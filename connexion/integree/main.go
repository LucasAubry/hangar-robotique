// Hangar's private transport. The local coordinator remains the owner of all training state.
package main

import (
	"bufio"
	"context"
	"crypto/rand"
	"crypto/sha256"
	"crypto/subtle"
	"crypto/tls"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"os"
	"sort"
	"strings"
	"sync"
	"time"

	"tailscale.com/client/local"
	"tailscale.com/ipn/ipnstate"
	"tailscale.com/tsnet"
)

const port = "47522"

type config struct {
	Role, Dir, Invite, Node string
	Version                 int
}
type machine struct {
	ID, Name string
	Online   bool
}
type route struct {
	sync.RWMutex
	node, endpoint string
}

var output sync.Mutex

func emit(m map[string]any) {
	output.Lock()
	defer output.Unlock()
	_ = json.NewEncoder(os.Stdout).Encode(m)
}

func known(p *ipnstate.PeerStatus, self *ipnstate.PeerStatus) bool {
	return p != nil && self != nil && self.UserID != 0 && p.UserID == self.UserID && !p.Expired && !p.IsTagged() && !p.ShareeNode
}

func (r *route) update(st *ipnstate.Status) ([]machine, string) {
	nodes := []machine{}
	addresses := map[string]string{}
	for _, p := range st.Peer {
		if !known(p, st.Self) || !strings.HasPrefix(p.HostName, "hangar-mac-") {
			continue
		}
		id := string(p.ID)
		nodes = append(nodes, machine{id, strings.TrimPrefix(p.HostName, "hangar-mac-"), p.Online})
		if p.Online && len(p.TailscaleIPs) > 0 {
			addresses[id] = net.JoinHostPort(p.TailscaleIPs[0].String(), port)
		}
	}
	sort.Slice(nodes, func(i, j int) bool { return nodes[i].ID < nodes[j].ID })
	r.Lock()
	defer r.Unlock()
	if r.node == "" && len(nodes) == 1 {
		r.node = nodes[0].ID
	}
	r.endpoint = addresses[r.node]
	return nodes, r.node
}

func requestSize(path string) int64 {
	switch path {
	case "/pulse", "/frame":
		return 32768
	case "/result":
		return 20000000
	default:
		return 0
	}
}

type destination struct {
	base, bearer string
	client       *http.Client
}

func (d destination) forward(w http.ResponseWriter, r *http.Request, device string) {
	limit := requestSize(r.URL.Path)
	if r.Method != "POST" || limit == 0 {
		http.NotFound(w, r)
		return
	}
	if r.ContentLength < 1 || r.ContentLength > limit {
		http.Error(w, "Taille incorrecte", 413)
		return
	}
	req, err := http.NewRequestWithContext(r.Context(), "POST", d.base+r.URL.Path, r.Body)
	if err != nil {
		http.Error(w, "Requête incorrecte", 400)
		return
	}
	req.ContentLength = r.ContentLength
	req.Header.Set("Content-Type", "application/json")
	if device != "" {
		req.Header.Set("X-Hangar-Device", device)
	}
	if d.bearer != "" {
		req.Header.Set("Authorization", "Bearer "+d.bearer)
	}
	res, err := d.client.Do(req)
	if err != nil {
		http.Error(w, "Reconnexion au Mac…", 503)
		return
	}
	defer res.Body.Close()
	w.Header().Set("Content-Type", "application/json")
	if res.ContentLength >= 0 {
		w.Header().Set("Content-Length", fmt.Sprint(res.ContentLength))
	}
	w.WriteHeader(res.StatusCode)
	_, _ = io.Copy(w, io.LimitReader(res.Body, 20000000))
}
func noRedirect(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }

func coordinator(invite string) (destination, error) {
	u, err := url.Parse(invite)
	if err != nil || u.Scheme != "atelier" || u.Hostname() != "127.0.0.1" || u.Port() == "" {
		return destination{}, errors.New("session locale incorrecte")
	}
	pin, token, ok := strings.Cut(strings.TrimPrefix(u.Path, "/"), "/")
	if !ok || len(pin) != 64 || token == "" {
		return destination{}, errors.New("identité locale incorrecte")
	}
	transport := &http.Transport{TLSClientConfig: &tls.Config{MinVersion: tls.VersionTLS12, InsecureSkipVerify: true, VerifyConnection: func(s tls.ConnectionState) error {
		if len(s.PeerCertificates) > 0 {
			sum := sha256.Sum256(s.PeerCertificates[0].Raw)
			if hex.EncodeToString(sum[:]) == pin {
				return nil
			}
		}
		return errors.New("certificat du coordinateur incorrect")
	}}}
	return destination{"https://" + u.Host, token, &http.Client{Transport: transport, Timeout: 20 * time.Second, CheckRedirect: noRedirect}}, nil
}

func host(ctx context.Context, s *tsnet.Server, lc *local.Client, c config) error {
	target, err := coordinator(c.Invite)
	if err != nil {
		return err
	}
	ln, err := s.Listen("tcp", ":"+port)
	if err != nil {
		return err
	}
	defer ln.Close()
	emit(map[string]any{"state": "Prêt à recevoir les PC alloués", "connected": true})
	return serve(ctx, ln, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		who, err := lc.WhoIs(r.Context(), r.RemoteAddr)
		if err != nil || who.Node == nil || who.Node.StableID == "" || who.UserProfile == nil {
			http.Error(w, "Accès refusé", 403)
			return
		}
		st, err := lc.StatusWithoutPeers(r.Context())
		if err != nil || st.Self == nil || st.Self.UserID == 0 || st.Self.UserID != who.UserProfile.ID || len(who.Node.Tags) > 0 {
			http.Error(w, "Accès refusé", 403)
			return
		}
		target.forward(w, r, string(who.Node.StableID))
	}))
}

func serve(ctx context.Context, ln net.Listener, h http.Handler) error {
	server := &http.Server{Handler: h, ReadHeaderTimeout: 5 * time.Second, ReadTimeout: 35 * time.Second, WriteTimeout: 35 * time.Second, MaxHeaderBytes: 8192}
	go func() { <-ctx.Done(); server.Close() }()
	err := server.Serve(ln)
	if errors.Is(err, http.ErrServerClosed) {
		return nil
	}
	return err
}

func pc(ctx context.Context, s *tsnet.Server, lc *local.Client, routing *route, notify func(map[string]any)) error {
	ln, err := net.Listen("tcp4", "127.0.0.1:0")
	if err != nil {
		return err
	}
	defer ln.Close()
	var secret [32]byte
	if _, err := rand.Read(secret[:]); err != nil {
		return err
	}
	token := hex.EncodeToString(secret[:])
	client := s.HTTPClient()
	client.Timeout = 20 * time.Second
	client.CheckRedirect = noRedirect
	notify(map[string]any{"local": "hangar-local://" + ln.Addr().String() + "/" + token})
	go func() {
		last := ""
		for ctx.Err() == nil {
			st, err := lc.Status(ctx)
			if err == nil {
				nodes, node := routing.update(st)
				data := map[string]any{"nodes": nodes, "node": node}
				b, _ := json.Marshal(data)
				if string(b) != last {
					notify(data)
					last = string(b)
				}
			} else {
				routing.Lock()
				routing.endpoint = ""
				routing.Unlock()
			}
			select {
			case <-ctx.Done():
				return
			case <-time.After(3 * time.Second):
			}
		}
	}()
	return serve(ctx, ln, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if subtle.ConstantTimeCompare([]byte(r.Header.Get("Authorization")), []byte("Bearer "+token)) != 1 {
			http.Error(w, "Accès refusé", 403)
			return
		}
		routing.RLock()
		addr := routing.endpoint
		routing.RUnlock()
		if addr == "" {
			http.Error(w, "En attente du Mac", 503)
			return
		}
		destination{"http://" + addr, "", client}.forward(w, r, "")
	}))
}

func run() error {
	input := bufio.NewScanner(os.Stdin)
	if !input.Scan() {
		return errors.New("configuration absente")
	}
	var c config
	if err := json.Unmarshal(input.Bytes(), &c); err != nil {
		return err
	}
	if c.Dir == "" || (c.Role != "mac" && c.Role != "pc") {
		return errors.New("configuration incorrecte")
	}
	ctx, stop := context.WithCancel(context.Background())
	defer stop()
	routing := &route{node: c.Node}
	go func() {
		for input.Scan() {
			var v struct{ Select string }
			if json.Unmarshal(input.Bytes(), &v) == nil && v.Select != "" {
				routing.Lock()
				routing.node = v.Select
				routing.endpoint = ""
				routing.Unlock()
			}
		}
		stop()
	}()
	hostname, _ := os.Hostname()
	hostname = strings.Split(hostname, ".")[0]
	if err := os.MkdirAll(c.Dir, 0700); err != nil {
		return err
	}
	s := &tsnet.Server{Dir: c.Dir, Hostname: "hangar-" + c.Role + "-" + hostname, UserLogf: func(string, ...any) {}}
	defer s.Close()
	lc, err := s.LocalClient()
	if err != nil {
		return err
	}
	go func() {
		last := ""
		for ctx.Err() == nil {
			st, err := lc.StatusWithoutPeers(ctx)
			if err == nil {
				if st.BackendState == "Running" {
					return
				}
				if st.AuthURL != "" && st.AuthURL != last {
					emit(map[string]any{"auth": st.AuthURL})
					last = st.AuthURL
				}
			}
			select {
			case <-ctx.Done():
				return
			case <-time.After(time.Second):
			}
		}
	}()
	if _, err = s.Up(ctx); err != nil {
		return err
	}
	if c.Role == "mac" {
		return host(ctx, s, lc, c)
	}
	return pc(ctx, s, lc, routing, emit)
}
func main() {
	if err := run(); err != nil && !errors.Is(err, context.Canceled) {
		emit(map[string]any{"error": err.Error()})
		os.Exit(1)
	}
}
