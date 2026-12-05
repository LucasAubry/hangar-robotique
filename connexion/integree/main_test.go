package main

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"testing"
	"time"

	"tailscale.com/tsnet"
	"tailscale.com/tstest/integration"
	"tailscale.com/tstest/integration/testcontrol"
	"tailscale.com/types/logger"
)

func TestTwoAllocatedPCs(t *testing.T) {
	t.Setenv("TS_LOG_TARGET", "http://127.0.0.1:1")
	control := &testcontrol.Server{DERPMap: integration.RunDERPAndSTUN(t, logger.Discard, "127.0.0.1"), AllNodesSameUser: true, AllOnline: true}
	control.HTTPTestServer = httptest.NewServer(control)
	defer control.HTTPTestServer.Close()
	ctx, cancel := context.WithTimeout(context.Background(), 90*time.Second)
	defer cancel()
	start := func(name string) *tsnet.Server {
		node := &tsnet.Server{Dir: t.TempDir(), Hostname: name, ControlURL: control.HTTPTestServer.URL, Logf: logger.Discard, UserLogf: logger.Discard}
		t.Cleanup(func() { node.Close() })
		if _, err := node.Up(ctx); err != nil {
			t.Fatal(err)
		}
		return node
	}
	coordinator := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "Bearer test-session" || r.URL.Path != "/pulse" {
			http.Error(w, "denied", 403)
			return
		}
		data, _ := io.ReadAll(r.Body)
		fmt.Fprintf(w, "%s:%s", r.Header.Get("X-Hangar-Device"), data)
	}))
	defer coordinator.Close()
	pin := sha256.Sum256(coordinator.Certificate().Raw)
	mac := start("hangar-mac-test")
	macAPI, _ := mac.LocalClient()
	go host(ctx, mac, macAPI, config{Invite: "atelier://" + coordinator.Listener.Addr().String() + "/" + hex.EncodeToString(pin[:]) + "/test-session"})
	addresses := []*url.URL{}
	var devices []string
	for i := 1; i <= 2; i++ {
		worker := start(fmt.Sprintf("hangar-pc-%d", i))
		api, _ := worker.LocalClient()
		status, err := api.Status(ctx)
		if err != nil {
			t.Fatal(err)
		}
		devices = append(devices, string(status.Self.ID))
		ready := make(chan string, 1)
		go pc(ctx, worker, api, &route{}, func(m map[string]any) {
			if v, ok := m["local"].(string); ok {
				ready <- v
			}
		})
		select {
		case s := <-ready:
			u, _ := url.Parse(s)
			addresses = append(addresses, u)
		case <-ctx.Done():
			t.Fatal(ctx.Err())
		}
	}
	if devices[0] == "" || devices[0] == devices[1] {
		t.Fatal("distinct authenticated devices required")
	}
	for i, u := range addresses {
		for {
			payload := fmt.Sprintf("pc-%d", i)
			req, _ := http.NewRequestWithContext(ctx, "POST", "http://"+u.Host+"/pulse", strings.NewReader(payload))
			req.Header.Set("Authorization", "Bearer "+strings.TrimPrefix(u.Path, "/"))
			res, err := http.DefaultClient.Do(req)
			if err == nil {
				data, _ := io.ReadAll(res.Body)
				res.Body.Close()
				if res.StatusCode == 200 && string(data) == devices[i]+":"+payload {
					break
				}
				if res.StatusCode != 503 {
					t.Fatalf("unexpected status %d: %s", res.StatusCode, data)
				}
			}
			select {
			case <-ctx.Done():
				t.Fatal("worker never reached the private coordinator", ctx.Err())
			case <-time.After(300 * time.Millisecond):
			}
		}
	}
}
