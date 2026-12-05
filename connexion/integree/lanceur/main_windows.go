// The portable runtime and the UI are shipped beside this Windows launcher.
package main

import (
	"os"
	"os/exec"
	"path/filepath"
	"syscall"
	"unsafe"
)

func main() {
	exe, err := os.Executable()
	if err == nil {
		folder := filepath.Dir(exe)
		cmd := exec.Command(filepath.Join(folder, "runtime", "pythonw.exe"), "-E", "-s", "-m", "agent_windows.windows_ui")
		cmd.Dir = folder
		cmd.SysProcAttr = &syscall.SysProcAttr{HideWindow: true}
		err = cmd.Start()
	}
	if err != nil {
		msg, _ := syscall.UTF16PtrFromString("Extrais entièrement le ZIP de Hangar puis rouvre l’application.\n" + err.Error())
		title, _ := syscall.UTF16PtrFromString("Hangar Robotique")
		syscall.NewLazyDLL("user32.dll").NewProc("MessageBoxW").Call(0, uintptr(unsafe.Pointer(msg)), uintptr(unsafe.Pointer(title)), 16)
		os.Exit(1)
	}
}
