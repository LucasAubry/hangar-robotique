import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from connexion.embarquee import auth_url


class EmbeddedTests(unittest.TestCase):
    def test_authentication_page(self):
        self.assertTrue(auth_url("https://login.tailscale.com/a/example"))
        self.assertFalse(auth_url("https://login.tailscale.com.example.org/a/example"))
        self.assertFalse(auth_url("http://login.tailscale.com/a/example"))

    @unittest.skipUnless(os.name == "nt" and Path("hangar-connexion.exe").exists(), "Agent Windows portable")
    def test_first_allocation_and_stop(self):
        import tkinter as tk
        from agent_windows import windows_ui
        root = tk.Tk()
        root.withdraw()
        self.addCleanup(root.destroy)
        with tempfile.TemporaryDirectory() as folder, \
                patch("connexion.embarquee.state_folder", return_value=Path(folder)/"node"), \
                patch.object(windows_ui, "SETTINGS", Path(folder)/"agent.json"), \
                patch.object(windows_ui.webbrowser, "open") as browser:
            ui = windows_ui.AgentWindow(root)
            ui.start_button.invoke()
            try:
                deadline = time.monotonic() + 55
                while ui.running and not browser.called and time.monotonic() < deadline:
                    root.update()
                    time.sleep(.04)
                self.assertTrue(browser.called, "Le bouton Allouer doit proposer l’association au premier lancement.")
                self.assertTrue(auth_url(browser.call_args.args[0]))
            finally:
                ui.stop()
                deadline = time.monotonic() + 12
                while ui.running and time.monotonic() < deadline:
                    root.update()
                    time.sleep(.05)
            self.assertFalse(ui.running)
