"""Read-only installation diagnostics and pinned release metadata."""
import socket
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import engineering_doctor as doctor


class DoctorTests(unittest.TestCase):
    def test_empty_submodule_does_not_resolve_parent(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in doctor.MODULES:
                (root/name).mkdir()
            with patch.object(doctor, "git", return_value="expected"):
                result = doctor.submodules(root)
            self.assertTrue(all(item["status"] == "missing" for item in result.values()))

    def test_occupied_tcp_port(self):
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            self.assertFalse(doctor.port_available(listener.getsockname()[1], socket.SOCK_STREAM))

    def test_simulation_checks_are_opt_in(self):
        with patch.object(doctor, "port_available", return_value=True) as probe:
            report = doctor.inspect(simulation=False)
            probe.assert_not_called()
            self.assertNotIn("simulation", report)
            self.assertEqual(report["schema"], 1)
