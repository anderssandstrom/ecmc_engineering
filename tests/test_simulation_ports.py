import socket
import unittest
from unittest.mock import patch
from engineering.ecmc_simulation_qt import check_simulation_ports

class SimulationPortTests(unittest.TestCase):
    def test_free(self):
        with patch("engineering_doctor.port_available", return_value=True):
            check_simulation_ports()
    def test_tcp_conflict(self):
        with patch("engineering_doctor.port_available", side_effect=[False, True]):
            with self.assertRaisesRegex(ValueError, "5064.*TCP"):
                check_simulation_ports()
    def test_udp_conflict(self):
        with patch("engineering_doctor.port_available", side_effect=[True, False]):
            with self.assertRaisesRegex(ValueError, "5064.*UDP"):
                check_simulation_ports()
