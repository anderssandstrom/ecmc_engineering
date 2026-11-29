"""Offline injection contract, including real Fields validation with fake CA."""
import contextlib
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

from engineering.ecmc_sim_fault import field_name, inject_once, validate_environment

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ecmccfg/tools/simulation'))
from manual import Fields


class FaultTests(unittest.TestCase):
    def test_target_allowlist(self):
        self.assertEqual(field_name('SIMIOC', 0, 2, 'positionActual01_2'),
                         'SIMIOC:SIM:ec0:s2:positionActual01_2')
        for prefix, master, slave, field in (
            ('LIVE:axis', 0, 0, 'driveStatus01'), ('SIMIOC', -1, 0, 'driveStatus01'),
            ('SIMIOC', 256, 0, 'driveStatus01'), ('SIMIOC', 0, 65536, 'driveStatus01'),
            ('SIMIOC', 0, 0, 'driveControl01'), ('SIMIOC', 0, 0, 'binaryOutput01'),
            ('SIMIOC', 0, 0, 'driveStatus01-Set'), ('SIMIOC', 0, 0, 'driveStatus01.VAL')):
            with self.subTest(field=field, prefix=prefix, master=master, slave=slave):
                with self.assertRaises(ValueError):
                    field_name(prefix, master, slave, field)

    def test_environment_rejects_live_discovery(self):
        env = dict(ECMC_ONLINE_SESSION='simulation', EPICS_CA_AUTO_ADDR_LIST='NO',
                   EPICS_CA_ADDR_LIST='127.0.0.1')
        validate_environment(env)
        for key, value in (('ECMC_ONLINE_SESSION', 'live'), ('EPICS_CA_AUTO_ADDR_LIST', 'YES'),
                           ('EPICS_CA_ADDR_LIST', '127.0.0.1 controller'),
                           ('EPICS_CA_NAME_SERVERS', 'controller')):
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_environment(dict(env, **{key: value}))
        for key in env:
            with self.assertRaises(ValueError):
                validate_environment({k: v for k, v in env.items() if k != key})

    def fields(self, record='mbboDirect', bits=16, connected=True, put_result=1):
        name = 'SIMIOC:SIM:ec0:s2:driveStatus01'
        pvs, writes = [], []
        def factory(pvname, **kwargs):
            pv = Mock(pvname=pvname, connected=connected, read_access=True, write_access=True)
            pv.wait_for_connection.return_value = connected
            pv.get.return_value = ('mbboDirect' if pvname.endswith('-Set.RTYP') else record) if pvname.endswith('.RTYP') else bits if pvname.endswith('.NOBT') else 0
            pv.put.side_effect = lambda value, **kw: writes.append((pvname, value)) or put_result
            pvs.append(pv)
            return pv
        return name, Fields([name], 1, factory), pvs, writes

    def test_single_write_and_readback_cleanup(self):
        name, fields, pvs, writes = self.fields()
        with contextlib.redirect_stdout(io.StringIO()) as output:
            inject_once(name, 8, fields)
        self.assertEqual(writes, [(name, 8)])
        self.assertIn('Before: 0', output.getvalue())
        self.assertIn('Immediate readback: 0', output.getvalue())
        self.assertIn('may overwrite', output.getvalue())
        for pv in pvs:
            pv.disconnect.assert_called_once()

    def test_rejects_command_alias_and_out_of_range_without_write(self):
        for record, value in (('mbbiDirect', 1), ('mbboDirect', 65536), ('mbboDirect', -1)):
            name, fields, pvs, writes = self.fields(record=record)
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(ValueError):
                inject_once(name, value, fields)
            self.assertEqual(writes, [])
            for pv in pvs:
                pv.disconnect.assert_called_once()

    def test_connection_and_write_failure_release_handles(self):
        for options in ({'connected': False}, {'put_result': -1}):
            name, fields, pvs, writes = self.fields(**options)
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(RuntimeError):
                inject_once(name, 1, fields)
            for pv in pvs:
                pv.disconnect.assert_called_once()

    def test_exact_unsigned_64_bit_wire_value(self):
        name, fields, pvs, writes = self.fields(record='int64out')
        with contextlib.redirect_stdout(io.StringIO()):
            inject_once(name, 2**64 - 1, fields)
        self.assertEqual(writes, [(name, -1)])
