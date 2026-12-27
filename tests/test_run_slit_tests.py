import argparse
import contextlib
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import run_slit_tests as wrapper


class SlitWrapperTests(unittest.TestCase):
    def setUp(self):
        # Offline tests must never launch Podman or pull images.
        probe = patch.object(wrapper.subprocess, 'check_output', return_value='3.2.0\n')
        self.plugin_probe = probe.start()
        self.addCleanup(probe.stop)

    def fixture(self, source):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        directory = root / 'ecmc_podman'
        directory.mkdir()
        launcher = directory / 'run-sim.sh'
        launcher.write_text(f'#!{sys.executable}\n' + source)
        launcher.chmod(0o755)
        return root

    def test_runs_tests_and_returns_status_after_stopping_ioc(self):
        root = self.fixture('import sys\nprint("iocRun: All initialization complete", flush=True)\nassert sys.stdin.readline() == "exit\\n"\n')
        args = argparse.Namespace(image='test', startup_timeout=2)
        terminal = io.StringIO()
        with patch.object(wrapper, 'ROOT', root), contextlib.redirect_stdout(terminal):
            result = wrapper.run_ioc(args, [sys.executable, '-c', 'raise SystemExit(7)'], os.environ.copy())
        self.assertEqual(result, 7)
        logs = list((root / 'test-results/slit').glob('*.log'))
        self.assertEqual(len(logs), 1)
        self.assertIn('iocRun: All initialization complete', logs[0].read_text())
        self.assertNotIn('iocRun: All initialization complete', terminal.getvalue())
        self.assertIn(str(logs[0]), terminal.getvalue())

    def test_plugin_versions_forwarded(self):
        root = self.fixture('import sys\nassert "SAFETY_TEST_VER=3.2.0" in sys.argv\nassert "DAQ_TEST_VER=3.2.0" in sys.argv\nassert "FFT_TEST_VER=3.2.0" in sys.argv\nprint("iocRun: All initialization complete", flush=True)\nsys.stdin.readline()\n')
        args = argparse.Namespace(image='test', startup_timeout=2, shutdown_only=True)
        with patch.object(wrapper, 'ROOT', root):
            self.assertEqual(wrapper.run_ioc(args, [], {}), 0)
        self.assertEqual(self.plugin_probe.call_count, 3)

    def test_ambiguous_plugin_version_rejected(self):
        self.plugin_probe.return_value = '3.2.0\n3.3.0\n'
        args = argparse.Namespace(image='test', startup_timeout=2)
        with patch.object(wrapper.subprocess, 'Popen') as launch:
            with self.assertRaisesRegex(RuntimeError, 'expected one installed version'):
                wrapper.run_ioc(args, [], {})
            launch.assert_not_called()

    def test_shutdown_failure_cannot_pass_qualification(self):
        root = self.fixture('import sys\nprint("iocRun: All initialization complete", flush=True)\nsys.stdin.readline()\nraise SystemExit(134)\n')
        args = argparse.Namespace(image='test', startup_timeout=2)
        with patch.object(wrapper, 'ROOT', root):
            with self.assertRaisesRegex(RuntimeError, 'IOC shutdown returned 134'):
                wrapper.run_ioc(args, [sys.executable, '-c', 'pass'], os.environ.copy())

    def test_shutdown_failure_preserves_failed_test_status(self):
        root = self.fixture('import sys\nprint("iocRun: All initialization complete", flush=True)\nsys.stdin.readline()\nraise SystemExit(134)\n')
        args = argparse.Namespace(image='test', startup_timeout=2)
        terminal = io.StringIO()
        with patch.object(wrapper, 'ROOT', root), contextlib.redirect_stderr(terminal):
            result = wrapper.run_ioc(args, [sys.executable, '-c', 'raise SystemExit(7)'], os.environ.copy())
        self.assertEqual(result, 7)
        self.assertIn('IOC shutdown returned 134', terminal.getvalue())

    def test_shutdown_only_does_not_launch_motion_tests(self):
        root = self.fixture('import sys\nprint("iocRun: All initialization complete", flush=True)\nsys.stdin.readline()\n')
        args = argparse.Namespace(image='test', startup_timeout=2, shutdown_only=True)
        with patch.object(wrapper, 'ROOT', root):
            self.assertEqual(wrapper.run_ioc(args, ['must-not-execute'], os.environ.copy()), 0)

    def test_repeat_stops_at_first_failure(self):
        with patch.object(wrapper.subprocess, 'run'), patch.object(wrapper, 'run_ioc', side_effect=[0,7,0]) as ioc:
            self.assertEqual(wrapper.main(['--prebuilt','--shutdown-only','--repeat','3']), 7)
            self.assertEqual(ioc.call_count, 2)

    def test_trace_axis_is_forwarded_to_ioc(self):
        root = self.fixture('import sys\nassert "ECMC_MOTOR_STATUS_TRACE_AXIS=6" in sys.argv\nprint("iocRun: All initialization complete", flush=True)\nsys.stdin.readline()\n')
        args = argparse.Namespace(image='test', startup_timeout=2, motor_status_trace_axis=6)
        with patch.object(wrapper, 'ROOT', root):
            self.assertEqual(wrapper.run_ioc(args, [sys.executable, '-c', 'pass'], os.environ.copy()), 0)

    def test_timeout_does_not_start_tests(self):
        root = self.fixture('import sys\nsys.stdin.readline()\n')
        args = argparse.Namespace(image='test', startup_timeout=.1)
        with patch.object(wrapper, 'ROOT', root):
            with self.assertRaisesRegex(RuntimeError, 'Timed out'):
                wrapper.run_ioc(args, ['must-not-execute'], os.environ.copy())

    def test_failed_start_does_not_start_tests(self):
        root = self.fixture('raise SystemExit(3)\n')
        args = argparse.Namespace(image='test', startup_timeout=2)
        with patch.object(wrapper, 'ROOT', root), patch.object(wrapper, 'stop_ioc'):
            with self.assertRaisesRegex(RuntimeError, 'before initialization'):
                wrapper.run_ioc(args, ['must-not-execute'], os.environ.copy())

    def test_list_does_not_build_or_start_ioc(self):
        with patch.object(wrapper.subprocess, 'call', return_value=0) as call, patch.object(wrapper.subprocess, 'run') as run, patch.object(wrapper, 'run_ioc') as ioc:
            self.assertEqual(wrapper.main(['--list', '--case', 'feedback', '--loop', 'closed']), 0)
            self.assertNotIn('--run', call.call_args.args[0])
            run.assert_not_called()
            ioc.assert_not_called()

    def test_plugins_enabled_by_default(self):
        with patch.object(wrapper.subprocess, 'run') as run, patch.object(wrapper, 'run_ioc', return_value=0) as ioc:
            self.assertEqual(wrapper.main([]), 0)
            self.assertIn('--plugins', run.call_args.args[0])
            args, selected, _ = ioc.call_args.args
            self.assertTrue(args.safety and args.daq and args.fft)
            self.assertNotIn('--no-safety', selected)
            self.assertNotIn('--no-daq', selected)

    def test_plugins_disabled_explicitly(self):
        with patch.object(wrapper.subprocess, 'run') as run, patch.object(wrapper, 'run_ioc', return_value=0) as ioc:
            self.assertEqual(wrapper.main(['--no-safety', '--no-daq', '--no-fft']), 0)
            self.assertNotIn('--plugins', run.call_args.args[0])
            args, selected, _ = ioc.call_args.args
            self.assertFalse(args.safety or args.daq or args.fft)
            self.assertIn('--no-safety', selected)
            self.assertIn('--no-daq', selected)

    def test_grbl_opt_in_builds_plugins(self):
        with patch.object(wrapper.subprocess, 'run') as run, patch.object(wrapper, 'run_ioc', return_value=0) as ioc:
            self.assertEqual(wrapper.main(['--no-safety', '--no-daq', '--no-fft', '--case', 'grbl']), 0)
            self.assertIn('--plugins', run.call_args.args[0])
            self.assertIn('--grbl', ioc.call_args.args[1])

    def test_build_failure_prevents_ioc_start(self):
        with patch.object(wrapper.subprocess, 'run', side_effect=[None, None, subprocess.CalledProcessError(1, 'build')]), patch.object(wrapper, 'run_ioc') as ioc:
            with self.assertRaises(subprocess.CalledProcessError):
                wrapper.main([])
            ioc.assert_not_called()

    def test_prebuilt_skips_build_and_sets_local_ca(self):
        with patch.object(wrapper.subprocess, 'run') as run, patch.object(wrapper, 'run_ioc', return_value=0) as ioc:
            self.assertEqual(wrapper.main(['--prebuilt', '--plant-only']), 0)
            self.assertEqual(run.call_count, 2)
            self.assertIn('--plant-only', ioc.call_args.args[1])
            self.assertEqual(ioc.call_args.args[2]['EPICS_CA_ADDR_LIST'], '127.0.0.1')


if __name__ == '__main__':
    unittest.main()
