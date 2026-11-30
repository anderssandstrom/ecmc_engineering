import unittest
from unittest.mock import patch
import release_manifest as release
from pathlib import Path
from types import SimpleNamespace


class ReleaseManifestTests(unittest.TestCase):
    def test_clean_pinned_capture(self):
        report = {"errors": [], "submodules": {"ecmc": {"status": "matched"}}}
        with patch.object(release, "inspect", return_value=report), \
             patch.object(release, "git", return_value=""), \
             patch.object(release.subprocess, "run", return_value=SimpleNamespace(stdout="z==1\na==2\n")):
            result = release.capture(Path("."))
        self.assertEqual(result["python_lock"], ["a==2", "z==1"])

    def test_dirty_rejected(self):
        report = {"errors": [], "submodules": {}}
        with patch.object(release, "inspect", return_value=report), \
             patch.object(release, "git", return_value=" M README.md"):
            with self.assertRaises(RuntimeError):
                release.capture()

    def test_pin_mismatch_rejected(self):
        report = {"errors": [], "submodules": {"ecmc": {"status": "different"}}}
        with patch.object(release, "inspect", return_value=report):
            with self.assertRaises(RuntimeError):
                release.capture()
