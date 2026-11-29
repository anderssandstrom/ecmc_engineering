import unittest

from engineering.ecmc_commissioning_diagnostics import suggest
from engineering.ecmc_commissioning_report import render_report


class CommissioningTests(unittest.TestCase):
    def test_unknown_is_not_healthy(self):
        report = "\n".join(suggest([], []))
        self.assertIn("unavailable", report)
        self.assertIn("No healthy-system conclusion", report)

    def test_concurrent_faults_are_not_causation(self):
        report = "\n".join(suggest(["Error 123"], [("2", "Not OP"), ("3", "Paused")]))
        self.assertIn("Error 123", report)
        self.assertIn("2: Not OP", report)
        self.assertIn("does not establish cause", report)
        self.assertIn("coverage incomplete", report)

    def test_enabled_is_not_acceptance(self):
        report = "\n".join(suggest(["Enabled"], [("1", "OP")]))
        self.assertIn("verify", report.lower())
        self.assertIn("does not verify", report)

    def test_report_preserves_incomplete_steps_and_notes(self):
        report = render_report("TEST", "2", "Slit", [("Configuration", True),
            ("Motion", False)], ["Cached observation"], "Check encoder.")
        for expected in ("TEST", "Axis ID: 2", "Slit", "- [x] Configuration",
                         "- [ ] Motion", "Cached observation", "Check encoder.",
                         "not a safety or acceptance certificate"):
            self.assertIn(expected, report)

    def test_missing_evidence_explicit(self):
        report = render_report("TEST", "1", "Axis", [], [], "")
        self.assertIn("No diagnostic review captured.", report)
        self.assertIn("No operator notes recorded.", report)
