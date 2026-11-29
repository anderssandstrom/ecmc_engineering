"""Read-only comparison regression tests, without Qt or IOC connections."""
import unittest
from types import SimpleNamespace
from pathlib import Path
from engineering.ecmc_project_compare import compare_inventory, compare_startup_parameters


def obj(kind, **details):
    return SimpleNamespace(kind=kind, details=list(details.items()),
                           title=kind, source=Path("startup.cmd"), line=7)


class ComparisonTests(unittest.TestCase):
    def test_matching_and_differing_objects(self):
        project = [
            obj("slave", SLAVE_ID="00", HW_DESC="EL7062_OPT"),
            obj("slave", SLAVE_ID="1", HW_DESC="EL1008"),
            obj("axis", AXIS_ID="2", AX_NAME="X"),
            obj("axis", AXIS_ID="3", AX_NAME="Y"),
            obj("plc", PLC_ID="4"),
            obj("master_slave_sm", SM_ID="5"),
        ]
        runtime = {"hardware": [{"id": "0", "name": "EL7062"}, {"id": "1", "name": "EL2008"}],
                   "axes": [{"id": "2", "name": "X"}, {"id": "3", "name": "Z"}],
                   "plcs": [{"id": "4", "name": "PLC 4"}],
                   "state_machines": [{"id": "5", "name": "State Machine 5"}]}
        results = {r.identifier: r.status for r in compare_inventory(project, runtime)}
        self.assertEqual(results, {"0": "Type consistent (not verified)", "1": "Check hardware type",
                         "2": "ID and name match", "3": "Check axis name",
                         "4": "ID match only", "5": "ID match only"})

    def test_missing_and_unknown_are_not_confirmed_mismatches(self):
        project = [obj("axis", AXIS_ID="1"), obj("axis", AXIS_ID="${AXIS}"),
                   obj("slave", HW_DESC="EL1008"), obj("plc", PLC_ID="2")]
        runtime = {"axes": [{"id": "9", "name": "Axis 9"}]}
        rows = compare_inventory(project, runtime)
        statuses = [row.status for row in rows]
        self.assertEqual(statuses.count("Unresolved / implicit ID"), 2)
        self.assertIn("Not discovered", statuses)
        self.assertIn("Not matched in project", statuses)
        self.assertIn("Inventory unavailable", statuses)

    def test_duplicate_ids_are_ambiguous(self):
        project = [obj("axis", AXIS_ID="1"), obj("axis", AXIS_ID="01")]
        rows = compare_inventory(project, {"axes": [{"id": "1", "name": "Axis 1"}]})
        self.assertEqual([row.status for row in rows], ["Ambiguous ID", "Ambiguous ID"])

    def test_fallback_runtime_name_and_unresolved_project_name(self):
        rows = compare_inventory(
            [obj("axis", AXIS_ID="1", AX_NAME="X"), obj("axis", AXIS_ID="2", AX_NAME="${NAME}")],
            {"axes": [{"id": "1", "name": "Axis 1"}, {"id": "2", "name": "Y"}]})
        self.assertEqual([row.status for row in rows], ["ID match only", "ID match only"])
        self.assertEqual(rows[0].source, Path("startup.cmd"))
        self.assertEqual(rows[0].line, 7)


    def test_startup_parameter_comparison(self):
        project = obj("require", MODULE="ecmccfg")
        project.linked_file_details = [("EC_RATE", "1000"), ("MASTER_ID", "0"), ("ENG_MODE", "1")]
        snapshot = {"ecmc": [{"name": "General", "items": [
            {"label": "Realtime rate", "value": "1000.000"},
            {"label": "EtherCAT master", "value": "1"},
            {"label": "Engineering mode", "value": "Yes"}]}]}
        rows = compare_startup_parameters([project], snapshot)
        self.assertEqual([r.status for r in rows],
                         ["Parameter match", "Check startup parameter", "Parameter match"])
        self.assertEqual(rows[0].configured, "1000 Hz")

    def test_startup_unresolved_and_missing_values(self):
        project = obj("require", MODULE="ecmccfg")
        project.linked_file_details = [("EC_RATE", "${RATE}"), ("MASTER_ID", "0")]
        rows = compare_startup_parameters([project], {})
        self.assertEqual([r.status for r in rows],
                         ["Unresolved parameter", "Runtime value unavailable"])
        self.assertEqual(compare_startup_parameters([obj("require", MODULE="other")], {}), [])

    def test_multiple_requires_are_ambiguous(self):
        first = obj("require", MODULE="ecmccfg")
        second = obj("require", MODULE="ecmccfg")
        first.linked_file_details = [("EC_RATE", "1000")]
        second.linked_file_details = [("EC_RATE", "500")]
        rows = compare_startup_parameters([first, second], {})
        self.assertEqual([r.status for r in rows], ["Ambiguous startup scope"] * 2)



    def test_axis_comparison_macros_and_missing_readbacks(self):
        from engineering.ecmc_project_compare import compare_axis_parameters
        rows = compare_axis_parameters(
            "trajectory:\n  velocity: ${VEL} # retained\n  acceleration: 3\n  jerk: ${UNKNOWN}\n  deceleration: 4\n",
            {"VEL": "2.0"},
            {"raw_values": {"trajectory.velocity": "2", "trajectory.acceleration": "5"}},
            Path("axis.yaml"))
        self.assertEqual([r.status for r in rows],
                         ["Match", "Difference", "Unresolved / unsupported value", "Readback unavailable"])
        self.assertIn("${VEL}", rows[0].configured)
        self.assertEqual(rows[0].line, 2)
        self.assertEqual(rows[0].source, Path("axis.yaml"))

    def test_axis_comparison_units_and_quantization(self):
        from engineering.ecmc_project_compare import compare_axis_parameters
        rows = compare_axis_parameters(
            "controller:\n  Kp: 2\n  TiMs: 10\nmonitoring:\n  lag:\n    timeMs: 3\n",
            {}, {"raw_values": {"controller.Kp": "2", "controller.Ki": "0.4",
                                "monitoring.lag.time": "2"}, "conversion": {"rate": 500}})
        self.assertEqual([r.status for r in rows], ["Match"] * 3)
        self.assertEqual(rows[-1].discovered, "4")

    def test_axis_comparison_ambiguity_and_conversion_failure(self):
        from engineering.ecmc_project_compare import compare_axis_parameters
        rows = compare_axis_parameters(
            "controller:\n  Kp: 1\n  Ki: 0.1\n  TiMs: 10\nmonitoring:\n  lag:\n    timeMs: 4\n",
            {}, {"raw_values": {"controller.Kp": "1", "controller.Ki": "0.1",
                                "monitoring.lag.time": "2"}})
        self.assertEqual([r.status for r in rows],
                         ["Match", "Ambiguous parameter", "Ambiguous parameter", "Conversion unavailable"])


if __name__ == "__main__":
    unittest.main()
