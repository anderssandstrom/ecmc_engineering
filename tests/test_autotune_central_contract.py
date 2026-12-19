"""Cross-repository central PV contract in the pinned simulation environment."""
from pathlib import Path
import re
import unittest
ROOT=Path(__file__).resolve().parents[1]
class AutotuneContractTests(unittest.TestCase):
    def test_opt_in_precedes_configuration(self):
        script=(ROOT/'myProjects/MY_TEST_PROJECT_AUTOTUNE/MY_TEST_PROJECT_AUTOTUNE_startup.cmd').read_text()
        self.assertLess(script.index('ECMC_EXCITE_ENABLE'),script.index('require ecmccfg'))
        self.assertNotIn('ECMC_AX_EXCITE_ENABLE',script)
    def test_database_matches_core_parameters(self):
        core=(ROOT/'ecmc/devEcmcSup/motion/ecmcExcitationManager.cpp').read_text()
        database=(ROOT/'ecmccfg/db/core/ecmcExc.db').read_text()
        names=set(re.findall(r'mcu\.exc\.[a-z]+',database))
        self.assertEqual(len(names),29)
        self.assertTrue(names<=set(re.findall(r'mcu\.exc\.[a-z]+',core)))
        gui=(ROOT/'ecmc_cfg_tool/autotune/central.py').read_text()
        self.assertIn(':MCU-Excite-',gui)
        self.assertIn('def assert_axis',gui)
