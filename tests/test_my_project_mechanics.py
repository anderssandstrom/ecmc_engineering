import json
from pathlib import Path
import subprocess
import sys
import unittest

class MyProjectMechanicsTest(unittest.TestCase):
    def test_native_plan_and_scaling(self):
        root = Path(__file__).resolve().parents[1]
        code = """
import json
from pathlib import Path
import sys
root = Path(sys.argv[1])
sys.path.insert(0, str(root/'ecmccfg/tools/simulation'))
from mechanics.config import loads
from mechanics.transport import plan
from mechanics.native import Adapter
from ioc import Slave
p = root/'myProjects/MY_TEST_PROJECT/simulation'
cfg = loads((p/'mechanics.json').read_text())
settings = json.loads((p/'native.json').read_text())
for hw in ('EL7211-9014', 'EL7211-0010'):
    key, slave, channel, module, options = plan(cfg,[Slave(0,0,hw)],settings)[0]
a = Adapter(cfg,key,module,options,0)
assert channel == '01'
assert abs(cfg.axes[key]['encoder']['counts_per_output_unit'] * .001 - 1048576) < 1e-6
assert abs(2147483648/options.velocity_units_per_rev_per_second-8000)<1e-6
for control in (6,7,15):
    for _ in range(5):
        a.step(control,0,.005)
assert a.feedback().drive_status == 0x27
for _ in range(100):
    a.step(15,26844,.005)
assert a.model.state.drive_position > 0
assert a.model.state.drive_position < .001
"""
        subprocess.run([sys.executable, "-c", code, str(root)], check=True)
