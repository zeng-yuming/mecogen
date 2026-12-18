"""Reference values are outputs of the paper's pipeline. Slow tests run with MECOGEN_SLOW=1."""
import json
import os

import numpy as np
try:
    import pytest
except ImportError:
    pytest = None

from mecogen.datasets.ipsc import IPSCCore
from mecogen.mechanisms.ipsc import fit as F
from mecogen.mechanisms.ipsc.model import IPSCMechanism

REF = json.load(open(os.path.join(os.path.dirname(__file__), "reference", "ipsc_stage1.json")))
SLOW = os.environ.get("MECOGEN_SLOW") == "1"


def _fixture(f):
    return pytest.fixture(scope="module")(f) if pytest else f


@_fixture
def mech():
    data = IPSCCore()
    return IPSCMechanism(data), data


def test_simulator(mech):
    m, data = mech
    c = REF["sim_check"]
    snaps = m.simulate(np.array(REF["theta"]["0,1,3,5,7"]), c["N"], c["seed"], qmax_correction=np.array(c["qmax_correction"]))
    assert m.state_fractions(snaps, data.days).tolist() == c["fractions"]
    assert float(snaps[15][0].sum()) == c["x_sum_day15"]


def test_fit_ctmc(mech, split="0,1,3"):
    if not SLOW:
        return
    m, data = mech
    theta, obj = F.fit_ctmc(m, data, [int(x) for x in split.split(",")])
    assert np.array_equal(theta, np.array(REF["theta"][split]))
    assert obj == REF["objective"][split]


if __name__ == "__main__":
    data = IPSCCore()
    test_simulator((IPSCMechanism(data), data))
    print("test_simulator passed")
