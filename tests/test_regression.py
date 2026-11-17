"""Every model reproduces the reference NPP (mg C m-2 d-1) in reference_npp.json.

The reference was computed before the reorganisation into subpackages; regenerate it
with `python tests/make_reference.py` only after a deliberate change to a model.
"""
import json
from pathlib import Path

import numpy as np
import pytest

from scenarios import SCENARIOS, run_all

REFERENCE = json.loads((Path(__file__).parent / "reference_npp.json").read_text())


@pytest.mark.parametrize("scenario", SCENARIOS, ids=[s[0] for s in SCENARIOS])
def test_models_match_reference(scenario):
    name, *args = scenario
    got = run_all(*args)
    ref = REFERENCE[name]
    assert set(got) == set(ref)
    for model, value in got.items():
        np.testing.assert_allclose(value, ref[model], rtol=1e-10, equal_nan=True,
                                   err_msg=model)
