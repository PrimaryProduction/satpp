"""Regenerate tests/reference_npp.json from the current code."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from scenarios import SCENARIOS, run_all  # noqa: E402

ref = {name: run_all(*args) for name, *args in SCENARIOS}
(Path(__file__).parent / "reference_npp.json").write_text(json.dumps(ref,
                                                                     indent=1) + "\n")
print(json.dumps(ref, indent=1))
