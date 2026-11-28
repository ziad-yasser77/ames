"""End-to-end test of the whole code path on SYNTHETIC data.

Trains tiny models (quick mode), exports artifacts to a temp dir, then loads
them in a FRESH Python process (proving the pickle only needs the project
modules, not the notebook) and runs the verification checks.

Run:  python tests/test_synthetic_end_to_end.py     (or: pytest tests)
These numbers are meaningless; this only proves the pipeline/export/app logic.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.synthetic_data import make_synthetic_ames  # noqa: E402
from tests.verify_saved_model import verify  # noqa: E402
from train_model import train_and_export  # noqa: E402


def test_end_to_end(tmp_path: Path | None = None) -> None:
    out = Path(tmp_path) if tmp_path else Path(tempfile.mkdtemp())
    df = make_synthetic_ames(n=600)
    meta = train_and_export(df, out, final_model_choice="auto", quick=True, n_jobs=1)

    assert (out / "house_price_model.pkl").is_file()
    assert (out / "metadata.json").is_file()
    json.loads((out / "metadata.json").read_text())          # valid JSON
    assert set(meta["metrics"]) == {"Ridge", "SVR", "Random Forest", "Gradient Boosting", "Weighted Blend"}
    for m in meta["metrics"].values():
        assert set(m) == {"train", "validation", "test"}
    assert len(meta["raw_columns"]) == 79

    # in-process checks
    assert verify(out / "house_price_model.pkl", out / "metadata.json")

    # fresh-process check: no notebook, no state from training
    proc = subprocess.run(
        [sys.executable, str(ROOT / "tests" / "verify_saved_model.py"),
         "--model", str(out / "house_price_model.pkl"), "--meta", str(out / "metadata.json")],
        capture_output=True, text=True, cwd=tempfile.gettempdir(),
    )
    print(proc.stdout[-1500:])
    assert proc.returncode == 0, proc.stdout + proc.stderr

    # user-override path
    meta_rf = train_and_export(df, Path(tempfile.mkdtemp()), "Random Forest", quick=True, n_jobs=1)
    assert meta_rf["final_model"] == "Random Forest"


if __name__ == "__main__":
    test_end_to_end()
    print("SYNTHETIC END-TO-END TEST PASSED")
