"""Recompute analyses from exported numeric scores. No GPU or network required."""

from pathlib import Path
import os, subprocess, sys

os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
import numpy as np, pandas as pd

P = Path(__file__).parent.resolve()


def run(programs):
    folder = "research"
    for program in programs.split():
        print("Running", folder, program, flush=True)
        subprocess.run(
            [sys.executable, str(P / folder / (program + ".py"))], check=True
        )


if not __debug__:
    raise RuntimeError("Run without -O so validation checks remain active")
if __name__ == "__main__":
    q = P / "research"
    counts = {
        "mbpp": (348, 3),
        "controls": (585, 3),
        "patch": (359, 3),
        "polar": (128, 4),
        "syntax": (585, 2),
    }
    decisions = 0
    for name, (n, k) in counts.items():
        for m in ["model", "smol"]:
            t = pd.read_csv(q / (m + "_" + name + ".csv"))
            assert t.shape[0] == n and not t.isna().any().any()
            decisions += n * k
    assert decisions == 11116
    run("stats paired symmetry syntax_results triage sensitivity review polar_results")
    t = pd.read_csv(q / "triage.csv").query("author=='model' and rule=='own_center'")
    assert dict(zip(t.corpus, t.found)) == {"he": 43, "mbpp": 65}
    assert (
        pd.read_csv(q / "patch_results.csv").query("subset=='overall'").both_no.sum()
        == 718
    )
    print("R4 OK", flush=True)
