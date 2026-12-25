"""Cross-backend audit. Never overwrite the original pilot."""

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from followup.analysis import P, features, weights

COLUMNS = {
    "mbpp": ["tf", "ft", "plain"],
    "controls": ["anonymous", "input_only", "negated"],
    "syntax": ["positive", "negative"],
    "patch": ["complete", "fixed", "buggy"],
    "polar": ["positiveg", "positiveb", "negativeg", "negativeb"],
}


def compare(path, new, model, group, backend, cols):
    original = pd.read_csv(path)
    measured = pd.read_csv(new)
    fields = [c for c in measured if c not in cols]
    a = original.sort_values(fields).reset_index(drop=True)
    b = measured.sort_values(fields).reset_index(drop=True)
    pd.testing.assert_frame_equal(a[fields], b[fields])
    assert np.isfinite(b[cols]).all().all()
    for col in cols:
        diff = (a[col] - b[col]).abs()
        yield {
            "backend": backend,
            "model": model,
            "group": group,
            "score": col,
            "n": len(a),
            "changed": ((a[col] > 0) != (b[col] > 0)).sum(),
            "mae": diff.mean(),
            "maximum": diff.max(),
            "correlation": a[col].corr(b[col]),
        }


def main():
    scratch = Path(".venv/reanalysis")
    folder = scratch / "research"
    folder.mkdir(exist_ok=True, parents=True)
    for script in Path("research").glob("*.py"):
        shutil.copy(script, folder)
    rows = []
    risks = []
    for model in ["model", "smol"]:
        for group, cols in COLUMNS.items():
            name = f"{model}_{group}.csv"
            src = P / "replayed" / name
            rows.extend(
                compare(Path("research") / name, src, model, group, "cloud_cpu", cols)
            )
            shutil.copy(src, folder)
        for directory in [Path("research"), P / "replayed"]:
            x = pd.read_csv(directory / f"{model}_controls.csv")
            for corpus, g in x.groupby("corpus"):
                f = features(g.rename(columns={"anonymous": "base"})[["task", "base"]])
                k = len(g) // 4
                err = ((g.anonymous > 0) != g.gold).astype(float)
                risks.append(
                    dict(
                        source=directory.name,
                        model=model,
                        corpus=corpus,
                        errors=err.sum(),
                        k=k,
                        **{
                            m: weights(f[m], k) @ err
                            for m in ["raw", "local", "signed"]
                        },
                    )
                )
    assert sum(r["n"] for r in rows) == 11116
    for src in sorted((P / "metal_partial").glob("*.csv")):
        m, group = src.stem.split("_")
        cols = ["tf"] if m == "smol" else COLUMNS[group]
        rows.extend(
            compare(Path("research") / src.name, src, m, group, "mlx_partial", cols)
        )
    rows.extend(
        compare(
            "research/model_mbpp.csv", P / "cpu_tf.csv", "model", "mbpp", "cpu", ["tf"]
        )
    )
    pd.DataFrame(rows).to_csv(P / "audit.csv", index=False, float_format="%.10g")
    pd.DataFrame(risks).to_csv(P / "audit_queues.csv", index=False)
    for script in [
        "stats",
        "paired",
        "symmetry",
        "syntax_results",
        "triage",
        "sensitivity",
        "review",
        "polar_results",
    ]:
        subprocess.run([sys.executable, str(folder / (script + ".py"))], check=True)
    # Summarize numerical drift over every derived CSV, keeping NaNs aligned.
    drift = []
    for src in sorted(folder.glob("*.csv")):
        if src.name.startswith(("model_", "smol_")):
            continue
        a, b = [pd.read_csv(x) for x in (Path("research") / src.name, src)]
        assert list(a) == list(b) and a.shape == b.shape
        for col in a:
            if not pd.api.types.is_numeric_dtype(a[col]):
                assert a[col].equals(b[col])
                continue
            d = (a[col] - b[col]).abs()
            drift.append(
                {
                    "table": src.stem,
                    "column": col,
                    "n": len(a),
                    "changed": (d > 1e-8).sum(),
                    "missing_changes": (a[col].isna() != b[col].isna()).sum(),
                    "maximum": d.max(),
                }
            )
    pd.DataFrame(drift).to_csv(P / "drift.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    main()
