"""One-command offline replay in a disposable copy. No inference and no downloads."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main(regenerate):
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp)
        for folder in ("followup", "crossover", "attribution", "delegation"):
            dest = target / folder
            dest.mkdir()
            for src in (ROOT / folder).glob("*.py"):
                shutil.copyfile(src, dest / src.name)
        for folder in (
            "delegation/transfer",
            "delegation/releases",
            "delegation/history",
            "paper/tables",
        ):
            (target / folder).mkdir(parents=True)
        for src in (ROOT / "delegation/transfer").glob("*.py"):
            shutil.copyfile(src, target / "delegation/transfer" / src.name)
        for src in (ROOT / "delegation/releases").glob("*.py"):
            shutil.copyfile(src, target / "delegation/releases" / src.name)
        for src in (ROOT / "delegation/history").glob("*.py"):
            shutil.copyfile(src, target / "delegation/history" / src.name)
        inputs = [
            "delegation/history/projects.txt",
            "delegation/history/dates.json",
            "delegation/history/llama.csv",
            "delegation/history/q15.csv",
            "delegation/releases/projects.txt",
            "delegation/releases/versions.json",
            *[f"delegation/releases/{key}.csv" for key in ("llama", "q15", "q05")],
            "attribution/frame.csv",
            "crossover/frame.csv",
            "delegation/tasks.json",
        ]
        for key in ("llama", "q15", "gemma"):
            inputs += [
                f"attribution/{key}.csv",
                f"attribution/schema_{key}.csv",
                f"crossover/test_{key}.csv",
            ]
        for key in ("llama", "q15"):
            inputs.extend(
                [
                    f"delegation/{key}.json",
                    f"delegation/{key}.csv",
                    f"delegation/{key}_binding.csv",
                ]
            )
        if regenerate:
            (target / ".venv").mkdir()
            for f in ("normalization.txt", "cpython.tgz"):
                (target / ".venv" / f).symlink_to(ROOT / ".venv" / f)
        for i in [1, 2]:
            if not regenerate:
                inputs.append(f"delegation/transfer/cases_{i}.csv")
            for key in ("llama", "q15", "q05"):
                inputs.append(f"delegation/transfer/{key}_{i}.csv")
        for f in inputs:
            shutil.copyfile(ROOT / f, target / f)

        def run(module, *args):
            subprocess.run(
                [sys.executable, "-m", "delegation." + module, *args],
                cwd=target,
                check=True,
                env={
                    **os.environ,
                    "OPENBLAS_NUM_THREADS": "1",
                    "MKL_NUM_THREADS": "1",
                    "OMP_NUM_THREADS": "1",
                    "PYTHONPATH": str(target),
                },
                stdout=subprocess.DEVNULL,
            )

        for module in (
            "tasks",
            "screen",
            "evaluate",
            "diagnostics",
            "verify",
            "tables",
            "power",
        ):
            run(module)
        for i in ("1", "2"):
            if regenerate:
                run("transfer.evaluate", "prepare", i)
            run("transfer.evaluate", i)
            run("transfer.verify", i)
        run("transfer.tables")
        if (
            json.loads((target / "delegation/transfer/decision_2.json").read_text())[
                "decision"
            ]
            == "replicate"
        ):
            run("transfer.challenge")
        run("releases.evaluate")
        run("releases.verify")
        run("history.evaluate")
        run("history.verify")
        checks = 0
        for generated in sorted(target.rglob("*")):
            name = generated.relative_to(target)
            if generated.suffix not in (".csv", ".tex", ".json") or (
                str(name) in inputs and generated.name != "tasks.json"
            ):
                continue
            ref = ROOT / name
            if generated.suffix == ".csv":
                pd.testing.assert_frame_equal(
                    pd.read_csv(ref),
                    pd.read_csv(generated),
                    check_dtype=False,
                    check_exact=False,
                    atol=1e-8,
                    rtol=1e-8,
                    obj=str(name),
                )
            else:
                if generated.read_bytes() != ref.read_bytes():
                    raise ValueError(name)
            checks += 1
        print(
            f"Matched {checks} regenerated files. Archived margins were used throughout."
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sources",
        action="store_true",
        help="also rebuild cases from both cached source archives",
    )
    main(parser.parse_args().sources)
