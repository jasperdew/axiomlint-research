"""Direct answers and operator choices. A single rule per context."""

import json
import sys

import torch

from attribution.panel import write
from delegation.measure import CPU, Qwen, chat, measure, template
from delegation.releases.tasks import P, choices, generate
from delegation.transfer.tasks import KEYS


def bind(key, r):
    return chat(
        key,
        "Function f: "
        + r["spec"]
        + "\nPython parses version numbers before comparison. Which comparison should the tool use? Choose A, B, C or D.\n"
        + choices(r),
        "Answer:",
    )


def main(key):
    assert key in KEYS
    rows = list(generate())
    torch.manual_seed(108)
    engine = (CPU if key == "llama" else Qwen)(key)
    info = dict(model=key, threads=torch.get_num_threads())
    results, info["direct"] = measure(
        engine,
        [template(key, r["spec"], r["call"]) for r in rows],
        ["True", "False"],
        "direct",
    )
    bindings, info["binding"] = measure(
        engine, [bind(key, r) for r in rows[::4]], list("ABCD"), "binding"
    )
    write(
        P / (key + ".csv"),
        [
            dict(uid=r["uid"], **o, **bindings[i // 4])
            for i, (r, o) in enumerate(zip(rows, results))
        ],
    )
    (P / (key + ".json")).write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
