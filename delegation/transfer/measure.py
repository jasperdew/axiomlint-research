"""Transfer adapters. No label, execution result or right menu slot enters inference."""

import json
import sys

import torch

from attribution.panel import write
from delegation.measure import CPU, Qwen, chat, measure, second, template
from delegation.transfer.tasks import KEYS, P, generate, menu, sources


def bind(key, r):
    options = menu(r["domain"], r["anchor"])[1]
    choices = "\n".join(
        f"{letter}. {options[int(o)]}" for letter, o in zip("ABCD", r["options"])
    )
    desc = {
        "unicode": "Which Unicode form should leave the input unchanged?",
        "path": "For path s and literal x, which test should Python run?",
        "date": "For input date s and reference date x, which test should Python run?",
    }
    return chat(
        key,
        "Function f: "
        + r["spec"]
        + "\n"
        + desc[r["domain"]]
        + " Choose A, B, C or D.\n"
        + choices,
        "Answer:",
    )


def main(key, phase):
    assert key in KEYS
    rows = list(generate(phase, *sources()))
    torch.manual_seed(108)
    engine = (CPU if key == "llama" else Qwen)(key)
    meta = dict(key=key, threads=torch.get_num_threads(), phase=phase)
    labels = ["True", "False"]
    prompts = [template(key, r["spec"], r["call"]) for r in rows]
    out, meta["direct"] = measure(engine, prompts, labels, "direct")
    bindings, meta["binding"] = measure(
        engine, [bind(key, r) for r in rows[::4]], list("ABCD"), "binding"
    )
    selected = [
        min(range(i, i + 4), key=lambda j: abs(out[j]["direct"]))
        for i in range(0, len(rows), 4)
    ]
    rev = [i for i, r in enumerate(rows) if r["variant"]]
    for kind, idx, texts in [
        (
            "review",
            selected,
            [second(key, rows[i], out[i]["direct"] > 0, False) for i in selected],
        ),
        (
            "reverse",
            rev,
            [prompts[i].replace("True or False", "False or True") for i in rev],
        ),
    ]:
        if kind == "reverse":
            assert all(t != prompts[i] for i, t in zip(idx, texts))
        scores, meta[kind] = measure(engine, texts, labels, kind)
        for i, o in enumerate(out):
            o.update({kind: "", kind + "_tokens": ""})
        for i, score in zip(idx, scores):
            out[i].update(score)
    name = f"{key}_{phase}"
    write(
        P / (name + ".csv"),
        [
            dict(uid=r["uid"], **o, **bindings[i // 4])
            for i, (r, o) in enumerate(zip(rows, out))
        ],
    )
    (P / (name + ".json")).write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
