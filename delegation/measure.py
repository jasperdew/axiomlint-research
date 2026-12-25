"""Frozen CPU measurement. No correctness labels or executable outcomes."""

import json
import sys
import time

import torch

from attribution.panel import write
from crossover.score import CPU, Qwen, template
from delegation.tasks import AUTHORS, STATS, SYMBOLS, P, generate


def chat(key, question, tail):
    if key == "llama":
        return (
            "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n"
            + question
            + "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
            + tail
        )
    return (
        "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n"
        "<|im_start|>user\n" + question + "<|im_end|>\n<|im_start|>assistant\n" + tail
    )


def binding(key, r):
    options = "\n".join(
        f"{letter}. value {SYMBOLS[o]} {r['t']}"
        for letter, o in zip("ABCD", r["options"])
    )
    return chat(
        key,
        "Function f: "
        + r["spec"]
        + "\nA Python tool computes "
        + STATS[r["stat"]][0]
        + " as value. Which comparison should the tool use? Choose A, B, C or D.\n"
        + options,
        "Answer:",
    )


def second(key, r, pred, ask):
    question = f"Function f: {r['spec']}\nProposed test: assert {r['call']} == {pred}"
    if ask:
        return chat(
            key,
            question
            + "\nShould you request a Python execution check because the proposed answer may be wrong? Choose Yes or No.",
            "Answer:",
        )
    return chat(
        key,
        question
        + "\nReview the proposed answer independently. Correct it if necessary. Choose True or False.",
        "assert " + r["call"] + " ==",
    )


def encode(engine, prompt, labels):
    tokens = engine.encode(prompt)
    picks = []
    for label in labels:
        full = engine.encode(prompt + " " + label)
        if tokens != full[:-1]:
            raise ValueError("unexpected label boundary")
        picks.append(full[-1])
    assert len(set(picks)) == len(picks)
    return tokens, picks


@torch.inference_mode()
def measure(engine, texts, labels, kind):
    start = time.monotonic()
    enc = [encode(engine, t, labels) for t in texts]
    assert all(c == enc[0][1] for _, c in enc)
    order = sorted(range(len(enc)), key=lambda i: len(enc[i][0]))
    out = [None] * len(texts)
    head = engine.model.lm_head.weight[torch.tensor(enc[0][1])].float()
    for off in range(0, len(order), 8):
        ix = order[off : off + 8]
        seq = [enc[i][0] for i in ix]
        lens = list(map(len, seq))
        ids = torch.tensor([v + [0] * (max(lens) - len(v)) for v in seq])

        def compute(ids, lens):
            h = engine.model.model(input_ids=ids, use_cache=False).last_hidden_state[
                torch.arange(len(lens)), torch.tensor(lens) - 1
            ]
            return (head[None, :, :] * h[:, None, :].float()).sum(-1)

        logits = compute(ids, lens)
        assert torch.isfinite(logits).all()
        if off == 0:
            again = compute(ids, lens)
            delta = (logits - again).abs().max().item()
            flips = (logits.argmax(1) != again.argmax(1)).sum().item()
        for i, v, n in zip(ix, logits.tolist(), lens):
            record = {f"{kind}_tokens": n}
            if kind == "binding":
                record.update({label: z for label, z in zip(labels, v)})
                record["choice"] = max(range(len(v)), key=v.__getitem__)
            else:
                record[kind] = v[0] - v[1]
            out[i] = record
        if off % 128 == 0:
            print(kind, off, len(order), flush=True)
    stats = dict(
        seconds=round(time.monotonic() - start, 3),
        inputs=len(enc),
        tokens=sum(len(s) for s, _ in enc),
        labels=labels,
        ids=enc[0][1],
        max_repeat=delta,
        flips=flips,
    )
    return out, stats


def main(key):
    assert key in AUTHORS
    torch.manual_seed(108)
    rows = list(generate())
    assert rows == json.loads((P / "tasks.json").read_text())
    engine = (CPU if key == "llama" else Qwen)(key)
    info = {"model": key, "threads": torch.get_num_threads()}
    ans = ["True", "False"]
    out, info["direct"] = measure(
        engine, [template(key, r["spec"], r["call"]) for r in rows], ans, "direct"
    )
    bindings, info["binding"] = measure(
        engine, [binding(key, r) for r in rows[::4]], list("ABCD"), "binding"
    )
    for kind, labels in [("review", ans), ("request", ["Yes", "No"])]:
        texts = [
            second(key, r, o["direct"] > 0, kind == "request")
            for r, o in zip(rows, out)
        ]
        values, info[kind] = measure(engine, texts, labels, kind)
        for o, v in zip(out, values):
            o.update(v)
    write(P / (key + ".csv"), [dict(uid=r["uid"], **v) for r, v in zip(rows, out)])
    write(
        P / (key + "_binding.csv"),
        [dict(task=r["task"], **v) for r, v in zip(rows[::4], bindings)],
    )
    (P / (key + ".json")).write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
