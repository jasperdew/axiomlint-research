"""Fresh-context scoring. The callable sees the specification and a single input."""

import csv
import json
import sys
import time

import torch
from tokenizers import Tokenizer
from transformers import Qwen2ForCausalLM

from crossover.models import CACHE, P
from followup.collect import write
from followup.predicates import panel
from followup.score import boundary, prompt
from followup.torch_cpu import CPU


class Qwen(CPU):
    def __init__(self, key):
        self.t = Tokenizer.from_file(str(CACHE / key / "tokenizer.json"))
        self.model = Qwen2ForCausalLM.from_pretrained(
            CACHE / key, torch_dtype=torch.bfloat16, local_files_only=True
        ).eval()


def template(key, spec, call):
    if key.startswith("q"):
        return (
            "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n"
            "<|im_start|>user\nFunction f: "
            + spec
            + "\nComplete this Python test. Choose True or False.<|im_end|>\n"
            "<|im_start|>assistant\nassert " + call + " =="
        )
    return prompt("llama" if key == "little" else key, spec, call, "base")


@torch.inference_mode()
def batch(engine, texts):
    seq, choices = zip(*(boundary(engine.encode, t) for t in texts))
    lengths = list(map(len, seq))
    ids = torch.tensor([v + [0] * (max(lengths) - len(v)) for v in seq])
    h = engine.model.model(input_ids=ids, use_cache=False).last_hidden_state[
        torch.arange(len(seq)), torch.tensor(lengths) - 1
    ]
    head = engine.model.lm_head.weight[torch.tensor(choices)].float()
    logits = (head * h[:, None, :].float()).sum(-1)
    margin = logits[:, 0] - logits[:, 1]
    if not torch.isfinite(margin).all():
        raise ValueError("Nonfinite margin")
    return margin.tolist(), lengths, choices


def run(key, split):
    start = time.monotonic()
    torch.manual_seed(108)
    engine = (Qwen if key.startswith("q") else CPU)(key)
    if split == "bank":
        rows = [
            dict(uid=f"{r['task']}-{r['item']}", spec=r["spec"], call=r["call"])
            for r in panel()
        ]
    else:
        with open(
            ".venv/supplement_inputs.csv"
            if split == "supplement"
            else ".venv/cross_inputs.csv"
        ) as f:
            rows = list(csv.DictReader(f))
    out = [{"uid": r["uid"]} for r in rows]
    texts = [template(key, r["spec"], r["call"]) for r in rows]
    order = sorted(range(len(rows)), key=lambda i: len(texts[i]))
    tokens = set()
    for off in range(0, len(order), 8):
        idx = order[off : off + 8]
        b = [texts[i] for i in idx]
        s, n, choices = batch(engine, b)
        tokens.update(map(tuple, choices))
        if off == 0:
            again = batch(engine, b)[0]
            repeat = max(abs(x - y) for x, y in zip(s, again))
            flips = sum((x > 0) != (y > 0) for x, y in zip(s, again))
        for i, v, count in zip(idx, s, n):
            out[i].update(score=v, tokens=count)
        if off % 160 == 0:
            print(
                key,
                split,
                off,
                len(rows),
                round(time.monotonic() - start, 1),
                flush=True,
            )
    stats = dict(
        key=key,
        split=split,
        rows=len(rows),
        seconds=round(time.monotonic() - start, 2),
        threads=torch.get_num_threads(),
        tokens=sum(r["tokens"] for r in out),
        choices=sorted(tokens),
        ties=sum(r["score"] == 0 for r in out),
        repeat=repeat,
        repeat_flips=flips,
    )
    write(P / f"{split}_{key}.csv", out)
    (P / f"{split}_{key}.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(stats, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
