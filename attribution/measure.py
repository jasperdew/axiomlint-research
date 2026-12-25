"""No outcome labels are read here. Cache identical hidden prompts."""

import csv, json, sys, time
import torch
from crossover.score import CPU, Qwen, batch, template
from attribution.panel import CACHE, P, write, MODELS


@torch.inference_mode()
def run(model):
    assert model in MODELS
    torch.manual_seed(108)
    engine = (Qwen if model.startswith("q") else CPU)(model)
    with (CACHE / "att_inputs.csv").open() as f:
        data = list(csv.DictReader(f))
    out = [{"uid": r["uid"]} for r in data]
    stats = {}
    for condition in ["full", "hidden"]:
        start = time.monotonic()
        texts = [
            template(
                model,
                r["spec"] if condition == "full" else "Returns a Boolean.",
                r["call"],
            )
            for r in data
        ]
        order = sorted(dict.fromkeys(texts), key=len)
        scores = {}
        for i in range(0, len(order), 8):
            group = order[i : i + 8]
            values, lengths, choices = batch(engine, group)
            if i == 0:
                again = batch(engine, group)[0]
                delta = max(abs(x - y) for x, y in zip(values, again))
                flips = sum((x > 0) != (y > 0) for x, y in zip(values, again))
                tokens = list(choices[0])
            assert all(list(c) == tokens for c in choices)
            scores.update(zip(group, zip(values, lengths)))
            if i % 256 == 0:
                print(model, condition, i, len(order), flush=True)
        for row, t in zip(out, texts):
            row[condition], row[condition + "_tokens"] = scores[t]
        stats[condition] = dict(
            rows=len(texts),
            unique=len(order),
            seconds=round(time.monotonic() - start, 2),
            repeat_max=delta,
            repeat_flips=flips,
            choices=tokens,
            threads=torch.get_num_threads(),
        )
    write(P / f"{model}.csv", out)
    (P / f"{model}.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    run(sys.argv[1])
