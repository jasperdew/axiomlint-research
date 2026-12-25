"""No outcome labels are read here. Cache identical hidden prompts."""

import csv
import json
import sys
import time

import torch

from attribution.panel import CACHE, MODELS, P, write
from crossover.score import CPU, Qwen, batch, template


@torch.inference_mode()
def run(model, panel="program"):
    assert panel in ("program", "schema")
    name = ("schema_" if panel == "schema" else "") + model
    assert model in MODELS and panel in ("program", "schema", "normal", "inverse")
    polarity = panel in ("normal", "inverse")
    name = panel if polarity else ("schema_" if panel == "schema" else "") + model
    torch.manual_seed(108)
    engine = (Qwen if model.startswith("q") else CPU)(model)
    if polarity:
        from attribution.polarity import inputs

        data = inputs(panel)
    else:
        with (
            CACHE / ("att_inputs.csv" if panel == "program" else "schema_inputs.csv")
        ).open() as f:
            data = list(csv.DictReader(f))
    out = [{"uid": r["uid"]} for r in data]
    stats = {}
    for condition in ["first", "last"] if polarity else ["full", "hidden"]:
        start = time.monotonic()
        texts = [
            template(
                model,
                r[condition]
                if polarity
                else (r["spec"] if condition == "full" else "Returns a Boolean."),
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
    write(P / f"{name}.csv", out)
    (P / f"{name}.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    run(*sys.argv[1:])
