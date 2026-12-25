"""Constrained next-token adapter for two pinned 4-bit MLX models."""

import csv
import json
import math
from pathlib import Path
import sys
import time

from followup.collect import CACHE, HERE, write

TEMPLATES = {
    "llama": "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n{}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n",
    "gemma": "<bos><start_of_turn>user\n{}<end_of_turn>\n<start_of_turn>model\n",
}


def prompt(model, spec, call, mode):
    if mode == "blind":
        spec = "Returns a Boolean."
    instruction = (
        "Predict the result of this Python call. Choose True or False."
        if mode == "reword"
        else "Complete this Python test. Choose True or False."
    )
    return (
        TEMPLATES[model].format("Function f: " + spec + "\n" + instruction)
        + "assert "
        + call
        + " =="
    )


def boundary(encode, text):
    seq = encode(text)
    suffix = []
    for answer in (" True", " False"):
        full = encode(text + answer)
        if full[:-1] != seq:
            raise ValueError("Continuation boundary is not one token")
        suffix.append(full[-1])
    if len(set(suffix)) != 2:
        raise ValueError("Indistinguishable continuations")
    return seq, suffix


class Engine:
    def __init__(self, model):
        import mlx.core as mx
        from mlx_lm.utils import load_model
        from tokenizers import Tokenizer

        mx.random.seed(108)
        self.mx = mx
        folder = Path(".venv/weights") / model
        self.t = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.model, _ = load_model(folder)
        self.model.eval()
        self.name = model

    def encode(self, text):
        return self.t.encode(text, add_special_tokens=False).ids

    def batch(self, texts):
        mx, m = self.mx, self.model
        seq, choices = zip(*(boundary(self.encode, t) for t in texts))
        lengths = list(map(len, seq))
        ids = mx.array([v + [0] * (max(lengths) - len(v)) for v in seq])
        h = m.model(ids)[mx.arange(len(seq)), mx.array(lengths) - 1]
        z = m.lm_head(h) if hasattr(m, "lm_head") else m.model.embed_tokens.as_linear(h)
        pair = mx.take_along_axis(z, mx.array(choices), axis=1).astype(mx.float32)
        s = (pair[:, 0] - pair[:, 1]).tolist()
        if not all(map(math.isfinite, s)):
            raise ValueError("Non-finite logit")
        return s, lengths, choices, str(z.dtype)


def measure(model, split):
    start = time.monotonic()
    e = Engine(model)
    with (CACHE / (split + ".csv")).open() as f:
        rows = list(csv.DictReader(f))
    out = [{"fingerprint": r["fingerprint"]} for r in rows]
    tokens = 0
    repeats = []
    choices = set()
    for mode in ("base", "blind", "reword"):
        prompts = [prompt(model, r["spec"], r["call"], mode) for r in rows]
        order = sorted(range(len(rows)), key=lambda i: len(prompts[i]))
        for offset in range(0, len(rows), 8):
            idx = order[offset : offset + 8]
            batch = [prompts[i] for i in idx]
            scores, lens, ids, dtype = e.batch(batch)
            if offset == 0:
                again = e.batch(batch)[0]
                repeats.extend(abs(x - y) for x, y in zip(scores, again))
                one = e.model(e.mx.array([e.encode(batch[0])]))[0, -1].astype(
                    e.mx.float32
                )
                a, b = ids[0]
                print(
                    mode,
                    "first batch vs full single",
                    scores[0],
                    float((one[a] - one[b]).item()),
                    flush=True,
                )
            choices.update(map(tuple, ids))
            tokens += sum(lens)
            for i, s, n in zip(idx, scores, lens):
                out[i][mode] = s
                out[i][mode + "_tokens"] = n
            if offset % 160 == 0:
                print(mode, offset, round(time.monotonic() - start, 1), flush=True)
    write(HERE / f"{split}_{model}.csv", out)
    meta = dict(
        model=model,
        split=split,
        rows=len(rows),
        tokens=tokens,
        choices=sorted(choices),
        dtype=dtype,
        max_repeat_diff=max(repeats),
        repeats=len(repeats),
        ties={k: sum(r[k] == 0 for r in out) for k in ("base", "blind", "reword")},
        peak_bytes=e.mx.get_peak_memory(),
        seconds=round(time.monotonic() - start, 2),
        hardware=e.mx.device_info()["device_name"],
    )
    (HERE / f"{split}_{model}.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(meta)


if __name__ == "__main__":
    measure(*sys.argv[1:])
