"""Re-run the original prompt builders on Apple silicon without editing archived CSVs."""

from pathlib import Path
import sys
import time

import mlx.core as mx
import numpy as np
from followup.score import Engine

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / ".venv" / "replay"
sys.path.insert(0, str(ROOT / "research"))
import llm
import mbpp
import controls
import patches
import polarity
import syntax


class Replay(Engine):
    chat = llm.Engine.chat

    def hidden(self, seq):
        lengths = [len(v) for v in seq]
        pad = self.t.token_to_id("<|endoftext|>")
        ids = mx.array([v + [pad] * (max(lengths) - len(v)) for v in seq])
        h = self.model.model(ids)[mx.arange(len(seq)), mx.array(lengths) - 1]
        assert h.dtype == mx.bfloat16
        return h.astype(mx.float32)

    def weights(self, ids):
        return self.model.model.embed_tokens.weight[mx.array(ids)].astype(mx.float32)

    def forward(self, prompts, choices):
        h = self.hidden([self.t.encode(p).ids for p in prompts])
        ids = [self.t.encode(x).ids for x in choices]
        assert all(len(x) == 1 for x in ids)
        return np.array(h @ self.weights([a[0] for a in ids]).T), []


def score(engine, batch):
    h = engine.hidden([r[2] for r in batch])
    a, b = zip(*(r[3] for r in batch))
    return np.array((h * (engine.weights(a) - engine.weights(b))).sum(axis=1))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for module in (mbpp, controls, syntax, patches, polarity):
        module.P = OUT
        module.Engine = Replay
    patches.score = score
    for model in ["model", "smol"]:
        for fn in (mbpp.run, controls.run, syntax.run, patches.run, polarity.main):
            t = time.monotonic()
            archive = (
                [str(OUT / "defects4j.zip")]
                if fn in (patches.run, polarity.main)
                else []
            )
            fn(model, model, *archive)
            print(model, fn.__module__, round(time.monotonic() - t, 2), flush=True)
