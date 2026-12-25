"""Measure a fixed lowercase contrast at the start of the plain answer."""

import json
import sys

import torch

from attribution.panel import write
from delegation.measure import CPU, Qwen, chat, measure
from disclosure.tasks import KEYS, LANGS, P, generate, question


def main(key):
    assert key in KEYS
    torch.manual_seed(108)
    engine = (CPU if key == "llama" else Qwen)(key)

    class Boundary:
        model = engine.model

        def encode(self, text):
            # measure() normally appends a blank before each candidate.
            # Remove that blank only at this exact assistant boundary.
            for word in ("yes", "no", "ja", "nee"):
                if text.endswith(" " + word):
                    return engine.encode(text[: -len(word) - 1] + word)
            return engine.encode(text)

    result = []
    info = {}
    for lang, labels in zip(LANGS, [["yes", "no"], ["ja", "nee"]]):
        rows = [r for r in generate() if r["lang"] == lang]
        prompts = [chat(key, question(r, "plain"), "") for r in rows]
        assert all(t.endswith("\n") for t in prompts)
        scores, info[lang] = measure(Boundary(), prompts, labels, "score")
        assert info[lang]["ids"] == [engine.encode(w)[0] for w in labels]
        result.extend(dict(uid=r["uid"], **s) for r, s in zip(rows, scores))
    write(P / (key + "_scores.csv"), result)
    (P / (key + "_scores.json")).write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
