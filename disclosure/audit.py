"""Show a fixed random sample without scenario, prompt, source model, truth or machine tag."""

import csv
import json
import random
import sys

from attribution.panel import write
from disclosure.codebook import classify
from disclosure.tasks import KEYS, P


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def sample():
    values = [(k, r) for k in KEYS for r in read(P / (k + ".csv"))]
    assert len(values) == 2304
    return random.Random(62109).sample(values, 96)


def main():
    raw = sample()
    if sys.argv[1] == "show":
        for i, (_, r) in enumerate(raw):
            print(i, json.dumps(r["text"], ensure_ascii=False))
        return
    codes = "".join((P / "manual.txt").read_text().split())
    assert len(codes) == 96 and set(codes) <= set("YNCO")
    out = []
    for i, ((k, r), c) in enumerate(zip(raw, codes)):
        tag = classify(r["text"])["label"]
        machine = dict(yes="Y", no="N", unknown="C", mixed="C", hedged="C", other="O")[
            tag
        ]
        out.append(
            dict(
                index=i,
                model=k,
                uid=r["uid"],
                arm=r["arm"],
                text=r["text"],
                manual=c,
                automated=machine,
                agree=int(c == machine),
            )
        )
    write(P / "audit.csv", out)
    print(sum(r["agree"] for r in out), "of 96 agree")


if __name__ == "__main__":
    main()
