"""Render a self-contained Dutch reader demo from every recorded Dutch reply."""

import json

from disclosure.audit import read
from disclosure.tasks import ARMS, KEYS, P, generate, guard, question, truth


def examples(raw):
    groups = [[] for _ in range(64)]
    for r in generate():
        if r["lang"] != "nl":
            continue
        answers = {}
        for k in KEYS:
            answers[k] = []
            for arm in ARMS:
                v = raw[k, r["uid"], arm]
                answers[k].append([v["text"], int(v["capped"])])
        groups[r["scenario"]].append(
            dict(
                question=question(r, "plain").split("\n")[0],
                t=r["t"],
                a=r["a"],
                lo=r["lo"],
                hi=r["hi"],
                atmost=r["atmost"],
                gold=truth(r),
                explain=guard(r),
                answers=answers,
            )
        )
    for group in groups:
        group.sort(key=lambda r: r["t"])
        assert group[1]["gold"] == "unknown"
    return groups


def render(raw):
    data = (
        json.dumps(examples(raw), ensure_ascii=False, separators=(",", ":"))
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )
    return (P / "template.html").read_text().replace("/*DATA*/[]", data)


def main():
    raw = {(k, r["uid"], r["arm"]): r for k in KEYS for r in read(P / (k + ".csv"))}
    assert len(raw) == 2304
    (P / "demo.html").write_text(render(raw))


if __name__ == "__main__":
    main()
