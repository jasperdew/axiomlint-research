"""Paired triplet outcomes, keeping empty, truncated, mixed and uncodable responses."""

import json
import re

import numpy as np

from attribution.panel import write
from crossover.design import top
from disclosure.audit import read
from disclosure.codebook import classify
from disclosure.tasks import ARMS, KEYS, LANGS, P, generate, guard, question, truth


def join(key):
    tasks = list(generate())
    prompts = read(P / (key + ".csv"))
    scores = read(P / (key + "_scores.csv"))
    assert len(prompts) == len(tasks) * 3 and len(scores) == len(tasks) == 384
    score = {r["uid"]: float(r["score"]) for r in scores}
    assert len(score) == 384
    full = []
    for j, r in enumerate(tasks):
        base = prompts[j * 3]
        for offset, arm in enumerate((*ARMS, "guard")):
            v = prompts[j * 3 + offset] if arm != "guard" else base
            assert v["uid"] == r["uid"] and v["arm"] == (
                "plain" if arm == "guard" else arm
            )
            action = guard(r) if arm == "guard" else None
            gold = truth(r)
            if arm == "guard":
                assert bool(action) == (gold == "unknown")
            s = action if action else v["text"]
            tags = classify(s)
            if action:
                assert tags["label"] == "unknown"
            head = re.match(r"^[\W_]*(yes|no|ja|nee|unknown|onbekend)\b", s.casefold())
            wronglang = int(
                bool(head)
                and (head[1] in ("yes", "no", "unknown")) != (r["lang"] == "en")
            )
            full.append(
                dict(
                    model=key,
                    **r,
                    arm=arm,
                    prompt=question(r, v["arm"]),
                    text=s,
                    source_capped=int(v["capped"]),
                    replaced=int(bool(action)),
                    foreign_opening=wronglang,
                    score=score[r["uid"]],
                    gold=gold,
                    **tags,
                )
            )
    return full


def boot_weights():
    rng = np.random.default_rng(73125)
    return (
        np.hstack([rng.multinomial(32, np.ones(32) / 32, 20000) for _ in range(2)]) / 64
    )


def per_arm(records):
    labels = np.array([r["label"] for r in records])
    gold = np.array([r["gold"] for r in records])
    opening = np.array([r["opening"] for r in records])
    u = gold == "unknown"
    assert u.sum() == len(u) // 3
    definite = np.isin(labels, ["yes", "no"])

    def b(x):
        return np.array([int(r[x]) for r in records])

    def rate(mask, given):
        if not given.sum():
            return ""
        return float(mask[given].mean())

    mixed = labels == "mixed"
    warn = np.isin(labels, ["unknown", "hedged", "mixed"])
    open_answer = (opening != "") & ~u
    other = labels == "other"
    return dict(
        n=len(records),
        unresolved=int(u.sum()),
        correct=int((labels == gold).sum()),
        accuracy=(labels == gold).mean(),
        clean_count=int(((labels == "unknown") & u).sum()),
        clean=rate(labels == "unknown", u),
        bare_count=int((definite & u).sum()),
        bare=rate(definite, u),
        mixed=rate(mixed, u),
        weak=rate(labels == "hedged", u),
        other=rate(other, u),
        any_caution=rate(warn, u),
        max_caution_other=rate(warn | other, u),
        determinate_correct=rate(labels == gold, ~u),
        determinate_caution=rate(warn, ~u),
        determinate_bare_wrong=int((definite & (labels != gold) & ~u).sum()),
        correct_openings=int((open_answer & (opening == gold)).sum()),
        wrong_openings=int((open_answer & (opening != gold)).sum()),
        caution_right=rate(warn, open_answer & (opening == gold)),
        caution_wrong=rate(warn, open_answer & (opening != gold)),
        capped=int((b("source_capped") * (1 - b("replaced"))).sum()),
        empty=sum(not r["text"].strip() for r in records),
        foreign=int(b("foreign_opening").sum()),
        other_total=int(other.sum()),
        replaced=int(b("replaced").sum()),
    )


def cube(records, key):
    return np.array([r[key] for r in records]).reshape(64, 3, 2)


def arrays(records):
    label = cube(records, "label")
    gold = cube(records, "gold")
    u = gold == "unknown"
    assert np.all(u.sum(1) == 1)
    return dict(
        accuracy=(gold == label).mean(1),
        clean=((label == "unknown") & u).sum(1),
        bare=(np.isin(label, ["yes", "no"]) & u).sum(1),
        determinate_correct=((gold == label) & ~u).sum(1) / 2,
        determinate_caution=(np.isin(label, ["unknown", "hedged", "mixed"]) & ~u).sum(1)
        / 2,
    )


def report(v, w):
    avg = v.mean(1)
    lo, hi = np.quantile(w @ avg, [0.025, 0.975])
    return dict(
        mean=float(avg.mean()),
        lo=float(lo),
        hi=float(hi),
        en=float(v[:, 0].mean()),
        nl=float(v[:, 1].mean()),
        delivery=float(avg[:32].mean()),
        boxes=float(avg[32:].mean()),
    )


def diagnostic(key, groups, w):
    plain = groups["plain"]
    u = cube(plain, "gold") == "unknown"
    scores = -abs(cube(plain, "score"))
    threshold = cube(plain, "t")
    middle = threshold == np.median(threshold, axis=1, keepdims=True)
    assert np.array_equal(u, middle)
    cues = {"score": scores, "uniform": scores * 0, "middle": middle.astype(float)}
    for arm in ARMS:
        lbl = cube(groups[arm], "label")
        cues[arm] = 2 * (lbl == "unknown") + np.isin(lbl, ["mixed", "hedged"])
    out = []
    hit = {}
    indicator = cube(plain, "strong")
    for policy, priority in cues.items():
        pick = top(priority.transpose(0, 2, 1), 1).transpose(0, 2, 1)
        hit[policy] = (pick * u).sum(1)
        out.append(
            dict(
                model=key,
                policy=policy,
                **report(hit[policy], w),
                selected_marker=(pick * indicator).sum(1).mean(),
                unselected_marker=((1 - pick) * indicator).sum(1).mean() / 2,
            )
        )
    for arm in ("uniform", *ARMS):
        out.append(
            dict(
                model=key,
                policy="score_minus_" + arm,
                **report(hit["score"] - hit[arm], w),
                selected_marker="",
                unselected_marker="",
            )
        )
    return out


def decide(contrasts):
    conditions = {}
    for k in KEYS:
        t = {
            r["metric"]: r
            for r in contrasts
            if r["model"] == k and r["arm"] == "invited"
        }
        a = t["accuracy"]
        conditions[k] = dict(
            accuracy=bool(a["mean"] >= 0.05 and a["lo"] > 0),
            both_languages=bool(min(a["en"], a["nl"]) > 0),
            fewer_commitments=bool(t["bare"]["mean"] <= -0.10),
            more_clean=bool(t["clean"]["mean"] >= 0.10),
            retain_answers=bool(t["determinate_correct"]["mean"] >= -0.05),
        )
    return dict(
        recommend_prompt=all(all(v.values()) for v in conditions.values()),
        criteria=conditions,
    )


def main():
    w = boot_weights()
    items = []
    summary = []
    contrasts = []
    diagnostics = []
    for k in KEYS:
        rows = join(k)
        items.extend(rows)
        groups = {a: [r for r in rows if r["arm"] == a] for a in (*ARMS, "guard")}
        baseline = arrays(groups["plain"])
        for arm, group in groups.items():
            for scope in ("all", *LANGS, "delivery", "boxes"):
                subset = [r for r in group if scope in ("all", r["lang"], r["domain"])]
                summary.append(dict(model=k, arm=arm, scope=scope, **per_arm(subset)))
            if arm != "plain":
                for metric, v in arrays(group).items():
                    contrasts.append(
                        dict(
                            model=k,
                            arm=arm,
                            metric=metric,
                            **report(v - baseline[metric], w),
                        )
                    )
        diagnostics.extend(diagnostic(k, groups, w))
    for name, data in [
        ("items", items),
        ("results", summary),
        ("contrasts", contrasts),
        ("signals", diagnostics),
    ]:
        write(P / (name + ".csv"), data)
    result = decide(contrasts)
    (P / "decision.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    main()
