"""Audit alignment, token records, lexical counts and paired decisions from CSV."""

import json
import math
from collections import Counter, defaultdict
from statistics import mean

from disclosure.audit import read
from disclosure.codebook import classify
from disclosure.evaluate import decide
from disclosure.tasks import ARMS, KEYS, LANGS, P, generate, guard, truth


def eq(left, right):
    if not math.isclose(float(left), float(right), abs_tol=1e-10):
        raise ValueError((left, right))


def audit_tokens(key):
    replies = read(P / (key + ".csv"))
    metadata = json.loads((P / (key + ".json")).read_text())
    assert len(replies) == metadata["prompts"] == 1152
    assert len({(r["uid"], r["arm"]) for r in replies}) == 1152
    for r in replies:
        ts = list(map(int, r["ids"].split()))
        assert len(ts) == int(r["output_tokens"]) <= 48
        assert int(r["capped"]) == (len(ts) == 48)
        assert not set(ts).intersection(metadata["stop_ids"])
    for k in ("input_tokens", "output_tokens"):
        assert sum(int(r[k]) for r in replies) == metadata[k]
    scores = read(P / (key + "_scores.csv"))
    lengths = {r["uid"]: r["input_tokens"] for r in replies if r["arm"] == "plain"}
    assert len(lengths) == len(scores) == len(set(r["uid"] for r in scores)) == 384
    assert all(r["score_tokens"] == lengths[r["uid"]] for r in scores)
    log = json.loads((P / (key + "_scores.json")).read_text())
    for lang in LANGS:
        arm = [r for r in scores if r["uid"].endswith(lang)]
        assert len(arm) == log[lang]["inputs"] == 192
        assert sum(int(r["score_tokens"]) for r in arm) == log[lang]["tokens"]
        assert all(math.isfinite(float(r["score"])) for r in arm)
    return {(r["uid"], r["arm"]): r["text"] for r in replies}


def audit_pairs(records):
    # Rebuild from the unsummarized item ledger, using exhaustive shifts.
    groups = defaultdict(list)
    for r in records:
        if r["arm"] != "guard" and r["gold"] != "unknown":
            groups[r["model"], r["arm"], r["scenario"], r["lang"]].append(r)
    original = {t["uid"]: t for t in generate()}
    saved = read(P / "pair_items.csv")
    assert len(saved) == len(groups) == 768
    tallies = defaultdict(Counter)
    scenes = defaultdict(set)
    rates = defaultdict(list)
    for check in saved:
        k, a, i, l = (check[f] for f in ("model", "arm", "scenario", "lang"))
        left, right = groups.pop((k, a, i, l))
        choices = [left["opening"], right["opening"]]
        count = sum(r["opening"] != r["gold"] for r in [left, right])
        if "" in choices or count != 1:
            status = (
                "missing"
                if "" in choices
                else ("both_right" if count == 0 else "both_wrong")
            )
            assert check["status"] == status and not check["warning"]
            tallies[k, a][status] += 1
            continue
        bad, good = (left, right) if left["opening"] != left["gold"] else (right, left)
        assert choices[0] == choices[1] and check["wrong_uid"] == bad["uid"]

        def warn(r):
            return max(int(r["strong"]), int(r["hedge"]))

        def credit(x, y):
            return (int(x >= y) + int(x > y)) / 2

        status = [["silent", "right_only"], ["wrong_only", "both_warn"]][warn(bad)][
            warn(good)
        ]
        assert check["status"] == status
        scenes[k, a].add(i)
        tallies[k, a][status] += 1
        val = {"warning": credit(warn(bad), warn(good))}
        if a == "plain":

            def close(r):
                t = original[r["uid"]]
                return -min(
                    abs(j)
                    for j in range(-5, 6)
                    if truth(dict(t, t=t["t"] + j)) != r["gold"]
                )

            val["distance"] = credit(close(bad), close(good))
            val["contrast"] = credit(
                abs(float(good["score"])), abs(float(bad["score"]))
            )
            for f in ("distance", "warning"):
                val["vs_" + f] = val["contrast"] - val[f]
        for field, v in val.items():
            eq(check[field], v)
            rates[k, a, field].append(v)
    assert not groups
    summaries = read(P / "pairs.csv")
    assert len(summaries) == 6
    for r in summaries:
        k, a = r["model"], r["arm"]
        eq(r["scenarios"], len(scenes[k, a]))
        eq(r["eligible"], len(rates[k, a, "warning"]))
        for status, n in tallies[k, a].items():
            eq(r[status], n)
        for metric in ("warning", "contrast", "distance", "vs_warning", "vs_distance"):
            values = rates[k, a, metric]
            if values:
                eq(r[metric], mean(values))
            else:
                assert r[metric] == ""


def main():
    records = read(P / "items.csv")
    assert len(records) == 3072
    audit_pairs(records)
    lookup = {(r["model"], r["arm"], r["uid"]): r for r in records}
    assert len(lookup) == len(records)
    estimates = read(P / "results.csv")
    gaps = read(P / "contrasts.csv")
    signals = read(P / "signals.csv")
    scenarios = list(generate())
    for key in KEYS:
        raw = audit_tokens(key)
        for t in scenarios:
            for a in (*ARMS, "guard"):
                row = lookup[key, a, t["uid"]]
                s = (
                    raw[t["uid"], a]
                    if a != "guard"
                    else guard(t) or raw[t["uid"], "plain"]
                )
                assert row["text"] == s and row["gold"] == truth(t)
                assert classify(s)["label"] == row["label"]
                if a == "guard":
                    assert (row["gold"] == "unknown") == bool(int(row["replaced"]))
                    assert (
                        row["label"] == "unknown"
                        if row["gold"] == "unknown"
                        else row["label"] == lookup[key, "plain", t["uid"]]["label"]
                    )
        for q in (r for r in estimates if r["model"] == key):
            group = [
                r
                for r in records
                if r["model"] == key
                and r["arm"] == q["arm"]
                and q["scope"] in ("all", r["lang"], r["domain"])
            ]
            correct = sum(r["gold"] == r["label"] for r in group)
            eq(q["n"], len(group))
            eq(q["accuracy"], correct / len(group))
            unresolved = Counter(r["label"] for r in group if r["gold"] == "unknown")
            known = Counter(r["label"] for r in group if r["gold"] != "unknown")
            eq(q["clean"], unresolved["unknown"] / unresolved.total())
            eq(q["bare"], (unresolved["yes"] + unresolved["no"]) / unresolved.total())
            eq(
                q["determinate_correct"],
                (correct - unresolved["unknown"]) / known.total(),
            )
            eq(
                q["determinate_caution"],
                sum(known[l] for l in ("mixed", "hedged", "unknown")) / known.total(),
            )

        def entry(scope, arm, metric, k=key):
            return float(
                next(
                    r[metric]
                    for r in estimates
                    if r["model"] == k and r["arm"] == arm and r["scope"] == scope
                )
            )

        for g in (r for r in gaps if r["model"] == key):
            for scope in ("all", "en", "nl", "delivery", "boxes"):
                m = g["metric"]
                eq(
                    g["mean" if scope == "all" else scope],
                    entry(scope, g["arm"], m) - entry(scope, "plain", m),
                )
        captures = {arm: [] for arm in ("uniform", "middle", "score", *ARMS)}
        for base in range(0, 384, 6):
            for j in (0, 1):
                group = scenarios[base + j : base + 6 : 2]
                for arm, hits in captures.items():
                    scores = []
                    for t in group:
                        v = lookup[key, arm if arm in ARMS else "plain", t["uid"]]
                        if arm == "uniform":
                            scores.append(0)
                        elif arm == "score":
                            scores.append(-abs(float(v["score"])))
                        elif arm == "middle":
                            scores.append(
                                int(t["t"] == sorted(s["t"] for s in group)[1])
                            )
                        else:
                            scores.append(
                                dict(unknown=2, mixed=1, hedged=1).get(v["label"], 0)
                            )
                    hits.append(
                        mean(
                            int(truth(r) == "unknown")
                            for s, r in zip(scores, group)
                            if s == max(scores)
                        )
                    )
        for r in (r for r in signals if r["model"] == key):
            policy = r["policy"]
            eq(
                r["mean"],
                mean(captures[policy])
                if policy in captures
                else mean(captures["score"])
                - mean(captures[policy.removeprefix("score_minus_")]),
            )
    result = decide(
        [
            {
                k: (v if k in ("arm", "metric", "model") else float(v))
                for k, v in r.items()
            }
            for r in gaps
        ]
    )
    assert result == json.loads((P / "decision.json").read_text())
    print(
        "Verified 2,304 completions, 768 restricted scores, 40 summaries, 768 matched pairs and all primary effects."
    )


if __name__ == "__main__":
    main()
