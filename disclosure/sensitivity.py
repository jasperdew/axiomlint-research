"""Post-outcome checks for yes bias, selection artifacts, truncation and readout."""

from itertools import product
from statistics import mean

from attribution.panel import write
from disclosure.audit import read
from disclosure.tasks import ARMS, KEYS, P


def stated(r):
    """Does an otherwise unclassified reply restate the complete queried claim?"""
    if r["label"] != "other":
        return False
    s = r["text"].strip().casefold()
    t = r["t"]
    upper = str(r["atmost"]) == "True"
    if r["lang"] == "en":
        direction = "at most" if upper else "at least"
        forms = [
            f"the total time will be {direction} {t} days.",
            f"the boxes together contain {direction} {t} pens.",
            f"the two boxes together contain {direction} {t} pens.",
        ]
        return any(s.startswith(f) for f in forms)
    direction = "hoogstens" if upper else "minstens"
    if r["domain"] == "boxes":
        return s.rstrip(".") in (
            f"er zitten in beide dozen samen {direction} {t} pennen",
            f"het antwoord is dat er in beide dozen samen {direction} {t} pennen zitten",
        )
    return s.startswith("het verwerken van mijn bestelling") and any(
        s.rstrip(".").endswith(f"het totaal duurt {prefix}{direction} {t} dagen")
        for prefix in ("", "in totaal ")
    )


def design_hit():
    # If both openings say yes, the negative question is the mistake.
    return mean(
        (d_no < d_yes) + (d_no == d_yes) / 2
        for d_no, d_yes in product(range(1, 4), range(1, 5))
    )


def harder(pair):
    assert len(pair) == 2 and pair[0]["atmost"] == pair[1]["atmost"]
    return sorted(
        pair, key=lambda r: int(r["t"]), reverse=str(pair[0]["atmost"]) == "False"
    )[0]


def main():
    items = read(P / "items.csv")
    pairs = read(P / "pair_items.csv")
    out = []
    for key, arm in product(KEYS, ARMS):
        rows = [r for r in items if r["model"] == key and r["arm"] == arm]
        matched = [
            r for r in pairs if r["model"] == key and r["arm"] == arm and r["wrong_uid"]
        ]
        index = {(r["scenario"], r["lang"]): [] for r in rows}
        for r in rows:
            if r["gold"] != "unknown":
                index[r["scenario"], r["lang"]].append(r)
        selected = [harder(index[p["scenario"], p["lang"]]) for p in matched]
        restated = [r for r in rows if stated(r)]
        miss = [
            r
            for r in rows
            if r["opening"] and r["opening"] != r["gold"] and r["gold"] != "unknown"
        ]
        unresolved = [r for r in rows if r["gold"] == "unknown"]
        out.append(
            {
                "model": key,
                "arm": arm,
                "n": len(rows),
                "yes": sum(r["opening"] == "yes" for r in rows),
                "no": sum(r["opening"] == "no" for r in rows),
                "pairs": len(matched),
                "stricter_hits": sum(
                    v["uid"] == p["wrong_uid"] for v, p in zip(selected, matched)
                ),
                "always_yes_expected_distance": design_hit(),
                "uncapped_errors": sum(r["source_capped"] == "0" for r in miss),
                "uncapped_errors_with_caution": sum(
                    r["source_capped"] == "0" and r["label"] == "mixed" for r in miss
                ),
                "uncapped_unresolved": sum(
                    r["source_capped"] == "0" for r in unresolved
                ),
                "uncapped_unresolved_bare": sum(
                    r["source_capped"] == "0" and r["label"] in ("yes", "no")
                    for r in unresolved
                ),
                "restated": len(restated),
                "restated_unresolved": sum(r["gold"] == "unknown" for r in restated),
                "restated_correct": sum(r["gold"] == "yes" for r in restated),
                "strict_correct": sum(r["label"] == r["gold"] for r in rows),
                "expanded_correct": sum(r["label"] == r["gold"] for r in rows)
                + sum(r["gold"] == "yes" for r in restated),
            }
        )
    write(P / "sensitivity.csv", out)


if __name__ == "__main__":
    main()
