"""Reconstruct the two prospective panels without running external code."""

import csv
import hashlib
import json
import random
import tarfile
import urllib.request
from collections import Counter
from pathlib import Path

P = Path(__file__).parent
CACHE = Path(".venv")
REV = "5010d028b8ad1ae1cce4ee85e495730cd38f374a"
MODELS = ("llama", "gemma", "q15")


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def write(path, rows):
    with path.open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def atom(k, j, t, v):
    a, b = v[j], v[(j + 1) % 3]
    x, y = "xyz"[j], "xyz"[(j + 1) % 3]
    return [
        (f"{x} exceeds {t}", a > t, a >= t + 1),
        (f"{x} is at most {t}", a <= t, not a > t),
        (f"{x} plus {y} is below {t}", a + b < t, a < t - b),
        (f"{x} minus {y} is at least {t}", a - b >= t, a >= b + t),
        (
            f"the absolute value of {x} is above {abs(t)}",
            abs(a) > abs(t),
            a * a > t * t,
        ),
        (f"{x} and {y} have the same parity", a % 2 == b % 2, (a + b) % 2 == 0),
        (
            f"{x} is closer to {t} than {y} is",
            abs(a - t) < abs(b - t),
            (a - b) * (a + b - 2 * t) < 0,
        ),
        (f"the larger of {x} and {y} exceeds {t}", max(a, b) > t, a > t or b > t),
    ][k]


def compose(op, a, b):
    one = [a and b, a or b, a != b, a == b, a and not b][op]
    two = [
        int(a) + int(b) == 2,
        not (not a and not b),
        int(a) + int(b) == 1,
        not (a ^ b),
        int(a) - int(b) == 1,
    ][op]
    return one, two


def programs(seed=741852, n=384, history=None):
    rng = random.Random(seed)
    seen, calls = (set(), set()) if history is None else history
    start = len(seen)
    while len(seen) < start + n:
        u, v = [
            (rng.randrange(8), rng.randrange(3), rng.randint(-6, 6)) for _ in range(2)
        ]
        op = rng.randrange(5)
        a, b = [atom(*p, (0, 0, 0))[0] for p in (u, v)]
        rule = [
            "both A and B",
            "at least one of A or B (including both)",
            "exactly one of A or B",
            "A and B have equal truth values",
            "A holds and B does not",
        ][op]
        spec = f"For integers x,y,z return True iff {rule}. A means {a}. B means {b}."
        key = (op, tuple(sorted([a, b])) if op != 4 else (a, b))
        if a == b or key in seen:
            continue
        idx = len(seen)
        seen.add(key)
        for i in range(4):
            while True:
                w = tuple(rng.randint(-12, 12) for _ in range(3))
                if w not in calls:
                    break
            calls.add(w)
            _, p, r = atom(*u, w)
            _, q, s = atom(*v, w)
            golden = compose(op, p, q)[0]
            assert golden == compose(op, r, s)[1]
            yield (
                "program",
                idx // 8,
                f"rule{idx:03}",
                str(op),
                spec,
                "f" + repr(w),
                int(golden),
            )


def compact(v):
    return json.dumps(v, sort_keys=True, separators=(",", ":"), allow_nan=False)


def supported(v):
    if isinstance(v, dict):
        return all(
            k
            not in {"$ref", "$dynamicRef", "$recursiveRef", "$schema", "$id", "format"}
            and supported(x)
            for k, x in v.items()
        )
    return not isinstance(v, list) or all(map(supported, v))


def compatible(spec):
    valid = True
    for part in spec.split(",") if spec else []:
        number = int(part.lstrip("<="))
        if part.startswith("<="):
            valid = 2020 <= number
        elif part.startswith("="):
            valid = 2020 == number
        else:
            valid = 2020 >= number
        if number >= 2020:
            break
    return valid


def external():
    from jsonschema import Draft202012Validator

    path = CACHE / "schema.tgz"
    if not path.exists():
        url = f"https://codeload.github.com/json-schema-org/JSON-Schema-Test-Suite/tar.gz/{REV}"
        with urllib.request.urlopen(url, timeout=60) as f:
            path.write_bytes(f.read())
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    pin = P / "schema.sha256"
    if pin.exists():
        assert pin.read_text().strip() == sha
    pin.write_text(sha + "\n")
    stats = Counter()
    choices = []
    with tarfile.open(path) as ar:
        for member in sorted(ar, key=lambda x: x.name):
            parts = member.name.split("/")
            if (
                len(parts) != 4
                or parts[1:3] != ["validation", "tests"]
                or not parts[-1].endswith(".json")
            ):
                continue
            for i, g in enumerate(json.load(ar.extractfile(member))["tests"]):
                if not compatible(g.get("compatibility")):
                    continue
                schema = compact(g["schema"])
                stats["groups"] += 1
                if len(schema) > 320 or not supported(g["schema"]):
                    stats["excluded_schema"] += 1
                    continue
                tests = {
                    compact(t["data"]): t["valid"]
                    for t in g["tests"]
                    if len(compact(t["data"])) <= 128
                    and compatible(t.get("compatibility"))
                }
                if len(tests) < 4:
                    stats["small"] += 1
                    continue
                key = f"{parts[-1]}#{i}"
                choices.append((digest(key), key, parts[-1], schema, tests))
    seen = set()
    byfile = {}
    for _, key, file, schema, tests in sorted(choices):
        if schema in seen:
            stats["duplicate"] += 1
            continue
        if len(seen) >= 160:
            stats["capped"] += 1
            continue
        seen.add(schema)
        byfile.setdefault(file, []).append((key, schema, tests))
    block = 0
    count = 0
    for file in sorted(byfile, key=digest):
        if count >= 8:
            count = 0
            block += 1
        for key, schema, tests in byfile[file]:
            valid = Draft202012Validator(json.loads(schema))
            spec = f"Return True iff the JSON text argument decodes to a value valid under this JSON Schema (2020-12): {schema}"
            for arg in sorted(tests, key=digest)[:4]:
                try:
                    if valid.is_valid(json.loads(arg)) != tests[arg]:
                        stats["disagreements"] += 1
                except Exception:
                    stats["uncheckable"] += 1
                yield ("schema", block, key, file, spec, f"f({arg!r})", int(tests[arg]))
            count += 1
    stats.update(suites=len(seen), files=len(byfile), blocks=block + 1)
    (P / "coverage.json").write_text(json.dumps(stats, sort_keys=True, indent=2) + "\n")


def main():
    rows, inputs = [], []
    for source, block, task, group, spec, call, gold in [*programs(), *external()]:
        uid = digest(compact([spec, call]))
        inputs.append(dict(uid=uid, spec=spec, call=call))
        rows.append(
            dict(uid=uid, source=source, block=block, task=task, group=group, gold=gold)
        )
    assert len({r["uid"] for r in rows}) == len(rows)
    write(P / "frame.csv", rows)
    assert len(inputs) > 1536
    write(CACHE / "att_inputs.csv", inputs[:1536])
    write(CACHE / "schema_inputs.csv", inputs[1536:])
    write(P / "index.csv", [{k: v for k, v in x.items() if k != "gold"} for x in rows])
    print(len(rows))


if __name__ == "__main__":
    main()
