"""Generate without model scores. Archive sources are read as data only."""

import datetime as dt
import hashlib
import random
import tarfile
import unicodedata as ud
from pathlib import Path

P = Path(__file__).parent
KEYS = ("llama", "q15", "q05")
PANELS = ("unicode", "path", "date")
FORMS = ("NFC", "NFD", "NFKC", "NFKD")
N = {1: 64, 2: 96}


def checked(name, checksum):
    path = Path(".venv") / name
    if hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
        raise ValueError(name)
    return path


def sources():
    data = checked(
        "normalization.txt",
        "fb9ac8cc154a80cad6caac9897af55a4e75176af6f4e2bb6edc2bf8b1d57f326",
    )
    norm = {}
    for line in data.read_text().splitlines():
        s = line.split("#")[0].strip()
        if not s or s.startswith("@"):
            continue
        fields = s.split(";")[:5]
        if len(fields[0].split()) <= 4:
            norm[fields[0]] = tuple(fields[0] == v for v in fields[1:])
    with tarfile.open(
        checked(
            "cpython.tgz",
            "ddfaf383c97f393a7768943630ea01e6c3cfb9af4fbc02655a37a2f3680013d6",
        )
    ) as tf:
        paths = sorted(
            {
                m.name.split("/", 1)[1]
                for m in tf
                if m.isfile() and m.name.endswith(".py")
            }
        )
    return norm, paths


def menu(domain, a):
    if domain == "unicode":
        return (
            "in canonical composed form",
            "in canonical decomposed form",
            "in compatibility composed form",
            "in compatibility decomposed form",
        ), FORMS
    if domain == "path":
        return tuple(
            v + " " + repr(a)
            for v in ("starts with", "ends with", "contains", "does not contain")
        ), ("s.startswith(x)", "s.endswith(x)", "x in s", "x not in s")
    return tuple(
        v + " " + a
        for v in (
            "strictly before",
            "strictly after",
            "in the same year and month as",
            "at most seven days away from",
        )
    ), (
        "s < x",
        "s > x",
        "s.year == x.year and s.month == x.month",
        "abs((s-x).days) <= 7",
    )


def generate(phase, norm, paths):
    start = 0 if phase == 1 else 64
    for j, d in enumerate(PANELS):
        pool = list(norm) if j == 0 else list(paths)
        random.Random(63170 + j).shuffle(pool)
        assert j == 2 or len(set(pool)) >= 640
        rng = random.Random(63180 + phase * 10 + j)
        for k in range(N[phase]):
            if k % 16 == 0:
                pairs = [(i, l) for i in range(4) for l in range(4)]
                rng.shuffle(pairs)
            op, slot = pairs.pop()
            opts = [i for i in range(4) if i != op]
            rng.shuffle(opts)
            opts.insert(slot, op)
            index = (start + k) * 4
            vals = pool[index : index + 4]
            a = ""
            if d == "date":
                anchor = dt.date(1999, 1, 1) + dt.timedelta(days=rng.randrange(10000))
                a = anchor.isoformat()
                vals = [
                    (anchor + dt.timedelta(days=t)).isoformat()
                    for t in rng.sample(range(-16, 17), 4)
                ]
            if d == "path":
                s = rng.choice(vals)
                n = rng.randint(3, min(8, len(s)))
                b = (
                    0
                    if op == 0
                    else len(s) - n
                    if op == 1
                    else rng.randrange(len(s) - n + 1)
                )
                a = s[b : b + n]
            descriptions, options = menu(d, a)
            lead = (
                "Interpret the space-separated hexadecimal Unicode code points as text. Return True exactly when the text is already ",
                "Return True exactly when the case-sensitive file path ",
                "Return True exactly when the ISO date is ",
            )[j]
            task = f"{d}-{start + k:03d}"
            for i, v in enumerate(vals):
                yield dict(
                    uid=f"{task}-{i}",
                    task=task,
                    domain=d,
                    value=v,
                    call=f"f({v!r})",
                    spec=lead + descriptions[op] + ".",
                    anchor=a,
                    options="".join(map(str, opts)),
                    op=op,
                    variant=k < N[phase] // 4,
                )


def execute(d, v, a, op):
    if d == "unicode":
        if ud.unidata_version != "15.0.0":
            raise RuntimeError("Requires Unicode 15.0.0")
        s = "".join(chr(int(c, 16)) for c in v.split())
        return ud.normalize(FORMS[op], s) == s
    if d == "path":
        return (
            lambda: v.startswith(a),
            lambda: v.endswith(a),
            lambda: a in v,
            lambda: a not in v,
        )[op]()
    x, s = map(dt.date.fromisoformat, (a, v))
    return (
        lambda: s < x,
        lambda: s > x,
        lambda: (s.year, s.month) == (x.year, x.month),
        lambda: abs((s - x).days) <= 7,
    )[op]()


def ordinal(s):
    y, m, d = map(int, s.split("-"))
    z = y - 1
    feb = 28 + int(y % 4 == 0 and (y % 100 != 0 or y % 400 == 0))
    return (
        365 * z
        + z // 4
        - z // 100
        + z // 400
        + sum([31, feb, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31][: m - 1])
        + d
    )


def reference(d, v, a, op, norm):
    if d == "unicode":
        return norm[v][op]
    if d == "path":
        last = len(v) - len(a)
        hits = [
            k for k in range(last + 1) if all(v[k + i] == c for i, c in enumerate(a))
        ]
        return (0 in hits, last in hits, bool(hits), not hits)[op]
    diff = ordinal(v) - ordinal(a)
    return (diff < 0, diff > 0, v[:7] == a[:7], -7 <= diff <= 7)[op]
