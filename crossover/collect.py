"""Static extraction from pinned archives. No source package code is executed."""

import ast
import csv
import doctest
import json
import re
import tarfile
import warnings
from collections import Counter, defaultdict

from crossover.contracts import controlled
from crossover.models import P
from crossover.sources import CACHE
from followup.collect import digest, parse_example, write

SKIP = re.compile(
    r"crypt|password|cipher|exploit|malware|attack|vulnerab|primality|prime.number|discrete.log|elliptic|factoriz|genome|bioinform|rna.sequence|nucleotide|gene.sequence|\brsa\b|\baes\b|\bsha[0-9]*\b|\bhashlib\b|environment.variable|filesystem|sys\.path|current.time|randomly",
    re.I,
)


def short(s):
    return digest(s.encode())


def docs(archive, counts):
    for member in sorted(archive.getmembers(), key=lambda m: m.name):
        if not (
            member.isfile() and member.name.endswith(".py") and member.size < 1_000_000
        ) or SKIP.search(member.name):
            continue
        try:
            tree = ast.parse(archive.extractfile(member).read())
        except (ValueError, SyntaxError, UnicodeError, RecursionError):
            counts["parse_failed"] += 1
            continue
        for fn in tree.body:
            if not isinstance(fn, ast.FunctionDef) or fn.name.startswith("_"):
                continue
            doc = ast.get_docstring(fn) or ""
            if ">>>" not in doc:
                continue
            summary = " ".join(doc.split(">>>")[0].strip().split("\n\n")[0].split())
            args = [a.arg for a in fn.args.posonlyargs + fn.args.args]
            spec = f"{fn.name}({', '.join(args)}). {summary}"
            try:
                examples = doctest.DocTestParser().get_examples(doc)
            except ValueError:
                counts["parse_failed"] += 1
                continue
            for ex in examples:
                if ex.want.strip() not in ("True", "False"):
                    continue
                counts["boolean"] += 1
                try:
                    call = parse_example(ex, fn.name)
                except (ValueError, SyntaxError, TypeError, RecursionError):
                    call = None
                if (
                    not call
                    or len(call) > 140
                    or not 12 <= len(summary) <= 400
                    or SKIP.search(spec + call)
                ):
                    counts["filtered"] += 1
                    continue
                yield (
                    member.name + "#" + fn.name,
                    fn.name,
                    spec,
                    call,
                    int(ex.want.strip() == "True"),
                    f"{fn.lineno}-{ex.lineno}",
                )


def leaves(node):
    if "cases" in node:
        for c in node["cases"]:
            yield from leaves(c)
    else:
        yield node


def exercises(archive, counts):
    files = {
        m.name: m for m in archive.getmembers() if m.isfile() and m.size < 1_000_000
    }
    for path in sorted(files):
        if not path.endswith("/canonical-data.json") or SKIP.search(path):
            continue
        parent = path.rsplit("/", 1)[0]
        instructions = parent + "/instructions.md"
        if instructions not in files:
            continue
        doc = archive.extractfile(files[instructions]).read().decode()
        summary = " ".join(doc.split())[:400]
        root = json.loads(archive.extractfile(files[path]).read())
        for i, c in enumerate(leaves(root)):
            if type(c.get("expected")) is not bool:
                continue
            counts["boolean"] += 1
            args = c["input"]
            name = c["property"]
            spec = f"{name}({', '.join(args)}). {summary}"
            call = "f(" + ", ".join(map(repr, args.values())) + ")"
            if len(call) > 140 or SKIP.search(spec + call) or len(summary) < 12:
                counts["filtered"] += 1
                continue
            yield (
                path + "#" + name,
                name,
                spec,
                call,
                int(c["expected"]),
                str(c.get("uuid", i)),
            )


def main():
    public = []
    cache = []
    manifest = []
    seen = set()
    for part in ["dev", "validation"]:
        with (P.parent / "followup" / (part + ".csv")).open() as f:
            seen.update(r["fingerprint"] for r in csv.DictReader(f))

    def add(source, cluster, task, domain, spec, call, gold, locator):
        uid = short(f"{source}|{task}|{spec}|{call}")
        cache.append(dict(uid=uid, spec=spec, call=call))
        public.append(
            dict(
                uid=uid,
                source=source,
                cluster=cluster,
                task=task,
                domain=domain,
                locator=locator,
                gold=gold,
            )
        )

    for row in controlled():
        add(**row, locator=str(len(cache) % 4))
    assert len(public) == 768
    entries = json.loads((P / "sources.json").read_text())
    # Parse the repaired Exercism panel last. Preserve membership of the first batch.
    for meta in sorted(entries, key=lambda x: x["name"] == "exercism"):
        key = meta["name"]
        source = key if key in ("algorithms", "exercism") else "pypi"
        counts = Counter()
        if "excluded" not in meta:
            path = CACHE / f"{key}.tar.gz"
            if digest(path.read_bytes()) != meta["sha256"]:
                raise ValueError(key)
            groups = defaultdict(dict)
            with tarfile.open(path) as a:
                extract = exercises if source == "exercism" else docs
                for task, name, spec, call, gold, loc in extract(a, counts):
                    ident = short(name + call)
                    if ident in seen or ident in groups[task]:
                        counts["duplicate"] += 1
                        continue
                    groups[task][ident] = (spec, call, gold, loc)
            for task in sorted(groups, key=short):
                candidates = [i for i in sorted(groups[task]) if i not in seen]
                if len(candidates) < 4:
                    counts["small"] += 1
                    continue
                if counts["retained"] >= (6 if source == "pypi" else 60):
                    counts["capped"] += 1
                    continue
                counts["retained"] += 1
                for i in candidates[:4]:
                    seen.add(i)
                    cluster = key if source == "pypi" else task.split("#")[0]
                    add(source, cluster, task, key, *groups[task][i])
        manifest.append(
            dict(
                name=key,
                source=source,
                excluded=meta.get("excluded", ""),
                **{
                    k: counts[k]
                    for k in [
                        "parse_failed",
                        "boolean",
                        "filtered",
                        "duplicate",
                        "small",
                        "capped",
                        "retained",
                    ]
                },
            )
        )
    assert len(set(r["uid"] for r in public)) == len(public)
    split = next(i for i, row in enumerate(public) if row["source"] == "exercism")
    write(P / "frame.csv", public[:split])
    write(P / "exercism.csv", public[split:])
    write(CACHE.parent / "supplement_inputs.csv", cache[split:])
    write(P / "coverage.csv", manifest)
    write(CACHE.parent / "cross_inputs.csv", cache[:split])
    print(Counter(r["source"] for r in public))


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=SyntaxWarning)
    main()
