"""Static extraction from pinned public sdists. No project code is imported or run."""

import ast
import collections
import concurrent.futures
import csv
import doctest
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import tarfile
import urllib.request
import warnings

HERE = Path(__file__).parent
CACHE = Path(".venv/sources")
DEV = "pydash boltons more-itertools networkx sympy toolz python-stdnum".split()


def digest(x):
    return hashlib.sha256(x).hexdigest()


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def get(url):
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=50) as r:
                return r.read()
        except OSError:
            if attempt == 2:
                raise


def source(project):
    meta = CACHE / (project + ".json")
    path = CACHE / (project + ".tar.gz")
    if not meta.exists():
        info = json.loads(get(f"https://pypi.org/pypi/{project}/json"))
        entry = next(r for r in info["urls"] if r["filename"].endswith(".tar.gz"))
        meta.write_text(
            json.dumps(
                dict(
                    project=project,
                    version=info["info"]["version"],
                    url=entry["url"],
                    sha256=entry["digests"]["sha256"],
                )
            )
        )
    record = json.loads(meta.read_text())
    if not path.exists():
        path.write_bytes(get(record["url"]))
    if digest(path.read_bytes()) != record["sha256"]:
        raise ValueError(project)
    return record, path


def parse_example(example, name):
    call = ast.parse(example.source, mode="eval").body
    if not isinstance(call, ast.Call) or ast.unparse(call.func).split(".")[-1] != name:
        return
    if any(k.arg is None for k in call.keywords):
        return
    for expr in call.args + [k.value for k in call.keywords]:
        ast.literal_eval(expr)
    call.func = ast.Name(id="f", ctx=ast.Load())
    return ast.unparse(call)


def extract(project):
    record, path = source(project)
    rows = []
    counts = collections.Counter()
    with tarfile.open(path) as archive:
        for member in sorted(archive.getmembers(), key=lambda m: m.name):
            if not (
                member.isfile()
                and member.name.endswith(".py")
                and member.size < 2_000_000
            ):
                continue
            try:
                tree = ast.parse(archive.extractfile(member).read())
            except (SyntaxError, ValueError, UnicodeError):
                counts["parse_failed"] += 1
                continue
            for fn in tree.body:
                if not isinstance(fn, ast.FunctionDef) or fn.name.startswith("_"):
                    continue
                doc = ast.get_docstring(fn) or ""
                if ">>>" not in doc:
                    continue
                try:
                    examples = doctest.DocTestParser().get_examples(doc)
                except ValueError:
                    counts["doc_failed"] += 1
                    continue
                summary = " ".join(doc.split(">>>")[0].strip().split("\n\n")[0].split())
                args = [a.arg for a in fn.args.posonlyargs + fn.args.args]
                spec = f"{fn.name}({', '.join(args)}). {summary}"
                task = member.name + "#" + fn.name
                for ex in examples:
                    if ex.want.strip() not in ("True", "False"):
                        continue
                    counts["boolean"] += 1
                    try:
                        call = parse_example(ex, fn.name)
                    except (ValueError, SyntaxError, TypeError):
                        call = None
                    if (
                        not call
                        or len(call) > 140
                        or not 12 <= len(summary) <= 400
                        or re.search(
                            r">>>|\b(assert|password|cipher|exploit|malware|attack|vulnerability)\b",
                            spec,
                            re.I,
                        )
                    ):
                        counts["filtered"] += 1
                        continue
                    rows.append(
                        dict(
                            project=project,
                            task=task,
                            line=fn.lineno,
                            example=ex.lineno,
                            spec=spec,
                            call=call,
                            gold=int(ex.want.strip() == "True"),
                        )
                    )
    return record, counts, rows


def main(split, projects):
    CACHE.mkdir(exist_ok=True, parents=True)
    manifest = HERE / f"{split}_sources.csv"
    if manifest.exists():
        projects = []
        for rec in csv.DictReader(manifest.open()):
            project = rec["project"]
            projects.append(project)
            (CACHE / (project + ".json")).write_text(
                json.dumps({k: rec[k] for k in ("project", "version", "url", "sha256")})
            )
    seen = set()
    if split != "dev":
        seen.update(r["fingerprint"] for r in csv.DictReader((HERE / "dev.csv").open()))
    files, out = [], []
    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        for record, counts, rows in pool.map(extract, projects):
            accepted = []
            for row in rows:
                key = digest((row["task"].split("#")[-1] + row["call"]).encode())
                if key in seen:
                    counts["duplicates"] += 1
                    continue
                seen.add(key)
                row["fingerprint"] = key
                accepted.append(row)
            if split != "dev":
                # Preserve complete functions up to a soft project cap.
                tasks = {}
                for r in accepted:
                    tasks.setdefault(r["task"], []).append(r)
                accepted = []
                for key in sorted(tasks, key=lambda t: digest(t.encode())):
                    if len(accepted) >= 16:
                        counts["capped"] += len(tasks[key])
                    else:
                        accepted.extend(tasks[key])
            n = len(accepted)
            files.append(
                dict(
                    **record,
                    **{
                        k: counts[k]
                        for k in [
                            "parse_failed",
                            "doc_failed",
                            "boolean",
                            "filtered",
                            "duplicates",
                        ]
                    },
                    **({"capped": counts["capped"]} if split != "dev" else {}),
                    tasks=len({r["task"] for r in accepted}),
                    retained=n,
                )
            )
            print(record["project"], files[-1]["tasks"], n, flush=True)
            out.extend(accepted)
    write(manifest, files)
    write(CACHE / (split + ".csv"), out)
    write(
        HERE / (split + ".csv"),
        [{k: v for k, v in r.items() if k not in ("spec", "call")} for r in out],
    )


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=SyntaxWarning)
    main(
        sys.argv[1],
        DEV if sys.argv[1] == "dev" else (HERE / "projects.txt").read_text().split(),
    )
