"""Pin public archives without interpreting any examples. No third-party execution."""

import concurrent.futures
import json
import urllib.request
from pathlib import Path

from crossover.models import P
from followup.collect import digest

CACHE = Path(".venv/cross_data")
REPOS = {
    "algorithms": ("TheAlgorithms/Python", "9059f70e80e3be3c987b9e7c20d63f5053b0d440"),
    "exercism": (
        "exercism/problem-specifications",
        "b16732a05e6796c6873c302e6df2a56d5fab140c",
    ),
}


def get(url):
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=30) as f:
                data = f.read(25_000_001)
                if len(data) > 25_000_000:
                    raise ValueError("archive limit")
                return data
        except OSError:
            if attempt == 2:
                raise


def acquire(key, meta=None):
    if meta is None:
        if key in REPOS:
            repo, rev = REPOS[key]
            meta = dict(
                name=key,
                version=rev,
                url=f"https://codeload.github.com/{repo}/tar.gz/{rev}",
            )
        else:
            info = json.loads(get(f"https://pypi.org/pypi/{key}/json"))
            entry = next(
                r
                for r in info["urls"]
                if r["filename"].endswith(".tar.gz") and r["size"] <= 25_000_000
            )
            meta = dict(
                name=key,
                version=info["info"]["version"],
                url=entry["url"],
                sha256=entry["digests"]["sha256"],
            )
    path = CACHE / f"{key}.tar.gz"
    if not path.exists():
        path.write_bytes(get(meta["url"]))
    actual = digest(path.read_bytes())
    if actual != meta.get("sha256", actual):
        raise ValueError("digest mismatch")
    return dict(meta, sha256=actual)


def initial(key):
    try:
        return acquire(key)
    except (OSError, ValueError, StopIteration, KeyError) as err:
        return dict(name=key, excluded=str(err)[:100] or "no eligible archive")


def main():
    CACHE.mkdir(exist_ok=True, parents=True)
    file = P / "sources.json"
    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        if not file.exists():
            names = list(REPOS) + (P / "packages.txt").read_text().split()
            old = set((P.parent / "followup" / "projects.txt").read_text().split())
            assert not old.intersection(names) and len(names) == len(set(names))
            entries = list(pool.map(initial, names))
            file.write_text(json.dumps(entries, indent=2) + "\n")
        else:
            entries = json.loads(file.read_text())
            list(
                pool.map(
                    lambda x: acquire(x["name"], x),
                    [x for x in entries if "sha256" in x],
                )
            )
    print(len(entries), sum("sha256" in x for x in entries))
    for x in entries[:2]:
        print(x)


if __name__ == "__main__":
    main()
