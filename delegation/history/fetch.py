"""Public metadata only. Never fetch distributions."""

import hashlib
import json
import time
import urllib.request
from pathlib import Path

P = Path(__file__).parent


def main():
    projects = (P / "projects.txt").read_text().split()
    assert len(set(projects)) == len(projects) == 48
    assert not set(projects).intersection(
        (P.parent / "releases/projects.txt").read_text().split()
    )
    out = {}
    for name in projects:
        url = f"https://pypi.org/pypi/{name}/json"
        for i in range(3):
            try:
                with urllib.request.urlopen(url, timeout=25) as fp:
                    data = fp.read()
                break
            except OSError:
                if i == 2:
                    raise
                time.sleep(2**i)
        timestamps = [
            min(r["upload_time_iso_8601"] for r in group)
            for group in json.loads(data)["releases"].values()
            if group
        ]
        assert all(t.endswith("Z") for t in timestamps)
        dates = sorted({t[:10] for t in timestamps})
        out[name] = dict(
            source=url, sha256=hashlib.sha256(data).hexdigest(), dates=dates
        )
        print(name, len(dates), flush=True)
        time.sleep(0.5)
    assert sum(len(r["dates"]) >= 8 for r in out.values()) >= 36
    (P / "dates.json").write_text(json.dumps(out, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
