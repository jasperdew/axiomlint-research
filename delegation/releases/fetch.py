"""Public PyPI index metadata only. Never fetch distributions."""

import json
import re
import time
import urllib.request
from hashlib import sha256
from pathlib import Path

P = Path(__file__).parent


def main():
    packages = (P / "projects.txt").read_text().split()
    assert len(set(packages)) == len(packages) == 48
    output = {}
    for name in packages:
        url = f"https://pypi.org/simple/{name}/"
        request = urllib.request.Request(
            url,
            headers={
                "Accept": "application/vnd.pypi.simple.v1+json",
                "User-Agent": "AxiomLintResearch/1.0 (public release metadata)",
            },
        )
        for i in range(3):
            try:
                with urllib.request.urlopen(request, timeout=30) as f:
                    data = f.read()
                v = json.loads(data)["versions"]
                break
            except OSError:
                if i == 2:
                    raise
                time.sleep(2**i)
        versions = sorted(
            {s for s in v if re.fullmatch(r"(?:0|[1-9]\d*)(?:\.(?:0|[1-9]\d*)){2}", s)},
            key=lambda s: tuple(map(int, s.split("."))),
        )
        output[name] = dict(
            source=url, sha256=sha256(data).hexdigest(), versions=versions
        )
        print(name, len(versions), flush=True)
        time.sleep(0.5)
    assert sum(len(v["versions"]) >= 8 for v in output.values()) >= 36
    (P / "versions.json").write_text(json.dumps(output, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
