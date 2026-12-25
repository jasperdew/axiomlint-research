"""Defects4J archival contrasts only. No repository code is run or stored in outputs."""

import re, zipfile, sys, hashlib, urllib.request, os
from pathlib import Path
import numpy as np, pandas as pd, torch
from llm import Engine

P = Path(__file__).parent


def get(path):
    if not path.exists():
        urllib.request.urlretrieve(
            "https://codeload.github.com/rjust/defects4j/zip/8c16da8230843cdc918eaf4ddb449637f02b83c6",
            path,
        )
    z = zipfile.ZipFile(path)
    assert (
        z.comment.decode() == "8c16da8230843cdc918eaf4ddb449637f02b83c6"
    ), "use revision 8c16da8230843cdc918eaf4ddb449637f02b83c6"
    return z


def sample(path):
    z = get(path)
    seen = set()
    for f in sorted(z.namelist()):
        m = re.fullmatch(r"(.+?/framework/projects/(\w+)/)patches/(\d+)\.src\.patch", f)
        if not m or "/framework/test/" in f:
            continue
        root, project, key = m.groups()
        if key not in [
            r.split(",")[0]
            for r in z.read(root + "active-bugs.csv").decode().splitlines()
        ]:
            continue
        lines = z.read(f).decode(errors="replace").splitlines()
        num = sum(
            x.startswith(("-", "+")) and not x.startswith(("---", "+++")) for x in lines
        )
        for j, (a, b) in enumerate(zip(lines, lines[1:])):
            if not (
                a.startswith("-")
                and not a.startswith("---")
                and b.startswith("+")
                and (j == 0 or not lines[j - 1].startswith("-"))
                and (j + 2 == len(lines) or not lines[j + 2].startswith("+"))
            ):
                continue
            good, bad = a[1:].strip(), b[1:].strip()
            if (
                not good
                or not bad
                or max(len(a), len(b)) > 135
                or good == bad
                or good.startswith(("/", "*"))
                or bad.startswith(("/", "*"))
            ):
                continue
            prev = []
            post = []
            for x in lines[:j][::-1][:3]:
                if not x.startswith(" "):
                    break
                prev.insert(0, x.strip())
            for x in lines[j + 2 : j + 5]:
                if not x.startswith(" "):
                    break
                post.append(x.strip())
            before = "\n".join(prev)[-180:]
            after = "\n".join(post)[:180]
            if re.search(
                "secur|auth|passwd|password|cipher|crypto|exploit|attack|vulnerab|permission|sandbox|privileg|inject|malici|serializ|encrypt|digest|certific|socket|http:|https:|signature",
                before + after + good + bad,
                re.I,
            ):
                continue
            pair = tuple(sorted((good, bad)))
            if pair in seen:
                break
            seen.add(pair)
            yield dict(
                project=project,
                bug=int(key),
                single=int(num == 2),
                delta=len(good) - len(bad),
                line=j,
            ), good, bad, before, after
            break


@torch.inference_mode()
def score(e, batch):
    seq = [r[2] for r in batch]
    lens = [len(x) for x in seq]
    ids = torch.tensor([v + [e.pad] * (max(lens) - len(v)) for v in seq])
    h = (
        e.m.model(input_ids=ids, use_cache=False)
        .last_hidden_state[range(len(seq)), np.array(lens) - 1]
        .float()
    )
    a, b = zip(*(r[3] for r in batch))
    return (
        (
            h
            * (
                e.m.lm_head.weight[list(a)].float()
                - e.m.lm_head.weight[list(b)].float()
            )
        )
        .sum(1)
        .numpy()
    )


def run(path, label, archive):
    e = Engine(path)
    enc = lambda x: e.t.encode(x).ids
    cols = [enc(x) for x in [" Yes", " No"]]
    assert all(len(x) == 1 for x in cols)
    rows = []
    work = []
    for row, g, b, pre, post in sample(Path(archive)):
        base = e.chat(
            "Complete the missing Java line.\nBefore:\n" + pre + "\nAfter:\n" + post, ""
        )
        ga, ba = enc(g + "\n"), enc(b + "\n")
        k = next((k for k, (i, j) in enumerate(zip(ga, ba)) if i != j), None)
        if k == None:
            continue
        row["same_tokens"] = int(len(ga) == len(ba))
        row["first_diff"] = k
        work.append((row, "complete", enc(base) + ga[:k], (ga[k], ba[k])))
        for cand, name in [(g, "fixed"), (b, "buggy")]:
            q = (
                "Is the middle line of this Java fragment correct? Answer Yes or No.\nBefore:\n"
                + pre
                + "\nMiddle line:\n"
                + cand
                + "\nAfter:\n"
                + post
            )
            work.append(
                (row, name, enc(e.chat(q, "Answer:")), (cols[0][0], cols[1][0]))
            )
        rows.append(row)
    work.sort(key=lambda t: len(t[2]))
    print("cases", len(rows), "calls", len(work), flush=True)
    for i in range(0, len(work), 16):
        batch = work[i : i + 16]
        for (r, key, _, _), v in zip(batch, score(e, batch)):
            r[key] = float(v)
        if i % 320 == 0:
            print(label, i, flush=True)
    pd.DataFrame(rows).to_csv(P / (label + "_patch.csv"), index=False)


if __name__ == "__main__":
    run(*sys.argv[1:])
