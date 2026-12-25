from pathlib import Path
import ast, hashlib, sys, json, urllib.request
import pandas as pd
from llm import Engine

P = Path(__file__).parent


def read():
    path = P / "mbpp.jsonl"
    if not path.exists():
        path.write_bytes(
            urllib.request.urlopen(
                "https://raw.githubusercontent.com/google-research/google-research/master/mbpp/mbpp.jsonl",
                timeout=50,
            ).read()
        )
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest()
        == "ccf64ceae9c5403bf50a044cb6d505bfd2a2963ee58338ba268fd65beab92a9f"
    )
    for l in path.read_text().splitlines():
        a = json.loads(l)
        rows = []
        for i, line in enumerate(a["test_list"]):
            try:
                x = ast.parse(line).body[0].test
                if (
                    isinstance(x, ast.Compare)
                    and isinstance(x.ops[0], ast.Eq)
                    and isinstance(x.left, ast.Call)
                    and len(x.ops) == 1
                    and isinstance(x.comparators[0], ast.Constant)
                    and type(x.comparators[0].value) == bool
                ):
                    call = ast.unparse(x.left)
                    rows.append(
                        dict(
                            task=a["task_id"],
                            item=i,
                            gold=int(x.comparators[0].value),
                            chars=len(call),
                            call=call,
                            spec=a["text"],
                        )
                    )
            except (SyntaxError, AttributeError):
                pass
        if len(set(r["gold"] for r in rows)) == 2:
            yield from rows


def run(path, label):
    eng = Engine(path)
    rows = list(read())
    rows.sort(key=lambda r: len(r["spec"]) + r["chars"])
    print(label, len(rows), flush=True)
    for name, extra in [
        ("tf", " Choose True or False."),
        ("ft", " Choose False or True."),
        ("plain", ""),
    ]:
        for k in range(0, len(rows), 16):
            batch = rows[k : k + 16]
            texts = [
                eng.chat(
                    "Specification: "
                    + x["spec"]
                    + "\nComplete the unit test according to the specification."
                    + extra,
                    "assert " + x["call"] + " ==",
                )
                for x in batch
            ]
            s, _ = eng.forward(texts, [" True", " False"])
            for r, (a, b) in zip(batch, s):
                r[name] = a - b
        pd.DataFrame(rows).drop(columns=["call", "spec"]).to_csv(
            P / (label + "_mbpp.csv"), index=False
        )
        print(label, name, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
