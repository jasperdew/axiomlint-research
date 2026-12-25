from mbpp import read, Engine, P, sys, ast, pd, urllib, hashlib, json
import gzip, re


def he():
    p = P / "HumanEval.jsonl.gz"
    if not p.exists():
        p.write_bytes(
            urllib.request.urlopen(
                "https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz",
                timeout=40,
            ).read()
        )
    assert (
        hashlib.sha256(p.read_bytes()).hexdigest()
        == "b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef"
    )
    for l in gzip.open(p):
        d = json.loads(l)
        rows = []
        doc = ast.get_docstring(ast.parse(d["prompt"]).body[-1]) or ""
        doc = re.split(
            r">>>|[Ee]xample|[Ff]or instance|\n\s*" + d["entry_point"] + r"\s*\(", doc
        )[0].strip()
        for i, test in enumerate(ast.walk(ast.parse(d["test"]))):
            if not isinstance(test, ast.Assert):
                continue
            x = test.test
            if (
                isinstance(x, ast.Compare)
                and isinstance(x.ops[0], (ast.Eq, ast.Is))
                and len(x.ops) == 1
                and isinstance(x.comparators[0], ast.Constant)
                and type(x.comparators[0].value) == bool
            ):
                gold = x.comparators[0].value
                x = x.left
            elif isinstance(x, ast.UnaryOp) and isinstance(x.op, ast.Not):
                x = x.operand
                gold = False
            else:
                continue
            if not isinstance(x, ast.Call) or ast.unparse(x.func) != "candidate":
                continue
            if any(isinstance(n, ast.Name) for a in x.args for n in ast.walk(a)):
                continue
            call = ast.unparse(x)
            rows.append(
                dict(
                    task=int(d["task_id"].split("/")[1]),
                    item=i,
                    gold=int(gold),
                    call=call,
                    spec=doc,
                )
            )
        if len(set(r["gold"] for r in rows)) == 2:
            yield from rows


def data():
    for name, src in [("mbpp", read()), ("he", he())]:
        for row in src:
            row.update(corpus=name)
            row["call"] = "f(" + row["call"].split("(", 1)[1]
            row["chars"] = len(row["call"])
            yield row


def run(path, label):
    eng = Engine(path)
    rows = list(data())
    for name in ["anonymous", "input_only", "negated"]:
        for r in rows:
            spec = (
                "Specification: " + r["spec"]
                if name != "input_only"
                else "Function f returns a Boolean value."
            )
            if name == "negated":
                spec += "\nNow f returns the logical opposite of that result."
            r["txt"] = eng.chat(
                spec
                + "\nComplete the unit test according to the specification. Choose True or False.",
                "assert " + r["call"] + " ==",
            )
        rows.sort(key=lambda r: len(r["txt"]))
        for k in range(0, len(rows), 16):
            batch = rows[k : k + 16]
            s, _ = eng.forward([x["txt"] for x in batch], [" True", " False"])
            for r, (a, b) in zip(batch, s):
                r[name] = a - b
        pd.DataFrame(rows).drop(columns=["call", "spec", "txt"]).to_csv(
            P / (label + "_controls.csv"), index=False
        )
        print(label, name, len(rows), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
