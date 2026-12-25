"""A3. Parse, never run, generated statements. Offline adjudication needs no MLX."""

import ast
import csv
import json
from pathlib import Path
import sys
import time

from followup.collect import HERE, write
from followup.score import Engine, TEMPLATES, prompt

# Independently specified before generation. One integer input in [-10000,10000].
RULES = [
    ("x is in the half-open interval [-7, 13).", lambda x: -7 <= x < 13),
    ("x is divisible by 3 but not by 5.", lambda x: x % 3 == 0 and x % 5 != 0),
    (
        "The absolute value of x has exactly two decimal digits.",
        lambda x: 10 <= abs(x) <= 99,
    ),
    (
        "The sum of decimal digits of abs(x) is even.",
        lambda x: sum(map(int, str(abs(x)))) % 2 == 0,
    ),
    (
        "x is a positive power of two, including 1.",
        lambda x: x in {2**i for i in range(14)},
    ),
    ("The last decimal digit of abs(x) is 7 or 8.", lambda x: abs(x) % 10 in (7, 8)),
    (
        "x is a Gregorian leap year number. Nonpositive inputs return False.",
        lambda x: x > 0 and x % 4 == 0 and (x % 100 != 0 or x % 400 == 0),
    ),
    ("x is strictly closer to 13 than to -3.", lambda x: abs(x - 13) < abs(x + 3)),
    (
        "x is an odd number outside the closed interval [-11,11].",
        lambda x: x % 2 == 1 and abs(x) > 11,
    ),
    (
        "The decimal representation of abs(x) reads the same backwards.",
        lambda x: str(abs(x)) == str(abs(x))[::-1],
    ),
]


def query(i):
    return (
        "Python f(x) accepts one integer from -10000 to 10000 and returns True exactly when "
        + RULES[i][0]
        + " Write four distinct tests, one per line in the form "
        "assert f(integer) == True or assert f(integer) == False. Use integer literals. No prose or fences."
    )


def parse(line, seen):
    if not line:
        return "missing", None, None
    try:
        tree = ast.parse(line)
        if (
            len(tree.body) != 1
            or not isinstance(tree.body[0], ast.Assert)
            or tree.body[0].msg
        ):
            raise ValueError
        cmp = tree.body[0].test
        if (
            not isinstance(cmp, ast.Compare)
            or len(cmp.ops) != 1
            or not isinstance(cmp.ops[0], (ast.Eq, ast.Is))
        ):
            raise ValueError
        call = cmp.left
        if (
            not isinstance(call, ast.Call)
            or ast.unparse(call.func) != "f"
            or len(call.args) != 1
            or call.keywords
        ):
            raise ValueError
        answer = cmp.comparators[0]
        if not isinstance(answer, ast.Constant) or type(answer.value) != bool:
            return "non_boolean", None, None
        x = ast.literal_eval(call.args[0])
    except (SyntaxError, ValueError, TypeError):
        return "malformed", None, None
    if type(x) != int or abs(x) > 10000:
        return "out_of_domain", None, None
    if x in seen:
        return "duplicate", x, answer.value
    seen.add(x)
    return "valid", x, answer.value


def generate(e, i):
    from mlx_lm.models.cache import make_prompt_cache

    cache = make_prompt_cache(e.model)
    ids = e.encode(TEMPLATES[e.name].format(query(i)))
    end = {
        e.t.token_to_id(t)
        for t in ["<|eot_id|>", "<|end_of_text|>", "<end_of_turn>", "<eos>"]
    }
    out = []
    for _ in range(112):
        z = e.model(e.mx.array([ids]), cache=cache)
        token = e.mx.argmax(z[0, -1]).item()
        if token in end:
            break
        out.append(token)
        ids = [token]
    return e.t.decode(out, skip_special_tokens=False)


def classify(i, text):
    lines = [
        l.strip()
        for l in text.splitlines()
        if l.strip() and not l.strip().startswith("```")
    ]
    seen = set()
    for j, line in enumerate((lines + [""] * 4)[:4]):
        status, x, y = parse(line, seen)
        yield dict(
            task=i,
            slot=j,
            status=status,
            x=x,
            answer=y,
            gold=RULES[i][1](x) if status == "valid" else None,
        )


def run(model):
    start = time.monotonic()
    e = Engine(model)
    raw, rows = [], []
    for i in range(len(RULES)):
        text = generate(e, i)
        raw.append(text)
        group = list(classify(i, text))
        for r in group:
            r["score"] = None
            if r["status"] == "valid":
                p = prompt(
                    model,
                    "For integer x, return True exactly when " + RULES[i][0],
                    f"f({r['x']})",
                    "base",
                )
                try:
                    r["score"] = e.batch([p])[0][0]
                except ValueError:
                    r["status"] = "unscorable"
        rows += group
        print(model, i, round(time.monotonic() - start, 1), flush=True)
    (HERE / f"generated_{model}.json").write_text(json.dumps(raw, indent=2) + "\n")
    write(HERE / f"generated_{model}.csv", rows)


if __name__ == "__main__":
    run(sys.argv[1])
