"""A4b counterfactual stress test. Fixed parameter stream, no filtering on answers."""

import random

RULES = [
    ("x is less than {a}", lambda x, a, b: x < a),
    ("x is at least {a}", lambda x, a, b: x >= a),
    ("x is strictly between {a} and {b}", lambda x, a, b: a < x < b),
    ("x is outside the closed interval [{a}, {b}]", lambda x, a, b: x < a or x > b),
    ("x is closer to {a} than to {b}", lambda x, a, b: abs(x - a) < abs(x - b)),
    ("x and {a} have the same parity", lambda x, a, b: x % 2 == a % 2),
    ("x plus {a} is divisible by 3", lambda x, a, b: (x + a) % 3 == 0),
    ("x times {a} is less than {b}", lambda x, a, b: x * a < b),
    ("x squared is greater than {b}", lambda x, a, b: x * x > b),
    ("the absolute value of x is at most {b}", lambda x, a, b: abs(x) <= b),
    (
        "the absolute difference between x and {a} is at most 5",
        lambda x, a, b: abs(x - a) <= 5,
    ),
    ("x is nonnegative and smaller than {b}", lambda x, a, b: 0 <= x < b),
    ("x is negative or larger than {b}", lambda x, a, b: x < 0 or x > b),
    (
        "exactly one of x being even and x being below {a} holds",
        lambda x, a, b: (x % 2 == 0) != (x < a),
    ),
    ("x is odd and greater than {a}", lambda x, a, b: x % 2 != 0 and x > a),
    (
        "the last decimal digit of abs(x) is less than that of {b}",
        lambda x, a, b: abs(x) % 10 < b % 10,
    ),
    (
        "x plus {b} has at least two digits in absolute value",
        lambda x, a, b: abs(x + b) >= 10,
    ),
    (
        "the sum of decimal digits of abs(x) exceeds {a}",
        lambda x, a, b: sum(map(int, str(abs(x)))) > a,
    ),
    ("x divided by 3 and rounded down is at least {a}", lambda x, a, b: x // 3 >= a),
    (
        "x has the same strictly positive or strictly negative sign as {a}",
        lambda x, a, b: x * a > 0,
    ),
    ("x is a multiple of 4 or equals {a}", lambda x, a, b: x % 4 == 0 or x == a),
    (
        "x is in the set containing {a}, {b}, zero and one",
        lambda x, a, b: x in {a, b, 0, 1},
    ),
    ("twice x plus {a} is greater than {b}", lambda x, a, b: 2 * x + a > b),
    (
        "x modulo 5 using Python semantics is greater than {b} modulo 5",
        lambda x, a, b: x % 5 > b % 5,
    ),
]


def panel():
    rng = random.Random(12252026)
    for family, (phrase, check) in enumerate(RULES):
        for variant in range(3):
            a = rng.choice([v for v in range(-9, 10) if v])
            b = rng.randint(10, 19)
            values = rng.sample(range(-20, 21), 4)
            for reverse in [0, 1]:
                sense = "False" if reverse else "True"
                spec = (
                    f"For integer x, return {sense} exactly when "
                    + phrase.format(a=a, b=b)
                    + ". Otherwise return "
                    + ("True" if reverse else "False")
                    + "."
                )
                for item, x in enumerate(values):
                    yield dict(
                        project=family,
                        task=f"{family}-{variant}-{reverse}",
                        variant=variant,
                        reverse=reverse,
                        item=item,
                        call=f"f({x})",
                        spec=spec,
                        gold=int(check(x, a, b)) ^ reverse,
                    )
