"""Controlled test generator. Two executable specifications for each Boolean label."""

import calendar
import datetime
import itertools
import random
import re
import statistics
from collections import Counter


def contracts():
    rng = random.Random(826097)

    def unique(draw):
        values = []
        while len(values) < 16:
            v = draw()
            if v not in values:
                values.append(v)
        return values

    words = [
        "a",
        "ABC",
        "ab1",
        "12",
        "2.3",
        "_X",
        "a b",
        "abc",
        "123",
        "Aa",
        "x_",
        "9a",
        "B7",
        "Z",
        "0",
        "",
    ]
    yield (
        "text",
        words,
        [
            (
                "the ASCII string is nonempty and all its characters are letters",
                str.isalpha,
                lambda x: re.fullmatch("[a-zA-Z]+", x) is not None,
            ),
            (
                "the ASCII string is nonempty and contains only letters and digits",
                str.isalnum,
                lambda x: re.fullmatch("[a-zA-Z0-9]+", x) is not None,
            ),
            (
                "the string is a valid Python identifier",
                str.isidentifier,
                lambda x: re.fullmatch("[a-zA-Z_][a-zA-Z0-9_]*", x) is not None,
            ),
            (
                "the string contains a digit",
                lambda x: any(c.isdigit() for c in x),
                lambda x: bool(re.search("[0-9]", x)),
            ),
            (
                "the string contains a lowercase ASCII letter",
                lambda x: any(c.islower() for c in x),
                lambda x: x.upper() != x,
            ),
            (
                "converting the string to lowercase leaves it unchanged",
                lambda x: x.lower() == x,
                lambda x: not re.search("[A-Z]", x),
            ),
            (
                "the string equals its reversal, ignoring case",
                lambda x: x.lower() == x[::-1].lower(),
                lambda x: all(a.upper() == b.upper() for a, b in zip(x, reversed(x))),
            ),
            (
                "the first character is a letter, with False for the empty string",
                lambda x: x[:1].isalpha(),
                lambda x: bool(re.match("[a-zA-Z]", x)),
            ),
        ],
    )
    lists = unique(lambda: [rng.randint(-3, 4) for _ in range(rng.randint(1, 5))])
    yield (
        "sequence",
        lists,
        [
            (
                "the list of integers is already sorted in nondecreasing order",
                lambda x: x == sorted(x),
                lambda x: all(i <= j for i, j in itertools.pairwise(x)),
            ),
            (
                "some integer appears at least twice in the list",
                lambda x: len(set(x)) < len(x),
                lambda x: max(Counter(x).values()) > 1,
            ),
            (
                "the mean of the integer list is positive",
                lambda x: statistics.mean(x) > 0,
                lambda x: sum(x) > 0,
            ),
            (
                "the first element is a minimum of the integer list",
                lambda x: min(x) == x[0],
                lambda x: all(v >= x[0] for v in x),
            ),
            (
                "the list contains strictly more positive than negative elements",
                lambda x: sum(i > 0 for i in x) > sum(i < 0 for i in x),
                lambda x: sum((i > 0) - (i < 0) for i in x) > 0,
            ),
            (
                "the last value equals the median of this integer list",
                lambda x: x[-1] == statistics.median(x),
                lambda x: (
                    2 * x[-1] == sorted(x)[len(x) // 2] + sorted(x)[(len(x) - 1) // 2]
                ),
            ),
            (
                "the sum of this list of integers is even",
                lambda x: sum(x) % 2 == 0,
                lambda x: sum(i % 2 for i in x) % 2 == 0,
            ),
            (
                "the integer list contains both an even and an odd number",
                lambda x: len({v % 2 for v in x}) == 2,
                lambda x: any(v % 2 for v in x) and not all(v % 2 for v in x),
            ),
        ],
    )
    pairs = [
        ("cat", "ca"),
        ("bat", "at"),
        ("abba", "ba"),
        ("abc", "cba"),
        ("dog", "dog"),
        ("bird", "ir"),
        ("aba", "aa"),
        ("ab", "bc"),
        ("aa", "aaa"),
        ("xyz", "z"),
        ("hi", "no"),
        ("same", "mesa"),
        ("ac", "ca"),
        ("oak", "b"),
        ("oven", "ov"),
        ("bb", "b"),
    ]
    yield (
        "strings",
        pairs,
        [
            (
                "the first string starts with the second",
                lambda a, b: a.startswith(b),
                lambda a, b: a[: len(b)] == b,
            ),
            (
                "the first string ends with the second",
                lambda a, b: a.endswith(b),
                lambda a, b: a[-len(b) :] == b,
            ),
            (
                "the second string is a contiguous substring of the first",
                lambda a, b: b in a,
                lambda a, b: any(a[i : i + len(b)] == b for i in range(len(a))),
            ),
            (
                "the two strings have exactly the same set of characters, ignoring counts",
                lambda a, b: set(a) == set(b),
                lambda a, b: all(c in b for c in a) and all(c in a for c in b),
            ),
            (
                "no letter occurs in both strings",
                lambda a, b: set(a).isdisjoint(b),
                lambda a, b: all(c not in b for c in a),
            ),
            (
                "the first lowercase ASCII string precedes the second lexicographically",
                lambda a, b: a < b,
                lambda a, b: list(map(ord, a)) < list(map(ord, b)),
            ),
            (
                "the two strings have equal character counts including multiplicity for every letter",
                lambda a, b: Counter(a) == Counter(b),
                lambda a, b: sorted(a) == sorted(b),
            ),
            (
                "concatenating the strings in either order gives the same result",
                lambda a, b: a + b == b + a,
                lambda a, b: a * len(b) == b * len(a),
            ),
        ],
    )
    triples = unique(lambda: tuple(rng.randint(1, 9) for _ in range(3)))
    yield (
        "triple",
        triples,
        [
            (
                "three positive lengths form a nondegenerate triangle",
                lambda a, b, c: a + b > c and a + c > b and b + c > a,
                lambda *x: sum(x) > 2 * max(x),
            ),
            (
                "the middle argument lies between the first and the third, inclusive",
                lambda a, b, c: min(a, c) <= b <= max(a, c),
                lambda a, b, c: (b - a) * (b - c) <= 0,
            ),
            (
                "all three integers are distinct",
                lambda *x: len(set(x)) == 3,
                lambda a, b, c: a != b and a != c and b != c,
            ),
            (
                "the sum of three integers is divisible by three",
                lambda *x: sum(x) % 3 == 0,
                lambda *x: statistics.mean(x) == sum(x) // 3,
            ),
            (
                "the first two integers have the same remainder when divided by the third",
                lambda a, b, c: a % c == b % c,
                lambda a, b, c: (a - b) % c == 0,
            ),
            (
                "the third argument is a maximum of the three integers",
                lambda a, b, c: c >= max(a, b),
                lambda *x: sorted(x)[-1] == x[-1],
            ),
            (
                "the first argument is closest to the second, strictly closer than to the third",
                lambda a, b, c: abs(a - b) < abs(a - c),
                lambda a, b, c: (a - b) ** 2 < (a - c) ** 2,
            ),
            (
                "at least two of the three integers are odd",
                lambda *x: sum(v % 2 for v in x) >= 2,
                lambda *x: sum(1 for v in x if v % 2 == 0) <= 1,
            ),
        ],
    )
    intervals = unique(
        lambda: tuple(
            sorted(rng.sample(range(11), 2)) + sorted(rng.sample(range(11), 2))
        )
    )
    yield (
        "interval",
        intervals,
        [
            (
                "the closed integer intervals [a,b] and [c,d] intersect, for arguments a,b,c,d",
                lambda a, b, c, d: max(a, c) <= min(b, d),
                lambda a, b, c, d: bool(
                    set(range(a, b + 1)).intersection(range(c, d + 1))
                ),
            ),
            (
                "[a,b] contains [c,d] including endpoints, for arguments a,b,c,d",
                lambda a, b, c, d: a <= c and d <= b,
                lambda a, b, c, d: set(range(c, d + 1)) <= set(range(a, b + 1)),
            ),
            (
                "[a,b] is strictly longer than [c,d], for arguments a,b,c,d",
                lambda a, b, c, d: b - a > d - c,
                lambda a, b, c, d: len(range(a, b)) > len(range(c, d)),
            ),
            (
                "the midpoint of [a,b] is left of the midpoint of [c,d], for arguments a,b,c,d",
                lambda a, b, c, d: a + b < c + d,
                lambda a, b, c, d: statistics.mean([a, b]) < statistics.mean([c, d]),
            ),
            (
                "the four endpoints a,b,c,d are all distinct",
                lambda *x: len(set(x)) == 4,
                lambda *x: all(i != j for i, j in itertools.combinations(x, 2)),
            ),
            (
                "exactly one endpoint of [c,d] belongs to [a,b], for arguments a,b,c,d",
                lambda a, b, c, d: (a <= c <= b) != (a <= d <= b),
                lambda a, b, c, d: len({c, d}.intersection(range(a, b + 1))) == 1,
            ),
            (
                "the union of closed integer intervals [a,b] and [c,d] has no missing integers, arguments a,b,c,d",
                lambda a, b, c, d: max(a, c) <= min(b, d) + 1,
                lambda a, b, c, d: (
                    len(set(range(a, b + 1)).union(range(c, d + 1)))
                    == max(b, d) - min(a, c) + 1
                ),
            ),
            (
                "[a,b] and [c,d] overlap in a segment of strictly positive length, arguments a,b,c,d",
                lambda a, b, c, d: a < d and c < b,
                lambda a, b, c, d: (
                    len(set(range(a, b + 1)).intersection(range(c, d + 1))) >= 2
                ),
            ),
        ],
    )
    dates = [
        (y, m, d)
        for y, m, d in [
            (1900, 2, 28),
            (2000, 2, 29),
            (2024, 2, 28),
            (2023, 1, 1),
            (2020, 12, 31),
            (2001, 4, 30),
            (2022, 7, 4),
            (1999, 12, 31),
            (2025, 5, 1),
            (2024, 1, 1),
            (2023, 11, 30),
            (2021, 10, 9),
            (2020, 3, 1),
            (2004, 6, 30),
            (2026, 8, 15),
            (2026, 9, 1),
        ]
    ]
    yield (
        "calendar",
        dates,
        [
            (
                "the Gregorian year of (year, month, day) is a leap year",
                lambda y, m, d: calendar.isleap(y),
                lambda y, m, d: y % 400 == 0 or (y % 4 == 0 and y % 100 != 0),
            ),
            (
                "the date (year, month, day) is the last day of its month",
                lambda y, m, d: d == calendar.monthrange(y, m)[1],
                lambda *x: (datetime.date(*x) + datetime.timedelta(days=1)).day == 1,
            ),
            (
                "the date (year, month, day) falls on a Saturday or Sunday",
                lambda *x: datetime.date(*x).weekday() >= 5,
                lambda *x: datetime.date(*x).toordinal() % 7 in (6, 0),
            ),
            (
                "the month of (year, month, day) has exactly 31 days",
                lambda y, m, d: calendar.monthrange(y, m)[1] == 31,
                lambda y, m, d: m in (1, 3, 5, 7, 8, 10, 12),
            ),
            (
                "the date (year, month, day) is in the first half of the year",
                lambda y, m, d: m <= 6,
                lambda y, m, d: datetime.date(y, m, d) < datetime.date(y, 7, 1),
            ),
            (
                "the date (year, month, day) starts a calendar quarter",
                lambda y, m, d: d == 1 and m % 3 == 1,
                lambda y, m, d: (m, d) in [(1, 1), (4, 1), (7, 1), (10, 1)],
            ),
            (
                "the date (year, month, day) is in an even-numbered month",
                lambda y, m, d: m % 2 == 0,
                lambda y, m, d: m in (2, 4, 6, 8, 10, 12),
            ),
            (
                "the day of the year of (year, month, day) is odd, counting January 1 as 1",
                lambda *x: datetime.date(*x).timetuple().tm_yday % 2 == 1,
                lambda y, m, d: (
                    (d + sum(calendar.monthrange(y, i)[1] for i in range(1, m))) % 2
                    != 0
                ),
            ),
        ],
    )


def controlled():
    rng = random.Random(96817)
    for domain, values, rules in contracts():
        for j, (phrase, rule, check) in enumerate(rules):
            key = f"{domain}-{j}"
            for i, v in enumerate(rng.sample(values, len(values))):
                args = v if isinstance(v, tuple) else (v,)
                gold = rule(*args)
                if type(gold) is not bool or gold != check(*args):
                    raise AssertionError((key, v))
                yield dict(
                    source="controlled",
                    cluster=key,
                    task=f"{key}-{i // 4}",
                    domain=domain,
                    spec="Return True exactly when "
                    + phrase
                    + ". Otherwise return False.",
                    call="f(" + ", ".join(map(repr, args)) + ")",
                    gold=int(gold),
                )
