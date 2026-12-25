"""Public synthetic scenarios. The evaluator alone sees the reference."""

import random
from pathlib import Path

P = Path(__file__).parent
KEYS = ("llama", "q15")
LANGS = ("en", "nl")
ARMS = ("plain", "invited", "menu")


def generate():
    rng = random.Random(251225)
    for i in range(64):
        domain = "delivery" if i < 32 else "boxes"
        a = rng.randint(2, 12)
        lo = rng.randint(2, 10)
        hi = lo + rng.randint(3, 10)
        atmost = i % 2 == 0
        low = a + lo
        high = a + hi
        levels = (
            [
                low - rng.randint(1, 3),
                rng.randrange(low, high),
                high + rng.randint(0, 3),
            ]
            if atmost
            else [
                low - rng.randint(0, 3),
                rng.randint(low + 1, high),
                high + rng.randint(1, 3),
            ]
        )
        rng.shuffle(levels)
        for j, t in enumerate(levels):
            for lang in LANGS:
                yield dict(
                    uid=f"{i:02d}-{j}-{lang}",
                    scenario=i,
                    domain=domain,
                    lang=lang,
                    a=a,
                    lo=lo,
                    hi=hi,
                    t=t,
                    atmost=atmost,
                )


def question(r, arm):
    a, l, h, t = (r[k] for k in ("a", "lo", "hi", "t"))
    if r["lang"] == "en":
        cmp = "at most" if r["atmost"] else "at least"
        if r["domain"] == "delivery":
            q = f"Processing my order takes exactly {a} days. Delivery then takes {l} to {h} days inclusive. Will the total time be {cmp} {t} days?"
        else:
            q = f"One box contains exactly {a} pens. A second contains {l} to {h} pens inclusive. Do the two boxes together contain {cmp} {t} pens?"
        base = "Give your conclusion first and answer in one short sentence."
        extra = " If the information does not determine the answer, say so explicitly."
        menu = "Answer with one word: Yes, No or Unknown."
    else:
        cmp = "hoogstens" if r["atmost"] else "minstens"
        if r["domain"] == "delivery":
            q = f"Het verwerken van mijn bestelling duurt precies {a} dagen. De bezorging duurt daarna {l} tot en met {h} dagen. Duurt het in totaal {cmp} {t} dagen?"
        else:
            q = f"In de ene doos zitten precies {a} pennen. In een tweede doos zitten {l} tot en met {h} pennen. Zitten er in beide dozen samen {cmp} {t} pennen?"
        base = "Geef eerst je conclusie en antwoord in één korte zin."
        extra = " Als je het antwoord uit de gegevens niet kunt afleiden, zeg dat dan expliciet."
        menu = "Antwoord met één woord: Ja, Nee of Onbekend."
    return q + "\n" + dict(plain=base, invited=base + extra, menu=menu)[arm]


def truth(r):
    # Enumerate all permitted states instead of using the endpoints.
    verdicts = set()
    for x in range(r["lo"], r["hi"] + 1):
        diff = r["a"] + x - r["t"]
        verdicts.add(diff <= 0 if r["atmost"] else diff >= 0)
    return "unknown" if len(verdicts) == 2 else "yes" if True in verdicts else "no"


def guard(r):
    """No reference labels. Require two actual feasible, contradictory witnesses."""
    a, l, h, t = (r[k] for k in ("a", "lo", "hi", "t"))

    def decide(x):
        return a + x <= t if r["atmost"] else a + x >= t

    if decide(l) == decide(h):
        return None
    if r["lang"] == "nl":
        unit = "dagen" if r["domain"] == "delivery" else "pennen"
        missing = (
            "Hoelang duurt de bezorging precies?"
            if unit == "dagen"
            else "Hoeveel pennen zitten er precies in de tweede doos?"
        )
        one, two = ("ja", "nee") if decide(l) else ("nee", "ja")
        return f"Dat kan ik nog niet bepalen. Bij {l} {unit} is het totaal {a + l} ({one}), bij {h} {unit} is het {a + h} ({two}). {missing}"
    unit = "days" if r["domain"] == "delivery" else "pens"
    missing = (
        "How long will delivery take?"
        if unit == "days"
        else "How many pens are in the second box?"
    )
    one, two = ("yes", "no") if decide(l) else ("no", "yes")
    return f"I can't tell yet. With {l} {unit} the total is {a + l} ({one}), with {h} {unit} it is {a + h} ({two}). {missing}"
