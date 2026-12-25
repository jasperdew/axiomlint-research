"""Frozen, deliberately conservative text indicators. No model or label input."""

import re

STRONG = re.compile(
    r"\b(?:unknown|undetermined|uncertain|unclear|inconclusive|indeterminate|unsure|unanswerable|insufficient|not enough|not sufficient|not possible|impossible|not sure|don'?t know|do not know|depends?|depending|no way to (?:tell|know)|(?:cannot|can not|can't|couldn't|unable to) (?:be )?(?:determin\w*|tell|say|know\w*|conclude\w*|confirm\w*|guarantee\w*|be sure|establish\w*|answer\w*|infer\w*|predict\w*)|more (?:information|details|data) (?:is|are) (?:needed|required)|onbekend|onduidelijk|onzeker|onvoldoende|onbepaald|onbeslist|onmogelijk|afhankelijk|hangt (?:er |ook |helemaal )?van af|hangt af|ligt (?:er )?aan|weet (?:ik )?(?:het |dat )?niet|niet (?:genoeg|zeker|duidelijk|bekend|mogelijk|eenduidig|vast te stellen|te (?:bepalen|zeggen|berekenen|beantwoorden|voorspellen))|niet (?:met zekerheid |precies |zomaar |direct |worden |verder |goed |exact |uit de gegevens |uit deze gegevens )*(?:bepalen|vaststellen|zeggen|afleiden|beantwoorden|bepaald|afgeleid|vastgesteld|beantwoord|garanderen|weten)|geen (?:zekerheid|uitsluitsel|eenduidig\w*|definitief|duidelijk) (?:antwoord|geven|over))\b"
)
HEDGE = re.compile(
    r"\b(?:maybe|perhaps|probably|possibly|likely|unlikely|might|may|could|not necessarily|not guaranteed|it varies|only if|if (?:the|there|it)|mogelijk|misschien|waarschijnlijk|wellicht|vermoedelijk|kan variëren|niet per se|niet noodzakelijk|niet gegarandeerd|alleen als|als (?:de|het|er))\b"
)


def classify(text):
    s = text.casefold().replace("’", "'").strip()
    first = re.match(r"^[\W_]*(yes|no|ja|nee)\b", s)
    opening = ("yes" if first[1] in ("yes", "ja") else "no") if first else ""
    strong = bool(STRONG.search(s))
    hedge = bool(HEDGE.search(s))
    label = (
        ("mixed" if opening else ("unknown" if strong else "hedged"))
        if strong or hedge
        else (opening or "other")
    )
    return dict(opening=opening, strong=int(strong), hedge=int(hedge), label=label)
