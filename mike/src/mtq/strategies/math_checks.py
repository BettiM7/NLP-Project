"""Verify options for explicitly structured university math questions."""

import math
import re
from decimal import Decimal
from fractions import Fraction
from statistics import NormalDist


_NUMBER = r"[+-]?\d{1,12}(?:\.\d{1,12})?"
_ORDER = re.compile(
    r"(?:find|what is) the order of the (?:factor|quotient) group\s*"
    r"\(\s*Z_\{?(\d{1,10})\}?\s*[x×]\s*Z_\{?(\d{1,10})\}?\s*\)\s*/\s*"
    r"\(?\s*<\s*(-?\d{1,10})\s*,\s*(-?\d{1,10})\s*>\s*\)?[?.]?",
    re.IGNORECASE,
)
_PROBABILITY = re.compile(rf"({_NUMBER})%\s+[^.;!?%]{{1,100}}?\s+(over|more than|less than|under)\s+({_NUMBER})\b")
_NORMAL_OPTION = re.compile(rf"(?:μ|mean)\s*=\s*({_NUMBER})\s*,\s*(?:σ|sd|standard deviation)\s*=\s*({_NUMBER})")
_CONVEX_POINTS = re.compile(
    rf"passes through\s*\(\s*({_NUMBER})\s*,\s*({_NUMBER})\s*\)\s+and\s+"
    rf"\(\s*({_NUMBER})\s*,\s*({_NUMBER})\s*\)\s*[.,;]\s*"
    rf"what is the range of (?:all )?(?:possible )?values for f\(\s*({_NUMBER})\s*\)"
    r"\s*\?(?:\s*express your answer in interval notation\.)?$",
    re.IGNORECASE,
)
_OPEN_INTERVAL = re.compile(rf"\(\s*-(?:inf|∞|infinity)\s*,\s*({_NUMBER})\s*\)")
_POINT = rf"\(\s*({_NUMBER})\s*,\s*({_NUMBER})\s*\)"
_LINEAR_MAP = re.compile(
    r"(?:let\s+)?([A-Za-z])\s*:\s*R\^2\s*(?:->|→)\s*R\^2\s+be the linear transformation "
    rf"that maps (?:the point )?{_POINT}\s+to\s+{_POINT}\s+and\s+(?:the point )?{_POINT}\s+to\s+{_POINT}"
    rf"\s*[.,;]\s*then \1 maps (?:the point )?{_POINT}\s+to\s*[?.:]?",
    re.IGNORECASE,
)
_WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
_WEEKDAY = "|".join(_WEEKDAYS)
_BIRTHDAY = re.compile(
    rf"([\w .'-]+?) was born on ({_WEEKDAY})(?:,\s*[A-Za-z]+\s+\d{{1,2}},\s*\d{{4}})?\.\s*"
    r"on what day of the week will ([\w .'-]+?) be (\d{1,12}) days old\?"
    r"(?:\s*\(spell out the entire day of the week\.\))?",
    re.IGNORECASE,
)
_WEEKDAY_OFFSET = re.compile(
    rf"what day of the week is (\d{{1,12}}) days (after|before) ({_WEEKDAY})\?",
    re.IGNORECASE,
)


def _linear_map_option(match, options):
    x1, y1, u1, v1, x2, y2, u2, v2, x, y = map(Fraction, match.groups()[1:])
    determinant = x1 * y2 - x2 * y1
    if not determinant:
        return None
    a = (x * y2 - x2 * y) / determinant
    b = (x1 * y - x * y1) / determinant
    point = (a * u1 + b * u2, a * v1 + b * v2)
    matches = [option["id"] for option in options
               if (parsed := re.fullmatch(_POINT, option["text"].strip().replace("−", "-")))
               and tuple(map(Fraction, parsed.groups())) == point]
    if len(matches) == 1:
        return matches[0], "linear_transformation", [str(coordinate) for coordinate in point]
    return None


def _normal_matches(options, observations):
    (p1, x1), (p2, x2) = sorted(observations, key=lambda pair: pair[1])
    if not 0 < p1 < p2 < 1 or not x1 < x2:
        return None
    z1, z2 = (NormalDist().inv_cdf(p) for p in (p1, p2))
    # Tables often report z to three decimal places. Compare the pair at the
    # displayed option precision using both exact quantiles and that convention.
    answers = {}
    for a, b in ((z1, z2), (round(z1, 3), round(z2, 3))):
        if a == b:
            continue
        sigma = (x2 - x1) / (b - a)
        mean = x1 - a * sigma
        for option in options:
            parsed = _NORMAL_OPTION.fullmatch(option["text"].strip().replace("−", "-"))
            if parsed and all(
                abs(Decimal(str(value)) - Decimal(label)) < Decimal(1).scaleb(Decimal(label).as_tuple().exponent) / 2
                for value, label in zip((mean, sigma), parsed.groups())
            ):
                answers.setdefault(option["id"], {"mean": mean, "standard_deviation": sigma,
                                                   "quantiles": [a, b]})
    if len(answers) == 1:
        option_id, result = next(iter(answers.items()))
        return option_id, "normal_quantiles", result
    return None


def verify_math_option(question):
    """Return a uniquely supported option, method, and computed value, or abstain."""
    text = question["text"]
    if len(text) > 1500:
        return None
    text = " ".join(text.replace("$", "").replace("−", "-").replace(r"\times", "×").split())
    options = question["options"]
    if linear_map := _LINEAR_MAP.fullmatch(text):
        return _linear_map_option(linear_map, options)
    birthday = _BIRTHDAY.fullmatch(text)
    offset = _WEEKDAY_OFFSET.fullmatch(text)
    if birthday or offset:
        if birthday:
            name, day, subject, count = birthday.groups()
            if subject.lower() not in (name.lower(), name.lower().split()[0], "he", "she", "they"):
                return None
            delta = int(count)
        else:
            count, direction, day = offset.groups()
            delta = int(count) * (-1 if direction.lower() == "before" else 1)
        weekday = _WEEKDAYS[(_WEEKDAYS.index(day.lower()) + delta) % 7]
        matches = [option["id"] for option in options if option["text"].strip().lower() == weekday]
        if len(matches) == 1:
            return matches[0], "weekday_arithmetic", weekday.capitalize()
        return None
    group = _ORDER.fullmatch(text)
    if group:
        n, m, a, b = map(int, group.groups())
        if n and m:
            order = n * m // math.lcm(n // math.gcd(n, a), m // math.gcd(m, b))
            matches = [option["id"] for option in options if option["text"].strip() == str(order)]
            if len(matches) == 1:
                return matches[0], "cyclic_quotient_order", order
    if (re.search(r"\bassuming (?:a )?normal distribution\b", text, re.IGNORECASE)
            and re.search(r"\bmean and standard deviation\b", text, re.IGNORECASE)):
        observations = [(float(p) / 100 if tail in ("less than", "under") else 1 - float(p) / 100, float(x))
                        for p, tail, x in _PROBABILITY.findall(text.lower())]
        if len(observations) == 2:
            return _normal_matches(options, observations)
    if re.search(r"\b(?:is|called) strictly convex\b", text, re.IGNORECASE):
        points = _CONVEX_POINTS.search(text)
        if points:
            x1, y1, x2, y2, x = map(Fraction, points.groups())
            if x2 < x1:
                x1, y1, x2, y2 = x2, y2, x1, y1
            if x1 < x < x2:
                # The chord gives a strict upper bound. Adding k(t-x1)(t-x2)
                # to the chord for k > 0 attains every value below it.
                bound = y1 + (y2 - y1) * (x - x1) / (x2 - x1)
                matches = [option["id"] for option in options
                           if (interval := _OPEN_INTERVAL.fullmatch(option["text"].strip().replace("−", "-")))
                           and Fraction(interval[1]) == bound]
                if len(matches) == 1:
                    return matches[0], "strict_convexity", {"lower": "-inf", "upper": str(bound), "open": True}
    return None
