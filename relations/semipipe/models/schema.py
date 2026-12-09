import re
from collections import defaultdict

from .resources import SCHEMA, TAXONOMY

AXES = [a["axis_id"] for a in TAXONOMY["axes"]]
LABELS = ["NO_RELATION"] + [r["predicate_id"] for r in SCHEMA["relations"]]
SIG = {r["predicate_id"]: (r["head"], r["tail"]) for r in SCHEMA["relations"]}
PERMITTED = defaultdict(list)
for predicate, (heads, tails) in SIG.items():
    for head in heads:
        for tail in tails:
            PERMITTED[head, tail].append(predicate)


def types(a, b):
    return PERMITTED.get((a, b), ())


def compact(s):
    return "".join(s.split()).lower()


def sent_break(g):
    return len(re.findall(r"(?:[!?。]+|(?<!\d)\.(?=\s|$)|\n+)", g))


def bounds(h, t):
    return min(h[0], t[0]), max(h[1], t[1])


def between(s, h, t):
    return s[min(h[1], t[1]) : max(h[0], t[0])]


def possible(h, t, s, limit=260):
    if not types(h[2], t[2]) or not (h[1] <= t[0] or t[1] <= h[0]):
        return False
    gap = between(s, h, t)
    return len(gap) <= limit and sent_break(gap) <= 2


def cut(s, h, t, pad=55):
    i, j = bounds(h, t)
    left = max(0, i - pad)
    right = min(len(s), j + pad)

    def local(z):
        return [z[0] - left, z[1] - left, z[2]]

    return s[left:right], local(h), local(t), left
