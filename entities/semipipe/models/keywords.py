import re

import torch

from .catalog import Matcher, choose, norm
from .keyword_model import AX, PATHS, Context, Tagger, W, infer, make_chars
from .resources import CONFIG, TAXONOMY, load_weights


def whole_english_span(text, start, end, path_index, matcher):
    """Recover a partial word only when its complete form matches the proposed catalog concept."""

    def lower_letter(char):
        return char.isascii() and char.islower()

    def letter(char):
        return char.isascii() and char.isalpha()

    left, right = start, end
    if start > 0 and letter(text[start - 1]) and lower_letter(text[start]):
        while left > 0 and letter(text[left - 1]):
            left -= 1
    if end < len(text) and letter(text[end - 1]) and lower_letter(text[end]):
        while right < len(text) and letter(text[right]):
            right += 1
    if (left, right) == (start, end):
        return start, end
    word = text[left:right]
    forms = [word]
    if word.endswith("s"):
        forms.append(word[:-1])
    if word.endswith("es"):
        forms.append(word[:-2])
    if word.endswith("ies"):
        forms.append(word[:-3] + "y")
    for form in forms:
        for alias, case_sensitive, paths in matcher.byword.get(norm(form), ()):
            if path_index in paths and (not case_sensitive or form == alias):
                return left, right
    return None


def windows(s):
    start = 0
    while True:
        yield start, s[start : start + W]
        if start + W >= len(s):
            break
        start += 128


def net_spans(texts, enc, nets, bias):
    chunks = [(i, a, s) for i, t in enumerate(texts) for a, s in windows(t)]
    out = [{} for t in texts]
    for st in range(0, len(chunks), 96):
        pieces = chunks[st : st + 96]
        snips = [s for i, a, s in pieces]
        c = torch.as_tensor(make_chars(snips), device=enc.device)
        pred = infer(nets, enc.compute(snips), c, True, bias)
        for (i, off, s), ps in zip(pieces, pred):
            for a, b, ax, k, prob, p in ps:
                if (off and a == 0) or (off + b < len(texts[i]) and b == W):
                    continue
                key = (a + off, b + off)
                # Central windows dominate boundary views of the same occurrence.
                central = min(
                    a if off else 48, len(s) - b if off + len(s) < len(texts[i]) else 48
                )
                item = (central, prob, p, ax, k)
                if key not in out[i] or item > out[i][key]:
                    out[i][key] = item
    return [
        [(a, b, ax, k, prob, p) for (a, b), (_, prob, p, ax, k) in sorted(r.items())]
        for r in out
    ]


def nested(text, a, b, k, match):
    ax = PATHS[k]["axis_id"]
    allowed = {
        "EQUIP": {"PROCESS", "TECH"},
        "EFFECT": {"KPI", "PROCESS", "DEFECT"},
        "PART": {"PROCESS", "TECH"},
        "ACTION": {"PART", "PROCESS", "PARAM"},
        "CAUSE": {"PARAM", "PART", "DEFECT"},
        "METHOD": {"EQUIP"},
    }
    if ax not in allowed:
        return []
    opts = []
    for i in range(a, b):
        for j in range(b, i + 1, -1):
            if (i == a and j == b) or text[i].isspace() or text[j - 1].isspace():
                continue
            key = norm(text[i:j])
            if key not in match.byword:
                continue
            ids = [
                c
                for c in match.allowed(text, i, j, key)
                if PATHS[c]["axis_id"] in allowed[ax]
            ]
            if ids:
                opts.append((i, j, choose(text, i, j, ids, PATHS), ids))
                break
    chosen = []
    for x in sorted(opts, key=lambda z: (z[0] - z[1], z[0])):
        if not any(x[0] < t[1] and x[1] > t[0] for t in chosen):
            chosen.append(x)
    return chosen


def resolve(s, preds, match, include_nested=True):
    byspan = {(a, b): (ax, k, p, q) for a, b, ax, k, p, q in preds}
    main = list(match.find(s))
    expanded = []
    rows = []
    occupied = bytearray(len(s))
    for a, b, k, ids in main:
        occupied[a:b] = b"1" * (b - a)
        expanded.append((a, b, k, ids, None))
        if include_nested:
            expanded.extend([(*v, (a, b)) for v in nested(s, a, b, k, match)])
    for a, b, k, ids, parent in expanded:
        ix = byspan.get((a, b))
        agrees = bool(ix and k == ix[1] and AX[k] == ix[0])
        how = (
            "nested"
            if parent
            else "model+catalog"
            if agrees
            else "catalog_context"
            if len(ids) > 1
            else "catalog_only"
        )
        rows.append(
            dict(
                start=a,
                end=b,
                idx=k,
                axis=int(AX[k]),
                other=[v for v in ids if v != k],
                parent=parent,
                source=how,
                span_score=round(ix[2], 5) if ix else None,
                path_score=round(ix[3], 5) if agrees else None,
            )
        )
    for a, b, ax, k, p, q in sorted(preds, key=lambda z: -(z[4] * z[5])):
        whole = whole_english_span(s, a, b, k, match)
        if whole is None:
            continue
        corrected = whole != (a, b)
        a, b = whole
        raw = s[a:b]
        if isinstance(match, Matcher) and match.blocked(s, a, norm(raw)):
            continue
        if (
            any(occupied[a:b])
            or p < 0.60
            or b - a < 2
            or raw != raw.strip()
            or not any(c.isalpha() for c in raw)
        ):
            continue
        if re.search(r"[|;\n。!?]|,(?!\d)", raw) or len(raw) > 56:
            continue
        solid = ax == AX[k] and q >= 0.75 and p >= 0.72
        rows.append(
            dict(
                start=a,
                end=b,
                idx=k if solid else None,
                axis=ax,
                other=[k] if ax == AX[k] and not solid else [],
                parent=None,
                source=("model+catalog_boundary" if corrected else "model_proposal")
                if solid
                else "review_unlinked",
                span_score=round(p, 5),
                path_score=round(q, 5) if ax == AX[k] else None,
            )
        )
        occupied[a:b] = b"1" * (b - a)
    return sorted(rows, key=lambda x: (x["start"], -x["end"], x["source"]))


class Classifier:
    def __init__(self, device, weights_file=None):
        self.device = device
        settings = CONFIG["keywords"]
        weights = load_weights("keywords", weights_file)
        self.nets = []
        for state in weights["folds"]:
            tagger = Tagger(settings["width"], 0)
            tagger.load_state_dict(state)
            self.nets.append(tagger.to(device).eval())
        self.context = Context(device)
        self.context.encoder.layers[-1].load_state_dict(weights["encoder_tail"])
        self.matcher = Matcher(TAXONOMY)
        self.bias = settings["bias"]

    def predict(self, texts, include_nested=True):
        if not texts:
            return []
        if not all(isinstance(s, str) and s.strip() for s in texts):
            raise ValueError("Nonempty text is required")
        pp = net_spans(texts, self.context, self.nets, self.bias)
        return [resolve(s, z, self.matcher, include_nested) for s, z in zip(texts, pp)]
