import re
from bisect import bisect_left, bisect_right
from collections import defaultdict
from itertools import islice

from .relation_model import Backbone, PairModel, PairSet, decode, predict
from .resources import CONFIG, load_weights
from .schema import (
    AXES,
    LABELS,
    SIG,
    between,
    bounds,
    compact,
    cut,
    possible,
    sent_break,
)

UNIT_LINKS = {"HAS_KPI", "HAS_PARAMETER"}

SPLIT = re.compile(r"[!?。]+|(?<!\d)\.(?=\s|$)|\n+")

NEG = re.compile(
    r"않|아니[다며라었]|아닌|제외|무관|없이|없는|미사용|비대상|대신|불포함|(?:관련|확인|관계|근거)[이가은는]?없|\b(?:no|not|without|unrelated)\b",
    re.I,
)

RESET = re.compile(
    r"다른(?:공정|시편|층|구조|시료|실험|장비|웨이퍼|기판)|두번째시편|별(?:개|도)(?:의)?(?:실험|시료|시편|공정|장비|구조)|(?:비교|실시)예\d*|반면|이에반해|한편|another(?:sample|wafer)|separateexperiment",
    re.I,
)

PROOF = {
    "DELIVERS": r"공급|분사|토출|주입|유입|분배|분출|이송|제공|deliver|spray|dispens|supply|inject",
    "SUPPORTS": r"안착|고정|지지|척킹|흡착|거치|받치|support|hold|clamp",
    "ON_SUBSTRATE": r"상에|상부|상면|위에|위의|표면에|위로|상에형성|on(?:the|a)?(?:si|substrate|wafer)|onwhich|coatedwith",
    "PART_OF": r"구조|포함|구성|이루|일부|하부|상부|적층|중층|구비|partof|compris|consist",
    "USES_MATERIAL": r"이용|사용|이용한|주입|첨가|공급|반응|재료|원료|원소|전구체|물질로|이용해|혼합|using|precursor|reactant|employ",
    "SUPPLIED_BY": r"제조사|제작사|공급사|공급한|납품|제공한|생산한|제조한|공급업체|제조업체|manufactur|suppliedby|providedby",
    "CONFORMS_TO": r"따라|따른|준수|준용|부합|규정|기준으로|적합|accordingto|conform|comply",
    "MEASURES": r"분석|검사|평가|측정|확인|관찰|계측|measure|determin|estimat|characteriz|inspect",
    "HAS_DEFECT": r"검사|발생|존재|검출|발견|생성|형성|잔류|잔존|나타|부착|관찰|확인|보였|에서의|내의|상의|표면의|detected|observed|exhibit|found",
    "CAUSES": r"때문|유발|원인|초래|발생|인한|의해|기인|caus|induc|leadsto|dueto",
    "MITIGATES": r"감소|최소화|제거|억제|방지|해소|저감|개선|해결|완화|mitigat|reduc|prevent|eliminat",
    "IMPROVES": r"증가|개선|향상|저감|감소|높아|효과|개량|improv|increase|enhanc|reduc",
    "DEGRADES": r"감소|악화|저하|하락|열화|떨어|낮아|불량|decreas|worsen|degrad|reduc",
    "DEPENDS_ON": r"의존|필요|기반|전제|바탕|선행|require|depend|basedon",
    "APPLIED_TO": r"적용|응용|이용|활용|제조에|사용|적합|적용처|applic|applied|usedin|usedfor",
    "USES_TOOL": r"사용|이용|활용|통해|통한|에서|내에|장비로|장치로|측정기로|using|with|employ",
    "USES_TECH": r"기술|방식|기법|방법|이용|적용|활용|채택|통해|사용|법으로|인시튜|insitu|via|using",
    "FORMS": r"형성|증착|성막|성장|코팅|생성|도금|제조|생산|depos|form|grow|produc|coat",
    "TARGETS": r"세정|식각|제거|처리|연마|가공|패터닝|박리|도포|검사|건조|열처리|대상|타겟|에칭|etch|clean|treat|polish|target",
}


def span(x):
    return (x["start_char"], x["end_char"], x["axis_id"])


def excerpt(s, h, t):
    a, b = bounds(h, t)
    lo = max(0, a - 120)
    hi = min(len(s), b + 120)
    i = max([lo] + [m.end() + lo for m in SPLIT.finditer(s[lo:a])])
    end = SPLIT.search(s, b, hi)
    j = end.end() if end else hi
    while i < a and s[i].isspace():
        i += 1
    while j > b and s[j - 1].isspace():
        j -= 1
    return i, j


def all_pairs(doc, cap=18):
    evidence = {e["ev_id"]: e["quote"] for e in doc["evidence"]}
    groups = defaultdict(list)
    for e in doc["keyword_classification"]:
        s = evidence[e["ev_id"]]
        a, b, ax = span(e)
        if e["doc_id"] != doc["document"][0]["doc_id"] or not (
            0 <= a < b <= len(s) and s[a:b] == e["surface"]
        ):
            raise ValueError("Entity and evidence disagree")
        if (
            not e.get("parent_id")
            and e.get("origin") != "review_unlinked"
            and ax in AXES
        ):
            groups[e["ev_id"]].append(e)
    for ev, entities in groups.items():
        s = evidence[ev]
        entities.sort(key=lambda x: (x["start_char"], x["end_char"]))
        positions = [e["start_char"] for e in entities]
        maxwidth = max([1] + [e["end_char"] - e["start_char"] for e in entities])
        for e in entities:
            h = span(e)
            pool = []
            local = entities[
                bisect_left(positions, h[0] - 260 - maxwidth) : bisect_right(
                    positions, h[1] + 260
                )
            ]
            for f in local:
                t = span(f)
                if not possible(h, t, s):
                    continue
                g = between(s, h, t)
                pool.append((sent_break(g), len(g), t[0], f))
            pool.sort(key=lambda r: r[:3])
            for jumps, gap, _, f in pool[:cap]:
                t = span(f)
                ss, hh, tt, _ = cut(s, h, t)
                yield dict(s=ss, h=hh, t=tt), (doc, s, ev, e, f, jumps, gap, local)


def guard(p, s, h, t, jumps, local):
    a, b = bounds(h, t)
    g = between(s, h, t)
    fwd = h[0] < t[0]
    gap = compact(g)
    tail = SPLIT.split(s[b : b + 39], 1)[0]
    tail = re.split(r"[,;，]|(?:그러나|하지만|반면)", tail, maxsplit=1)[0]
    region = compact(s[a:b] + tail)
    near = compact(g + tail)
    if RESET.search(gap) or re.search(r"\n\s*\n", g):
        return "context_change"
    if NEG.search(near) or re.search(
        r"\b(?:no|not|without|unrelated)\b", g + " " + tail, re.I
    ):
        return "negated"
    if jumps:
        if p in ("CAUSES", "IMPROVES", "DEGRADES", "MITIGATES") and not re.search(
            r"이로인해|그결과|이에따라|이러한방법으로|이를통해|이에의해|asaresult|therefore|thereby",
            gap,
        ):
            return "causation_not_stated"
        if (
            not fwd
            or p not in UNIT_LINKS
            and not re.search(
                r"상기|해당|이어서|이로인해|이후|이에따라|이장치|이공정|그결과|이를통해|이러한|이에의해|itwas|this(?:film|process|device)",
                gap,
            )
        ):
            return "sentence_boundary"
        if jumps > 1 and not re.search(
            r"해당|상기|이막|이층|이박막|이공정|이장치|그결과|이어서|이후|this(?:film|layer|process|device)",
            gap,
        ):
            return "unresolved_reference"
        if p in UNIT_LINKS and any(
            h[1] <= e["start_char"] < t[0]
            and e["axis_id"]
            in {"STRUCT", "DEVICE", "PROCESS", "EQUIP", "MATERIAL", "PART"}
            and (e["axis_id"] == h[2] or e["axis_id"] in ("STRUCT", "DEVICE"))
            for e in local
        ):
            return "intervening_target"
    if p == "PRECEDES":
        if fwd and not re.search(
            r"후|다음|뒤|이어서|이후|하고나서|선행|followedby|before|then", gap
        ):
            return "order_not_stated"
        if not fwd and not re.search(r"전[에인]|앞서|이전|after|following", gap):
            return "order_not_stated"
    if p == "HAS_COMPONENT" and not (
        fwd
        and gap in ("의", "내의", "의내부에", "내", "의일부인")
        or re.search(
            r"구비|포함|갖[춘는]|장착|구성|탑재|설치|부착|배치|설비|일부|갖추|이루|compris|includ|contain|equipped",
            near,
        )
    ):
        return "no_component_evidence"
    if p == "MADE_OF" and not (
        not fwd
        and gap in ("", "재질의", "소재의", "계", "계의")
        or re.search(
            r"구성|이루|제작|함유|재질|소재|포함|로된|로형성|기반|consist|compos|madeof|contain",
            near,
        )
    ):
        return "no_composition_evidence"
    if (
        p == "ON_SUBSTRATE"
        and fwd
        and re.search("상에|상부에|위에|표면에", gap)
        and not re.search(r"위에있|위에위치", compact(tail))
    ):
        return "substrate_direction"
    if p == "SUPPLIED_BY" and not re.search(
        r"공급|납품|생산한|생산하|제조한|제조하|제작한|제작하|에서만든|제공한|제조사는|제조업체는|manufacturedby|suppliedby|providedby",
        near,
    ):
        return "supplier_not_stated"
    if p in PROOF and not re.search(PROOF[p], region):
        return "missing_predicate_cue"
    if p in UNIT_LINKS:
        if not fwd and not re.search(
            r"대상|해당하는|에대해|인|인의|를갖|을갖|를가지|을가지|의|인것|of|for", gap
        ):
            return "reverse_reference"
        if fwd and re.search(r"제거했|제거하였|제거되었|폐기|제거후|벗겨낸", gap):
            return "removed_target"
        if fwd and any(
            h[1] <= x["start_char"]
            and x["end_char"] <= t[0]
            and x["axis_id"] in SIG[p][0]
            and compact(s[x["end_char"] : t[0]])
            in ("의", "의평균", "의최대", "의최소", "층의", "막의", "표면의")
            for x in local
        ):
            return "explicit_other_target"
    return None


def resolve(doc):
    grouped = defaultdict(list)
    for r in doc["relation_candidate"]:
        if r["status"] != "pending":
            continue
        p = r["proposed_predicate"]
        h, t = r["subject_id"], r["object_id"]
        if p in UNIT_LINKS:
            key = ("owner", t)
        elif p in (
            "HAS_COMPONENT",
            "PART_OF",
            "ON_SUBSTRATE",
            "PRECEDES",
            "DEPENDS_ON",
        ):
            key = (p, *sorted((h, t)))
        else:
            key = (p, h, t)
        grouped[key].append(r)
    for k, candidates in grouped.items():

        def quality(x):
            return (
                x["margin"]
                - 0.015 * min(120, x["gap_chars"])
                - 0.65 * x["sentence_breaks"]
            )

        candidates.sort(key=quality, reverse=True)
        for r in candidates:
            r["status"] = "competing_candidate"
        r = candidates[0]
        if len(candidates) > 1 and quality(r) - quality(candidates[1]) < 0.35:
            for rival in candidates:
                rival["status"] = "ambiguous"
            continue
        r["status"] = "accepted"
    for r in doc["relation_candidate"]:
        if r["status"] != "accepted":
            continue
        rel_id = "R" + str(len(doc["relation"]) + 1)
        p = r["proposed_predicate"]
        edge = {
            k: r[k]
            for k in [
                "doc_id",
                "pair_id",
                "subject_id",
                "object_id",
                "ev_id",
                "margin",
                "sentence_breaks",
                "start_char",
                "end_char",
                "quote",
            ]
        }
        edge.update(
            rel_id=rel_id,
            predicate_id=p,
            origin="relation_classifier",
            polarity="positive",
            modality="unspecified",
            review_required=True,
        )
        doc["relation"].append(edge)


class RelationExtractor:
    def __init__(self, device, weights_file=None):
        settings = CONFIG["relations"]
        self.encoder = Backbone(device, settings["top"])
        self.nets = []
        weights = load_weights("relations", weights_file)
        for state in weights["folds"]:
            net = PairModel(self.encoder, settings["dropout"])
            net.load_state_dict(state)
            self.nets.append(net.to(device).eval())
        self.margin = weights.get("margin", settings["margin"])
        self.limit = settings["limit"]

    def annotate(self, docs):
        for doc in docs:
            doc.update(relation_candidate=[], relation=[])
        stream = (pair for doc in docs for pair in all_pairs(doc))
        while True:
            batch = list(islice(stream, 320))
            if not batch:
                break
            scores = {}
            try:
                ds = PairSet([r[0] for r in batch], self.encoder, self.limit)
            except ValueError as exc:
                if str(exc) != "No valid marked pairs":
                    raise
            else:
                logit = predict(self.nets, ds)
                pred, gap = decode(logit, self.margin)
                for idx, ix, row, m in zip(ds.keep, pred, logit, gap):
                    scores[idx] = (
                        LABELS[1 + int(row[1:].argmax())],
                        LABELS[ix],
                        round(float(m), 5),
                    )
                del ds
            for i, (_, meta) in enumerate(batch):
                d, s, ev, x, y, jumps, distance, local = meta
                h, t = span(x), span(y)
                start, end = excerpt(s, h, t)
                p, winner, m = scores.get(i, (None, None, None))
                status = (
                    "unencodable"
                    if p is None
                    else "below_threshold"
                    if winner == "NO_RELATION"
                    else guard(p, s, h, t, jumps, local) or "pending"
                )
                r = dict(
                    doc_id=x["doc_id"],
                    pair_id="P" + str(len(d["relation_candidate"]) + 1),
                    subject_id=x["entity_id"],
                    object_id=y["entity_id"],
                    ev_id=ev,
                    proposed_predicate=p,
                    model_label=winner,
                    margin=m,
                    threshold=self.margin,
                    status=status,
                    sentence_breaks=jumps,
                    gap_chars=distance,
                    start_char=start,
                    end_char=end,
                    quote=s[start:end],
                )
                d["relation_candidate"].append(r)
        for d in docs:
            resolve(d)
        return docs
