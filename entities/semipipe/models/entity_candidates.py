import collections
import re
from .catalog import Matcher
from .patterns import CUES, LEX, ROLE, add_entities
from .resources import SCHEMA, TAXONOMY
from .schema import LABELS as LAB

lookup = Matcher(TAXONOMY)


cat = TAXONOMY


axes = [r["axis_id"] for r in cat["paths"]]


BARRIER = re.compile(r"[;\n!?。]|(?<!\d)\.(?:\s|$)|(?:청구항|실시예|비교예)\s*\d")


NEG = re.compile(
    r"무관|아닌|않|제외|금지|대신|아니|없는|이외|없이|각각|적어도\s*(?:하나|한\s*가지)|중\s*어느|또는|적합하지|삭제|포기|취하|양자택일"
)


TECH_NAME = (
    r"(?:고밀도\s*플라즈마|유도\s*결합(?:형)?\s*플라즈마|용량\s*결합(?:형)?\s*플라즈마|비열\s*플라즈마|산소\s*플라즈마|수소\s*플라즈마|원격\s*플라즈마|대기압\s*플라즈마|플라즈마|플라스마|나노\s*임프린트|자기\s*정렬|전기\s*도금|스퍼터(?:링)?|열\s*분해|광\s*경화|마이크로파|이온\s*빔|전자\s*빔|레이저\s*어닐링|감광성\s*수지\s*패터닝|광학\s*리소그래피|포토\s*리소그래피|리소그래피|포토리소그라피|화학\s*기계적\s*연마|금속\s*유기\s*화학\s*기상\s*증착|전기화학적?\s*증착|전기화학적?\s*반응|전기\s*방사|습식\s*에칭|건식\s*에칭|반응성\s*이온\s*에칭|원자층\s*식각|반도체\s*미세공정|잉크젯\s*프린팅|잉크젯\s*인쇄|레이저\s*전사|롤투롤\s*인쇄|전사\s*인쇄|진공\s*증착|화학기상증착|스핀\s*코팅|딥\s*코팅|무전해\s*도금|금속\s*유도\s*결정화|에피택셜\s*성장|(?:식각|에칭|세정|증착|인쇄|패터닝|분석|표면\s*처리|도금|전사|노광|본딩|감지|박막\s*형성|접합|분리|표면\s*개질|박막\s*증착|표면\s*가공)\s*(?:방식|기술|기법|프로세스|방법|법)|"
    + LEX["TECH"]
    + ")"
)


TECHNO = re.compile(TECH_NAME)


TRIG = re.compile(
    r"기반|기초로|바탕으로|기초한|에\s*기초|에\s*의존|을\s*전제로|를\s*전제로|필수적|선행되|필요로"
)


def rare(s, marks):
    # Long claims are split into short scan ranges below; eligibility is checked again on the pair itself.
    possible = [k for k, c in CUES.items() if c.search(s)]
    if not possible:
        return
    extra = set(marks)
    for ax in set(t for k in possible for t in ROLE[k]):
        extra.update(add_entities(s, ax))
    by = collections.defaultdict(list)
    for a in sorted(extra):
        by[a[2]].append(a)
    for k in possible:
        sig = SCHEMA["relations"][LAB.index(k) - 1]
        for H in sig["head"]:
            for h in by.get(H, ()):
                for T in sig["tail"]:
                    for t in by.get(T, ()):
                        if h[1] > t[0] and t[1] > h[0]:
                            continue
                        left_span, r = sorted((h, t))
                        gap = s[left_span[1] : r[0]]
                        if (
                            len(gap) > 76
                            or BARRIER.search(gap)
                            or NEG.search(gap)
                            or s[left_span[0] : left_span[1]] == s[r[0] : r[1]]
                        ):
                            continue
                        local = s[max(0, left_span[0] - 13) : r[1] + 23]
                        if not CUES[k].search(local):
                            continue
                        if k == "SUPPLIED_BY" and not re.search(
                            r"제조|구매|제작|구입|에서\s*공급|공급받|로부터|시판|제품|사\s*제|社\s*제|Aldrich|[Mm]anufactured|[Ss]upplied",
                            local,
                        ):
                            continue
                        if k == "MEASURES" and not re.search(
                            "측정|계측|평가|분석", s[left_span[1] : r[1] + 16]
                        ):
                            continue
                        if k == "DEPENDS_ON" and (
                            not CUES[k].search(gap + s[r[1] : r[1] + 15])
                            or s[left_span[0] : left_span[1]] in s[r[0] : r[1]]
                            or s[r[0] : r[1]] in s[left_span[0] : left_span[1]]
                        ):
                            continue
                        yield k, h, t


def rare_marks(s, primary):
    found = set()
    for k, h, t in rare(s, primary):
        found.add(tuple(h))
        found.add(tuple(t))
    if TRIG.search(s):
        for m in TECHNO.finditer(s):
            found.add((*m.span(), "TECH"))
    return found


def document(doc_id, s, source_type):
    if not isinstance(s, str) or not s.strip():
        raise ValueError("text must be a non-empty string")
    paths = {(a, b, axes[k]): cat["paths"][k] for a, b, k, _ in lookup.find(s)}
    extra = rare_marks(s, list(paths))
    all_marks = sorted(set(paths) | extra)
    ents = []
    for a, b, ax in all_marks:
        meta = paths.get((a, b, ax), {})
        ents.append(
            dict(
                doc_id=doc_id,
                source=source_type,
                entity_id="K" + str(len(ents) + 1),
                ev_id="E1",
                axis_id=ax,
                path_id=meta.get("path_id"),
                name=meta.get("name", s[a:b]),
                surface=s[a:b],
                start_char=a,
                end_char=b,
                origin="dictionary" if meta else "context_term",
            )
        )
    return dict(
        document=[dict(doc_id=doc_id)],
        evidence=[dict(ev_id="E1", quote=s)],
        entity=ents,
        keyword_classification=ents,
    )
