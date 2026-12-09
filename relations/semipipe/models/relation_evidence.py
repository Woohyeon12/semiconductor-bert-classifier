import re
from .patterns import CUES
from .relations import resolve


def compact(s):
    return "".join(s.lower().split())


BARRIER = re.compile(r"[;\n!?。]|(?<!\d)\.(?:\s|$)|(?:청구항|실시예|비교예)\s*\d")


def reject_boundary(s, h, t, k):
    for a, b, ax in (h, t):
        raw = s[a:b]
        w = compact(raw)
        if not w or w.isnumeric() or not 0 <= a < b <= len(s):
            return "invalid_span"
        if len(w) == 2 and any(v.isspace() for v in raw) and re.search("[가-힣]", w):
            return "broken_compound"
        if s[a - 1 : a] in ("비", "무") and w in (
            "전도층",
            "전도막",
            "도전막",
            "반사막",
            "반사층",
            "전도성막",
        ):
            return "negative_prefix"
        if w == "불순물" and re.search(
            "주입|도핑|n형|p형|도펀트|불순물영역", compact(s)
        ):
            return "dopant"
        if w.startswith("유량") and s[a - 1 : a] == "함":
            return "word_boundary"
        if w.startswith("도금") and s[a - 1 : a] in ("강", "온", "농"):
            return "word_boundary"
        if w in {
            "구리",
            "인산",
            "황산",
            "실리콘",
            "기포",
            "기판",
            "박막",
            "전극",
            "반도체",
            "유리",
            "배선",
            "금속",
            "패턴",
            "식각",
            "증착",
            "박리",
            "도금",
            "습식식각",
            "건식식각",
            "세정",
            "산화",
            "기체",
            "전압",
            "가스",
            "이온",
            "세정액",
        }:
            if re.match(
                "(?:시키지|되지않|제조용|방지용|제거용|용액제조|공급수단|보호용|수단|발생기|보관함|발생장치|보관장치|보관용)",
                compact(s[b : b + 9]),
            ):
                return "suffix"
        if ax in ("PROCESS", "TECH") and re.match(
            r"^(?:액|제(?:의|를|로|인|에|가|$)|장비|용(?:액|의|장비|장치|조성물|필름|레지스트|타깃|타겟)|장치용|원료|방지|가스|억제제|재료|마스크|선택비|속도|챔버|타[깃겟])",
            compact(s[b : b + 12]),
        ):
            return "modifier_not_process"
        if ax == "STRUCT" and re.match(
            "^(?:지지대|이송부|처리장치|제조용|지지부|지지체|공급부)",
            compact(s[b : b + 9]),
        ):
            return "modifier_not_struct"
    if h[2] == t[2] and compact(s[h[0] : h[1]]) == compact(s[t[0] : t[1]]):
        return "same_term"
    if k == "HAS_KPI" and re.search(
        "대비|보다|대한|비하여|비교|비해", compact(s[min(h[1], t[1]) : max(h[0], t[0])])
    ):
        return "comparison_owner"
    if k == "MADE_OF" and re.search(
        "어느하나|적어도하나|또는|선택된|하나이상|중에서|혼합물중", compact(s)
    ):
        return "alternative"
    if k == "USES_TOOL" and re.search(
        r"장비를\s*(?:세정|식각|연마|제거)|장치를\s*(?:세정|식각|제거)", s
    ):
        return "possible_target"


def teachgate(row):
    n, g, s, h, t, k, kind, *_ = row
    a, b = sorted((h, t))
    fw = h[0] < t[0]
    gap = compact(s[a[1] : b[0]])
    tail = compact(s[b[1] : b[1] + 18])
    short = gap + tail
    area = compact(s[max(0, a[0] - 13) : b[1] + 20])
    x = compact(s[h[0] : h[1]])
    y = compact(s[t[0] : t[1]])
    if reject_boundary(s, h, t, k):
        return False
    if "상관없이" in area or re.search(
        "하지않|제외한|또는|어느하나|이아닌|가아닌|대신에|없는경우|무관한|아니한", short
    ):
        return False
    if k == "DEPENDS_ON":
        if (
            x in y
            or y in x
            or re.search(
                r"[,;()（）]|및|내지|뿐만|무관|없이|불필요|제외|용도|회로|기판을", gap
            )
        ):
            return False
        if "또는" in area or re.search(
            "장비|상태|공정에필수적인|정보|용공정|화학반응을|위한|가스|센서|밀도|기판|파워|전력|신호|시간|플럭스|조건|농도|두께|압력|선택비",
            gap + tail[:3],
        ):
            return False
        if not fw:
            return (
                bool(
                    re.match(
                        r"^[-·]?(?:공정|기술|방법|프로세스|방식|법|처리)?(?:에|을|를|의|-)?(?:기반|기초|바탕|전제)",
                        gap,
                    )
                )
                and len(gap) <= 18
            )
        return len(gap) < 25 and bool(
            re.match(
                r"(?:공정|기술|법|프로세스)?(?:에의존|를필요로|을필요로|을기반|를기반|가필수|이필수|을전제|를전제|에기초)",
                tail,
            )
        )
    if k == "SUPPLIED_BY":
        return (
            bool(
                re.search(
                    "제조|로부터입수|제공|구입|구매|제작|제조원|사제|社제|시판|공급받|만든|생산한|사제품",
                    area,
                )
            )
            and len(gap) < 34
            and not re.search("예를들|예컨대|입수가능|다른|중에서|임의의", area)
            and y
            not in {
                "상사",
                "회사",
                "공급사",
                "제조사",
                "장비제조사",
                "주식회사",
                "제조회사",
                "제조업체",
            }
        )
    if k == "CONFORMS_TO":
        return bool(
            re.search(
                r"의거|규정|준하여|준거|따른|따라|기준|준한|의한|규격|의해|방법에|에기재|준용|준수",
                area,
            )
        ) and not re.search("예를들|예컨대|예시", area)
    if k == "IMPROVES":
        return (
            fw
            and len(gap) < 43
            and bool(
                re.search(
                    "통해|기인|함으로|하여|으로써|따라|함에|의하여|의해|해서|시켜|하므로|함으|함으로써|함과|의한|거쳐|한결과|으로|하였",
                    gap,
                )
            )
            and not re.search(
                "위한|타[깃겟]|위해|재료|용액|원료|장비|장치|챔버", gap[:6]
            )
        )
    if k == "CAUSES":
        return (
            len(gap) < 40
            and bool(
                re.search(
                    "인하여|로인해|의한|유발|야기|원인|초래|로인한|기인|의해|발생시|의하여|때문|로발생|에따라",
                    short,
                )
            )
            and not re.search("막기위|방지하기위", gap)
        )
    if k == "MITIGATES":
        return (
            fw
            and len(gap) < 34
            and bool(re.search("방지|제거|감소|저감|억제|줄이|최소화|완화|줄일", tail))
            and not re.search(
                "공급원|위한|공급장치|약액|세정액|유기용매|장비|장치|챔버|세정방법|공급부",
                gap[:9],
            )
        )
    if k == "DEGRADES":
        return (
            fw
            and len(gap) < 32
            and bool(re.search("열화|악화|저하|떨어|저해|감소|낮아", tail))
            and x not in ("기포", "열화", "불량")
            and not (x in y or y in x)
        )
    if k == "APPLIED_TO":
        return (
            len(gap) < 35
            and bool(
                re.search(
                    "에적용|에응용|의제조에|에이용|에사용|에활용|제조시|에채용|적용된",
                    short,
                )
            )
            and not re.search(
                "레지스트|타[깃겟]|장치용|원료|용도|예로|유사|조성물", area
            )
        )
    if k == "MEASURES":
        return (
            len(gap) < 40
            and bool(re.search("측정|평가|분석", short))
            and not re.search("다른|예를들|기능이없는", area)
        )
    return True


def span(e):
    return (e["start_char"], e["end_char"], e["axis_id"])


def restrict(d):
    ents = {r["entity_id"]: r for r in d["entity"]}
    s = d["evidence"][0]["quote"]
    for pair in d["relation_candidate"]:
        k = pair["model_label"]
        if not k or k == "NO_RELATION":
            continue
        h, t = span(ents[pair["subject_id"]]), span(ents[pair["object_id"]])
        a, b = sorted((h, t))
        gap = "".join(s[a[1] : b[0]].split())
        if pair["status"] in ("accepted", "ambiguous", "competing_candidate"):
            pair["status"] = "pending"
        if reject_boundary(s, h, t, k):
            pair["status"] = "incomplete_term"
            continue
        if k in CUES:
            if BARRIER.search(s[a[1] : b[0]]) or not teachgate(
                (None, None, s, h, t, k, "inference")
            ):
                pair["status"] = "insufficient_evidence"
                continue
            if k == "MITIGATES" and re.search(
                "방지|저지|억제|제거|하지않|을막|를막", gap[:8]
            ):
                pair["status"] = "action_or_defect_ambiguous"
                continue
            if k == "SUPPLIED_BY" and re.search(
                r"구매\s*가능|구입\s*가능|공급\s*가능|입수\s*가능", s[a[0] : b[1] + 15]
            ):
                pair["status"] = "availability_only"
                continue
            if k == "APPLIED_TO" and re.search(
                "이용한|를위한|제조방법및|적용가능|수있는", gap
            ):
                pair["status"] = "indirect_use"
                continue
            if (
                pair["status"] in ("supplier_not_stated", "missing_predicate_cue")
                and CUES[k].search(s[max(0, a[0] - 12) : b[1] + 23])
                and pair["sentence_breaks"] == 0
            ):
                pair["status"] = "pending"
        if (
            k == "PART_OF"
            and re.search("상에|위에|상부에|표면에", gap)
            and not re.search("포함|구비", gap)
        ):
            pair["status"] = "position_only"
    d["relation"] = []
    resolve(d)
    for edge in d["relation"]:
        edge["head"] = ents[edge["subject_id"]]["surface"]
        edge["tail"] = ents[edge["object_id"]]["surface"]
        edge["head_span"] = span(ents[edge["subject_id"]])
        edge["tail_span"] = span(ents[edge["object_id"]])
        assert edge["quote"] == s[edge["start_char"] : edge["end_char"]]
    return d
