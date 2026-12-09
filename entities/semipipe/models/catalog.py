import re
from collections import defaultdict


def norm(x):
    return re.sub(r"[ \t\u00a0]+", "", x).lower()


def choose(s, a, b, ids, paths):
    if len(ids) == 1:
        return ids[0]
    left = s[max(0, a - 18) : a]
    right = s[b : b + 18]
    roles = {paths[i]["axis_id"]: i for i in ids}
    if "TECH" in roles and "PROCESS" in roles:
        return roles[
            "PROCESS"
            if re.match(
                r"\s*(?:공정|단계|처리|이후|후에|전후|시\b|순서|라인|process|step)",
                right,
                re.I,
            )
            or re.search(r"(공정|단계)\s*[:：]\s*$", left)
            else "TECH"
        ]
    if "EQUIP" in roles and "METHOD" in roles:
        return roles[
            "EQUIP"
            if re.match(
                r"\s*(?:기기|장비|장치|시스템|모델|를?\s*구축|구매|도입|도입비|설비|설치)",
                right,
            )
            or re.search(r"(장비|모델|장치|설비)\s*[:：]?\s*$", left)
            else "METHOD"
        ]
    if "KPI" in roles and "PARAM" in roles:
        if re.match(
            r"\s*(?:목표|성능|편차|산포|오차|균일도|측정|결과|정확도|상한|하한)", right
        ) or re.search(
            r"(?:목표|결과|측정된|최대\s*도달|측정한|지표)\s*[:：]?\s*$", left
        ):
            return roles["KPI"]
        if re.match(
            r"\s*(?:조건|설정|제어|유지|조절|변경|고정|조정)", right
        ) or re.search(r"(?:조건|설정|제어|초기|입력)\s*[:：]?\s*$", left):
            return roles["PARAM"]
        return roles[
            "PARAM"
            if paths[roles["KPI"]]["name"] in ("온도", "압력", "증착 온도")
            else "KPI"
        ]
    return ids[0]


def latin(c):
    return c.isascii() and c.isalnum()


class CatalogMatcher:
    def __init__(self, cat):
        self.cat = cat
        self.paths = cat["paths"]
        self.byword = defaultdict(list)
        cids = defaultdict(list)
        for i, r in enumerate(self.paths):
            cids[r["concept_id"]].append(i)
        self.trie = {}
        for r in cat["aliases"]:
            t = r["surface"]
            k = norm(t)
            if not k or t in ("비오이", "세정수단", "전력", "구리선") or len(k) < 2:
                continue
            self.byword[k].append((t, r["case_sensitive"], cids[r["concept_id"]]))
            cur = self.trie
            for c in k:
                cur = cur.setdefault(c, {})
            cur[None] = k

    def find(self, s):
        low = s.translate(
            str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")
        )
        n = len(s)
        a = 0
        while a < n:
            node = self.trie.get(low[a])
            best = None
            if node is not None:
                b = a + 1
                while True:
                    k = node.get(None)
                    if k:
                        ids = self.allowed(s, a, b, k)
                        if ids:
                            best = (a, b, choose(s, a, b, ids, self.paths), ids)
                    while b < n and low[b] in " \t\u00a0":
                        b += 1
                    if b == n or low[b] not in node or b - a > 80:
                        break
                    node = node[low[b]]
                    b += 1
            if best is None:
                a += 1
            else:
                yield best
                a = best[1]

    def allowed(self, s, a, b, k):
        if (latin(k[0]) and a and latin(s[a - 1])) or (
            latin(k[-1]) and b < len(s) and latin(s[b])
        ):
            return []
        if k in (
            "과식각",
            "전세정",
            "후세정",
            "세정수",
            "세정조",
            "실리콘",
            "구리",
            "건조",
            "인산",
            "질산",
            "황산",
            "단락",
            "단선",
            "조도",
            "순도",
            "길이",
            "직경",
            "정밀도",
        ) and b - a != len(k):
            return []
        if k in ("과식각", "전세정", "후세정") and a and s[a - 1] in "이직안운효":
            return []
        if k == "세정수" and s.startswith(("단", "준", "행"), b):
            return []
        if k == "세정조" and s.startswith(("성", "건", "절"), b):
            return []
        if k == "게이트" and s.startswith(("밸브", "웨이"), b):
            return []
        if k in ("인산", "황산", "질산", "염산") and (
            (a and "가" <= s[a - 1] <= "힣")
            or s.startswith(("염", "나트륨", "구리", "암모늄", "칼륨", "아연"), b)
        ):
            return []
        if k == "실리콘" and s.startswith(("고무", "수지", "오일", "실란트"), b):
            return []
        if k == "구리" and a and s[a - 1] in "개옆너":
            return []
        if (
            k in ("질화규소", "질화실리콘", "등방성식각", "등방성에칭")
            and a
            and s[a - 1] in "산이비"
        ):
            return []
        if k == "조도" and a and s[a - 1] in "구참보강제":
            return []
        if k in ("건조", "절연", "노광", "비아", "전극") and s.startswith("한계", b):
            return []
        out = []
        for term, cs, ids in self.byword[k]:
            if cs and s[a:b] != term:
                continue
            if k.isascii() and " " not in term and b - a > len(k) and len(k) < 5:
                continue
            out += ids
        return list(dict.fromkeys(out))


class Matcher(CatalogMatcher):
    @staticmethod
    def blocked(s, a, k):
        if k == "광다이오드" and s[max(0, a - 3) : a].rstrip().endswith("발"):
            return True
        return k in {
            "전도층",
            "전도성막",
            "도전성박막",
            "도전층",
            "도전막",
            "전도막",
            "도전성막",
            "전기전도도",
            "전기전도율",
            "반사층",
            "반사막",
        } and s[max(0, a - 2) : a].rstrip().endswith(("비", "부", "무"))

    def allowed(self, s, a, b, k):
        if self.blocked(s, a, k):
            return []
        return super().allowed(s, a, b, k)
