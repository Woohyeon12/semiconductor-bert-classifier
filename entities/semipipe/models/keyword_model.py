from contextlib import nullcontext

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .encoder import Encoder
from .resources import TAXONOMY, load_tokenizer

PATHS = TAXONOMY["paths"]
AXES = [r["axis_id"] for r in TAXONOMY["axes"]]
AX = np.asarray([AXES.index(p["axis_id"]) for p in PATHS], dtype=np.int32)
P = len(PATHS)
A = len(AXES)
W = 192

D = 96


def amp(device):
    return (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if str(device).startswith("cuda") and torch.cuda.is_bf16_supported()
        else nullcontext()
    )


def charnum(c):
    n = ord(c)
    if n < 256:
        return n + 1
    if 0xAC00 <= n <= 0xD7A3:
        return n - 0xAC00 + 257
    return 11429 + n % 4955


def make_chars(texts):
    c = np.zeros((len(texts), W), dtype=np.int16)
    for i, s in enumerate(texts):
        c[i, : len(s)] = [charnum(x) for x in s]
    return c


def align(s, enc):
    cm = [0] * len(s)
    for j, (a, b) in enumerate(enc.offsets):
        if b > a:
            cm[a:b] = [j] * (b - a)
    for j, u in enumerate(cm):
        if not u:
            cm[j] = cm[j - 1] if j else 1
    return cm


class Context:
    def __init__(self, device="cuda"):
        self.device = device
        self.encoder = Encoder().to(device).eval()
        self.t = load_tokenizer()
        # Fixed random projection for GPU-resident contextual features. No learned label information.
        g = torch.Generator(device="cpu").manual_seed(61208)
        q = torch.linalg.qr(torch.randn(384, D, generator=g))[0]
        self.q = q.to(device)

    @torch.no_grad()
    def compute(self, texts):
        encs = self.t.encode_batch(texts)
        width = max(len(e.ids) for e in encs)
        assert width <= 512 and max(map(len, texts)) <= W
        ids = np.ones((len(texts), width), np.int32)
        pos = np.zeros((len(texts), W), np.int32)
        for j, (s, e) in enumerate(zip(texts, encs)):
            ids[j, : len(e.ids)] = e.ids
            pos[j, : len(s)] = align(s, e)
        ids = torch.as_tensor(ids, device=self.device)
        with amp(self.device):
            v = self.encoder(ids) @ self.q
        v = F.layer_norm(v.float(), (D,))
        h = v.gather(
            1,
            torch.as_tensor(pos, device=self.device, dtype=torch.long)
            .unsqueeze(-1)
            .expand(-1, -1, D),
        )
        return (h * 31).round().clamp(-127, 127).to(torch.int8)


class Tagger(nn.Module):
    def __init__(self, width=128, drop=0.12):
        super().__init__()
        self.emb = nn.Embedding(16384, 64, padding_idx=0)
        self.proj = nn.Linear(D + 64, width)
        self.conv = nn.ModuleList(
            [
                nn.Conv1d(width, width, 5, padding=2),
                nn.Conv1d(width, width, 5, padding=2),
                nn.Conv1d(width, width, 3, padding=1),
            ]
        )
        self.norm = nn.ModuleList([nn.LayerNorm(width) for _ in self.conv])
        self.drop = nn.Dropout(drop)
        self.bio = nn.Linear(width, 1 + 2 * A)
        self.leaf = nn.Linear(width, P)

    def forward(self, ctx, ch):
        mask = ch.ne(0).unsqueeze(-1)
        e = self.emb(ch.int())
        h = self.proj(torch.cat([ctx.float() * (1 / 31), e], -1)) * mask
        for j, (conv, norm) in enumerate(zip(self.conv, self.norm)):
            z = conv(h.transpose(1, 2)).transpose(1, 2)
            h = norm(h + self.drop(F.gelu(z))) * mask
        return self.bio(self.drop(h)), h


def spans(tags):
    # Only well-formed B-led spans count. Ignore orphan I predictions.
    n, w = tags.shape
    b = (tags > 0) & (tags % 2 == 1)
    nxt = np.empty_like(tags)
    nxt[:, :-1] = tags[:, 1:]
    nxt[:, -1] = 0
    ends = np.flatnonzero((tags > 0) & (nxt != tags + (tags % 2)))
    start = np.flatnonzero(b)
    return start // w, start % w, ends[np.searchsorted(ends, start)] % w + 1


@torch.inference_mode()
def infer(nets, ctx, ch, with_conf=False, bias=0.0):
    device = ctx.device
    tag = None
    hids = []
    with amp(device):
        for net in nets:
            t, h = net(ctx, ch)
            hids.append(h)
            tag = t.float() if tag is None else tag + t.float()
        tag /= len(nets)
        tag[:, :, 0] += bias
        labels = tag.argmax(-1).masked_fill(ch == 0, 0)
        ix = (labels % 2 == 1).nonzero(as_tuple=True)
        path = None
        for net, h in zip(nets, hids):
            u = net.leaf(h[ix]).float()
            path = u if path is None else path + u
        path /= len(nets)
    tags = labels.cpu().numpy().astype(np.int16)
    ii, aa, bb = spans(tags)
    cc = ((tags[ii, aa] - 1) // 2).tolist()
    pred = path.argmax(-1).cpu().tolist()
    out = [[] for _ in tags]
    if with_conf:
        p = path.softmax(-1).amax(-1).cpu().tolist()
        bio = tag.softmax(-1).amax(-1).cpu().numpy()
        for j, (i, a, b, ax, k) in enumerate(zip(ii, aa, bb, cc, pred)):
            out[i].append(
                (int(a), int(b), ax, k, float(bio[i, a:b].mean()), float(p[j]))
            )
    else:
        for i, a, b, ax, k in zip(ii, aa, bb, cc, pred):
            out[i].append((int(a), int(b), ax, k))
    return out
