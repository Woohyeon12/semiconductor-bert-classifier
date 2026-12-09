import math
from contextlib import nullcontext
from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .encoder import Encoder
from .resources import TAXONOMY, load_tokenizer
from .schema import AXES, LABELS, types

D = len(AXES)


def amp(device):
    return (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if str(device).startswith("cuda") and torch.cuda.is_bf16_supported()
        else nullcontext()
    )


def attention_step(layer, h, mask, markers):
    n, length, d = h.shape
    heads = getattr(layer, "heads", 12)
    w = d // heads
    q, k, v = layer.qkv(h).view(n, length, 3, heads, w).permute(2, 0, 3, 1, 4).unbind(0)
    att = None
    if markers is not None:
        queries = q.gather(2, markers[:, None, :, None].expand(-1, heads, -1, w))
        att = (
            ((queries @ k.transpose(-1, -2)).float() / math.sqrt(w))
            .masked_fill(~mask, -1e4)
            .softmax(-1)
        )
    r = (
        F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        .transpose(1, 2)
        .reshape(n, length, d)
    )
    z = layer.norm1(h + layer.proj(r))
    out = layer.norm2(z + layer.down(F.gelu(layer.up(z))))
    return out, att


def prepare(s, h, t, tokenizer, limit):
    # Insert four virtual boundary tokens. The IDs carry semantic role and type, irrespective of text order.
    spans = sorted(
        [(h[0], h[1], AXES.index(h[2]), 0), (t[0], t[1], AXES.index(t[2]), 1)]
    )
    if spans[0][1] > spans[1][0]:
        return None
    pieces = []
    prev = 0
    for i, j, _, _ in spans:
        pieces.extend((s[prev:i], s[i:j]))
        prev = j
    pieces.append(s[prev:])
    parts = [
        tokenizer.encode(x, add_special_tokens=False).ids if x else [] for x in pieces
    ]
    if not parts[1] or not parts[3]:
        return None
    body = len(parts[1]) + len(parts[2]) + len(parts[3]) + 6
    if body > limit:
        return None
    free = limit - body
    left = min(len(parts[0]), free // 2)
    right = min(len(parts[4]), free - left)
    left = min(len(parts[0]), free - right)
    ids = [0] + (parts[0][-left:] if left else [])
    pos = [0] * 4
    role = [0] * 4
    for j, (_, _, ax, r) in enumerate(spans):
        if j:
            ids.extend(parts[2])
        pos[2 * r] = len(ids)
        role[2 * r] = 2 * D * r + ax * 2
        ids.append(0)
        ids.extend(parts[2 * j + 1])
        pos[2 * r + 1] = len(ids)
        role[2 * r + 1] = 2 * D * r + ax * 2 + 1
        ids.append(0)
    ids.extend(parts[4][:right])
    ids.append(2)
    assert len(ids) <= limit and len(set(pos)) == 4
    return ids, pos, role


def encode_metadata(rows, tokenizer, limit):
    data = []
    kept = []
    for i, r in enumerate(rows):
        x = prepare(r["s"], r["h"], r["t"], tokenizer, limit)
        if x is None:
            continue
        data.append(x)
        kept.append(i)
    if not data:
        return None, kept
    lens = np.array([len(v[0]) for v in data], np.int32)
    ids = np.ones((len(data), int(lens.max())), np.int32)
    markers = np.empty((len(data), 4), np.int64)
    role = np.empty_like(markers)
    allowed = np.zeros((len(data), len(LABELS)), bool)
    allowed[:, 0] = True
    for j, (v, p, r) in enumerate(data):
        ids[j, : len(v)] = v
        markers[j] = p
        role[j] = r
        x = rows[kept[j]]
        for k in types(x["h"][2], x["t"][2]):
            allowed[j, LABELS.index(k)] = True
    return (ids, markers, role, lens, allowed), kept


class Backbone:
    def __init__(self, device, top):
        self.device = device
        self.top = top
        self.enc = Encoder()
        self.shift = 0
        self.tokenizer = load_tokenizer()
        self.enc = self.enc.eval().to(device)
        self.d = self.enc.word.embedding_dim
        if top < 1 or top > len(self.enc.layers):
            raise ValueError("Invalid count of trainable layers")
        self.virtual = []
        # Initial marker = mask + role and type semantics. A trainable residual follows the frozen prefix.
        with torch.no_grad():
            m = self.tokenizer.token_to_id("<mask>")
            if not isinstance(m, int) or m >= self.enc.word.num_embeddings:
                m = 0
            for side in ["subject", "object"]:
                for a in TAXONOMY["axes"]:
                    for boundary in ["start", "end"]:
                        term = (
                            side + " " + a["name"] + " " + a["axis_id"] + " " + boundary
                        )
                        ii = self.tokenizer.encode(term, add_special_tokens=False).ids
                        e = self.enc.word.weight[ii].mean(0)
                        self.virtual.append(
                            (0.45 * self.enc.word.weight[m] + 0.55 * e).detach()
                        )
            self.virtual = torch.stack(self.virtual)

    @torch.no_grad()
    def trunk(self, ids, positions, role):
        n, length = ids.shape
        enc = self.enc
        z = enc.word(ids)
        z[torch.arange(n, device=ids.device)[:, None], positions] = self.virtual[role]
        z = enc.norm(z + enc.type0 + enc.pos[self.shift : self.shift + length])
        mask = (ids != 1)[:, None, None, :]
        with amp(self.device):
            for block in enc.layers[: -self.top]:
                z = block(z, mask)
        return z


class PairModel(nn.Module):
    def __init__(self, backbone, drop=0.15):
        super().__init__()
        d = backbone.d
        self.top = deepcopy(backbone.enc.layers[-backbone.top :])
        self.top.requires_grad_(True)
        self.mark = nn.Embedding(4 * D, d)
        nn.init.normal_(self.mark.weight, std=0.035)
        self.typevec = nn.Embedding(2 * D, 32)
        self.fc = nn.Sequential(
            nn.LayerNorm(5 * d + 64),
            nn.Dropout(drop),
            nn.Linear(5 * d + 64, 256),
            nn.GELU(),
            nn.LayerNorm(256),
            nn.Dropout(drop),
            nn.Linear(256, len(LABELS)),
        )

    def forward(self, x, ids, p, r, allowed):
        n, length, d = x.shape
        mask = (ids != 1)[:, None, None, :]
        x = x.float().scatter_add(
            1, p[:, :, None].expand(-1, -1, d), self.mark(r).float()
        )
        for block in self.top[:-1]:
            x = block(x, mask)
        x, att = attention_step(self.top[-1], x, mask, p[:, [0, 2]])
        # Pair-specific context from common attention of subject and object starts.
        weights = (att[:, :, 0] * att[:, :, 1]).mean(1)
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-8)
        context = (weights.unsqueeze(1) @ x).squeeze(1)
        m = x.gather(1, p.unsqueeze(-1).expand(-1, -1, d))
        h = (m[:, 0] + m[:, 1]) * 0.5
        t = (m[:, 2] + m[:, 3]) * 0.5
        z = torch.cat(
            [
                h,
                t,
                h * t,
                (h - t).abs(),
                context,
                self.typevec(r[:, [0, 2]] // 2).flatten(1),
            ],
            dim=1,
        )
        return self.fc(z).float().masked_fill(~allowed, -1e4)


def decode(logits, bias=0):
    ix = 1 + logits[:, 1:].argmax(1)
    gap = logits[np.arange(len(ix)), ix] - logits[:, 0]
    return np.where(gap >= bias, ix, 0), gap


class PairSet:
    """Tokenize valid pairs once and share their frozen representations across classifiers."""

    def __init__(self, rows, backbone, limit):
        self.device = backbone.device
        packed, self.keep = encode_metadata(rows, backbone.tokenizer, limit)
        if not self.keep:
            raise ValueError("No valid marked pairs")
        ids, markers, roles, self.lengths, allowed = packed
        self.ids = torch.as_tensor(ids, device=self.device)
        self.markers = torch.as_tensor(markers, device=self.device)
        self.roles = torch.as_tensor(roles, device=self.device)
        self.allowed = torch.as_tensor(allowed, device=self.device)
        self.storage = self.device
        is_cuda = str(self.device).startswith("cuda")
        shape = (len(self.keep), ids.shape[1], backbone.d)
        if is_cuda and math.prod(shape) * 2 > torch.cuda.mem_get_info()[0] * 0.62:
            self.storage = "cpu"
        self.cache = torch.zeros(
            shape,
            device=self.storage,
            dtype=torch.bfloat16 if is_cuda else torch.float32,
        )
        self.order = np.argsort(self.lengths)
        for offset in range(0, len(self.order), 96):
            group = self.order[offset : offset + 96]
            index = torch.as_tensor(group, device=self.device)
            width = int(self.lengths[group].max())
            states = backbone.trunk(
                self.ids.index_select(0, index)[:, :width],
                self.markers.index_select(0, index),
                self.roles.index_select(0, index),
            )
            self.cache[torch.as_tensor(group, device=self.storage), :width] = states.to(
                device=self.storage, dtype=self.cache.dtype
            )

    def batches(self, size):
        for start in range(0, len(self.order), size):
            group = self.order[start : start + size]
            width = int(self.lengths[group].max())
            index = torch.as_tensor(group, device=self.device)
            cache_index = index if self.storage == self.device else index.cpu()
            states = (
                self.cache[:, :width]
                .index_select(0, cache_index)
                .to(self.device, non_blocking=True)
            )
            yield (
                index,
                (
                    states,
                    self.ids[:, :width].index_select(0, index),
                    self.markers.index_select(0, index),
                    self.roles.index_select(0, index),
                    self.allowed.index_select(0, index),
                ),
            )


@torch.inference_mode()
def predict(models, pairs, batch_size=48):
    logits = torch.empty((len(pairs.keep), len(LABELS)), device=pairs.device)
    for index, inputs in pairs.batches(batch_size):
        with amp(pairs.device):
            logits[index] = torch.stack([model(*inputs) for model in models]).mean(0)
    return logits.cpu().numpy()
