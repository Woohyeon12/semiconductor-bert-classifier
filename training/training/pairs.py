import numpy as np
import torch
from torch.nn import functional as F
from semipipe.models.relation_model import encode_metadata, amp
from semipipe.models.schema import LABELS


class PairSet:
    def __init__(self, rows, backbone, limit):
        self.device = backbone.device
        device = self.device
        pack, self.keep = encode_metadata(rows, backbone.tokenizer, limit)
        if not self.keep:
            raise ValueError("No valid marked pairs")
        self.rows = [rows[i] for i in self.keep]
        ids, markers, roles, lens, allowed = pack
        self.lens = lens
        self.folds = np.array([a.get("fold", 0) for a in self.rows])
        self.ids = torch.as_tensor(ids, device=device)
        self.p = torch.as_tensor(markers, device=device)
        self.r = torch.as_tensor(roles, device=device)
        self.allowed = torch.as_tensor(allowed, device=device)
        self.target = torch.tensor(
            [LABELS.index(r.get("label", "NO_RELATION")) for r in self.rows],
            device=device,
        )
        assert self.allowed.gather(1, self.target[:, None]).all()
        # Keep the frozen prefix only once per pair, shared by all folds.
        self.storage = device
        if (
            str(device).startswith("cuda")
            and len(self.rows) * ids.shape[1] * backbone.d * 2
            > torch.cuda.mem_get_info()[0] * 0.62
        ):
            self.storage = "cpu"
        self.cache = torch.zeros(
            (len(self.rows), ids.shape[1], backbone.d),
            device=self.storage,
            dtype=torch.bfloat16 if str(device).startswith("cuda") else torch.float32,
        )
        sort = np.argsort(self.lens)
        for st in range(0, len(sort), 96):
            ix = sort[st : st + 96]
            ii = torch.as_tensor(ix, device=device)
            n = int(self.lens[ix].max())
            x = backbone.trunk(
                self.ids.index_select(0, ii)[:, :n],
                self.p.index_select(0, ii),
                self.r.index_select(0, ii),
            )
            self.cache[torch.as_tensor(ix, device=self.storage), :n] = x.to(
                device=self.storage, dtype=self.cache.dtype
            )

    def batches(self, ix, bs, seed=0):
        rng = np.random.default_rng(seed)
        order = ix[
            np.argsort(self.lens[ix] + (rng.uniform(0, 15, len(ix)) if seed else 0))
        ]
        parts = [order[i : i + bs] for i in range(0, len(order), bs)]
        if seed:
            rng.shuffle(parts)
        for z in parts:
            w = int(self.lens[z].max())
            i = torch.as_tensor(z, device=self.device)
            frozen = (
                self.cache[:, :w]
                .index_select(0, i if self.storage == self.device else i.cpu())
                .to(self.device, non_blocking=True)
            )
            yield (
                z,
                (
                    frozen,
                    self.ids[:, :w].index_select(0, i),
                    self.p.index_select(0, i),
                    self.r.index_select(0, i),
                    self.allowed.index_select(0, i),
                ),
                self.target.index_select(0, i),
            )


@torch.inference_mode()
def predict(nets, ds, ix, bs=96):
    logits = torch.empty((len(ds.rows), len(LABELS)), device=ds.device)
    for net in nets:
        net.eval()
    for z, args, _ in ds.batches(ix, bs):
        with amp(ds.device):
            v = torch.stack([m(*args) for m in nets], 0).mean(0)
        logits[torch.as_tensor(z, device=ds.device)] = v
    return logits.index_select(0, torch.as_tensor(ix, device=ds.device)).cpu().numpy()


def metric(y, p):
    y = np.asarray(y)
    p = np.asarray(p)
    same = (y == p) & (y != 0)
    tp = int(same.sum())
    gold = int((y != 0).sum())
    n = int((p != 0).sum())
    return dict(
        tp=tp,
        pred=n,
        gold=gold,
        fp=n - tp,
        fn=gold - tp,
        precision=round(100 * tp / max(1, n), 4),
        recall=round(100 * tp / max(1, gold), 4),
        f1=round(200 * tp / max(1, gold + n), 4),
    )


def detail(y, p):
    z = metric(y, p)
    z["per_relation"] = {
        k: metric((y == i).astype(int), (p == i).astype(int))
        for i, k in enumerate(LABELS)
        if i
    }
    ok = [d["f1"] for d in z["per_relation"].values() if d["gold"] >= 10]
    z["macro10"] = round(sum(ok) / len(ok), 4) if ok else None
    return z


def loss_fn(logits, target, weight, kind):
    logp = F.log_softmax(logits, dim=-1).gather(1, target[:, None]).flatten()
    mod = (1 - logp.exp()).pow(1.5) if kind == "focal" else 1.0
    # Class 0 is the adaptive no-relation threshold. Rank the positive above it and other valid choices below it.
    th = logits[:, 0]
    pos = logits.gather(1, target[:, None]).flatten()
    pos_loss = F.softplus(th - pos) * (target != 0)
    wrong = logits.scatter(1, target[:, None], -1e4)[:, 1:]
    neg_loss = F.softplus(wrong.logsumexp(-1) - th)
    w = weight[target]
    return ((-logp * mod + 0.35 * (pos_loss + neg_loss)) * w).sum() / w.sum().clamp_min(
        1e-8
    )
