"""Train five relation heads on four document folds each and calibrate on validation."""

import math
import random

import numpy as np
import torch

from semipipe.models.relation_model import Backbone, PairModel, amp, decode
from semipipe.models.resources import CONFIG, load_weights
from semipipe.models.schema import LABELS
from .common import (
    ROOT,
    capture_rng,
    dataset,
    read_json,
    restore_rng,
    save_json,
    save_tensor,
    state,
)
from .pairs import PairSet, detail, loss_fn, predict


def class_weights(rows, device):
    counts = np.zeros((5, len(LABELS)), dtype=np.float64)
    for r in rows:
        counts[r["fold"], LABELS.index(r["label"])] += 1
    freqs = counts.sum(axis=0) - counts
    weights = np.clip(
        (np.median(freqs[:, 1:], axis=1)[:, None] / np.maximum(1, freqs)) ** 0.265,
        0.72,
        2.8,
    )
    weights[:, 0] = 1.38
    return [torch.as_tensor(w, dtype=torch.float32, device=device) for w in weights]


def evaluate(nets, rows, backbone, margin=None):
    ds = PairSet(rows, backbone, CONFIG["relations"]["limit"])
    if len(ds.keep) != len(rows):
        raise ValueError("Evaluation pair outside token window.")
    scores = predict(nets, ds, np.arange(len(rows)))
    truth = ds.target.cpu().numpy()
    if margin is not None:
        return detail(truth, decode(scores, margin)[0])
    grid = []
    for step in range(-24, 33):
        cutoff = step / 4
        metrics = detail(truth, decode(scores, cutoff)[0])
        # Tiny smoke splits may have no relation with ten positive labels.
        macro = metrics["macro10"] if metrics["macro10"] is not None else metrics["f1"]
        grid.append(
            (round(0.7 * metrics["f1"] + 0.3 * macro, 5), -abs(cutoff), cutoff, metrics)
        )
    _, _, margin, metrics = max(grid, key=lambda x: x[:3])
    return margin, metrics


def fit(out, device, smoke):
    seed = 261209
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    cfg = read_json(ROOT / "records/relation_selection.json")["selection"]
    batch, block = (12, 64) if smoke else (160, 4096)
    epochs = 1 if smoke else cfg["epochs"]
    rates = (cfg["encoder_lr"], cfg["head_lr"])
    backbone = Backbone(device, CONFIG["relations"]["top"])
    nets = []
    opts = []
    for saved in load_weights("relation_start")["folds"]:
        net = PairModel(backbone, CONFIG["relations"]["dropout"]).to(device)
        net.load_state_dict(saved)
        nets.append(net)
        opts.append(
            torch.optim.AdamW(
                [
                    {"params": list(net.top.parameters()), "lr": rates[0]},
                    {
                        "params": [
                            p
                            for name, p in net.named_parameters()
                            if not name.startswith("top.")
                        ],
                        "lr": rates[1],
                    },
                ],
                weight_decay=0.01,
                fused=(device == "cuda"),
            )
        )
    rows = dataset("relations", "train", min(block, 24) if smoke else None)
    if any(r["fold"] not in range(5) for r in rows):
        raise ValueError("Training data contains a reserved fold.")
    weights = class_weights(rows, device)
    prior = [i for i, r in enumerate(rows) if "application" not in r]
    reviewed = [
        i for i, r in enumerate(rows) if r["label_tier"] == "qwen_double_checked"
    ]
    order = list(range(len(rows))) + prior * 2 + reviewed * 6
    random.Random(seed).shuffle(order)
    blocks = math.ceil(len(order) / block)
    sequence = list(range(blocks))
    for epoch in range(1, epochs):
        mix = list(range(blocks))
        random.Random(seed + epoch).shuffle(mix)
        sequence.extend(mix)
    resume = out / "resume.pt"
    start = 0
    steps = [0] * 5
    seen = [0] * 5
    if resume.exists():
        saved = torch.load(resume, map_location="cpu", weights_only=True)
        start, steps, seen = saved["next_block"], saved["steps"], saved["seen"]
        for m, opt, w, o in zip(
            nets, opts, saved["models"], saved["opts"], strict=True
        ):
            m.load_state_dict(w)
            opt.load_state_dict(o)
        restore_rng(saved["rng"], device)
        del saved
    for c in range(start, len(sequence)):
        b = sequence[c]
        group = [rows[i] for i in order[b * block : (b + 1) * block]]
        ds = PairSet(group, backbone, CONFIG["relations"]["limit"])
        if len(ds.keep) != len(group):
            raise ValueError("Training pair outside token window.")
        progress = ((c % blocks) + 0.5) / blocks
        scale = min(1.0, 0.24 + progress / 0.044) * (
            0.20 + 0.80 * (1 + math.cos(math.pi * progress)) / 2
        )
        for f, (net, opt, w) in enumerate(zip(nets, opts, weights, strict=True)):
            net.train()
            for g, rate in zip(opt.param_groups, rates, strict=True):
                g["lr"] = rate * scale
            for ix, args, y in ds.batches(
                np.flatnonzero(ds.folds != f), batch, seed=seed + f + 5 * c
            ):
                opt.zero_grad(set_to_none=True)
                with amp(device):
                    loss = loss_fn(net(*args), y, w, "weighted_ce")
                if not torch.isfinite(loss):
                    raise ValueError("Non-finite loss.")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                steps[f] += 1
                seen[f] += len(ix)
        del ds
        if (c + 1) % 12 == 0 or (c + 1) % blocks == 0:
            save_tensor(
                resume,
                {
                    "next_block": c + 1,
                    "models": [state(m) for m in nets],
                    "opts": [o.state_dict() for o in opts],
                    "steps": steps,
                    "seen": seen,
                    "rng": capture_rng(device),
                },
            )
            print(f"relations block {c + 1}/{len(sequence)}", flush=True)
    if sum(seen) != 4 * len(order) * epochs:
        raise ValueError("Fold training exposure mismatch.")
    size = 24 if smoke else None
    margin, val = evaluate(nets, dataset("relations", "validation", size), backbone)
    save_tensor(
        out / "relations.pt", {"folds": [state(n) for n in nets], "margin": margin}
    )
    results = {
        part: evaluate(nets, dataset("relations", part, size), backbone, margin)
        for part in ("test", "challenge", "unseen")
    }
    save_json(
        out / "metrics.json",
        {
            "smoke": smoke,
            "training_pairs": len(rows),
            "epochs": epochs,
            "updates_per_fold": steps,
            "examples_seen_per_fold": seen,
            "margin": margin,
            "validation": val,
            "held_out": results,
        },
    )
