"""Fine-tune the last E5 layer and rotating pairs of existing entity heads."""

import math
import random
from copy import deepcopy

import numpy as np
import torch
from torch.nn import functional as F

from semipipe.models import keyword_model as model
from semipipe.models.resources import CONFIG, load_weights
from .common import capture_rng, dataset, restore_rng, save_json, save_tensor, state


@torch.no_grad()
def cache_prefix(context, rows, folder):
    folder.mkdir(exist_ok=True, parents=True)
    tokens = context.t.encode_batch([r[2] for r in rows])
    order = sorted(range(len(rows)), key=lambda i: len(tokens[i].ids))
    packs = []
    for pos in range(0, len(order), 64):
        path = folder / f"{pos:06}.pt"
        packs.append(path)
        if path.exists():
            continue
        ix = order[pos : pos + 64]
        width = max(len(tokens[i].ids) for i in ix)
        if width > 512 or max(len(rows[i][2]) for i in ix) > model.W:
            raise ValueError("Training snippet exceeds the model window.")
        ids = np.ones((len(ix), width), dtype=np.int32)
        align = np.zeros((len(ix), model.W), dtype=np.int16)
        texts = [rows[i][2] for i in ix]
        for j, i in enumerate(ix):
            ids[j, : len(tokens[i].ids)] = tokens[i].ids
            align[j, : len(texts[j])] = model.align(texts[j], tokens[i])
        ids = torch.as_tensor(ids)
        enc = context.encoder
        mask = ids.ne(1)
        hidden = enc.norm(enc.word(ids) + enc.type0 + enc.pos[:width])
        for layer in enc.layers[:-1]:
            hidden = layer(hidden, mask[:, None, None, :])
        save_tensor(
            path,
            (
                ix,
                hidden.half().contiguous(),
                mask,
                torch.from_numpy(align),
                torch.from_numpy(model.make_chars(texts)),
            ),
        )
    return packs


def features(layer, projection, pack, device, train):
    _, frozen, mask, align, chars = pack
    with model.amp(device):
        output = (
            layer(
                frozen.to(device, dtype=torch.float32),
                mask.to(device)[:, None, None, :],
            )
            @ projection
        )
    output = F.layer_norm(output.float(), (model.D,))
    aligned = output.gather(
        1, align.to(device, dtype=torch.long).unsqueeze(-1).expand(-1, -1, model.D)
    )
    clipped = (aligned * 31).clamp(-127, 127)
    values = (
        clipped + (clipped.round() - clipped).detach()
        if train
        else clipped.round().to(torch.int8)
    )
    return values, chars.to(device)


def labels(rows, ix, device):
    width = max(1, max(len(rows[i][3]) for i in ix))
    bio = np.full((len(ix), model.W), -100, dtype=np.int64)
    anchors = np.zeros((len(ix), width), dtype=np.int64)
    paths = np.full((len(ix), width), -100, dtype=np.int64)
    for j, i in enumerate(ix):
        _, _, text, marks = rows[i]
        bio[j, : len(text)] = 0
        for m, (a, b, kind) in enumerate(marks):
            if not (0 <= a < b <= len(text) and 0 <= kind < len(model.PATHS)):
                raise ValueError("Broken labeled entity span.")
            axis = int(model.AX[kind])
            bio[j, a] = 1 + 2 * axis
            bio[j, a + 1 : b] = 2 + 2 * axis
            anchors[j, m] = a
            paths[j, m] = kind
    return tuple(torch.as_tensor(t, device=device) for t in (bio, anchors, paths))


def heads(device):
    warm = load_weights("entity_start")
    n = warm["old_paths"]
    nets = []
    for saved in warm["folds"]:
        net = model.Tagger(CONFIG["keywords"]["width"], 0.08)
        params = dict(saved)
        for key in ("leaf.weight", "leaf.bias"):
            initial = net.state_dict()[key].clone()
            initial[:n] = saved[key]
            initial[n:] *= 0.15
            params[key] = initial
        net.load_state_dict(params)
        nets.append(net.to(device))
    return nets, n


@torch.no_grad()
def evaluate(layer, q, nets, rows, packs, device):
    layer.eval()
    for net in nets:
        net.eval()
    correct = predicted = gold = 0
    for path in packs:
        pack = torch.load(path, weights_only=True, mmap=True)
        values, chars = features(layer, q, pack, device, False)
        preds = model.infer(nets, values, chars, bias=CONFIG["keywords"]["bias"])
        for i, hits in zip(pack[0], preds, strict=True):
            truth = {(a, b, int(model.AX[k]), k) for a, b, k in rows[i][3]}
            found = set(hits)
            correct += len(truth & found)
            predicted += len(found)
            gold += len(truth)
    return {
        "correct": correct,
        "predicted": predicted,
        "reference": gold,
        "f1": round(200 * correct / max(1, predicted + gold), 3),
    }


def fit(out, device, smoke):
    torch.manual_seed(1209)
    limit = 12 if smoke else None
    splits = {
        name: dataset("entities", name, limit)
        for name in ("train", "replay", "validation", "test", "legacy_test", "human")
    }
    context = model.Context("cpu")
    packs = {
        part: cache_prefix(context, rows, out / "cache" / part)
        for part, rows in splits.items()
    }
    layer = deepcopy(context.encoder.layers[-1]).to(device).requires_grad_(True)
    q = context.q.to(device)
    del context
    nets, old_paths = heads(device)
    epochs = 1 if smoke else 4
    rates = [0.000006, 0.00032, 0.0025]
    opt = torch.optim.AdamW(
        [
            {"params": list(layer.parameters()), "lr": rates[0]},
            {
                "params": [
                    p
                    for net in nets
                    for n, p in net.named_parameters()
                    if not n.startswith("leaf.")
                ],
                "lr": rates[1],
            },
            {
                "params": [
                    p
                    for net in nets
                    for n, p in net.named_parameters()
                    if n.startswith("leaf.")
                ],
                "lr": rates[2],
            },
        ],
        weight_decay=0.01,
    )
    tag_w = torch.ones(1 + 2 * len(model.AXES), device=device)
    tag_w[0] = 0.4
    path_w = torch.ones(len(model.PATHS), device=device)
    path_w[old_paths:] = 2.5
    batches = [(part, b) for part in ("train", "replay") for b in packs[part]]
    history = []
    best = -1
    resume = out / "resume.pt"
    if resume.exists():
        ck = torch.load(resume, map_location="cpu", weights_only=True)
        layer.load_state_dict(ck["layer"])
        for net, params in zip(nets, ck["folds"], strict=True):
            net.load_state_dict(params)
        opt.load_state_dict(ck["optimizer"])
        history, best = ck["history"], ck["best"]
        restore_rng(ck["rng"], device)
        del ck
    for epoch in range(1, epochs + 1):
        random.Random(9909 + epoch).shuffle(batches)
        if epoch <= len(history):
            continue
        layer.train()
        for net in nets:
            net.train()
        losses = []
        for j, (part, path) in enumerate(batches):
            step = (epoch - 1) * len(batches) + j
            scale = (
                0.32
                + 0.68 * (1 + math.cos(math.pi * step / (epochs * len(batches)))) / 2
            ) * min(1, (step + 1) / 23)
            for group, rate in zip(opt.param_groups, rates, strict=True):
                group["lr"] = rate * scale
            pack = torch.load(path, weights_only=True, mmap=True)
            x, ch = features(layer, q, pack, device, True)
            bio, at, paths = labels(splits[part], pack[0], device)
            opt.zero_grad(set_to_none=True)
            loss = 0
            with model.amp(device):
                for i in (step % 5, (step + 1 + epoch % 3) % 5):
                    net = nets[i]
                    tags, h = net(x, ch)
                    leaf = net.leaf(
                        h.gather(1, at.unsqueeze(-1).expand(-1, -1, h.shape[-1]))
                    )
                    l1 = F.cross_entropy(
                        tags.flatten(0, 1), bio.flatten(), weight=tag_w
                    )
                    l2 = F.cross_entropy(
                        leaf.flatten(0, 1),
                        paths.flatten(),
                        weight=path_w,
                        reduction="sum",
                    ) / paths.ne(-100).sum().clamp_min(1)
                    loss = loss + (l1 + l2) * 0.5
            if not torch.isfinite(loss):
                raise ValueError("Non-finite loss.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [
                    p
                    for g in opt.param_groups
                    for p in g["params"]
                    if p.grad is not None
                ],
                1.0,
            )
            opt.step()
            losses.append(loss.item())
        validation = evaluate(
            layer, q, nets, splits["validation"], packs["validation"], device
        )
        if validation["f1"] > best:
            best = validation["f1"]
            save_tensor(
                out / "entities.pt",
                {"folds": [state(n) for n in nets], "encoder_tail": state(layer)},
            )
        history.append(
            {
                "epoch": epoch,
                "loss": sum(losses) / len(losses),
                "validation": validation,
            }
        )
        save_tensor(
            resume,
            {
                "layer": state(layer),
                "folds": [state(n) for n in nets],
                "optimizer": opt.state_dict(),
                "history": history,
                "best": best,
                "rng": capture_rng(device),
            },
        )
        print(
            f"entities epoch {epoch}/{epochs}, validation F1 {validation['f1']}",
            flush=True,
        )
    best_state = torch.load(
        out / "entities.pt", map_location="cpu", weights_only=True, mmap=True
    )
    layer.load_state_dict(best_state["encoder_tail"])
    for net, params in zip(nets, best_state["folds"], strict=True):
        net.load_state_dict(params)
    results = {
        part: evaluate(layer, q, nets, splits[part], packs[part], device)
        for part in ("test", "legacy_test", "human")
    }
    save_json(
        out / "metrics.json",
        {
            "smoke": smoke,
            "training_windows": len(splits["train"]) + len(splits["replay"]),
            "optimizer_steps": len(history) * len(batches),
            "epochs": history,
            "held_out": results,
        },
    )
