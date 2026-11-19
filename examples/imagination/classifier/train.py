# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Train the success head on cached features (``features.py``) of the train split.

Each batch holds ``--batch-size`` windows: half real and half imagined, and each half
half success and half failure windows, drawn with replacement. Without imagined
windows the batch is all real. Every ``--eval-every`` steps the head is scored on all
val-split windows; the checkpoint with the best balanced accuracy (the mean over real
and imagined windows) is kept as ``best.pt``, and training stops after
``--patience`` evaluations without a gain.

Writes ``episodes.jsonl`` (the episode table with splits and labels),
``config.json``, ``metrics.jsonl`` and ``best.pt`` to ``--out``.
"""

import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from examples.imagination.classifier.data import (
    IGNORE,
    WINDOW_ENDS,
    Episode,
    build_episodes,
    feature_indices,
    feature_path,
    load_sources,
    save_table,
)
from examples.imagination.classifier.model import HeadConfig, SuccessHead
from rlinf.utils.logging import get_logger

logger = get_logger()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--warmup", type=int, default=250)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument(
        "--imagined-labels",
        choices=["agree", "replay"],
        default="agree",
        help="Imagined window labels; see data.py.",
    )
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


class FeatureBank:
    """Cached frame tokens of a set of episodes on one device, and their text features."""

    def __init__(self, episodes: list[Episode], features: Path, device: str):
        text = torch.load(features / "text.pt")
        tasks = sorted({e.task for e in episodes})
        missing = [t for t in tasks if t not in text]
        if missing:
            raise KeyError(
                f"Expected CLIP text features for {missing}; rerun features.py."
            )
        self.text = torch.stack([text[t] for t in tasks]).to(device)
        self.task_index = torch.tensor(
            [tasks.index(e.task) for e in episodes], device=device
        )
        first = np.load(
            feature_path(
                features, episodes[0].kind, episodes[0].tag, episodes[0].episode
            )
        )
        self.tokens = torch.empty(
            (len(episodes), *first.shape), dtype=torch.float16, device=device
        )
        for i, e in enumerate(episodes):
            path = feature_path(features, e.kind, e.tag, e.episode)
            if not path.exists():
                raise FileNotFoundError(
                    f"Expected cached features at {path}; run features.py."
                )
            self.tokens[i] = torch.from_numpy(np.load(path)).to(device)
        self.frames = torch.tensor(
            [feature_indices(end) for end in WINDOW_ENDS], device=device
        )  # [num_windows, clip_frames]

    def clips(self, episode: torch.Tensor, window: torch.Tensor):
        """Clip tokens ``[B, F, T, D]`` (float32) and text ``[B, 512]`` of (episode, window) pairs."""
        frames = self.frames[window]  # [B, F]
        clips = self.tokens[episode.unsqueeze(1), frames].float()
        return clips, self.text[self.task_index[episode]]


def window_table(episodes: list[Episode], device: str) -> dict[str, torch.Tensor]:
    """Every labeled window: its episode index, window index, label, and whether it is real."""
    rows = [
        (i, w, label, e.kind == "real")
        for i, e in enumerate(episodes)
        for w, label in enumerate(e.window_labels)
        if label != IGNORE
    ]
    if not rows:
        raise ValueError("Expected labeled windows, found none.")
    episode, window, label, real = (torch.tensor(c, device=device) for c in zip(*rows))
    return {"episode": episode, "window": window, "label": label.float(), "real": real}


class BalancedSampler:
    """Equal shares of (real, imagined) x (success, failure) windows; empty pools give their share away."""

    def __init__(self, table: dict[str, torch.Tensor], batch_size: int, seed: int):
        self.table = table
        self.generator = torch.Generator(device=table["label"].device).manual_seed(seed)
        pools = []
        for real in (True, False):
            for label in (1.0, 0.0):
                mask = (table["real"] == real) & (table["label"] == label)
                pools.append(torch.nonzero(mask).squeeze(1))
        sizes = [len(p) for p in pools]
        real_share = 0.5 if sum(sizes[2:]) else 1.0
        shares = [real_share / 2] * 2 + [(1 - real_share) / 2] * 2
        self.pools = [
            (p, round(batch_size * s)) for p, s in zip(pools, shares) if len(p) and s
        ]
        logger.info(
            "Train windows (real success, real failure, imagined success, imagined "
            f"failure): {sizes}; per batch {[n for _, n in self.pools]}"
        )

    def sample(self) -> torch.Tensor:
        return torch.cat(
            [
                pool[
                    torch.randint(
                        len(pool), (n,), generator=self.generator, device=pool.device
                    )
                ]
                for pool, n in self.pools
            ]
        )


def lr_at(step: int, args: argparse.Namespace) -> float:
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    progress = (step - args.warmup) / max(1, args.steps - args.warmup)
    return args.lr * 0.5 * (1 + math.cos(math.pi * progress))


@torch.no_grad()
def window_probs(
    model: SuccessHead,
    bank: FeatureBank,
    episode: torch.Tensor,
    window: torch.Tensor,
    batch: int = 1024,
) -> torch.Tensor:
    model.eval()
    out = []
    for start in range(0, len(episode), batch):
        clips, text = bank.clips(
            episode[start : start + batch], window[start : start + batch]
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(torch.sigmoid(model(clips, text).float()))
    model.train()
    return torch.cat(out)


def balanced_accuracy(probs: torch.Tensor, labels: torch.Tensor) -> dict[str, float]:
    pred = probs > 0.5
    pos, neg = labels == 1, labels == 0
    tpr = (pred & pos).sum().item() / max(1, pos.sum().item())
    tnr = (~pred & neg).sum().item() / max(1, neg.sum().item())
    return {"tpr": tpr, "tnr": tnr, "balanced": (tpr + tnr) / 2, "n": len(labels)}


def evaluate(
    model: SuccessHead, bank: FeatureBank, table: dict[str, torch.Tensor]
) -> dict:
    probs = window_probs(model, bank, table["episode"], table["window"])
    out = {}
    for name, mask in (("real", table["real"]), ("imagined", ~table["real"])):
        if mask.any():
            out[name] = balanced_accuracy(probs[mask], table["label"][mask])
    out["score"] = float(np.mean([v["balanced"] for v in out.values()]))
    out["loss"] = F.binary_cross_entropy(
        probs.clamp(1e-6, 1 - 1e-6), table["label"]
    ).item()
    return out


def main() -> None:
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    sources = load_sources(args.sources)
    episodes, counts = build_episodes(sources, args.split_seed, args.imagined_labels)
    save_table(episodes, out / "episodes.jsonl")
    logger.info(f"Imagined label counts: {counts}")

    # Dropped imagined episodes have no labeled window; judge.py still scores them.
    labeled = [e for e in episodes if e.label_source != "dropped"]
    train = [e for e in labeled if e.split == "train"]
    val = [e for e in labeled if e.split == "val"]
    features = Path(sources["features"])
    train_bank = FeatureBank(train, features, args.device)
    val_bank = FeatureBank(val, features, args.device)
    train_table = window_table(train, args.device)
    val_table = window_table(val, args.device)
    sampler = BalancedSampler(train_table, args.batch_size, args.seed)

    cfg = HeadConfig(dropout=args.dropout)
    model = SuccessHead(cfg).to(args.device)
    logger.info(f"Head: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M params")
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    (out / "config.json").write_text(
        json.dumps(
            {"args": vars(args), "head": asdict(cfg), "sources": sources}, indent=2
        )
    )

    best, stale, started = -1.0, 0, time.time()
    metrics = open(out / "metrics.jsonl", "w")
    for step in range(args.steps):
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step, args)
        rows = sampler.sample()
        clips, text = train_bank.clips(
            train_table["episode"][rows], train_table["window"][rows]
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(clips, text).float()
        loss = F.binary_cross_entropy_with_logits(logits, train_table["label"][rows])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()

        if (step + 1) % args.eval_every == 0 or step + 1 == args.steps:
            result = evaluate(model, val_bank, val_table)
            row = {
                "step": step + 1,
                "train_loss": loss.item(),
                "grad_norm": grad_norm.item(),
                "lr": lr_at(step, args),
                "val": result,
                "minutes": (time.time() - started) / 60,
            }
            metrics.write(json.dumps(row) + "\n")
            metrics.flush()
            logger.info(
                f"step {step + 1}: train loss {loss.item():.4f}, val score "
                f"{result['score']:.4f} "
                + " ".join(
                    f"{k} TPR {v['tpr']:.3f} TNR {v['tnr']:.3f}"
                    for k, v in result.items()
                    if isinstance(v, dict)
                )
            )
            if result["score"] > best:
                best, stale = result["score"], 0
                torch.save(
                    {
                        "model": model.state_dict(),
                        "head": asdict(cfg),
                        "step": step + 1,
                        "val": result,
                    },
                    out / "best.pt",
                )
            else:
                stale += 1
                if stale >= args.patience:
                    logger.info(
                        f"Stopping at step {step + 1}: no gain in {stale} evaluations"
                    )
                    break
    metrics.close()
    logger.info(f"Best val score {best:.4f}; checkpoint {out / 'best.pt'}")


if __name__ == "__main__":
    main()
