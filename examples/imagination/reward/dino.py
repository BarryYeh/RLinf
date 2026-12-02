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

"""DINO success head: a transformer over frozen DINOv3 clip tokens and a CLIP text token.

A clip is ``CLIP_FRAMES`` frames ``--frame-stride`` steps apart (default
``FRAME_STRIDE``; ``best.pt`` records it), one ending every ``WINDOW_SPACING`` steps. Each frame is the DINOv3 ViT-S/16 CLS token plus its
16 x 16 patch grid pooled to 8 x 8; the instruction is the CLIP text
``pooler_output`` the Multitask DiT conditions on. DINOv3 is gated on the Hugging
Face Hub: set ``HF_TOKEN`` when ``HF_HOME`` does not hold the login token.

Training caches the frame tokens of every episode in the sources file
(``<features>/<kind>_<tag>/<episode>.npy``, float16) and the text features
(``<features>/text.pt``), then trains the head on train-split windows: each batch
is half real and half generated (imagined or WM-replay) windows, each half half
successes, or all real when there are no generated ones. The checkpoint with the best
val balanced accuracy (mean over real and generated) is ``best.pt``.
"""

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset

from examples.imagination.reward import logger
from examples.imagination.reward.data import (
    FRAME_STRIDE,
    IGNORE,
    WINDOW_SPACING,
    Episode,
    build_episodes,
    feature_indices,
    feature_path,
    load_sources,
    num_feature_frames,
    save_table,
    window_ends,
)
from examples.imagination.reward.model import BaseRewardModel

DINO = "facebook/dinov3-vits16-pretrain-lvd1689m"
CLIP_TEXT = "openai/clip-vit-base-patch16"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
NUM_REGISTERS = 4
POOLED_GRID = 8


@dataclass
class HeadConfig:
    frames: int = 8
    tokens_per_frame: int = 65
    feature_dim: int = 384
    text_dim: int = 512
    width: int = 384
    depth: int = 4
    heads: int = 6
    mlp_ratio: int = 4
    dropout: float = 0.1


class SuccessHead(nn.Module):
    """Success logit of clips ``[B, frames, tokens, feature_dim]`` and instructions ``[B, text_dim]``."""

    def __init__(self, cfg: HeadConfig):
        super().__init__()
        self.cfg = cfg
        self.frame_in = nn.Sequential(
            nn.LayerNorm(cfg.feature_dim), nn.Linear(cfg.feature_dim, cfg.width)
        )
        self.text_in = nn.Sequential(
            nn.LayerNorm(cfg.text_dim), nn.Linear(cfg.text_dim, cfg.width)
        )
        self.frame_embed = nn.Parameter(torch.zeros(cfg.frames, 1, cfg.width))
        self.position_embed = nn.Parameter(
            torch.zeros(1, cfg.tokens_per_frame, cfg.width)
        )
        self.text_embed = nn.Parameter(torch.zeros(1, 1, cfg.width))
        self.cls = nn.Parameter(torch.zeros(1, 1, cfg.width))
        for p in (self.frame_embed, self.position_embed, self.text_embed, self.cls):
            nn.init.trunc_normal_(p, std=0.02)
        layer = nn.TransformerEncoderLayer(
            cfg.width,
            cfg.heads,
            cfg.width * cfg.mlp_ratio,
            cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(
            layer, cfg.depth, norm=nn.LayerNorm(cfg.width), enable_nested_tensor=False
        )
        self.out = nn.Linear(cfg.width, 1)

    def forward(self, clips: torch.Tensor, text: torch.Tensor) -> torch.Tensor:
        b, f, t, _ = clips.shape
        if (f, t) != (self.cfg.frames, self.cfg.tokens_per_frame):
            raise ValueError(
                f"Expected clips of {self.cfg.frames} frames x "
                f"{self.cfg.tokens_per_frame} tokens, got {f} x {t}."
            )
        x = self.frame_in(clips) + self.frame_embed + self.position_embed
        text_token = self.text_in(text).unsqueeze(1) + self.text_embed
        x = torch.cat([self.cls.expand(b, -1, -1), text_token, x.flatten(1, 2)], dim=1)
        return self.out(self.blocks(x)[:, 0]).squeeze(-1)


def head_autocast(device: str | torch.device) -> torch.autocast:
    kind = torch.device(device).type
    return torch.autocast(kind, dtype=torch.bfloat16, enabled=kind == "cuda")


def load_dino(device: str) -> nn.Module:
    from transformers import AutoModel

    return AutoModel.from_pretrained(DINO).to(device).eval()


def load_text_encoder(device: str):
    from transformers import AutoTokenizer, CLIPTextModel

    tokenizer = AutoTokenizer.from_pretrained(CLIP_TEXT)
    return tokenizer, CLIPTextModel.from_pretrained(CLIP_TEXT).to(device).eval()


@torch.no_grad()
def text_features(tokenizer, text_model: nn.Module, tasks: list[str]) -> torch.Tensor:
    device = next(text_model.parameters()).device
    tokens = tokenizer(tasks, padding=True, truncation=True, return_tensors="pt")
    return text_model(**tokens.to(device)).pooler_output


def frame_tokens(model: nn.Module, frames: torch.Tensor) -> torch.Tensor:
    """uint8 ``[N, H, W, 3]`` to CLS + pooled patch tokens ``[N, 65, D]``."""
    mean = torch.tensor(IMAGENET_MEAN, device=frames.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=frames.device).view(1, 3, 1, 1)
    x = (frames.permute(0, 3, 1, 2).float() / 255.0 - mean) / std
    hidden = model(pixel_values=x).last_hidden_state
    cls, patches = hidden[:, :1], hidden[:, 1 + NUM_REGISTERS :]
    side = int(patches.shape[1] ** 0.5)
    if side * side != patches.shape[1]:
        raise ValueError(
            f"Expected a square patch grid, got {patches.shape[1]} patches."
        )
    grid = patches.transpose(1, 2).reshape(len(x), -1, side, side)
    pooled = F.adaptive_avg_pool2d(grid, POOLED_GRID).flatten(2).transpose(1, 2)
    return torch.cat([cls, pooled], dim=1)


class DinoRewardModel(BaseRewardModel):
    name = "dino"
    consecutive = 1

    def __init__(self, weights: str, device: str = "cuda"):
        """``weights`` is a training output directory holding ``best.pt``."""
        if not weights:
            raise ValueError("Expected --weights, a dino training run, for dino.")
        self.weights, self.device = str(Path(weights).resolve()), device
        checkpoint = torch.load(Path(weights) / "best.pt", map_location=device)
        self.step = checkpoint["step"]
        self.stride = checkpoint.get("frame_stride", FRAME_STRIDE)
        self.head = SuccessHead(HeadConfig(**checkpoint["head"])).to(device).eval()
        self.head.load_state_dict(checkpoint["model"])
        self.dino = load_dino(device)
        self.tokenizer, self.text_model = load_text_encoder(device)
        self.text: dict[str, torch.Tensor] = {}

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "DinoRewardModel":
        return cls(args.weights, args.device)

    def describe(self) -> dict:
        return {
            "weights": self.weights,
            "checkpoint_step": self.step,
            "frame_stride": self.stride,
        }

    @torch.no_grad()
    def score(self, paths: list[Path]) -> list[dict]:
        out = []
        for path in paths:
            with np.load(path) as episode:
                task = str(episode["task"].item())
                frames = episode["frames"][:: self.stride]
                num_steps = len(episode["actions"])
            ends = window_ends(self.stride, num_steps)
            if num_steps % WINDOW_SPACING or not ends:
                raise ValueError(
                    f"Expected a multiple of {WINDOW_SPACING} steps, at least "
                    f"{window_ends(self.stride)[0]}, in {path.name}; got {num_steps}."
                )
            if task not in self.text:
                self.text[task] = text_features(
                    self.tokenizer, self.text_model, [task]
                )[0]
            # float16 like the cached tokens the head trained on
            tokens = frame_tokens(self.dino, torch.from_numpy(frames).to(self.device))
            tokens = tokens.half().float()
            clips = torch.stack(
                [tokens[feature_indices(end, self.stride)] for end in ends]
            )
            text = self.text[task].expand(len(ends), -1)
            with head_autocast(self.device):
                probs = torch.sigmoid(self.head(clips, text).float()).cpu().numpy()
            out.append({"steps": ends, "success_prob": probs})
        return out

    @classmethod
    def add_train_args(cls, parser: argparse.ArgumentParser) -> None:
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
        parser.add_argument("--frame-stride", type=int, default=FRAME_STRIDE)
        parser.add_argument("--seed", type=int, default=0)
        parser.add_argument("--split-seed", type=int, default=0)
        parser.add_argument(
            "--imagined-labels", choices=["agree", "replay"], default="agree"
        )
        parser.add_argument("--encode-batch-episodes", type=int, default=4)
        parser.add_argument("--encode-workers", type=int, default=12)

    @classmethod
    def train(cls, args: argparse.Namespace) -> None:
        train_head(args)


class FrameDataset(Dataset):
    def __init__(self, jobs: list[tuple[str, Path]], stride: int):
        self.jobs, self.stride = jobs, stride

    def __len__(self) -> int:
        return len(self.jobs)

    def __getitem__(self, i: int):
        npz, out = self.jobs[i]
        with np.load(npz) as episode:
            frames = episode["frames"][:: self.stride]
        if len(frames) != num_feature_frames(self.stride):
            raise ValueError(
                f"Expected {num_feature_frames(self.stride)} frames at stride "
                f"{self.stride} in {npz}, got {len(frames)}."
            )
        # numpy, not a tensor: worker tensors pass through /dev/shm, which can run out
        return np.ascontiguousarray(frames), str(out)


@torch.no_grad()
def cache_text(tasks: list[str], out: Path, device: str) -> None:
    known = torch.load(out) if out.exists() else {}
    new = sorted(set(tasks) - set(known))
    if not new:
        return
    tokenizer, model = load_text_encoder(device)
    known.update(dict(zip(new, text_features(tokenizer, model, new).float().cpu())))
    torch.save(known, out)
    logger.info(f"Cached CLIP text features of {len(new)} new instructions in {out}")


@torch.no_grad()
def cache_features(
    episodes: list[Episode],
    features: Path,
    device: str,
    batch_episodes: int,
    workers: int,
    stride: int,
) -> None:
    features.mkdir(parents=True, exist_ok=True)
    cache_text([e.task for e in episodes], features / "text.pt", device)
    jobs = []
    for e in episodes:
        out = feature_path(features, e.kind, e.tag, e.episode)
        if not out.exists():
            jobs.append((e.npz, out))
    logger.info(f"{len(jobs)} episodes to encode, {len(episodes) - len(jobs)} cached")
    if not jobs:
        return
    model = load_dino(device)
    loader = DataLoader(
        FrameDataset(jobs, stride),
        batch_size=batch_episodes,
        num_workers=workers,
        collate_fn=lambda batch: batch,
        timeout=600,
    )
    done, per_episode = 0, num_feature_frames(stride)
    for batch in loader:
        frames = torch.from_numpy(np.concatenate([f for f, _ in batch])).to(device)
        tokens = frame_tokens(model, frames).cpu().numpy().astype(np.float16)
        for i, (_, out) in enumerate(batch):
            Path(out).parent.mkdir(parents=True, exist_ok=True)
            part = tokens[i * per_episode : (i + 1) * per_episode]
            tmp = Path(out).with_suffix(".tmp.npy")
            np.save(tmp, part)
            tmp.rename(out)
        done += len(batch)
        if done % 200 < batch_episodes:
            logger.info(f"{done}/{len(jobs)} episodes encoded")
    logger.info(f"Encoded {done} episodes into {features}")


class FeatureBank:
    """Cached frame tokens and text features of a set of episodes on one device."""

    def __init__(
        self, episodes: list[Episode], features: Path, device: str, stride: int
    ):
        text = torch.load(features / "text.pt")
        tasks = sorted({e.task for e in episodes})
        missing = [t for t in tasks if t not in text]
        if missing:
            raise KeyError(f"Expected CLIP text features for {missing}.")
        self.text = torch.stack([text[t] for t in tasks]).to(device)
        self.task_index = torch.tensor(
            [tasks.index(e.task) for e in episodes], device=device
        )
        first = np.load(
            feature_path(
                features, episodes[0].kind, episodes[0].tag, episodes[0].episode
            )
        )
        if len(first) != num_feature_frames(stride):
            raise ValueError(
                f"Expected {num_feature_frames(stride)} cached frames (stride {stride}) "
                f"per episode in {features}, got {len(first)}; use a features "
                "directory of this stride."
            )
        self.tokens = torch.empty(
            (len(episodes), *first.shape), dtype=torch.float16, device=device
        )
        for i, e in enumerate(episodes):
            path = feature_path(features, e.kind, e.tag, e.episode)
            if not path.exists():
                raise FileNotFoundError(f"Expected cached features at {path}.")
            self.tokens[i] = torch.from_numpy(np.load(path)).to(device)
        self.frames = torch.tensor(
            [feature_indices(end, stride) for end in window_ends(stride)],
            device=device,
        )

    def clips(self, episode: torch.Tensor, window: torch.Tensor):
        """Clip tokens ``[B, F, T, D]`` and text ``[B, 512]`` of (episode, window) pairs."""
        clips = self.tokens[episode.unsqueeze(1), self.frames[window]].float()
        return clips, self.text[self.task_index[episode]]


def window_table(episodes: list[Episode], device: str) -> dict[str, torch.Tensor]:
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
    """Equal shares of (real, imagined) x (success, failure) windows; empty pools give theirs away."""

    def __init__(self, table: dict[str, torch.Tensor], batch_size: int, seed: int):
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
        with head_autocast(clips.device):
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


def train_head(args: argparse.Namespace) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    sources = load_sources(args.sources)
    episodes, counts = build_episodes(
        sources, args.split_seed, args.imagined_labels, args.frame_stride
    )
    save_table(episodes, out / "episodes.jsonl")
    logger.info(f"Imagined label counts: {counts}")
    features = Path(sources["features"])
    cache_features(
        episodes,
        features,
        args.device,
        args.encode_batch_episodes,
        args.encode_workers,
        args.frame_stride,
    )

    labeled = [e for e in episodes if e.label_source != "dropped"]
    train = [e for e in labeled if e.split == "train"]
    val = [e for e in labeled if e.split == "val"]
    train_bank = FeatureBank(train, features, args.device, args.frame_stride)
    val_bank = FeatureBank(val, features, args.device, args.frame_stride)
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
        with head_autocast(args.device):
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
                        "frame_stride": args.frame_stride,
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
