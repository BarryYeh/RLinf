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

"""Cache frozen DINOv3 frame tokens and CLIP text features for every source episode.

For each episode of the sources file (see ``data.py``), every ``FRAME_STRIDE``-th
frame goes through DINOv3 ViT-S/16 at its native 256 x 256: the CLS token plus the
16 x 16 patch grid average-pooled to 8 x 8, ``[121, 65, 384]`` float16, saved as
``<features>/<kind>_<tag>/<episode>.npy``. Existing files are skipped, so a rerun
only adds new episodes. ``text.pt`` maps each instruction to the 512-d
``pooler_output`` of the frozen CLIP text encoder the Multitask DiT conditions on.

DINOv3 is gated on the Hugging Face Hub: set ``HF_TOKEN`` when ``HF_HOME`` is not
the directory holding the login token.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from examples.imagination.classifier.data import (
    FRAME_STRIDE,
    NUM_FEATURE_FRAMES,
    build_episodes,
    feature_path,
    load_sources,
)
from rlinf.utils.logging import get_logger

logger = get_logger()

DINO = "facebook/dinov3-vits16-pretrain-lvd1689m"
CLIP_TEXT = "openai/clip-vit-base-patch16"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
NUM_REGISTERS = 4
POOLED_GRID = 8


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", required=True)
    parser.add_argument("--batch-episodes", type=int, default=4)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


class FrameDataset(Dataset):
    """Every ``FRAME_STRIDE``-th frame of each episode, uint8 ``[121, H, W, 3]``."""

    def __init__(self, jobs: list[tuple[str, Path]]):
        self.jobs = jobs

    def __len__(self) -> int:
        return len(self.jobs)

    def __getitem__(self, i: int):
        npz, out = self.jobs[i]
        with np.load(npz) as episode:
            frames = episode["frames"][::FRAME_STRIDE]
        if len(frames) != NUM_FEATURE_FRAMES:
            raise ValueError(
                f"Expected {NUM_FEATURE_FRAMES} frames at stride {FRAME_STRIDE} in "
                f"{npz}, got {len(frames)}."
            )
        return torch.from_numpy(np.ascontiguousarray(frames)), str(out)


def frame_tokens(model, frames: torch.Tensor) -> torch.Tensor:
    """uint8 ``[N, H, W, 3]`` to CLS + pooled patch tokens ``[N, 65, D]``."""
    mean = torch.tensor(IMAGENET_MEAN, device=frames.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=frames.device).view(1, 3, 1, 1)
    x = (frames.permute(0, 3, 1, 2).float() / 255.0 - mean) / std
    hidden = model(pixel_values=x).last_hidden_state  # [N, 1 + R + P, D]
    cls, patches = hidden[:, :1], hidden[:, 1 + NUM_REGISTERS :]
    side = int(patches.shape[1] ** 0.5)
    if side * side != patches.shape[1]:
        raise ValueError(
            f"Expected a square patch grid, got {patches.shape[1]} patches."
        )
    grid = patches.transpose(1, 2).reshape(len(x), -1, side, side)
    pooled = F.adaptive_avg_pool2d(grid, POOLED_GRID).flatten(2).transpose(1, 2)
    return torch.cat([cls, pooled], dim=1)


@torch.no_grad()
def cache_text(tasks: list[str], out: Path, device: str) -> None:
    from transformers import AutoTokenizer, CLIPTextModel

    known = torch.load(out) if out.exists() else {}
    new = sorted(set(tasks) - set(known))
    if not new:
        return
    tokenizer = AutoTokenizer.from_pretrained(CLIP_TEXT)
    model = CLIPTextModel.from_pretrained(CLIP_TEXT).to(device).eval()
    tokens = tokenizer(new, padding=True, truncation=True, return_tensors="pt").to(
        device
    )
    features = model(**tokens).pooler_output.float().cpu()
    known.update(dict(zip(new, features)))
    torch.save(known, out)
    logger.info(f"Cached CLIP text features of {len(new)} new instructions in {out}")


@torch.no_grad()
def main() -> None:
    args = parse_args()
    from transformers import AutoModel

    sources = load_sources(args.sources)
    features = Path(sources["features"])
    features.mkdir(parents=True, exist_ok=True)
    episodes, counts = build_episodes(sources)
    logger.info(f"{len(episodes)} labeled episodes; imagined label counts {counts}")
    cache_text([e.task for e in episodes], features / "text.pt", args.device)

    jobs = []
    for e in episodes:
        out = feature_path(features, e.kind, e.tag, e.episode)
        if not out.exists():
            jobs.append((e.npz, out))
    logger.info(f"{len(jobs)} episodes to encode, {len(episodes) - len(jobs)} cached")
    if not jobs:
        return
    model = AutoModel.from_pretrained(DINO).to(args.device).eval()
    loader = DataLoader(
        FrameDataset(jobs),
        batch_size=args.batch_episodes,
        num_workers=args.workers,
        collate_fn=lambda batch: batch,
    )
    done = 0
    for batch in loader:
        frames = torch.cat([f for f, _ in batch]).to(args.device, non_blocking=True)
        tokens = frame_tokens(model, frames).cpu().numpy().astype(np.float16)
        for i, (_, out) in enumerate(batch):
            Path(out).parent.mkdir(parents=True, exist_ok=True)
            part = tokens[i * NUM_FEATURE_FRAMES : (i + 1) * NUM_FEATURE_FRAMES]
            tmp = Path(out).with_suffix(".tmp.npy")
            np.save(tmp, part)
            tmp.rename(out)
        done += len(batch)
        if done % 200 < args.batch_episodes:
            logger.info(f"{done}/{len(jobs)} episodes encoded")
    logger.info(f"Encoded {done} episodes into {features}")


if __name__ == "__main__":
    main()
