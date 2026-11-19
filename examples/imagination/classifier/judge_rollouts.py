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

"""Label any rollout run with a trained success head, as ``robometer_judge.py`` does.

Encodes each episode in ``<rollouts>/episodes/*.npz`` with the frozen DINOv3 and CLIP
text encoders (as ``features.py`` caches them), scores a clip ending every 8 steps,
and calls the episode a success when ``--consecutive`` clips in a row score above
``--threshold``; ``success_step`` is the last frame of the first of them. Writes
``classifier_judge.jsonl`` and ``classifier_judge_summary.json`` to ``<rollouts>``,
with the fields ``export_imagined.py --labels`` reads.

DINOv3 is gated on the Hugging Face Hub: set ``HF_TOKEN`` when ``HF_HOME`` is not
the directory holding the login token.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from examples.imagination.classifier.data import (
    FIRST_END,
    FRAME_STRIDE,
    WINDOW_SPACING,
    feature_indices,
)
from examples.imagination.classifier.features import CLIP_TEXT, DINO, frame_tokens
from examples.imagination.classifier.model import HeadConfig, SuccessHead
from examples.imagination.robometer_judge import success_window
from rlinf.utils.logging import get_logger

logger = get_logger()

RECORD_KEYS = ("state_id", "task_id", "trial_id", "rerun", "task")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--head", required=True, help="A train.py output directory.")
    parser.add_argument(
        "--rollouts", required=True, help="Directory with episodes/*.npz."
    )
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--consecutive", type=int, default=3)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


@torch.no_grad()
def main() -> None:
    args = parse_args()
    from transformers import AutoModel, AutoTokenizer, CLIPTextModel

    checkpoint = torch.load(Path(args.head) / "best.pt", map_location=args.device)
    head = SuccessHead(HeadConfig(**checkpoint["head"])).to(args.device).eval()
    head.load_state_dict(checkpoint["model"])
    dino = AutoModel.from_pretrained(DINO).to(args.device).eval()
    tokenizer = AutoTokenizer.from_pretrained(CLIP_TEXT)
    text_model = CLIPTextModel.from_pretrained(CLIP_TEXT).to(args.device).eval()
    text_cache: dict[str, torch.Tensor] = {}

    rollouts = Path(args.rollouts)
    paths = sorted((rollouts / "episodes").glob("*.npz"))
    logger.info(f"Judging {len(paths)} episodes in {rollouts} with {args.head}")
    rows = []
    for path in paths:
        with np.load(path) as episode:
            record = {k: episode[k].item() for k in RECORD_KEYS}
            frames = episode["frames"][::FRAME_STRIDE]
            num_steps = len(episode["actions"])
        if num_steps % WINDOW_SPACING or num_steps < FIRST_END:
            raise ValueError(
                f"Expected a multiple of {WINDOW_SPACING} steps, at least {FIRST_END}, "
                f"in {path.name}; got {num_steps}."
            )
        ends = list(range(FIRST_END, num_steps + 1, WINDOW_SPACING))
        task = str(record["task"])
        if task not in text_cache:
            tokens = tokenizer(
                [task], padding=True, truncation=True, return_tensors="pt"
            )
            text_cache[task] = text_model(**tokens.to(args.device)).pooler_output[0]
        # Rounded to float16 as features.py caches the tokens the head trained on.
        tokens = frame_tokens(dino, torch.from_numpy(frames).to(args.device))
        tokens = tokens.half().float()
        clips = torch.stack([tokens[feature_indices(end)] for end in ends])
        text = text_cache[task].expand(len(ends), -1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            probs = torch.sigmoid(head(clips, text).float()).cpu().numpy()
        start = success_window(probs, args.threshold, args.consecutive)
        rows.append(
            {
                "episode": path.stem,
                **record,
                "steps": ends,
                "success_prob": [float(p) for p in probs],
                "success": start >= 0,
                "success_step": ends[start] if start >= 0 else -1,
                "mean_score": float(probs.mean()),
            }
        )
    with open(rollouts / "classifier_judge.jsonl", "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    per_task = {}
    for task_id in sorted({r["task_id"] for r in rows}):
        task_rows = [r for r in rows if r["task_id"] == task_id]
        per_task[task_id] = float(np.mean([r["success"] for r in task_rows]))
    summary = {
        "head": str(Path(args.head).resolve()),
        "checkpoint_step": checkpoint["step"],
        "episodes": len(rows),
        "success_rate": float(np.mean([r["success"] for r in rows])),
        "per_task": per_task,
    }
    (rollouts / "classifier_judge_summary.json").write_text(
        json.dumps(summary, indent=2)
    )
    logger.info(f"Success rate {summary['success_rate']:.3f} over {len(rows)} episodes")


if __name__ == "__main__":
    main()
