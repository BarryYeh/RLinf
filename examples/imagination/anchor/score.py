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

"""FIPER's failure scores of real episodes, the methods ``fit.py --method`` picks.

A score rates every chunk boundary of every episode of a ``collect_rollouts.py`` run
from what the policy saw there: its frame history and the instruction. Higher means
closer to failing. As in FIPER, where every task is its own dataset, a score is fitted
per task on that task's calibration successes (``fit``), saved in the detector
directory, and then applied unchanged to any run (``score``). ``SCORES`` maps a method
name to its class; a new method subclasses ``AnchorScore`` and is added there.
"""

import argparse
import copy
import json
import os
from abc import ABC, abstractmethod
from pathlib import Path
from typing import ClassVar, Iterator

import numpy as np
import torch
from torch import nn

from rlinf.utils.logging import get_logger

from ..common import episode_name, load_policy, load_records

logger = get_logger()


class RealRun:
    """A finished ``collect_rollouts.py`` run, read at its chunk boundaries.

    Boundary ``c`` is the policy call before step ``c * chunk``; every episode has
    ``num_chunks`` of them.
    """

    def __init__(self, path: str, chunk: int):
        self.path = Path(path)
        self.records = load_records(self.path)
        self.chunk = chunk
        with np.load(self.episode_path(self.records[0])) as episode:
            num_steps = len(episode["actions"])
        if num_steps % chunk:
            raise ValueError(
                f"Expected episodes of {self.path} a multiple of {chunk} steps, got "
                f"{num_steps}."
            )
        self.num_chunks = num_steps // chunk

    @property
    def names(self) -> list[str]:
        return [episode_name(r) for r in self.records]

    def episode_path(self, record: dict) -> Path:
        return self.path / "episodes" / f"{episode_name(record)}.npz"

    def pre_success_chunks(self, record: dict) -> int:
        """How many leading chunks a successful episode acts before its first success."""
        return min(-(-record["first_success_step"] // self.chunk), self.num_chunks)

    def length(self, record: dict) -> int:
        """The chunks FIPER scores: a success ends at its first success."""
        return self.pre_success_chunks(record) if record["success"] else self.num_chunks

    def task_episodes(self) -> dict[int, np.ndarray]:
        """Each task's episode indices."""
        tasks = np.array([r["task_id"] for r in self.records])
        return {int(t): np.flatnonzero(tasks == t) for t in np.unique(tasks)}

    def boundaries(
        self, n_obs_steps: int, episodes_per_call: int
    ) -> Iterator[tuple[int, np.ndarray, list[str]]]:
        """Yield ``(first episode, histories, instructions)`` for consecutive episodes.

        ``histories`` is ``[episodes * num_chunks, n_obs_steps, H, W, 3]``,
        episode-major; a fresh history repeats the reset frame, as ``FrameHistory``
        does.
        """
        calls = np.arange(self.num_chunks)[:, None] + np.arange(1 - n_obs_steps, 1)
        frame_ids = np.clip(calls, 0, None) * self.chunk
        for start in range(0, len(self.records), episodes_per_call):
            histories, instructions = [], []
            for record in self.records[start : start + episodes_per_call]:
                with np.load(self.episode_path(record)) as episode:
                    frames = episode["frames"]
                    if len(frames) != self.num_chunks * self.chunk + 1:
                        raise ValueError(
                            f"Expected {self.num_chunks * self.chunk + 1} frames in "
                            f"{self.episode_path(record)}, got {len(frames)}."
                        )
                    histories.append(frames[frame_ids])
                    instructions += [str(episode["task"])] * self.num_chunks
            yield start, np.concatenate(histories), instructions


def save_run_cache(path: Path, run: RealRun, meta: dict, **arrays: np.ndarray) -> None:
    """Save ``arrays`` computed from ``run``'s episodes with the settings ``meta``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, names=np.array(run.names), meta=json.dumps(meta), **arrays)
    logger.info(f"Wrote {path}")


def load_run_cache(path: Path, run: RealRun, meta: dict, key: str) -> np.ndarray | None:
    """The array ``key`` of a ``save_run_cache`` file, or None without the file.

    Raises:
        ValueError: The file was computed with other settings or episodes.
    """
    if not path.exists():
        return None
    with np.load(path) as cached:
        found = json.loads(str(cached["meta"]))
        if found != meta or list(cached["names"]) != run.names:
            raise ValueError(
                f"Expected {path} computed with {meta} on the episodes of {run.path}, "
                f"found {found}; delete it to recompute."
            )
        logger.info(f"Loaded {key} from {path}")
        return cached[key]


class AnchorScore(ABC):
    """A failure score fitted per task. Subclasses set ``name`` and implement the
    methods below.

    ``args`` holds the shared ``ckpt``, ``model_cfg``, ``batch_size`` and ``seed``,
    plus the score's own options; ``detector`` is the directory its fitted state is
    saved in and loaded from.
    """

    name: ClassVar[str]

    def __init__(self, args: argparse.Namespace, detector: Path):
        self.args = args
        self.detector = Path(detector)

    @staticmethod
    @abstractmethod
    def add_args(group: argparse._ArgumentGroup) -> None:
        """Add the score's options, each prefixed with ``--<name>-``."""

    @abstractmethod
    def settings(self) -> dict:
        """The score's options, saved with the detector."""

    @abstractmethod
    def fit(
        self, run: RealRun, calibration: dict[int, np.ndarray], cache_dir: Path
    ) -> tuple[np.ndarray, dict]:
        """Fit each task of ``calibration`` (task: calibration episode indices of
        ``run``) and save it in ``detector``; return ``run``'s scores, as ``score``
        does, and a summary of the fit per task."""

    @abstractmethod
    def score(self, run: RealRun, cache_dir: Path) -> np.ndarray:
        """``[episodes, num_chunks]`` scores in ``run.records`` order; NaN for tasks
        without a fitted model. ``cache_dir`` holds per-run intermediates."""


def histogram_entropy(points: np.ndarray, cell: np.ndarray) -> np.ndarray:
    """FIPER's ACE estimator (``EntropyEval._entropy_endpoints``) for ``points``
    ``[..., samples, dims]``.

    The samples fall into a grid of ``cell``-sized cells that starts 1% of their
    spread below their minimum; returns the Shannon entropy (bits) of the cell
    counts, ``[...]``. Departs from FIPER: ``entropy_eval.py:89-90`` shifts the z cell
    index down twice; here every axis shifts once.
    """
    low, high = points.min(axis=-2, keepdims=True), points.max(axis=-2, keepdims=True)
    cells = np.floor((points - (low - 0.01 * (high - low))) / cell).astype(np.int64)
    base = int(cells.max()) + 1
    keys = np.zeros(cells.shape[:-1], dtype=np.int64)
    for d in range(cells.shape[-1]):
        keys = keys * base + cells[..., d]
    # Each sample's share of its cell; averaging -log2(share) over samples is the
    # entropy of the cell distribution.
    shares = (keys[..., :, None] == keys[..., None, :]).mean(axis=-1)
    return -np.log2(shares).mean(axis=-1)


class ActionChunkEntropy(AnchorScore):
    """FIPER's action-chunk entropy (ACE), ``evaluation/method_eval_classes/
    entropy_eval.py``.

    At each boundary the policy draws ``--ace-samples`` chunks over its whole
    horizon. The cumulative sum of their xyz deltas is the end-effector path from
    the boundary, FIPER's position trajectory for velocity actions without states.
    At each horizon step the samples fall into cells of ``--ace-cell-size`` (FIPER's
    ``cellsize_factor``) times each axis's range over the task's calibration paths (a
    zero range takes the largest), and the score is the mean over steps of the
    entropy of the cell counts.

    A run's sampled paths are kept in ``ace_paths.npz`` in its cache directory and
    reused while the checkpoint, seed, samples, batch size and episodes match.
    """

    name = "ace"

    @staticmethod
    def add_args(group: argparse._ArgumentGroup) -> None:
        group.add_argument(
            "--ace-samples", type=int, default=32, help="Chunks drawn per boundary."
        )
        group.add_argument(
            "--ace-cell-size",
            type=float,
            default=0.03,
            help="Histogram cell size as a fraction of each axis's range.",
        )

    def settings(self) -> dict:
        return {"samples": self.args.ace_samples, "cell_size": self.args.ace_cell_size}

    def fit(
        self, run: RealRun, calibration: dict[int, np.ndarray], cache_dir: Path
    ) -> tuple[np.ndarray, dict]:
        paths = self._paths(run, cache_dir)  # [E, C, H, S, 3]
        cells = {}
        for task, episodes in calibration.items():
            points = np.concatenate(
                [
                    paths[i, : run.pre_success_chunks(run.records[i])].reshape(-1, 3)
                    for i in episodes
                ]
            )
            spread = points.max(axis=0) - points.min(axis=0)
            spread = np.where(spread > 0, spread, spread.max())
            cells[task] = (spread * self.args.ace_cell_size).tolist()
            logger.info(f"ace: task {task} cell size {np.round(cells[task], 4)}")
        self.detector.mkdir(parents=True, exist_ok=True)
        (self.detector / "ace.json").write_text(json.dumps(cells, indent=1))
        return self._apply(run, paths, cells), {
            str(t): {"cell": c} for t, c in cells.items()
        }

    def score(self, run: RealRun, cache_dir: Path) -> np.ndarray:
        cells = json.loads((self.detector / "ace.json").read_text())
        cells = {int(t): c for t, c in cells.items()}
        return self._apply(run, self._paths(run, cache_dir), cells)

    @staticmethod
    def _apply(run: RealRun, paths: np.ndarray, cells: dict[int, list]) -> np.ndarray:
        scores = np.full((len(run.records), run.num_chunks), np.nan)
        for task, episodes in run.task_episodes().items():
            if task in cells:
                cell = np.array(cells[task])
                scores[episodes] = histogram_entropy(paths[episodes], cell).mean(
                    axis=-1
                )
        return scores

    def _paths(self, run: RealRun, cache_dir: Path) -> np.ndarray:
        """The sampled paths, from ``ace_paths.npz`` in ``cache_dir`` or sampled and
        saved there."""
        args = self.args
        cache = Path(cache_dir) / "ace_paths.npz"
        meta = {
            "ckpt": os.path.abspath(args.ckpt),
            "seed": args.seed,
            "samples": args.ace_samples,
            "batch_size": args.batch_size,
        }
        paths = load_run_cache(cache, run, meta, "paths")
        if paths is None:
            paths = self._sample_paths(run)
            save_run_cache(cache, run, meta, paths=paths)
        return paths

    def _sample_paths(self, run: RealRun) -> np.ndarray:
        """``[episodes, num_chunks, horizon, samples, 3]`` xyz paths from each boundary."""
        args, samples = self.args, self.args.ace_samples
        policy = load_policy(args.model_cfg, args.ckpt)
        generator = torch.Generator(device="cuda").manual_seed(args.seed)
        per_call = max(1, args.batch_size // (run.num_chunks * samples))
        paths = np.zeros(
            (len(run.records), run.num_chunks, policy.cfg.horizon, samples, 3),
            dtype=np.float32,
        )
        for start, histories, tasks in run.boundaries(policy.cfg.n_obs_steps, per_call):
            actions = policy.sample_actions(
                torch.from_numpy(histories), tasks, generator, num_samples=samples
            )
            xyz = actions[..., :3].cumsum(dim=1).float().cpu().numpy()
            xyz = xyz.reshape(-1, run.num_chunks, samples, *xyz.shape[1:])
            paths[start : start + len(xyz)] = xyz.transpose(0, 1, 3, 2, 4)
            if (start // per_call) % 50 == 0:
                logger.info(f"ace: sampled {start + len(xyz)}/{len(run.records)}")
        return paths


class RandomNetworkDistillation(nn.Module):
    """FIPER's RND-OE networks (``rnd/rnd_models.py:RND_OE``, ``rnd_loss: l2``); the
    forward is the error.

    The predictor learns to match the frozen, randomly initialized target, so its
    error is small on inputs like its training data.
    """

    def __init__(self, input_dim: int, output_dim: int = 512):
        super().__init__()
        self.target = nn.Sequential(
            nn.Linear(input_dim, 1024),
            nn.LeakyReLU(),
            nn.Linear(1024, 2048),
            nn.LeakyReLU(),
            nn.Linear(2048, 4096),
            nn.LeakyReLU(),
            nn.Linear(4096, output_dim),
        )
        self.predictor = nn.Sequential(
            nn.Linear(input_dim, 1024),
            nn.LeakyReLU(),
            nn.Linear(1024, 2048),
            nn.LeakyReLU(),
            nn.Linear(2048, 4096),
            nn.LeakyReLU(),
            nn.Linear(4096, 2048),
            nn.ReLU(),
            nn.Linear(2048, 1024),
            nn.ReLU(),
            nn.Linear(1024, output_dim),
        )
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.orthogonal_(layer.weight, np.sqrt(2))
                nn.init.zeros_(layer.bias)
        self.target.requires_grad_(False)
        self.distance = nn.PairwiseDistance(p=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.distance(self.predictor(x), self.target(x))


class RndObservationEmbedding(AnchorScore):
    """FIPER's RND-OE: random network distillation on the policy's observation
    embedding, here its denoiser condition (``encode_obs``: frame-history CLS
    features and instruction features).

    Per task, the predictor trains on the boundaries of the task's calibration
    successes before their first success, as FIPER's ``RNDTrainer`` trains on the
    calibration rollouts: a random 10% of those boundaries validates, the best
    validation epoch is kept, and training stops after ``--rnd-patience`` epochs
    without improvement or once validation error exceeds 5 times training error
    after epoch 20. Optimizer and schedule follow ``configs/eval/rnd_parameters.yaml``.
    ``--rnd-weights`` reuses another detector's predictors instead of training.
    """

    name = "rnd_oe"
    LR, LR_MIN, WEIGHT_DECAY, BATCH_SIZE = 1e-4, 1e-6, 1e-5, 256
    TRAIN_RATIO, RATIO_STOP, RATIO_STOP_AFTER = 0.9, 5.0, 20

    @staticmethod
    def add_args(group: argparse._ArgumentGroup) -> None:
        group.add_argument("--rnd-epochs", type=int, default=250)
        group.add_argument("--rnd-patience", type=int, default=7)
        group.add_argument(
            "--rnd-weights",
            default=None,
            help="Detector directory whose RND-OE predictors to reuse untrained.",
        )

    def settings(self) -> dict:
        args = self.args
        return {
            "epochs": args.rnd_epochs,
            "patience": args.rnd_patience,
            "weights": os.path.abspath(args.rnd_weights) if args.rnd_weights else None,
        }

    def weights_path(self, task: int, detector: Path | None = None) -> Path:
        return Path(detector or self.detector) / "rnd_oe" / f"task_{task}.pt"

    def fit(
        self, run: RealRun, calibration: dict[int, np.ndarray], cache_dir: Path
    ) -> tuple[np.ndarray, dict]:
        embeddings = self._run_embeddings(run)
        self.weights_path(0).parent.mkdir(parents=True, exist_ok=True)
        models, summary = {}, {}
        for task, episodes in calibration.items():
            if self.args.rnd_weights:
                source = self.weights_path(task, self.args.rnd_weights)
                state = torch.load(source, map_location="cpu")
                summary[str(task)] = {"weights": str(source)}
            else:
                x = torch.cat(
                    [
                        embeddings[i, : run.pre_success_chunks(run.records[i])]
                        for i in episodes
                    ]
                )
                state, summary[str(task)] = self._fit(x, task)
            torch.save(state, self.weights_path(task))
            models[task] = self._model(state, embeddings.shape[-1])
        return self._apply(run, embeddings, models), summary

    def score(self, run: RealRun, cache_dir: Path) -> np.ndarray:
        embeddings = self._run_embeddings(run)
        models = {}
        for task in run.task_episodes():
            path = self.weights_path(task)
            if path.exists():
                state = torch.load(path, map_location="cpu")
                models[task] = self._model(state, embeddings.shape[-1])
        return self._apply(run, embeddings, models)

    @staticmethod
    def _model(state: dict, input_dim: int) -> nn.Module:
        model = RandomNetworkDistillation(input_dim)
        model.load_state_dict(state)
        return model.to("cuda").eval()

    @torch.no_grad()
    def _apply(
        self, run: RealRun, embeddings: torch.Tensor, models: dict[int, nn.Module]
    ) -> np.ndarray:
        scores = np.full((len(run.records), run.num_chunks), np.nan)
        for task, episodes in run.task_episodes().items():
            if task in models:
                x = embeddings[torch.from_numpy(episodes).to(embeddings.device)]
                errors = torch.cat(
                    [models[task](b) for b in x.flatten(0, 1).split(4096)]
                )
                scores[episodes] = errors.view(len(episodes), -1).cpu().numpy()
        return scores

    @torch.no_grad()
    def _run_embeddings(self, run: RealRun) -> torch.Tensor:
        """``[episodes, num_chunks, D]`` embeddings of every boundary of ``run``."""
        args = self.args
        policy = load_policy(args.model_cfg, args.ckpt)
        per_call = max(1, args.batch_size // run.num_chunks)
        embeddings = torch.cat(
            [
                policy.encode_obs(torch.from_numpy(histories), tasks)
                for _, histories, tasks in run.boundaries(
                    policy.cfg.n_obs_steps, per_call
                )
            ]
        )
        del policy
        return embeddings.float().view(len(run.records), run.num_chunks, -1)

    @staticmethod
    def _batch_mean(model: nn.Module, x: torch.Tensor, batch: int) -> float:
        """Mean over batches of the batch-mean error, as FIPER's validation loss."""
        return float(np.mean([model(b).mean().item() for b in x.split(batch)]))

    def _fit(self, x: torch.Tensor, task: int) -> tuple[dict, dict]:
        """Train a predictor on boundaries ``x``; return its best state and a summary."""
        args = self.args
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        val_ids = np.random.choice(len(x), int(len(x) * (1 - self.TRAIN_RATIO)), False)
        if not len(val_ids):
            raise ValueError(
                f"Expected enough task {task} boundaries for a validation split, got "
                f"{len(x)}."
            )
        train_ids = np.setdiff1d(np.arange(len(x)), val_ids)
        train, val = x[torch.from_numpy(train_ids)], x[torch.from_numpy(val_ids)]
        train_batch = min(self.BATCH_SIZE, len(train))
        val_batch = min(self.BATCH_SIZE, len(val))

        model = RandomNetworkDistillation(x.shape[1]).to(x.device)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=self.LR, eps=1e-8, weight_decay=self.WEIGHT_DECAY
        )
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.rnd_epochs, eta_min=self.LR_MIN
        )
        best, best_state, stale, stop = float("inf"), None, 0, "epochs"
        for epoch in range(args.rnd_epochs):
            model.train()
            losses = []
            for ids in torch.randperm(len(train), device=x.device).split(train_batch):
                loss = model(train[ids]).mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                losses.append(loss.item())
            schedule.step()
            train_loss = float(np.mean(losses))
            model.eval()
            with torch.no_grad():
                val_loss = self._batch_mean(model, val, val_batch)
            if val_loss < best:
                best, best_state, stale = val_loss, copy.deepcopy(model.state_dict()), 0
            else:
                stale += 1
            if stale >= args.rnd_patience:
                stop = "patience"
            elif (
                epoch > self.RATIO_STOP_AFTER
                and val_loss / train_loss > self.RATIO_STOP
            ):
                stop = "validation/train ratio"
            if epoch % 25 == 0 or stop != "epochs":
                logger.info(
                    f"rnd_oe: task {task} epoch {epoch} train {train_loss:.4f} "
                    f"validation {val_loss:.4f} (best {best:.4f})"
                )
            if stop != "epochs":
                break
        logger.info(
            f"rnd_oe: task {task} trained on {len(train)} boundaries, validated on "
            f"{len(val)}; stopped by {stop} at epoch {epoch}, best validation {best:.4f}"
        )
        summary = {
            "boundaries": len(x),
            "epochs": epoch + 1,
            "stop": stop,
            "best_validation": best,
            "last_train": train_loss,
        }
        return best_state, summary


SCORES: dict[str, type[AnchorScore]] = {
    "ace": ActionChunkEntropy,
    "rnd_oe": RndObservationEmbedding,
}
