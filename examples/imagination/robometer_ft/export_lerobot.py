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

"""Export an upstream Robometer LoRA checkpoint as LeRobot ``Robometer-4B`` weights.

An upstream checkpoint holds the LoRA adapter of the language model
(``adapter_model.safetensors``, ``adapter_config.json``), the module it was attached
to (``peft_target_module.json``) and the trained heads (``custom_heads.safetensors``).
The export starts from the stock ``lerobot/Robometer-4B`` tensors, adds each LoRA
delta ``alpha / r * B @ A`` to its base weight in float32, replaces every head
tensor, and writes ``<out>/model.safetensors``, which ``reward/judge.py --model
robometer --weights <out>`` loads as is. Every adapter module and every stock head tensor must match,
by name and shape. ``--identity`` writes the stock tensors unchanged, to test the
save and load path.
"""

import argparse
import json
import logging
import re
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

logger = logging.getLogger(__name__)

STOCK_REPO = "lerobot/Robometer-4B"
HEADS = ("progress_head", "success_head", "preference_head", "frame_pool_attn")
TARGET_PREFIX = {"language_model": "model.model.language_model."}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", help="Upstream checkpoint directory.")
    parser.add_argument("--out", required=True)
    parser.add_argument("--identity", action="store_true")
    return parser.parse_args()


def stock_tensors() -> tuple[dict[str, torch.Tensor], Path]:
    from huggingface_hub import hf_hub_download

    path = Path(hf_hub_download(STOCK_REPO, "model.safetensors"))
    return load_file(str(path)), path


def lora_pairs(adapter: Path) -> dict[str, dict[str, torch.Tensor]]:
    """Module path inside the adapted module -> its ``A`` and ``B`` tensors."""
    pairs: dict[str, dict[str, torch.Tensor]] = {}
    with safe_open(str(adapter), "pt") as f:
        for key in f.keys():
            m = re.fullmatch(
                r"base_model\.model\.(.+)\.lora_([AB])(?:\.[^.]+)?\.weight", key
            )
            if not m:
                raise KeyError(
                    f"Expected only LoRA A/B weights in {adapter}, found {key!r}."
                )
            pairs.setdefault(m.group(1), {})[m.group(2)] = f.get_tensor(key)
    return pairs


def merge_lora(tensors: dict[str, torch.Tensor], ckpt: Path) -> int:
    config = json.loads((ckpt / "adapter_config.json").read_text())
    if config.get("use_dora") or config.get("use_rslora"):
        raise ValueError(
            f"Expected plain LoRA in {ckpt}, found use_dora/use_rslora set."
        )
    target = json.loads((ckpt / "peft_target_module.json").read_text())["target_module"]
    if target not in TARGET_PREFIX:
        raise ValueError(
            f"Expected LoRA on one of {sorted(TARGET_PREFIX)}, found {target!r}."
        )
    scaling = config["lora_alpha"] / config["r"]
    pairs = lora_pairs(ckpt / "adapter_model.safetensors")
    for module, ab in pairs.items():
        key = TARGET_PREFIX[target] + module + ".weight"
        if key not in tensors or set(ab) != {"A", "B"}:
            raise KeyError(
                f"Expected stock weight {key} with LoRA A and B, found A/B {sorted(ab)}."
            )
        base = tensors[key]
        delta = scaling * (ab["B"].float() @ ab["A"].float())
        if delta.shape != base.shape:
            raise ValueError(
                f"Expected LoRA delta of {key} shaped {tuple(base.shape)}, got {tuple(delta.shape)}."
            )
        tensors[key] = (base.float() + delta).to(base.dtype)
    logger.info(f"Merged {len(pairs)} LoRA modules into {target} (scaling {scaling})")
    return len(pairs)


def replace_heads(tensors: dict[str, torch.Tensor], ckpt: Path) -> int:
    heads = load_file(str(ckpt / "custom_heads.safetensors"))
    replaced = set()
    for key, value in heads.items():
        m = re.search(r"(?:^|\.)((?:" + "|".join(HEADS) + r")(?:\..+)?)$", key)
        if not m or m.group(1) not in tensors:
            raise KeyError(
                f"Expected head tensor {key!r} to match a stock head tensor."
            )
        name = m.group(1)
        if tensors[name].shape != value.shape:
            raise ValueError(
                f"Expected {name} shaped {tuple(tensors[name].shape)}, got {tuple(value.shape)}."
            )
        tensors[name] = value.to(tensors[name].dtype)
        replaced.add(name)
    stock_heads = {k for k in tensors if k.split(".")[0] in HEADS}
    if replaced != stock_heads:
        raise KeyError(
            f"Expected all stock head tensors replaced, missing {sorted(stock_heads - replaced)}."
        )
    logger.info(f"Replaced {len(replaced)} head tensors")
    return len(replaced)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    args = parse_args()
    if not args.identity and not args.ckpt:
        raise ValueError("Expected --ckpt unless --identity is set.")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tensors, stock_path = stock_tensors()
    info = {"stock": str(stock_path), "ckpt": args.ckpt, "identity": args.identity}
    if not args.identity:
        ckpt = Path(args.ckpt)
        info["lora_modules"] = merge_lora(tensors, ckpt)
        info["head_tensors"] = replace_heads(tensors, ckpt)
    save_file(tensors, str(out / "model.safetensors"), metadata={"format": "pt"})
    (out / "export_info.json").write_text(json.dumps(info, indent=2))
    logger.info(f"Wrote {out / 'model.safetensors'}")


if __name__ == "__main__":
    main()
