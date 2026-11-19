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

"""Turn labels saved by the labeling page into the ``labels.jsonl`` that ``data.py`` reads.

``--docs`` is a directory of the page's ``labels`` documents, one JSON file each
(``{key, label, success_step, time}``, as an artifact database export writes them).
Every label is checked against ``pool.json``; the output replaces ``--out``.
"""

import argparse
import json
from pathlib import Path

from rlinf.utils.logging import get_logger

logger = get_logger()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs", required=True)
    parser.add_argument("--pool", required=True, help="label_pool.py pool.json")
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pool = {e["key"]: e for e in json.loads(Path(args.pool).read_text())}
    rows = []
    for path in sorted(Path(args.docs).glob("*.json")):
        doc = json.loads(path.read_text())
        doc = doc.get("data", doc)
        key, label, step = doc.get("key"), doc.get("label"), doc.get("success_step")
        if key not in pool:
            raise KeyError(f"Expected a pool key in {path}, got {key!r}.")
        if label not in ("success", "failure", "unclear"):
            raise ValueError(
                f"Expected a success/failure/unclear label in {path}, got {label!r}."
            )
        if label == "success" and not (
            isinstance(step, int) and 1 <= step < pool[key]["num_frames"]
        ):
            raise ValueError(f"Expected a success frame in {path}, got {step!r}.")
        rows.append(
            {
                "key": key,
                "label": label,
                "success_step": step if label == "success" else None,
                "time": doc.get("time"),
            }
        )
    Path(args.out).write_text("".join(json.dumps(r) + "\n" for r in rows))
    counts = {
        k: sum(r["label"] == k for r in rows) for k in ("success", "failure", "unclear")
    }
    logger.info(f"Wrote {len(rows)} labels to {args.out}: {counts}")


if __name__ == "__main__":
    main()
