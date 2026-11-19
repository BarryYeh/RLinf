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

"""Build the labeling page (a claude.ai artifact) from a ``label_pool.py`` directory.

Writes ``<out>/labels.html``: ``label_page.html`` with the pool and each episode's
success ring (``success_region.py`` output) inlined, and ``<out>/videos/*.mp4``,
the pool's videos re-encoded small enough to publish beside the page. Publish the
page with ``labels.html`` as the file, ``<out>`` as root, every video as a file and
the ``db`` capability; it saves labels to the artifact's ``labels`` collection,
which ``import_labels.py`` turns into ``labels.jsonl``.
"""

import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from rlinf.utils.logging import get_logger

logger = get_logger()

TEMPLATE = Path(__file__).with_name("label_page.html")
PIXEL_CENTER = 0.5


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool-dir", required=True, help="A label_pool.py output.")
    parser.add_argument(
        "--regions", required=True, help="success_region.py output for the pool."
    )
    parser.add_argument("--out", required=True)
    parser.add_argument("--crf", type=int, default=27)
    parser.add_argument(
        "--title", default=None, help="Page name; default: the template's."
    )
    return parser.parse_args()


def encode(ffmpeg: str, src: Path, dst: Path, crf: int) -> int:
    # A keyframe every 10 frames keeps frame-by-frame seeking quick in the browser.
    subprocess.run(
        [ffmpeg, "-y", "-loglevel", "error", "-i", str(src), "-c:v", "libx264",
         "-preset", "slow", "-crf", str(crf), "-g", "10", "-pix_fmt", "yuv420p",
         "-movflags", "+faststart", "-an", str(dst)],
        check=True,
    )  # fmt: skip
    return dst.stat().st_size


def main() -> None:
    args = parse_args()
    import imageio_ffmpeg

    pool_dir, out = Path(args.pool_dir), Path(args.out)
    (out / "videos").mkdir(parents=True, exist_ok=True)
    pool = json.loads((pool_dir / "pool.json").read_text())
    regions = json.loads(Path(args.regions).read_text())
    missing = [e["key"] for e in pool if e["key"] not in regions]
    if missing:
        raise KeyError(
            f"Expected a success region for every pool key; missing {missing[:5]}."
        )

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    with ThreadPoolExecutor(32) as executor:
        sizes = list(
            executor.map(
                lambda e: encode(
                    ffmpeg,
                    pool_dir / e["video"],
                    out / "videos" / Path(e["video"]).name,
                    args.crf,
                ),
                pool,
            )
        )
    page_pool = [
        {
            "key": e["key"],
            "task_id": e["task_id"],
            "task": e["task"],
            "num_frames": e["num_frames"],
            "fps": e["fps"],
            "video": f"videos/{Path(e['video']).name}",
            "ring": [
                [round(x + PIXEL_CENTER, 1), round(y + PIXEL_CENTER, 1)]
                for x, y in regions[e["key"]]["ring"]
            ],
        }
        for e in pool
    ]
    template = TEMPLATE.read_text()
    if template.count("__POOL__") != 1:
        raise ValueError(f"Expected one __POOL__ placeholder in {TEMPLATE}.")
    pool_json = json.dumps(page_pool, separators=(",", ":"))
    page = template.replace("__POOL__", pool_json)
    if args.title:
        page = page.replace(
            "<title>LIBERO Imagination Labels</title>",
            f"<title>{args.title}</title>",
            1,
        ).replace("<h1>LIBERO imagination labels</h1>", f"<h1>{args.title}</h1>", 1)
    (out / "labels.html").write_text(page)
    logger.info(
        f"Wrote {out / 'labels.html'} and {len(sizes)} videos "
        f"({sum(sizes) / 1e6:.1f} MB) to {out / 'videos'}"
    )


if __name__ == "__main__":
    main()
