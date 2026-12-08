"""Build the static gallery in docs/gallery/: stock SD 1.5 vs our COCO LoRA on every prompt in config `gallery`.

Runs on a Mac (Apple GPU, about 20 s a pair) or on Colab. Needs the trained LoRA weights
(pytorch_lora_weights.safetensors from notebook 08). Resumable: rerun to continue after an interruption.

    python scripts/build_gallery.py --lora-dir ~/Downloads/lora_coco
    python scripts/build_gallery.py --render-only      # rebuild index.html from docs/gallery/data.json
"""

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.demo import DemoEngine  # noqa: E402
from src.gallery import check_complete, generate_gallery, render_gallery  # noqa: E402
from src.utils import get_paths, load_config  # noqa: E402

REPO_URL = "https://github.com/Pranav1011/ie7615-generative-project"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lora-dir", type=Path, help="folder holding pytorch_lora_weights.safetensors "
                                                  "(default: paths.lora_dir from the config)")
    ap.add_argument("--render-only", action="store_true", help="skip generation, only rewrite index.html")
    args = ap.parse_args()

    cfg = load_config()
    out_dir = REPO / cfg["gallery"]["out_dir"]
    if args.render_only:
        if not (out_dir / "data.json").exists():
            sys.exit(f"No {out_dir / 'data.json'} yet: run without --render-only first.")
        entries = json.loads((out_dir / "data.json").read_text())["entries"]
    else:
        paths = get_paths(cfg)
        if args.lora_dir:
            paths["lora_dir"] = args.lora_dir.expanduser()
        weights = Path(paths["lora_dir"]) / "pytorch_lora_weights.safetensors"
        if not weights.exists():
            sys.exit(f"No LoRA weights at {weights}. Download them from Drive "
                     "(ie7615-generative/checkpoints/lora_coco/) and pass --lora-dir.")
        cfg["demo"]["save_outputs"] = False
        entries = generate_gallery(DemoEngine(cfg, paths), cfg, out_dir)
    try:
        check_complete(entries, cfg)
    except RuntimeError as e:
        sys.exit(str(e))
    page = render_gallery(entries, out_dir, REPO_URL)
    print(f"Wrote {page} ({len(entries)} pairs)")


if __name__ == "__main__":
    main()
