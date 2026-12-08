"""Run the live demo on this machine (no Colab): stock SD 1.5 vs our COCO LoRA, one prompt box.

On an Apple-silicon Mac it uses the GPU (MPS, fp16): about 10 s an image, 20 s a pair after warm-up.
Opens at http://127.0.0.1:7860. Needs the trained LoRA weights from notebook 08.

    python scripts/run_demo_local.py --lora-dir ~/Downloads/lora_coco
"""

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.demo import DEFAULT_MODE, DemoEngine, build_app, launch_style  # noqa: E402
from src.utils import get_paths, load_config  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lora-dir", type=Path, help="folder holding pytorch_lora_weights.safetensors "
                                                  "(default: paths.lora_dir from the config)")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()

    cfg = load_config()
    paths = get_paths(cfg)
    if args.lora_dir:
        paths["lora_dir"] = args.lora_dir.expanduser()
    engine = DemoEngine(cfg, paths)
    print("Warming up (loads SD 1.5 and the LoRA, first run compiles GPU kernels)...")
    save = cfg["demo"]["save_outputs"]
    cfg["demo"]["save_outputs"] = False  # the warm-up isn't a demo request, so don't record it
    results = engine.run("a red double-decker bus on a city street", mode=DEFAULT_MODE, seed=1)
    cfg["demo"]["save_outputs"] = save
    if [r.info["encoder"] for r in results] != ["clip", "clip_lora"]:
        print("WARNING: the LoRA did not load, so the demo will show only the stock model. "
              f"Check {paths['lora_dir']}/pytorch_lora_weights.safetensors.")
    print("Ready: " + ", ".join(f"{r.info['encoder']} {r.info['elapsed_sec']:.1f}s" for r in results))
    build_app(engine).launch(server_name="127.0.0.1", server_port=args.port, inbrowser=True, **launch_style())


if __name__ == "__main__":
    main()
