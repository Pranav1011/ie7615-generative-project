"""Static results gallery: stock SD 1.5 vs our COCO LoRA on a fixed prompt list, for GitHub Pages.

generate_gallery() runs every prompt in config `gallery.prompts` once (one seed for all), with the
demo engine's default settings, and saves the image pairs plus data.json. render_gallery() turns
that into a self-contained docs/gallery/index.html. Every prompt is shown, nothing is
cherry-picked, and the page says so. Generation is resumable: finished pairs are reused.
"""

from __future__ import annotations

import hashlib
import html
import json
from pathlib import Path

from .demo import DEFAULT_MODE, prompt_hints

LABELS = {"base": "Stock SD 1.5", "lora": "SD 1.5 + our COCO LoRA"}
SETTING_KEYS = ("scheduler", "steps", "guidance_scale")


def _image_name(prompt: str, seed: int, key: str) -> str:
    """Stable per prompt and seed, so editing or reordering the prompt list never mixes up images."""
    return f"img/{hashlib.sha1(prompt.encode()).hexdigest()[:10]}_s{seed}_{key}.jpg"


def current_settings(engine) -> dict:
    """The settings every gallery image is made with: the demo's default preset."""
    p = engine.preset(None)
    return {k: p[k] for k in SETTING_KEYS}


def generate_gallery(engine, cfg: dict, out_dir: Path | None = None) -> list[dict]:
    """Generate (or reuse) every gallery pair. Raises if the LoRA isn't available: the gallery needs both."""
    gcfg = cfg["gallery"]
    out_dir = Path(out_dir or gcfg["out_dir"])
    (out_dir / "img").mkdir(parents=True, exist_ok=True)
    data_path = out_dir / "data.json"
    done = {}
    if data_path.exists():
        done = {e["prompt"]: e for e in json.loads(data_path.read_text())["entries"]}
    settings = current_settings(engine)

    def reusable(prev) -> bool:
        return bool(prev) and prev["seed"] == gcfg["seed"] and prev.get("settings") == settings and all(
            (out_dir / prev[k]["file"]).exists() for k in ("base", "lora"))

    prompts = gcfg["prompts"]
    if any(not reusable(done.get(p["prompt"])) for p in prompts) and not engine.lora_ready():
        raise RuntimeError("The LoRA isn't loaded, so the gallery would show only the stock model. "
                           "Make the LoRA weights available (notebook 08) and run again.")
    entries = []
    for i, p in enumerate(prompts):
        prev = done.get(p["prompt"])
        if reusable(prev):
            entries.append({**prev, "id": i, "category": p["category"]})
            continue
        results = engine.run(p["prompt"], mode=DEFAULT_MODE, seed=gcfg["seed"])
        if [r.info["encoder"] for r in results] != ["clip", "clip_lora"]:
            raise RuntimeError("The LoRA stopped being available mid-run; rerun to continue.")
        entry = {"id": i, "category": p["category"], "prompt": p["prompt"], "seed": gcfg["seed"],
                 "hints": prompt_hints(p["prompt"]), "settings": {k: results[0].info[k] for k in SETTING_KEYS}}
        for key, r in zip(("base", "lora"), results):
            name = _image_name(p["prompt"], gcfg["seed"], key)
            r.image.convert("RGB").save(out_dir / name, "JPEG", quality=88)
            entry[key] = {"file": name, "clip_score": r.info["clip_score"], "sec": r.info["elapsed_sec"],
                          "nsfw_flagged": r.info["nsfw_flagged"]}
        entries.append(entry)
        # Keep finished pairs for prompts not reached yet, so an interrupted rerun loses nothing.
        later = [done[q["prompt"]] for q in prompts[i + 1:] if q["prompt"] in done]
        _write_json(data_path, {"entries": entries + later})
        print(f"[{i + 1}/{len(prompts)}] {p['prompt']}")
    _write_json(data_path, {"entries": entries})
    return entries


def check_complete(entries: list[dict], cfg: dict) -> None:
    """The page claims every prompt is shown, so refuse to render a partial or stale gallery."""
    want = [p["prompt"] for p in cfg["gallery"]["prompts"]]
    have = [e["prompt"] for e in entries]
    mixed = len({(e["seed"], json.dumps(e["settings"], sort_keys=True)) for e in entries}) > 1
    if have != want or mixed:
        missing = [p for p in want if p not in have]
        raise RuntimeError(f"data.json doesn't match config `gallery` ({len(have)} of {len(want)} prompts"
                           f"{', missing ' + repr(missing[:3]) if missing else ''}"
                           f"{', mixed seeds or settings' if mixed else ''}). Run generation to finish it.")


def _write_json(path: Path, obj) -> None:
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(json.dumps(obj, indent=1))
    tmp.replace(path)


CSS = """
:root { --paper: oklch(96.8% 0.012 85); --paper-deep: oklch(93.5% 0.016 80); --ink: oklch(23% 0.02 55);
  --ink-soft: oklch(42% 0.02 55); --rule: oklch(84% 0.02 75); --accent: oklch(52% 0.16 35); }
* { box-sizing: border-box; }
body { margin: 0; background: var(--paper); color: var(--ink); font: 17px/1.55 "Source Sans 3", system-ui, sans-serif; }
main { max-width: 1240px; margin: 0 auto; padding: clamp(20px, 4vw, 56px) clamp(16px, 4vw, 40px) 80px; }
header { border-bottom: 1px solid var(--rule); padding-bottom: 20px; margin-bottom: 24px; }
h1 { font-family: "Fraunces", Georgia, serif; font-weight: 600; letter-spacing: -0.02em; line-height: 1.02;
  font-size: clamp(2.2rem, 5vw, 3.6rem); margin: 0 0 12px; }
.lede { font-size: 1.15rem; color: var(--ink-soft); max-width: 68ch; margin: 0 0 10px; }
.method { font-size: 0.95rem; color: var(--ink-soft); max-width: 80ch; margin: 0; }
.method a { color: var(--accent); }
nav { display: flex; flex-wrap: wrap; gap: 8px; margin: 0 0 32px; }
nav button { font: 600 0.95rem "Source Sans 3", sans-serif; color: var(--ink); background: transparent;
  border: 1.5px solid var(--rule); border-radius: 999px; padding: 6px 14px; cursor: pointer; }
nav button[aria-pressed="true"] { background: var(--ink); color: var(--paper); border-color: var(--ink); }
nav button:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
article { padding: 0 0 36px; margin: 0 0 36px; border-bottom: 1px solid var(--rule); }
article h2 { font-family: "Fraunces", Georgia, serif; font-weight: 500; font-size: clamp(1.25rem, 2.4vw, 1.6rem);
  line-height: 1.25; margin: 0 0 4px; }
.cat { font-size: 0.8rem; letter-spacing: 0.08em; text-transform: uppercase; color: var(--accent); font-weight: 600; }
.pair { display: grid; grid-template-columns: 1fr 1fr; gap: clamp(10px, 2vw, 24px); margin-top: 14px; }
figure { margin: 0; }
figure img { width: 100%; height: auto; display: block; border-radius: 2px; background: var(--paper-deep);
  aspect-ratio: 1 / 1; }
figcaption { margin-top: 6px; font-size: 0.95rem; color: var(--ink-soft); }
figcaption b { font-family: "Fraunces", Georgia, serif; font-weight: 500; color: var(--ink); font-size: 1.02rem; }
.hint { margin: 12px 0 0; padding: 8px 12px; background: var(--paper-deep); font-size: 0.95rem; max-width: 80ch; }
footer { color: var(--ink-soft); font-size: 0.9rem; }
@media (max-width: 640px) { .pair { grid-template-columns: 1fr; } }
"""

JS = """
const buttons = document.querySelectorAll('nav button');
buttons.forEach(b => b.addEventListener('click', () => {
  buttons.forEach(x => x.setAttribute('aria-pressed', String(x === b)));
  document.querySelectorAll('article').forEach(a => {
    a.hidden = b.dataset.cat !== 'all' && a.dataset.cat !== b.dataset.cat;
  });
}));
"""


def _caption(label: str, name: str, side: dict) -> str:
    score = "flagged by the safety checker" if side.get("nsfw_flagged") else (
        f"CLIP score {side['clip_score']:.2f}" if side.get("clip_score") is not None else "not scored")
    return f"<figcaption><b>{label} — {html.escape(name)}</b> · {score}</figcaption>"


def render_gallery(entries: list[dict], out_dir: Path, repo_url: str) -> Path:
    """Write out_dir/index.html for the given entries (paths in entries are relative to out_dir)."""
    out_dir = Path(out_dir)
    cats = list(dict.fromkeys(e["category"] for e in entries))
    s = entries[0]["settings"] if entries else {"scheduler": "dpm", "steps": 20, "guidance_scale": 7.5}
    seed = entries[0]["seed"] if entries else "-"
    nav = ['<button data-cat="all" aria-pressed="true">All</button>'] + [
        f'<button data-cat="{html.escape(c)}" aria-pressed="false">{html.escape(c.capitalize())}</button>' for c in cats]
    arts = []
    for e in entries:
        hints = "".join(f'<p class="hint">{html.escape(h)}</p>' for h in e.get("hints", []))
        arts.append(
            f'<article data-cat="{html.escape(e["category"])}">'
            f'<span class="cat">{html.escape(e["category"])}</span>'
            f'<h2>{html.escape(e["prompt"])}</h2>'
            f'<div class="pair">'
            f'<figure><img src="{e["base"]["file"]}" alt="Stock SD 1.5: {html.escape(e["prompt"])}" loading="lazy" '
            f'width="512" height="512">{_caption("a", LABELS["base"], e["base"])}</figure>'
            f'<figure><img src="{e["lora"]["file"]}" alt="With our COCO LoRA: {html.escape(e["prompt"])}" loading="lazy" '
            f'width="512" height="512">{_caption("b", LABELS["lora"], e["lora"])}</figure>'
            f'</div>{hints}</article>')
    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>From Words to Worlds: gallery</title>
<meta name="description" content="Stock Stable Diffusion 1.5 vs our COCO-trained LoRA, same seed, every prompt shown.">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,600&family=Source+Sans+3:wght@400;600&display=swap" rel="stylesheet">
<style>{CSS}</style>
</head>
<body>
<main>
<header>
<h1>From Words to Worlds</h1>
<p class="lede">Each prompt below was generated twice from the same seed: <b>a</b> with Stable Diffusion 1.5 as shipped,
<b>b</b> with our LoRA fine-tuned on 5,000 COCO images.</p>
<p class="method">All {len(entries)} prompts are shown, one seed each ({html.escape(str(seed))}); nothing was cherry-picked
or regenerated. Settings: {html.escape(str(s["scheduler"]).upper())}, {s["steps"]} steps, guidance {s["guidance_scale"]:g}.
CLIP score is ViT-B/32 alignment on a single image, so it is noisy; the measured comparison on 500 held-out captions
is in the <a href="{html.escape(repo_url)}#milestone-3-evaluation-and-analysis">project README</a>.
Prompts marked with a note hit a limit we measured in our probes.</p>
</header>
<nav aria-label="Filter by category">{"".join(nav)}</nav>
{"".join(arts)}
<footer>IE 7615 Deep Learning for AI · Generative Project · <a href="{html.escape(repo_url)}">source code</a></footer>
</main>
<script>{JS}</script>
</body>
</html>
"""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "index.html").write_text(page, encoding="utf-8")
    return out_dir / "index.html"
