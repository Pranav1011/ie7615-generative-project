"""Live demo: type any prompt and get an SD 1.5 image from CLIP, from projected BERT, or both.

DemoEngine does the work and has no UI dependency, so it is unit-tested on CPU with a
fake pipeline. build_app() wraps it in a Gradio page (notebook 07 launches it on Colab
with a public share link). Presets come from the Milestone 3 results (config: demo.presets).
"""

from __future__ import annotations

import random
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from .generate import SCHEDULERS, generate, set_scheduler, slugify
from .sweeps import LazyBertEmbeds

ENCODERS = {"clip": "CLIP (SD 1.5 native)", "bert_projected": "BERT → adapter"}
MODES = {"CLIP": ["clip"], "BERT → adapter": ["bert_projected"], "Both, side by side": ["clip", "bert_projected"]}
CLIP_MAX_TOKENS = 77
MAX_PROMPT_CHARS = 1000      # CLIP reads 77 tokens anyway; this stops multi-MB inputs from a public link
MAX_SEED = 2**32 - 1         # torch.Generator.manual_seed accepts 0 .. 2**64-1; keep seeds readable


def parse_seed(seed) -> int:
    """-1 / empty means random. Anything else must be an integer in 0..MAX_SEED."""
    if seed is None or seed == "":
        return -1
    try:
        value = float(seed)
    except (TypeError, ValueError):
        raise DemoInputError("Seed must be a whole number (or -1 for random).") from None
    if value != value or not value.is_integer():
        raise DemoInputError("Seed must be a whole number (or -1 for random).")
    value = int(value)
    if value < 0:
        return -1
    if value > MAX_SEED:
        raise DemoInputError(f"Seed must be between 0 and {MAX_SEED}, or -1 for random.")
    return value


class DemoInputError(ValueError):
    """A request the demo refuses, with a message fit to show the user."""


@dataclass
class DemoResult:
    image: object
    info: dict
    warnings: list[str] = field(default_factory=list)


class DemoEngine:
    """Loads SD 1.5, the projected-BERT encoder and the CLIP scorer lazily, then serves requests."""

    def __init__(self, cfg: dict, paths: dict | None = None, pipe=None, bert: LazyBertEmbeds | None = None,
                 scorer=None):
        self.cfg, self.paths = cfg, paths or {}
        self.d = cfg["demo"]
        self._pipe, self._bert, self._scorer = pipe, bert, scorer
        # One shared pipeline: the sampler is swapped per request, so generations must not overlap.
        self._lock = threading.Lock()

    # ---------------------------------------------------------------- lazy components
    def pipe(self):
        if self._pipe is None:
            from .generate import load_pipeline

            self._pipe = load_pipeline(self.cfg)
        return self._pipe

    def bert(self) -> LazyBertEmbeds:
        if self._bert is None:
            self._bert = LazyBertEmbeds(self.cfg, Path(self.paths["bert_adapter_ckpt"]))
        return self._bert

    def scorer(self):
        if self._scorer is None and self.d.get("score_images", True):
            from .metrics import ClipScorer

            sw = self.cfg["milestone2_sweeps"]
            self._scorer = ClipScorer(sw["eval_clip_model"], revision=sw["eval_clip_revision"])
        return self._scorer

    # ---------------------------------------------------------------- settings
    def preset(self, name: str | None) -> dict:
        presets = self.d["presets"]
        name = name or self.d["default_preset"]
        if name not in presets:
            raise DemoInputError(f"Unknown preset {name!r}. Choose one of: {', '.join(presets)}")
        return dict(presets[name])

    def validate(self, prompt: str, encoder: str, guidance: float, steps: int, scheduler: str) -> str:
        prompt = (prompt or "").strip()
        if not prompt:
            raise DemoInputError("Type a prompt first.")
        if len(prompt) > MAX_PROMPT_CHARS:
            raise DemoInputError(f"Keep the prompt under {MAX_PROMPT_CHARS} characters (CLIP reads only the first "
                                 f"{CLIP_MAX_TOKENS} tokens anyway).")
        if encoder not in ENCODERS:
            raise DemoInputError(f"Unknown encoder {encoder!r}.")
        if scheduler not in SCHEDULERS:
            raise DemoInputError(f"Unknown sampler {scheduler!r}. Choose one of: {', '.join(SCHEDULERS)}")
        lo, hi = self.d["guidance_range"]
        if not lo <= float(guidance) <= hi:
            raise DemoInputError(f"Guidance scale must be between {lo:g} and {hi:g}.")
        lo, hi = self.d["steps_range"]
        if not lo <= int(steps) <= hi:
            raise DemoInputError(f"Steps must be between {lo} and {hi}.")
        return prompt

    def prompt_warnings(self, prompt: str, encoder: str = "clip") -> list[str]:
        """Both encoders read at most 77 tokens of their own tokenizer; anything after that is cut off."""
        if encoder == "bert_projected":
            tok = getattr(getattr(self.bert()._encoder(), "bert", None), "tokenizer", None)
            name = "BERT"
        else:
            tok = getattr(self.pipe(), "tokenizer", None)
            name = "CLIP"
        if tok is None:
            return []
        n = len(tok(prompt).input_ids)
        if n > CLIP_MAX_TOKENS:
            return [f"The prompt is {n} {name} tokens long; only the first {CLIP_MAX_TOKENS} are used."]
        return []

    def preset_label(self, preset: str | None, guidance: float, steps: int, scheduler: str) -> str:
        """The preset name if the final settings are exactly that preset, otherwise 'custom'."""
        p = self.preset(preset)
        same = (float(p["guidance_scale"]), int(p["steps"]), p["scheduler"]) == (float(guidance), int(steps), scheduler)
        return (preset or self.d["default_preset"]) if same else "custom"

    # ---------------------------------------------------------------- generation
    def generate(self, prompt: str, *, encoder: str = "clip", guidance: float | None = None, steps: int | None = None,
                 scheduler: str | None = None, seed: int = -1, negative_prompt: str = "",
                 preset: str | None = None) -> DemoResult:
        """One image. Preset values fill in whatever guidance/steps/scheduler aren't given. seed < 0 picks one at random."""
        p = self.preset(preset)
        guidance = p["guidance_scale"] if guidance is None else float(guidance)
        steps = p["steps"] if steps is None else int(steps)
        scheduler = p["scheduler"] if scheduler is None else scheduler
        prompt = self.validate(prompt, encoder, guidance, steps, scheduler)
        seed = parse_seed(seed)
        if seed < 0:
            seed = random.SystemRandom().randrange(2**31)
        negative = (negative_prompt or "").strip()
        if len(negative) > MAX_PROMPT_CHARS:
            raise DemoInputError(f"Keep the negative prompt under {MAX_PROMPT_CHARS} characters.")

        label = self.preset_label(preset, guidance, steps, scheduler)
        g = self.cfg["generation"]
        with self._lock:
            pipe = self.pipe()
            set_scheduler(pipe, scheduler)
            warnings = self.prompt_warnings(prompt, encoder)
            kwargs = {}
            if encoder == "bert_projected":
                enc = self.bert()._encoder()
                kwargs = {"prompt_embeds": enc.encode_prompts([prompt]),
                          "negative_prompt_embeds": enc.encode_prompts([negative])}
            elif negative:
                kwargs = {"negative_prompt": negative}
            t0 = time.perf_counter()
            image, meta = generate(pipe, None if encoder == "bert_projected" else prompt, seed=seed, steps=steps,
                                   guidance_scale=guidance, height=g["height"], width=g["width"],
                                   extra_meta={"encoder": encoder, "prompt_text": prompt, "negative_text": negative,
                                               "preset": label}, **kwargs)
            info = {"prompt": prompt, "negative_prompt": negative, "encoder": encoder, "preset": label,
                    "guidance_scale": guidance, "steps": steps, "scheduler": scheduler, "seed": seed,
                    "elapsed_sec": meta["elapsed_sec"], "nsfw_flagged": bool(meta.get("nsfw_flagged")),
                    "clip_score": None}
            if info["nsfw_flagged"]:
                warnings.append("The safety checker flagged this image and replaced it with a black frame. "
                                "On everyday prompts this is usually a false positive; try another seed.")
            else:
                scorer = self.scorer()
                if scorer is not None:
                    info["clip_score"] = round(scorer.score([image], [prompt])[0], 2)
            info["total_sec"] = round(time.perf_counter() - t0, 2)
        if self.d.get("save_outputs") and self.paths.get("demo_outputs"):
            info["path"] = self._save(image, {**meta, **info})
        return DemoResult(image, info, warnings)

    def _save(self, image, meta: dict) -> str:
        from .utils import save_json

        out = Path(self.paths["demo_outputs"])
        out.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S") + f"{time.time() % 1:.3f}"[1:]
        stem = (f"{stamp}_{uuid.uuid4().hex[:6]}_{meta['encoder']}_{slugify(meta['prompt'], 40)}_s{meta['seed']}")
        image.save(out / f"{stem}.png")
        save_json(meta, out / f"{stem}.json", add_env=False)
        return f"{stem}.png"

    def run(self, prompt: str, mode: str = "CLIP", **kwargs) -> list[DemoResult]:
        """One image per encoder in the mode. 'Both' uses the same seed so only the encoder differs."""
        if mode not in MODES:
            raise DemoInputError(f"Unknown mode {mode!r}.")
        results, seed = [], kwargs.pop("seed", -1)
        for enc in MODES[mode]:
            r = self.generate(prompt, encoder=enc, seed=seed, **kwargs)
            seed = r.info["seed"]
            results.append(r)
        return results


# ---------------------------------------------------------------- presentation helpers


def caption(r: DemoResult) -> str:
    score = "flagged" if r.info["nsfw_flagged"] else (
        f"CLIP score {r.info['clip_score']:.2f}" if r.info["clip_score"] is not None else "not scored")
    return f"{ENCODERS[r.info['encoder']]} · {score} · {r.info['elapsed_sec']:.1f}s"


def info_markdown(results: list[DemoResult]) -> str:
    r0 = results[0].info
    lines = [f"**Prompt:** {r0['prompt']}"]
    if r0["negative_prompt"]:
        lines.append(f"**Negative prompt:** {r0['negative_prompt']}")
    lines.append(f"**Settings:** {r0['scheduler']} sampler, {r0['steps']} steps, guidance {r0['guidance_scale']:g}, "
                 f"seed {r0['seed']}")
    for r in results:
        lines.append(f"- {caption(r)}")
    warnings = [w for r in results for w in r.warnings]
    for w in dict.fromkeys(warnings):
        lines.append(f"> ⚠️ {w}")
    return "\n\n".join(lines)


def handle_request(engine: DemoEngine, prompt, negative, mode, preset, guidance, steps, scheduler, seed, history):
    """The Generate button: returns (gallery items, info markdown, updated history). Errors become a message."""
    history = list(history or [])
    try:
        results = engine.run(prompt, mode=mode, negative_prompt=negative, preset=preset, guidance=guidance,
                             steps=steps, scheduler=scheduler, seed=parse_seed(seed))
    except DemoInputError as e:
        return [], f"> ⚠️ {e}", history
    except Exception as e:  # out of GPU memory, a missing checkpoint, ...: show a message, keep the app up
        import traceback

        traceback.print_exc()
        hint = " The GPU ran out of memory; try fewer steps or one encoder." if "out of memory" in str(e).lower() else ""
        return [], f"> ⚠️ Generation failed ({type(e).__name__}).{hint} Try again.", history
    items = [(r.image, caption(r)) for r in results]
    history = (items + history)[:24]
    return items, info_markdown(results), history


def build_app(engine: DemoEngine):
    """The Gradio page. Import is local so the rest of the module works without Gradio installed."""
    import gradio as gr

    d = engine.d
    default = engine.preset(None)

    with gr.Blocks(title="From Words to Worlds: live demo") as app:
        gr.Markdown(
            "# From Words to Worlds: text-to-image demo\n"
            "Stable Diffusion 1.5 conditioned on **CLIP** (its native text encoder) or on **BERT** through our "
            "learned BERT → CLIP adapter. Presets come from our Milestone 3 evaluation on 500 held-out COCO "
            "captions: *Realistic* (s = 3) had the best FID/KID, *Prompt-faithful* (s = 7.5) matched stock SD's alignment at 2.3× its speed, "
            "*Fast* is DPM-Solver++ at 10 steps, *Stock SD 1.5* is the model as shipped.\n\n"
            "**Known limits:** counting beyond two, left/right relations, colour binding across two objects, and "
            "text inside images often fail, even with CLIP.\n\n"
            "*Prompts and images are saved for the project record. The safety checker is on.*")
        history = gr.State([])
        with gr.Row():
            with gr.Column(scale=1):
                prompt = gr.Textbox(label="Prompt", lines=2, max_length=MAX_PROMPT_CHARS,
                                    placeholder="a corgi wearing sunglasses on a beach")
                negative = gr.Textbox(label="Negative prompt (optional)", max_length=MAX_PROMPT_CHARS,
                                      placeholder="blurry, low quality")
                mode = gr.Radio(list(MODES), value="CLIP", label="Text encoder")
                preset = gr.Dropdown(list(d["presets"]), value=d["default_preset"], label="Preset")
                guidance = gr.Slider(*d["guidance_range"], value=default["guidance_scale"], step=0.5,
                                     label="Guidance scale s")
                steps = gr.Slider(*d["steps_range"], value=default["steps"], step=1, label="Sampling steps")
                scheduler = gr.Dropdown(list(SCHEDULERS), value=default["scheduler"], label="Sampler")
                seed = gr.Number(value=-1, precision=0, label="Seed (-1 = random)")
                go = gr.Button("Generate", variant="primary")
            with gr.Column(scale=2):
                gallery = gr.Gallery(label="Result", columns=2, height=540)
                info = gr.Markdown()
        gr.Examples([[p] for p in d.get("example_prompts", [])], inputs=[prompt], label="Try a prompt")
        recent = gr.Gallery(label="This session", columns=6, height=220)

        def apply_preset(name):
            p = engine.preset(name)
            return p["guidance_scale"], p["steps"], p["scheduler"]

        preset.change(apply_preset, inputs=preset, outputs=[guidance, steps, scheduler])

        def on_generate(*args):
            items, md, hist = handle_request(engine, *args)
            return items, md, hist, hist

        inputs = [prompt, negative, mode, preset, guidance, steps, scheduler, seed, history]
        # Button and Enter share one concurrency group, so only one generation runs at a time.
        for trigger in (go.click, prompt.submit):
            trigger(on_generate, inputs=inputs, outputs=[gallery, info, history, recent],
                    concurrency_id="generate", concurrency_limit=1)
    return app
