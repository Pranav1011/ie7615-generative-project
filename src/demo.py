"""Live demo: any prompt -> stock SD 1.5 and our COCO LoRA side by side (same seed), or other views.

DemoEngine does the work and has no UI dependency, so it is unit-tested on CPU with a
fake pipeline. build_app() wraps it in a Gradio page, styled by launch_style(); notebook 07
launches it on Colab with a public share link. Presets come from the Milestone 3 results
(config: demo.presets). The variants are:
- clip: Stable Diffusion 1.5 as shipped (its own CLIP text encoder),
- clip_lora: the same model with our COCO LoRA (notebook 08) switched on,
- bert_projected: BERT through our adapter (the Milestone 2/3 research comparison).
"""

from __future__ import annotations

import random
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from .generate import SCHEDULERS, generate, set_scheduler, slugify
from .sweeps import LazyBertEmbeds

ENCODERS = {"clip": "Stock SD 1.5", "clip_lora": "+ COCO LoRA (ours)", "bert_projected": "BERT → adapter"}
MODES = {"Base vs LoRA": ["clip", "clip_lora"], "LoRA only": ["clip_lora"], "Base only": ["clip"],
         "Base vs BERT → adapter (research)": ["clip", "bert_projected"]}
DEFAULT_MODE = "Base vs LoRA"
CLIP_MAX_TOKENS = 77
MAX_PROMPT_CHARS = 1000      # CLIP reads 77 tokens anyway; this stops multi-MB inputs from a public link
MAX_SEED = 2**32 - 1         # torch.Generator.manual_seed accepts 0 .. 2**64-1; keep seeds readable

# Known limits, detected from the prompt text and backed by our Milestone 3 probe rubric
# (outputs/milestone3/logs/probe_labels.csv, CLIP rows): counting probes 3/8 right count,
# spatial-relation probes 6/16, attribute-binding probes 2/12 right attributes; text in
# images was garbled in every setting we tested.
_NUMBER = r"\b(two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|[2-9]|1[0-2])\b"  # object counts, not "24 hours"
_SPATIAL = (r"\b(left of|right of|to the left|to the right|above|below|under|underneath|on top of|behind|"
            r"in front of|beside|next to|between)\b")
_COLOURS = r"\b(red|blue|green|yellow|orange|purple|pink|black|white|brown|gray|grey|gold|silver)\b"
_NOT_COLOUR_PAIRS = r"\bblack and white\b|\bblack-and-white\b|\borange juice\b"   # one style/thing, not two colours
# Quoted text (quotes at word boundaries, so possessives like "dog's" don't count) or words that ask for lettering.
_TEXT = r"((?<!\w)\"[^\"]+\"(?!\w)|(?<!\w)'[^']+'(?!\w)|\b(says|saying|written|reads|logo|sign that|lettering|the word)\b)"
HINTS = [
    ("counting", _NUMBER, "Counting: SD 1.5 often gets exact numbers wrong. CLIP drew the right count in only 3 of 8 "
                          "of our counting probe images."),
    ("spatial", _SPATIAL, "Spatial relation: placement words like 'left of' or 'on top of' are weakly followed. "
                          "CLIP got the relation right in 6 of 16 probe images."),
    ("binding", None, "Two colours: colours often attach to the wrong object. CLIP got the attributes right in only "
                      "2 of 12 attribute-binding probe images."),
    ("text", _TEXT, "Text in images: SD 1.5 renders letters as gibberish in every setting we tested."),
]


def prompt_hints(prompt: str) -> list[str]:
    """The known limits a prompt runs into, as presenter-ready notes."""
    p = (prompt or "").lower()
    out = []
    for kind, pattern, note in HINTS:
        if kind == "binding":
            hit = len(set(re.findall(_COLOURS, re.sub(_NOT_COLOUR_PAIRS, " ", p)))) >= 2
        else:
            hit = re.search(pattern, p) is not None
        if hit:
            out.append(note)
    return out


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

            self._pipe = load_pipeline(self.cfg, half_on_mps=True)
        return self._pipe

    def bert(self) -> LazyBertEmbeds:
        if self._bert is None:
            self._bert = LazyBertEmbeds(self.cfg, Path(self.paths["bert_adapter_ckpt"]))
        return self._bert

    def lora_ready(self) -> bool:
        """True once the trained LoRA is attached to the pipeline (loaded on first use, if notebook 08 has run)."""
        pipe = self.pipe()
        if getattr(pipe, "_ie7615_lora", None):
            return True
        weights = Path(self.paths.get("lora_dir", "")) / "pytorch_lora_weights.safetensors"
        if not self.paths.get("lora_dir") or not weights.exists():
            return False
        from .lora import load_lora
        from .utils import ensure_compatible_torchao

        adapter = self.cfg["lora"]["adapter_name"]
        try:
            ensure_compatible_torchao()
            load_lora(pipe, Path(self.paths["lora_dir"]), adapter)
        except Exception:
            import traceback

            traceback.print_exc()
            # A load that failed partway may have registered the adapter; remove it so a retry can work.
            if hasattr(pipe, "delete_adapters"):
                try:
                    pipe.delete_adapters(adapter)
                except Exception:
                    pass
            pipe._ie7615_lora = None
            return False
        return True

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
            if encoder == "clip_lora" and not self.lora_ready():
                raise DemoInputError("Our LoRA isn't available: no weights on Drive (run notebook 08) or it failed "
                                     "to load.")
            if getattr(pipe, "_ie7615_lora", None):
                from .lora import set_lora

                set_lora(pipe, encoder == "clip_lora")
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

    def run(self, prompt: str, mode: str = DEFAULT_MODE, **kwargs) -> list[DemoResult]:
        """One image per variant in the mode. Side-by-side modes share one seed, so only the model differs."""
        if mode not in MODES:
            raise DemoInputError(f"Unknown mode {mode!r}.")
        variants = list(MODES[mode])
        fallback_note = None
        if "clip_lora" in variants and len(variants) > 1:
            with self._lock:
                ready = self.lora_ready()
            if not ready:  # show the stock model rather than nothing
                variants = [v for v in variants if v != "clip_lora"]
                fallback_note = ("Our LoRA isn't available (no weights on Drive, or it failed to load), so only the "
                                 "stock model is shown. Train it in notebook 08.")
        results, seed = [], kwargs.pop("seed", -1)
        for enc in variants:
            r = self.generate(prompt, encoder=enc, seed=seed, **kwargs)
            seed = r.info["seed"]
            results.append(r)
        if fallback_note:
            results[0].warnings.append(fallback_note)
        return results


# ---------------------------------------------------------------- presentation helpers


def caption(r: DemoResult) -> str:
    score = "flagged by the safety checker" if r.info["nsfw_flagged"] else (
        f"CLIP score {r.info['clip_score']:.2f}" if r.info["clip_score"] is not None else "not scored")
    return f"{ENCODERS[r.info['encoder']]} · {score} · {r.info['elapsed_sec']:.1f} s"


def info_markdown(results: list[DemoResult]) -> str:
    """Settings, the prompt's known limits, and any warnings. (Per-image scores are in the figure captions.)"""
    r0 = results[0].info
    lines = [f"**{r0['scheduler'].upper()} · {r0['steps']} steps · guidance {r0['guidance_scale']:g} · "
             f"seed {r0['seed']}**" + (f" · negative: *{r0['negative_prompt']}*" if r0["negative_prompt"] else "")]
    hints = prompt_hints(r0["prompt"])
    if hints:
        lines.append("**What this prompt tests**")
        lines += [f"- {h}" for h in hints]
    for w in dict.fromkeys(w for r in results for w in r.warnings):
        lines.append(f"> ⚠️ {w}")
    return "\n\n".join(lines)


def handle_request(engine: DemoEngine, prompt, negative, mode, preset, guidance, steps, scheduler, seed, history):
    """Generate for the UI: returns (items [(image, caption)], info markdown, history). Errors become a message."""
    history = list(history or [])
    try:
        results = engine.run(prompt, mode=mode, negative_prompt=negative, preset=preset, guidance=guidance,
                             steps=steps, scheduler=scheduler, seed=parse_seed(seed))
    except DemoInputError as e:
        return [], f"> ⚠️ {e}", history
    except Exception as e:  # out of GPU memory, a missing checkpoint, ...: show a message, keep the app up
        import traceback

        traceback.print_exc()
        hint = " The GPU ran out of memory; try fewer steps or one model." if "out of memory" in str(e).lower() else ""
        return [], f"> ⚠️ Generation failed ({type(e).__name__}).{hint} Try again.", history
    items = [(r.image, caption(r)) for r in results]
    history = (items + history)[:24]
    return items, info_markdown(results), history


# ---------------------------------------------------------------- page

FIG_LABELS = "ab"

CSS = """
:root {
  --paper: oklch(96.8% 0.012 85);
  --paper-deep: oklch(93.5% 0.016 80);
  --ink: oklch(23% 0.02 55);
  --ink-soft: oklch(42% 0.02 55);
  --rule: oklch(84% 0.02 75);
  --accent: oklch(52% 0.16 35);
  --accent-ink: oklch(98% 0.01 85);
}
.gradio-container { background: var(--paper) !important; max-width: 1480px !important; margin: 0 auto;
  font-family: "Source Sans 3", system-ui, sans-serif; color: var(--ink); }
#masthead { padding: clamp(12px, 2vw, 28px) 0 8px; border-bottom: 1px solid var(--rule); margin-bottom: 18px; }
#masthead h1 { font-family: "Fraunces", Georgia, serif; font-weight: 600; letter-spacing: -0.02em;
  font-size: clamp(2.2rem, 3.6vw, 3.4rem); line-height: 1.02; margin: 0; color: var(--ink); }
#masthead p { font-size: 1.15rem; color: var(--ink-soft); margin: 8px 0 0; max-width: 70ch; }
#promptbar textarea { font-size: 1.3rem !important; line-height: 1.4 !important; background: oklch(99% 0.006 85) !important;
  border: 1.5px solid var(--rule) !important; border-radius: 6px !important; color: var(--ink) !important; }
#promptbar textarea:focus { border-color: var(--accent) !important; box-shadow: none !important; }
#go { background: var(--accent) !important; color: var(--accent-ink) !important; border: none !important;
  font-size: 1.15rem !important; font-weight: 600 !important; border-radius: 6px !important; min-height: 56px; }
#go:hover { filter: brightness(0.95); }
.figure { background: transparent !important; border: none !important; }
.figure img { border-radius: 2px; width: 100%; height: auto; max-height: 62vh; object-fit: contain; }
.figlabel { margin-top: 4px !important; }
.figlabel { font-family: "Fraunces", Georgia, serif; font-size: 1.15rem; color: var(--ink); margin: 6px 0 0; }
.figlabel em { color: var(--ink-soft); font-style: normal; font-family: "Source Sans 3", sans-serif; font-size: 1rem; }
#notes { border-top: 1px solid var(--rule); padding-top: 10px; font-size: 1.05rem; }
#notes blockquote { border-left: none; background: var(--paper-deep); padding: 8px 12px; margin: 6px 0; }
footer { display: none !important; }
"""

HEAD = ('<link rel="preconnect" href="https://fonts.googleapis.com">'
        '<link href="https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,600'
        '&family=Source+Sans+3:wght@400;600&display=swap" rel="stylesheet">')


def launch_style() -> dict:
    """theme, css and head for app.launch(): in Gradio 6 these go to launch(), not Blocks()."""
    import gradio as gr

    theme = gr.themes.Base(font=[gr.themes.GoogleFont("Source Sans 3"), "system-ui", "sans-serif"],
                           font_mono=["ui-monospace", "monospace"]).set(
        body_background_fill="oklch(96.8% 0.012 85)", body_text_color="oklch(23% 0.02 55)",
        block_background_fill="oklch(96.8% 0.012 85)", block_border_width="0px",
        block_label_text_color="oklch(42% 0.02 55)", input_background_fill="oklch(99% 0.006 85)",
        button_primary_background_fill="oklch(52% 0.16 35)", button_primary_text_color="oklch(98% 0.01 85)")
    return {"theme": theme, "css": CSS, "head": HEAD}


def figure_updates(items: list, n_slots: int = 2) -> list:
    """(image, label-markdown) pairs for the figure slots; slots without a result are hidden."""
    out = []
    for k in range(n_slots):
        if k < len(items):
            img, cap = items[k]
            name, _, rest = cap.partition(" · ")
            out.append((img, f"<p class='figlabel'>{FIG_LABELS[k]} — {name} <em>{rest}</em></p>", True))
        else:
            out.append((None, "", False))
    return out


def build_app(engine: DemoEngine):
    """The Gradio page: a prompt, one button, and stock SD 1.5 vs our LoRA side by side (same seed).

    Every request uses the default preset and mode from the config (Prompt-faithful, Base vs LoRA),
    so there is nothing to configure during the presentation. Import is local so the rest of the
    module works without Gradio installed.
    """
    import gradio as gr

    d = engine.d

    with gr.Blocks(title="From Words to Worlds: live demo") as app:
        gr.HTML("<div id='masthead'><h1>From Words to Worlds</h1>"
                "<p>Type any prompt. Both images come from Stable Diffusion 1.5 with the same seed: "
                "<b>a</b> as shipped, <b>b</b> with our COCO-trained LoRA.</p></div>")
        history = gr.State([])
        with gr.Row(elem_id="promptbar", equal_height=True):
            prompt = gr.Textbox(show_label=False, lines=1, max_lines=3, max_length=MAX_PROMPT_CHARS, scale=8,
                                placeholder="e.g. a corgi wearing sunglasses on a beach at sunset", autofocus=True)
            go = gr.Button("Generate", elem_id="go", scale=1, min_width=160)
        with gr.Row(equal_height=False):
            figs, labels = [], []
            for _ in range(2):
                with gr.Column():
                    figs.append(gr.Image(show_label=False, interactive=False, elem_classes="figure",
                                         buttons=["fullscreen"]))
                    labels.append(gr.HTML())
        notes = gr.Markdown(elem_id="notes")

        def on_generate(prompt_, hist):
            items, md, hist = handle_request(engine, prompt_, "", DEFAULT_MODE, d["default_preset"], None, None,
                                             None, -1, hist)
            outs = []
            for img, label_html, visible in figure_updates(items):
                outs += [gr.update(value=img, visible=visible), gr.update(value=label_html, visible=visible)]
            return [*outs, md, hist]

        outputs = [figs[0], labels[0], figs[1], labels[1], notes, history]
        # Button and Enter share one concurrency group, so only one generation runs at a time.
        for trigger in (go.click, prompt.submit):
            trigger(on_generate, inputs=[prompt, history], outputs=outputs, concurrency_id="generate",
                    concurrency_limit=1)
    return app
