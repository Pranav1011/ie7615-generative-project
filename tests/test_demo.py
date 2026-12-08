"""CPU tests for the live demo engine and its Gradio wrapper. No model downloads."""

import json
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from src import demo
from src.sweeps import LazyBertEmbeds
from src.utils import load_config


class _FakePipe:
    def __init__(self, flag_nsfw=False, tokenizer=None):
        from diffusers import DPMSolverMultistepScheduler

        self.device = torch.device("cpu")
        self.unet = SimpleNamespace(dtype=torch.float32)
        self.scheduler = DPMSolverMultistepScheduler()
        self.calls, self.flag_nsfw = [], flag_nsfw
        if tokenizer is not None:
            self.tokenizer = tokenizer

    def __call__(self, **kw):
        self.calls.append(kw)
        return SimpleNamespace(images=[Image.new("RGB", (32, 32), (kw["generator"].initial_seed() % 255, 0, 0))],
                               nsfw_content_detected=[self.flag_nsfw])


class _FakeBertEncoder:
    def __init__(self):
        self.texts = []

    def encode_prompts(self, texts):
        self.texts += list(texts)
        return torch.zeros(len(texts), 77, 768)


class _FakeScorer:
    def __init__(self):
        self.calls = 0

    def score(self, images, texts):
        self.calls += 1
        return [30.0 + len(texts[0]) / 100]


@pytest.fixture
def cfg():
    return load_config()


def _engine(cfg, tmp_path, pipe=None, save=False, **kw):
    cfg["demo"]["save_outputs"] = save
    bert_enc = _FakeBertEncoder()
    bert = LazyBertEmbeds(cfg, tmp_path / "missing.pt", encoder=bert_enc)
    eng = demo.DemoEngine(cfg, {"demo_outputs": tmp_path / "demo", "bert_adapter_ckpt": tmp_path / "missing.pt"},
                          pipe=pipe or _FakePipe(**kw), bert=bert, scorer=_FakeScorer())
    return eng, bert_enc


def test_clip_generation_uses_prompt_preset_and_negative(cfg, tmp_path):
    eng, _ = _engine(cfg, tmp_path)
    r = eng.generate("  a corgi on a beach  ", negative_prompt="blurry", seed=7)
    call = eng.pipe().calls[0]
    p = cfg["demo"]["presets"][cfg["demo"]["default_preset"]]
    assert call["prompt"] == "a corgi on a beach" and call["negative_prompt"] == "blurry"
    assert call["num_inference_steps"] == p["steps"] and call["guidance_scale"] == p["guidance_scale"]
    assert eng.pipe()._ie7615_scheduler == p["scheduler"]
    assert r.info["seed"] == 7 and call["generator"].initial_seed() == 7
    assert r.info["clip_score"] is not None and r.warnings == []


def test_bert_generation_uses_embeddings_for_prompt_and_negative(cfg, tmp_path):
    eng, bert_enc = _engine(cfg, tmp_path)
    r = eng.generate("a red bird", encoder="bert_projected", negative_prompt="", seed=3)
    call = eng.pipe().calls[0]
    assert "prompt" not in call and call["prompt_embeds"].shape == (1, 77, 768)
    assert "negative_prompt_embeds" in call and bert_enc.texts == ["a red bird", ""]
    assert r.info["encoder"] == "bert_projected"


def test_explicit_settings_override_the_preset(cfg, tmp_path):
    eng, _ = _engine(cfg, tmp_path)
    eng.generate("x", preset="Stock SD 1.5", steps=12, seed=1)
    call = eng.pipe().calls[0]
    assert call["num_inference_steps"] == 12 and eng.pipe()._ie7615_scheduler == "pndm"
    eng.generate("x", preset="Realistic", seed=1)
    assert eng.pipe().calls[1]["guidance_scale"] == 3.0


def test_random_seed_is_recorded_and_both_mode_shares_it(cfg, tmp_path):
    eng, _ = _engine(cfg, tmp_path)
    results = eng.run("a cat", mode="Base vs BERT → adapter (research)", seed=-1)
    seeds = [c["generator"].initial_seed() for c in eng.pipe().calls]
    assert len(results) == 2 and seeds[0] == seeds[1] == results[0].info["seed"] == results[1].info["seed"]
    assert [r.info["encoder"] for r in results] == ["clip", "bert_projected"]


@pytest.mark.parametrize("kwargs, message", [
    ({"prompt": "   "}, "Type a prompt"),
    ({"prompt": "x", "guidance": 50}, "Guidance scale"),
    ({"prompt": "x", "steps": 500}, "Steps must"),
    ({"prompt": "x", "scheduler": "lms"}, "Unknown sampler"),
    ({"prompt": "x", "preset": "Ultra"}, "Unknown preset"),
])
def test_bad_requests_raise_readable_errors(cfg, tmp_path, kwargs, message):
    eng, _ = _engine(cfg, tmp_path)
    with pytest.raises(demo.DemoInputError, match=message):
        eng.generate(**kwargs)
    assert eng.pipe().calls == []


@pytest.mark.parametrize("raw, expected", [(None, -1), ("", -1), (-1, -1), ("-5", -1), (42, 42), ("7", 7), (3.0, 3),
                                           (2**32 - 1, 2**32 - 1)])
def test_parse_seed_accepts(raw, expected):
    assert demo.parse_seed(raw) == expected


@pytest.mark.parametrize("raw", ["abc", 1.5, 2**32, 1e30, float("nan")])
def test_parse_seed_rejects_with_message(raw):
    with pytest.raises(demo.DemoInputError, match="Seed"):
        demo.parse_seed(raw)


def test_long_and_bad_inputs_from_the_api_return_messages(cfg, tmp_path):
    eng, _ = _engine(cfg, tmp_path)
    _, md, _ = demo.handle_request(eng, "x" * (demo.MAX_PROMPT_CHARS + 1), "", "Base only", "Prompt-faithful", 7.5, 20,
                                   "dpm", -1, [])
    assert "under" in md
    _, md, _ = demo.handle_request(eng, "a cat", "y" * (demo.MAX_PROMPT_CHARS + 1), "Base only", "Prompt-faithful", 7.5,
                                   20, "dpm", -1, [])
    assert "negative prompt" in md
    _, md, _ = demo.handle_request(eng, "a cat", "", "Base only", "Prompt-faithful", 7.5, 20, "dpm", "abc", [])
    assert "Seed" in md
    assert eng.pipe().calls == []


def test_nsfw_flag_warns_and_skips_scoring(cfg, tmp_path):
    eng, _ = _engine(cfg, tmp_path, flag_nsfw=True)
    r = eng.generate("a beach", seed=1)
    assert r.info["nsfw_flagged"] and r.info["clip_score"] is None and eng.scorer().calls == 0
    assert any("safety checker" in w for w in r.warnings)
    assert "flagged" in demo.caption(r)


def test_long_prompt_warning(cfg, tmp_path):
    tok = lambda text: SimpleNamespace(input_ids=list(range(len(text.split()) + 2)))
    eng, _ = _engine(cfg, tmp_path, tokenizer=tok)
    r = eng.generate(" ".join(["word"] * 100), seed=1)
    assert any("77" in w for w in r.warnings)
    assert eng.generate("short prompt", seed=1).warnings == []


def test_outputs_are_saved_with_sidecars(cfg, tmp_path):
    eng, _ = _engine(cfg, tmp_path, save=True)
    r = eng.generate("a blue bird on a red mailbox", seed=5)
    png = tmp_path / "demo" / r.info["path"]
    meta = json.loads(png.with_suffix(".json").read_text())
    assert png.exists() and meta["seed"] == 5 and meta["prompt"] == "a blue bird on a red mailbox"


def test_handle_request_returns_message_on_error_and_keeps_history(cfg, tmp_path):
    eng, _ = _engine(cfg, tmp_path)
    items, md, hist = demo.handle_request(eng, "a cat", "", "Base vs BERT → adapter (research)", "Prompt-faithful", 7.5, 20, "dpm",
                                          -1, [])
    assert len(items) == 2 and "CLIP score" in items[0][1] and "seed" in md and len(hist) == 2
    items2, md2, hist2 = demo.handle_request(eng, "", "", "Base only", "Prompt-faithful", 7.5, 20, "dpm", -1, hist)
    assert items2 == [] and "Type a prompt" in md2 and hist2 == hist


def test_generations_never_overlap_across_threads(cfg, tmp_path):
    import threading
    import time as _time

    class SlowPipe(_FakePipe):
        def __init__(self):
            super().__init__()
            self.active = self.max_active = 0
            self.guard = threading.Lock()

        def __call__(self, **kw):
            with self.guard:
                self.active += 1
                self.max_active = max(self.max_active, self.active)
            _time.sleep(0.05)
            with self.guard:
                self.active -= 1
            return super().__call__(**kw)

    pipe = SlowPipe()
    eng, _ = _engine(cfg, tmp_path, pipe=pipe)
    threads = [threading.Thread(target=eng.generate, args=("a cat",), kwargs={"seed": i, "preset": pr})
               for i, pr in enumerate(["Fast", "Stock SD 1.5", "Realistic", "Fast"])]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(pipe.calls) == 4 and pipe.max_active == 1


def test_preset_is_recorded_as_custom_after_manual_changes(cfg, tmp_path):
    eng, _ = _engine(cfg, tmp_path)
    assert eng.generate("x", preset="Realistic", seed=1).info["preset"] == "Realistic"
    assert eng.generate("x", preset="Realistic", guidance=12, seed=1).info["preset"] == "custom"
    assert eng.generate("x", preset="Realistic", guidance=3.0, steps=20, scheduler="dpm", seed=1).info["preset"] == \
        "Realistic"


def test_bert_mode_counts_bert_tokens(cfg, tmp_path):
    clip_tok = lambda text: SimpleNamespace(input_ids=list(range(10)))          # always short for CLIP
    bert_tok = lambda text: SimpleNamespace(input_ids=list(range(120)))         # always long for BERT
    eng, bert_enc = _engine(cfg, tmp_path, tokenizer=clip_tok)
    bert_enc.bert = SimpleNamespace(tokenizer=bert_tok)
    assert eng.generate("a prompt", seed=1).warnings == []
    w = eng.generate("a prompt", encoder="bert_projected", seed=1).warnings
    assert any("BERT tokens" in x for x in w)


def test_unexpected_errors_become_messages(cfg, tmp_path):
    class BrokenPipe(_FakePipe):
        def __call__(self, **kw):
            raise RuntimeError("CUDA out of memory. Tried to allocate 2 GiB")

    eng, _ = _engine(cfg, tmp_path, pipe=BrokenPipe())
    items, md, hist = demo.handle_request(eng, "a cat", "", "Base only", "Prompt-faithful", 7.5, 20, "dpm", 1, ["old"])
    assert items == [] and "Generation failed" in md and "out of memory" in md and hist == ["old"]


def test_saves_in_the_same_second_do_not_collide(cfg, tmp_path):
    eng, _ = _engine(cfg, tmp_path, save=True)
    a = eng.generate("same prompt", seed=7).info["path"]
    b = eng.generate("same prompt", seed=7).info["path"]
    assert a != b and len(list((tmp_path / "demo").glob("*.png"))) == 2


def test_config_presets_are_valid(cfg):
    from src.generate import SCHEDULERS

    d = cfg["demo"]
    assert d["default_preset"] in d["presets"]
    for p in d["presets"].values():
        assert p["scheduler"] in SCHEDULERS
        assert d["guidance_range"][0] <= p["guidance_scale"] <= d["guidance_range"][1]
        assert d["steps_range"][0] <= p["steps"] <= d["steps_range"][1]
    probes = {p["prompt"].lower() for p in cfg["milestone3"]["probe_prompts"]}
    assert not probes & {e.lower() for e in d["example_prompts"]}


def test_gradio_app_builds(cfg, tmp_path):
    pytest.importorskip("gradio")
    eng, _ = _engine(cfg, tmp_path)
    app = demo.build_app(eng)
    assert app is not None and hasattr(app, "launch")
    style = demo.launch_style()
    assert set(style) == {"theme", "css", "head"} and "Fraunces" in style["head"] and "--paper" in style["css"]


# ---------------------------------------------------------------- base vs LoRA


class _LoraFakePipe(_FakePipe):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.lora_on, self.on_per_call, self.loaded = False, [], None

    def load_lora_weights(self, path, weight_name=None, adapter_name=None):
        self.loaded = (path, adapter_name)

    def enable_lora(self):
        self.lora_on = True

    def disable_lora(self):
        self.lora_on = False

    def __call__(self, **kw):
        self.on_per_call.append(self.lora_on)
        return super().__call__(**kw)


def _lora_engine(cfg, tmp_path, with_weights=True):
    lora_dir = tmp_path / "lora"
    lora_dir.mkdir()
    if with_weights:
        (lora_dir / "pytorch_lora_weights.safetensors").write_bytes(b"w")
    cfg["demo"]["save_outputs"] = False
    pipe = _LoraFakePipe()
    eng = demo.DemoEngine(cfg, {"lora_dir": lora_dir, "bert_adapter_ckpt": tmp_path / "x.pt"}, pipe=pipe,
                          bert=LazyBertEmbeds(cfg, tmp_path / "x.pt", encoder=_FakeBertEncoder()), scorer=_FakeScorer())
    return eng, pipe


def test_base_vs_lora_uses_one_seed_and_lora_only_on_the_right(cfg, tmp_path):
    eng, pipe = _lora_engine(cfg, tmp_path)
    results = eng.run("a dog on a beach", seed=-1)  # default mode: Base vs LoRA
    assert [r.info["encoder"] for r in results] == ["clip", "clip_lora"]
    assert results[0].info["seed"] == results[1].info["seed"]
    assert pipe.on_per_call == [False, True] and pipe.loaded is not None
    eng.run("a dog on a beach", mode="Base only", seed=3)
    assert pipe.on_per_call[-1] is False  # base after LoRA really runs without it


def test_missing_lora_falls_back_to_the_stock_image_with_a_note(cfg, tmp_path):
    eng, pipe = _lora_engine(cfg, tmp_path, with_weights=False)
    items, md, hist = demo.handle_request(eng, "a cat", "", "Base vs LoRA", "Prompt-faithful", 7.5, 20, "dpm", 1, [])
    assert len(items) == 1 and items[0][1].startswith("Stock SD 1.5") and "notebook 08" in md
    assert pipe.on_per_call == [False]  # the stock image was made once, without the LoRA
    with pytest.raises(demo.DemoInputError, match="notebook 08"):  # asking for the LoRA alone still explains itself
        eng.run("a cat", mode="LoRA only", seed=1)


def test_failed_lora_load_cleans_up_and_can_retry(cfg, tmp_path):
    eng, pipe = _lora_engine(cfg, tmp_path)
    deleted, attempts = [], []

    def flaky_load(path, weight_name=None, adapter_name=None):
        attempts.append(adapter_name)
        if len(attempts) == 1:
            raise RuntimeError("CUDA out of memory")
        pipe.loaded = (path, adapter_name)

    pipe.load_lora_weights = flaky_load
    pipe.delete_adapters = lambda name: deleted.append(name)
    first = eng.run("a cat", seed=1)
    assert [r.info["encoder"] for r in first] == ["clip"] and deleted == ["coco"]
    second = eng.run("a cat", seed=1)  # the next request retries the load and succeeds
    assert [r.info["encoder"] for r in second] == ["clip", "clip_lora"] and len(attempts) == 2


@pytest.mark.parametrize("prompt", ["a black and white photo of a cat", "a dog's bone and a cat's toy",
                                    "a programmer at a text editor", "a glass of orange juice on a white table"])
def test_prompt_hints_ignore_false_positives(prompt):
    assert demo.prompt_hints(prompt) == []


def test_binding_hint_uses_the_binding_probes_number():
    (note,) = demo.prompt_hints("a blue bird on a red mailbox")
    assert "2 of 12" in note and "9 of 20" not in note


@pytest.mark.parametrize("prompt, kinds", [
    ("three apples on a plate", {"Counting"}),
    ("a giraffe standing to the right of an elephant", {"Spatial"}),
    ("a red cube on a blue sphere", {"Two colours"}),
    ("a street sign that says OPEN 24 HOURS", {"Text"}),
    ("5 balloons in the sky", {"Counting"}),
    ('a shop window with the word "SALE"', {"Text"}),
    ("a corgi wearing sunglasses on a beach at sunset", set()),
    ("a red apple on a table", set()),
])
def test_prompt_hints(prompt, kinds):
    got = {h.split(":")[0] for h in demo.prompt_hints(prompt)}
    assert {k.split()[0] for k in got} == {k.split()[0] for k in kinds}


def test_info_markdown_includes_hints(cfg, tmp_path):
    eng, _ = _engine(cfg, tmp_path)
    md = demo.info_markdown(eng.run("two dogs to the left of a car", mode="Base only", seed=1))
    assert "What this prompt tests" in md and "Counting" in md and "Spatial" in md


def test_figure_updates_hide_unused_slots():
    one = demo.figure_updates([("IMG", "Stock SD 1.5 · CLIP score 30.00 · 4.5 s")])
    assert one[0][0] == "IMG" and one[0][2] is True and "a — Stock SD 1.5" in one[0][1] and "4.5 s" in one[0][1]
    assert one[1] == (None, "", False)
    two = demo.figure_updates([("A", "Stock SD 1.5 · x"), ("B", "+ COCO LoRA (ours) · y")])
    assert "b — + COCO LoRA (ours)" in two[1][1] and all(t[2] for t in two)
