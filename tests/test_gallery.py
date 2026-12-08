"""CPU tests for the static gallery (src/gallery.py). Uses the demo tests' fake pipeline; no model downloads."""

import json

import pytest
from test_demo import _lora_engine

from src import gallery
from src.utils import load_config


@pytest.fixture
def cfg():
    c = load_config()
    c["gallery"]["prompts"] = [{"category": "animals", "prompt": "a dog on a beach"},
                               {"category": "known limits", "prompt": 'a shop sign that says "OPEN" <b>'}]
    return c


def test_generates_every_pair_with_one_seed_and_the_lora_on_the_right(cfg, tmp_path):
    eng, pipe = _lora_engine(cfg, tmp_path)
    entries = gallery.generate_gallery(eng, cfg, tmp_path / "g")
    assert len(entries) == 2 and pipe.on_per_call == [False, True, False, True]
    for e in entries:
        assert e["seed"] == cfg["gallery"]["seed"]
        assert (tmp_path / "g" / e["base"]["file"]).exists() and (tmp_path / "g" / e["lora"]["file"]).exists()
    assert entries[1]["hints"], "the text-rendering prompt should carry its measured-limit note"
    assert json.loads((tmp_path / "g" / "data.json").read_text())["entries"] == entries


def test_rerun_reuses_finished_pairs_and_regenerates_missing_images(cfg, tmp_path):
    eng, pipe = _lora_engine(cfg, tmp_path)
    entries = gallery.generate_gallery(eng, cfg, tmp_path / "g")
    gallery.generate_gallery(eng, cfg, tmp_path / "g")
    assert len(pipe.calls) == 4, "a finished gallery must not be regenerated"
    (tmp_path / "g" / entries[0]["lora"]["file"]).unlink()
    gallery.generate_gallery(eng, cfg, tmp_path / "g")
    assert len(pipe.calls) == 6, "only the pair with a missing image is redone"


def test_seed_change_invalidates_cached_pairs(cfg, tmp_path):
    eng, pipe = _lora_engine(cfg, tmp_path)
    gallery.generate_gallery(eng, cfg, tmp_path / "g")
    cfg["gallery"]["seed"] += 1
    entries = gallery.generate_gallery(eng, cfg, tmp_path / "g")
    assert len(pipe.calls) == 8 and all(e["seed"] == cfg["gallery"]["seed"] for e in entries)


def test_settings_change_invalidates_cached_pairs(cfg, tmp_path):
    eng, pipe = _lora_engine(cfg, tmp_path)
    gallery.generate_gallery(eng, cfg, tmp_path / "g")
    cfg["demo"]["presets"][cfg["demo"]["default_preset"]]["steps"] = 30
    entries = gallery.generate_gallery(eng, cfg, tmp_path / "g")
    assert len(pipe.calls) == 8 and all(e["settings"]["steps"] == 30 for e in entries)


def test_inserting_a_prompt_keeps_every_image_with_its_own_prompt(cfg, tmp_path):
    eng, pipe = _lora_engine(cfg, tmp_path)
    first = {e["prompt"]: e for e in gallery.generate_gallery(eng, cfg, tmp_path / "g")}
    cfg["gallery"]["prompts"].insert(0, {"category": "animals", "prompt": "a cat on a sofa"})
    entries = gallery.generate_gallery(eng, cfg, tmp_path / "g")
    assert len(pipe.calls) == 6, "only the new prompt is generated"
    files = [e[k]["file"] for e in entries for k in ("base", "lora")]
    assert len(set(files)) == 6, "no two prompts may share an image file"
    for e in entries[1:]:
        assert e["base"]["file"] == first[e["prompt"]]["base"]["file"]


def test_interrupted_rerun_keeps_finished_pairs_it_had_not_reached(cfg, tmp_path):
    cfg["gallery"]["prompts"].append({"category": "animals", "prompt": "a cat on a sofa"})
    eng, pipe = _lora_engine(cfg, tmp_path)
    gallery.generate_gallery(eng, cfg, tmp_path / "g")
    prompts = cfg["gallery"]["prompts"]
    prompts[0]["prompt"], prompts[1]["prompt"] = "a dog on a rocky beach", "a sign that says CLOSED"
    real_run, calls = eng.run, []

    def run_then_stop(*a, **kw):  # the second generation is "Ctrl-C'd"
        calls.append(a)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return real_run(*a, **kw)

    eng.run = run_then_stop
    with pytest.raises(KeyboardInterrupt):
        gallery.generate_gallery(eng, cfg, tmp_path / "g")
    data = [e["prompt"] for e in json.loads((tmp_path / "g" / "data.json").read_text())["entries"]]
    assert data == ["a dog on a rocky beach", "a cat on a sofa"], "the finished third pair must survive"


def test_refuses_to_build_without_the_lora_before_generating_anything(cfg, tmp_path):
    eng, pipe = _lora_engine(cfg, tmp_path, with_weights=False)
    with pytest.raises(RuntimeError, match="LoRA"):
        gallery.generate_gallery(eng, cfg, tmp_path / "g")
    assert pipe.calls == []


def test_check_complete_rejects_partial_or_mixed_galleries(cfg, tmp_path):
    eng, _ = _lora_engine(cfg, tmp_path)
    entries = gallery.generate_gallery(eng, cfg, tmp_path / "g")
    gallery.check_complete(entries, cfg)
    with pytest.raises(RuntimeError, match="1 of 2 prompts"):
        gallery.check_complete(entries[:1], cfg)
    mixed = [entries[0], {**entries[1], "seed": 99}]
    with pytest.raises(RuntimeError, match="mixed"):
        gallery.check_complete(mixed, cfg)


def test_rendered_page_shows_every_prompt_escaped_with_the_method_note(cfg, tmp_path):
    eng, _ = _lora_engine(cfg, tmp_path)
    entries = gallery.generate_gallery(eng, cfg, tmp_path / "g")
    page = gallery.render_gallery(entries, tmp_path / "g", "https://github.com/x/y").read_text()
    assert page.count("<article") == 2
    assert '"OPEN" <b>' not in page and "&quot;OPEN&quot; &lt;b&gt;" in page, "prompts must be HTML-escaped"
    assert "All 2 prompts are shown" in page and "nothing was cherry-picked" in page
    assert 'data-cat="known limits"' in page and f'src="{entries[0]["base"]["file"]}"' in page
    assert "https://github.com/x/y#milestone-3-evaluation-and-analysis" in page
