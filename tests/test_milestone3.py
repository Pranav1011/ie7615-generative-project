"""CPU tests for Milestone 3: eval/reference split, FID/KID/IS sanity, bootstrap, caching, generation loops. No downloads."""

import random
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from src import bert_adapter as ba
from src import evaluation as ev
from src.sweeps import LazyBertEmbeds
from src.utils import load_config


def _records(n_images=60, n_caps=5, extra_ids=(508586, 201148)):
    ids = list(range(1000, 1000 + n_images)) + list(extra_ids)
    return [{"image_id": i, "file_path": f"coco/val2017_512/{i}.jpg",
             "captions": [{"clean": f"caption {j} of image {i}"} for j in range(n_caps)]} for i in ids]


@pytest.fixture
def cfg():
    c = load_config()
    c["milestone3"]["n_eval"] = 5
    return c


# ---------------------------------------------------------------- split


def test_eval_set_is_exactly_the_adapter_validation_split(cfg):
    recs = _records()
    image_ids = torch.tensor([r["image_id"] for r in recs for _ in r["captions"]])
    _, val_rows = ba.split_by_image(image_ids, cfg["bert_adapter"]["val_split"], cfg["seed"], ba.excluded_image_ids(cfg))
    expected_val = set(image_ids[val_rows].tolist())
    assert set(ev.adapter_val_image_ids(cfg, recs)) == expected_val

    eval_set, reference = ev.eval_and_reference_records(cfg, recs)
    eval_ids, ref_ids = {r["image_id"] for r in eval_set}, {r["image_id"] for r in reference}
    excluded = set(ba.excluded_image_ids(cfg))
    assert len(eval_set) == 5 and eval_ids <= expected_val
    assert not ref_ids & (expected_val | excluded)
    assert ref_ids | expected_val | excluded == {r["image_id"] for r in recs}


def test_eval_set_is_deterministic_with_per_caption_seeds(cfg):
    recs = _records()
    a, _ = ev.eval_and_reference_records(cfg, recs)
    b, _ = ev.eval_and_reference_records(cfg, recs)
    assert a == b
    assert [r["seed"] for r in a] == [cfg["seed"] + i for i in range(5)]
    by_id = {r["image_id"]: r for r in recs}
    for r in a:
        assert r["caption"] in [c["clean"] for c in by_id[r["image_id"]]["captions"]]
        assert r["name"] == f"{r['index']:04d}_{r['image_id']}"


def test_dry_run_is_a_prefix_of_the_full_run_and_shares_the_reference(cfg):
    recs = _records()
    small, ref_small = ev.eval_and_reference_records(cfg, recs)
    cfg["milestone3"]["n_eval"] = 6
    full, ref_full = ev.eval_and_reference_records(cfg, recs)
    assert full[:5] == small and ref_small == ref_full


def test_n_eval_larger_than_split_raises(cfg):
    cfg["milestone3"]["n_eval"] = 10_000
    with pytest.raises(ValueError, match="validation split"):
        ev.eval_and_reference_records(cfg, _records())


# ---------------------------------------------------------------- metric sanity


def test_fid_zero_for_identical_and_matches_mean_shift():
    rng = np.random.default_rng(0)
    a = rng.standard_normal((20000, 8))
    assert ev.fid(a, a) == pytest.approx(0.0, abs=1e-6)
    shift = np.array([1.0, 2.0, 0, 0, 0, 0, 0, 0])
    b = rng.standard_normal((20000, 8)) + shift
    assert ev.fid(a, b) == pytest.approx(float(shift @ shift), rel=0.05)


def test_kid_near_zero_for_same_distribution_and_positive_for_shift():
    rng = np.random.default_rng(1)
    a, b = rng.standard_normal((400, 16)), rng.standard_normal((400, 16))
    same, _ = ev.kid(a, b, subsets=20, subset_size=100, seed=0)
    shifted, _ = ev.kid(a, b + 1.0, subsets=20, subset_size=100, seed=0)
    assert abs(same) < 0.05 and shifted > 10 * max(abs(same), 1e-3)
    # The subset size is capped at the smaller set instead of failing.
    assert ev.kid(a[:30], b, subsets=5, subset_size=100, seed=0)[0] == pytest.approx(ev.kid(a[:30], b, 5, 30, 0)[0])


def test_inception_score_bounds():
    assert ev.inception_score(np.zeros((100, 10)), splits=1, seed=0)[0] == pytest.approx(1.0)
    confident = np.full((100, 10), -50.0)
    confident[np.arange(100), np.arange(100) % 10] = 50.0
    assert ev.inception_score(confident, splits=1, seed=0)[0] == pytest.approx(10.0, rel=1e-6)


def test_image_metrics_fields(cfg):
    rng = np.random.default_rng(2)
    gen = {"pool": rng.standard_normal((120, 8)), "logits": rng.standard_normal((120, 10))}
    ref = {"pool": rng.standard_normal((300, 8)), "logits": rng.standard_normal((300, 10))}
    out = ev.image_metrics(gen, ref, cfg)
    assert set(out) == {"n", "fid", "kid_x1000", "kid_x1000_std", "is_mean", "is_std"} and out["n"] == 120


def test_paired_bootstrap():
    a = np.arange(50, dtype=float)
    res = ev.paired_bootstrap(a + 1, a, n_resamples=500, seed=0)
    assert res["mean_diff"] == 1 and res["ci95_low"] == 1 and res["ci95_high"] == 1 and res["ci_excludes_zero"]
    noise = np.random.default_rng(3).standard_normal(200)
    res = ev.paired_bootstrap(noise, -noise[::-1] * 0, n_resamples=2000, seed=0)
    assert res["ci95_low"] < 0 < res["ci95_high"] and not res["ci_excludes_zero"]
    with pytest.raises(ValueError):
        ev.paired_bootstrap([1.0], [0.0], 10, 0)


# ---------------------------------------------------------------- features and caching


class _FakeInception(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, x):
        assert x.dtype == torch.uint8 and x.shape[1] == 3
        self.calls += 1
        m = x.float().mean(dim=(1, 2, 3), keepdim=False)
        return m[:, None].repeat(1, 2048), m[:, None].repeat(1, 1008)


def _write_images(tmp_path, n, size=16):
    paths = []
    for i in range(n):
        p = tmp_path / f"img{i}.png"
        Image.new("RGB", (size, size), (i * 10 % 255, 0, 0)).save(p)
        paths.append(p)
    return paths


def test_inception_extract_batches_and_cache(tmp_path):
    fake = _FakeInception()
    ext = ev.InceptionFeatures("fake", device="cpu", batch_size=4, extractor=fake)
    paths = _write_images(tmp_path, 10)
    keys = [p.name for p in paths]
    f1 = ev.cached_features(ext, paths, tmp_path / "f.npz", keys)
    assert f1["pool"].shape == (10, 2048) and f1["logits"].shape == (10, 1008) and fake.calls == 3
    f2 = ev.cached_features(ext, paths, tmp_path / "f.npz", keys)
    assert fake.calls == 3 and np.array_equal(f1["pool"], f2["pool"])
    ev.cached_features(ext, paths[:9], tmp_path / "f.npz", keys[:9])
    assert fake.calls == 6  # a different image set re-extracts


def test_cache_invalidates_on_rewrite_jpeg_setting_and_corruption(tmp_path):
    import os

    fake = _FakeInception()
    ext = ev.InceptionFeatures("fake", device="cpu", batch_size=16, extractor=fake)
    paths = _write_images(tmp_path, 4)
    cache = tmp_path / "g.npz"
    ev.cached_features(ext, paths, cache, ev.file_keys(paths))
    assert fake.calls == 1
    # Regenerating an image under the same name must invalidate the cache.
    Image.new("RGB", (16, 16), (0, 200, 0)).save(paths[0])
    st = paths[0].stat()
    os.utime(paths[0], ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    ev.cached_features(ext, paths, cache, ev.file_keys(paths))
    assert fake.calls == 2
    ev.cached_features(ext, paths, cache, ev.file_keys(paths), jpeg_quality=95)
    assert fake.calls == 3  # a different JPEG setting is a different feature set
    cache.write_bytes(b"truncated")
    ev.cached_features(ext, paths, cache, ev.file_keys(paths), jpeg_quality=95)
    assert fake.calls == 4  # an unreadable cache is re-extracted, not fatal


def test_jpeg_reencoding_changes_pixels_but_not_shape():
    img = Image.fromarray(np.random.default_rng(0).integers(0, 255, (32, 32, 3), dtype=np.uint8))
    out = ev._maybe_jpeg(img, 95)
    assert out.size == img.size and not np.array_equal(np.asarray(out), np.asarray(img))
    assert ev._maybe_jpeg(img, None) is img


def test_nsfw_flags_drop_the_same_captions_everywhere():
    gen_rows = {"a": [{"index": 0, "nsfw_flagged": False}, {"index": 1, "nsfw_flagged": True}],
                "b": [{"index": 0, "nsfw_flagged": None}, {"index": 1, "nsfw_flagged": False},
                      {"index": 2, "nsfw_flagged": True}]}
    flagged = ev.nsfw_flagged_indices(gen_rows)
    assert flagged == {"a": {1}, "b": {2}}
    assert ev.common_clean_indices(4, flagged) == [0, 3]
    feats = {"pool": np.arange(8).reshape(4, 2), "logits": np.arange(4).reshape(4, 1)}
    sub = ev.subset_features(feats, [0, 3])
    assert sub["pool"].tolist() == [[0, 1], [6, 7]] and sub["logits"].tolist() == [[0], [3]]


def test_bootstrap_reports_ties_separately():
    res = ev.paired_bootstrap([1.0, 1.0, 2.0, 0.0], [1.0, 1.0, 1.0, 1.0], 100, 0)
    assert res["share_a_better"] == 0.25 and res["share_tied"] == 0.5


def test_split_check_against_checkpoints(cfg, tmp_path):
    recs = _records()
    val_ids = ev.adapter_val_image_ids(cfg, recs)
    excluded = ba.excluded_image_ids(cfg)
    new = tmp_path / "new.pt"
    torch.save({"config": cfg["bert_adapter"], "split": {"seed": cfg["seed"], "val_split": 0.1,
                "excluded_image_ids": excluded, "val_image_ids": val_ids}}, new)
    assert ev.check_split_matches_adapter(cfg, new, val_ids) == ([], [])
    errors, _ = ev.check_split_matches_adapter(cfg, new, val_ids[1:])
    assert errors and "differ" in errors[0]
    other = {**cfg, "seed": 7}
    assert any("seed" in e for e in ev.check_split_matches_adapter(other, new, val_ids)[0])

    old = tmp_path / "old.pt"
    torch.save({"config": cfg["bert_adapter"]}, old)
    metrics_ok = {"excluded_image_ids": excluded, "n_val_images": len(val_ids)}
    errors, warnings = ev.check_split_matches_adapter(cfg, old, val_ids, metrics_ok)
    assert errors == [] and any("seed" in w for w in warnings)
    errors, _ = ev.check_split_matches_adapter(cfg, old, val_ids, {**metrics_ok, "n_val_images": 3})
    assert errors
    _, warnings = ev.check_split_matches_adapter(cfg, old, val_ids, None)
    assert any("metrics" in w for w in warnings)


def test_committed_m2_metrics_match_the_rebuilt_split_shape():
    """The Milestone 2 adapter run excluded exactly today's prompt images and held out 500 images."""
    import json
    from pathlib import Path

    m = json.loads((Path(__file__).parents[1] / "outputs/milestone2/logs/bert_adapter_metrics.json").read_text())
    cfg = load_config()
    assert sorted(m["excluded_image_ids"]) == ba.excluded_image_ids(cfg)
    assert m["n_val_images"] == 500 and cfg["milestone3"]["n_eval"] <= m["n_val_images"]
    assert m["adapter_config"]["val_split"] == cfg["bert_adapter"]["val_split"]


# ---------------------------------------------------------------- generation loops


class _FakePipe:
    def __init__(self):
        from diffusers import DPMSolverMultistepScheduler

        self.device = torch.device("cpu")
        self.unet = SimpleNamespace(dtype=torch.float32)
        self.scheduler = DPMSolverMultistepScheduler()
        self.calls = []

    def __call__(self, **kw):
        self.calls.append(kw)
        seed = kw["generator"].initial_seed()
        return SimpleNamespace(images=[Image.new("RGB", (32, 32), (seed % 255, 0, 0))], nsfw_content_detected=[False])

    def set_progress_bar_config(self, **_):
        pass


class _FakeBert:
    def encode_prompts(self, texts):
        return torch.zeros(len(texts), 77, 768)


def _paths(tmp_path):
    return {"milestone3_samples": tmp_path / "samples", "milestone3_logs": tmp_path / "logs"}


def test_run_eval_setting_resumes_and_uses_per_caption_seeds(cfg, tmp_path):
    eval_set, _ = ev.eval_and_reference_records(cfg, _records())
    pipe, paths = _FakePipe(), _paths(tmp_path)
    setting = {"id": "clip_s7.5", "encoder": "clip", "guidance_scale": 7.5}
    rows = ev.run_eval_setting(pipe, cfg, paths, setting, eval_set)
    assert len(pipe.calls) == 5 and not any(r["resumed"] for r in rows)
    assert [c["generator"].initial_seed() for c in pipe.calls] == [r["seed"] for r in eval_set]
    assert all(c["num_inference_steps"] == cfg["milestone3"]["steps"] for c in pipe.calls)
    assert pipe._ie7615_scheduler == cfg["milestone3"]["scheduler"]
    again = ev.run_eval_setting(pipe, cfg, paths, setting, eval_set)
    assert len(pipe.calls) == 5 and all(r["resumed"] for r in again)
    assert {r["setting"] for r in again} == {"clip_s7.5"}


def test_bert_setting_uses_prompt_embeds_and_needs_an_encoder(cfg, tmp_path):
    eval_set, _ = ev.eval_and_reference_records(cfg, _records())
    pipe, paths = _FakePipe(), _paths(tmp_path)
    setting = {"id": "bert_s7.5", "encoder": "bert_projected", "guidance_scale": 7.5}
    with pytest.raises(ValueError, match="LazyBertEmbeds"):
        ev.run_eval_setting(pipe, cfg, paths, setting, eval_set)
    bert = LazyBertEmbeds(cfg, tmp_path / "missing.pt", encoder=_FakeBert())
    rows = ev.run_eval_setting(pipe, cfg, paths, setting, eval_set, bert=bert)
    assert all("prompt_embeds" in c and "prompt" not in c for c in pipe.calls)
    assert all(r["encoder"] == "bert_projected" for r in rows)
    with pytest.raises(ValueError, match="Unknown encoder"):
        ev.run_eval_setting(pipe, cfg, paths, {**setting, "encoder": "t5"}, eval_set, bert=bert)


def test_probes_grids_and_label_sheet(cfg, tmp_path):
    cfg["milestone3"]["probe_prompts"] = cfg["milestone3"]["probe_prompts"][:3]
    cfg["milestone3"]["probe_seeds"] = [0, 1]
    pipe, paths = _FakePipe(), _paths(tmp_path)
    bert = LazyBertEmbeds(cfg, tmp_path / "missing.pt", encoder=_FakeBert())
    rows = ev.run_probes(pipe, cfg, paths, bert=bert)
    assert len(rows) == 3 * 2 * 2 and {r["seed"] for r in rows} == {cfg["seed"], cfg["seed"] + 1}
    grids = ev.probe_grids(rows, paths, tmp_path / "grids", cell=32)
    assert grids and all(g.exists() for g in grids)

    sheet = tmp_path / "labels.csv"
    assert ev.write_label_sheet(rows, sheet)
    df = pd.read_csv(sheet)
    df.loc[0, "objects_correct"] = 1
    df.loc[1, "objects_correct"] = 0
    df.to_csv(sheet, index=False)
    assert not ev.write_label_sheet(rows, sheet)  # labels survive a rerun
    assert pd.read_csv(sheet).loc[0, "objects_correct"] == 1
    summary = ev.summarize_labels(sheet)
    assert summary[("objects_correct", "count")].sum() == 2


def test_comparison_grid_and_sensitivity_plot(cfg, tmp_path):
    eval_set, _ = ev.eval_and_reference_records(cfg, _records())
    pipe, paths = _FakePipe(), _paths(tmp_path)
    settings = cfg["milestone3"]["settings"][:2]
    for s in settings:
        ev.run_eval_setting(pipe, cfg, paths, s, eval_set)
    image_root = tmp_path / "root"
    for r in eval_set:
        p = image_root / r["file_path"]
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (32, 32)).save(p)
    grid = ev.comparison_grid(eval_set, settings, paths, image_root, tmp_path / "grid.jpg", n=3, cell=32)
    assert Image.open(grid).size[0] > 0

    all_settings = cfg["milestone3"]["settings"]
    metrics_df = pd.DataFrame([{"setting": s["id"], "fid": 50 + i, "kid_x1000": 5.0 + i, "kid_x1000_std": 0.5,
                                "is_mean": 10.0 - i, "is_std": 0.3} for i, s in enumerate(all_settings)])
    clip_df = pd.DataFrame([{"setting": s["id"], "clip_score_mean": 30.0 + i} for i, s in enumerate(all_settings)])
    out = ev.plot_sensitivity(metrics_df, clip_df, all_settings, {"fid": 20.0, "kid_x1000": 1.0, "is_mean": 25.0},
                              tmp_path / "plot.png")
    assert out.exists() and out.stat().st_size > 10_000


def test_setting_overrides_sampler_and_steps(cfg, tmp_path):
    eval_set, _ = ev.eval_and_reference_records(cfg, _records())
    pipe, paths = _FakePipe(), _paths(tmp_path)
    base = {"id": "clip_s7.5", "encoder": "clip", "guidance_scale": 7.5}
    sd = {"id": "sd_default_pndm50", "encoder": "clip", "guidance_scale": 7.5, "scheduler": "pndm", "steps": 50}
    assert ev.setting_sampler(cfg, base) == (cfg["milestone3"]["scheduler"], cfg["milestone3"]["steps"])
    assert ev.setting_sampler(cfg, sd) == ("pndm", 50) and not ev.is_default_sampler(cfg, sd)
    rows = ev.run_eval_setting(pipe, cfg, paths, sd, eval_set)
    assert all(c["num_inference_steps"] == 50 for c in pipe.calls) and pipe._ie7615_scheduler == "pndm"
    assert {r["scheduler"] for r in rows} == {"pndm"} and {r["steps"] for r in rows} == {50}
    # The default setting switches back to the default sampler, and reuse doesn't cross settings.
    ev.run_eval_setting(pipe, cfg, paths, base, eval_set)
    assert pipe._ie7615_scheduler == cfg["milestone3"]["scheduler"]
    assert [c["num_inference_steps"] for c in pipe.calls[5:]] == [cfg["milestone3"]["steps"]] * 5


def test_sampler_comparison_against_stock_sd(cfg):
    settings = cfg["milestone3"]["settings"]
    rows = [{"setting": s["id"], "fid": 80.0 + i, "kid_x1000": 5.0, "is_mean": 17.0, "clip_score_mean": 31.0 - i / 10,
             "elapsed_sec_mean": 5.0} for i, s in enumerate(settings)]
    df = ev.sampler_comparison(pd.DataFrame(rows), cfg, settings)
    ref = cfg["milestone3"]["sd_default_setting"]
    assert df.iloc[0]["setting"] == ref and df.iloc[0]["fid_vs_sd_default"] == 0
    assert "bert_s7.5" not in set(df["setting"])
    sd_row = df.set_index("setting").loc[ref]
    assert (sd_row["scheduler"], sd_row["steps"]) == ("pndm", 50)
    fid_ref = next(r["fid"] for r in rows if r["setting"] == ref)
    s3 = df.set_index("setting").loc["clip_s3"]
    assert s3["fid_vs_sd_default"] == pytest.approx(next(r["fid"] for r in rows if r["setting"] == "clip_s3") - fid_ref)
    with pytest.raises(ValueError, match="no results"):
        ev.sampler_comparison(pd.DataFrame([r for r in rows if r["setting"] != ref]), cfg, settings)


# ---------------------------------------------------------------- config


def test_milestone3_config_is_consistent(cfg):
    m3 = load_config()["milestone3"]
    ids = [s["id"] for s in m3["settings"]]
    assert len(ids) == len(set(ids)) and m3["baseline_setting"] in ids and m3["sd_default_setting"] in ids
    from src.generate import SCHEDULERS

    assert all(s.get("scheduler", m3["scheduler"]) in SCHEDULERS for s in m3["settings"])
    assert all(int(s.get("steps", m3["steps"])) > 0 for s in m3["settings"])
    assert {s["encoder"] for s in m3["settings"]} <= set(ev.ENCODERS)
    assert set(m3["probe_encoders"]) <= set(ev.ENCODERS)
    assert m3["kid_subset_size"] <= m3["n_eval"] and m3["n_eval"] <= 500
    probe_ids = [p["id"] for p in m3["probe_prompts"]]
    assert len(probe_ids) == len(set(probe_ids)) and all(p["category"] for p in m3["probe_prompts"])


def test_config_milestone3_paths_resolve(tmp_path, monkeypatch):
    from src.utils import get_paths

    monkeypatch.setenv("IE7615_ARTIFACT_ROOT", str(tmp_path))
    paths = get_paths(load_config())
    for key in ("milestone3_samples", "milestone3_logs", "milestone3_features"):
        assert paths[key].is_dir() and str(paths[key]).startswith(str(tmp_path))


# ---------------------------------------------------------------- LoRA settings (clip_lora)


class _LoraPipe(_FakePipe):
    """Fake pipeline with a loaded LoRA that records whether it was on for each generation."""

    def __init__(self):
        super().__init__()
        self._ie7615_lora = "coco"
        self.lora_on = False
        self.on_per_call = []

    def enable_lora(self):
        self.lora_on = True

    def disable_lora(self):
        self.lora_on = False

    def __call__(self, **kw):
        self.on_per_call.append(self.lora_on)
        return super().__call__(**kw)


def test_lora_setting_generates_with_lora_on_and_turns_it_off(cfg, tmp_path):
    eval_set, _ = ev.eval_and_reference_records(cfg, _records())
    pipe, paths = _LoraPipe(), _paths(tmp_path)
    lora_set = {"id": "lora_s7.5", "encoder": "clip_lora", "guidance_scale": 7.5}
    base_set = {"id": "clip_s7.5", "encoder": "clip", "guidance_scale": 7.5}
    ev.run_eval_setting(pipe, cfg, paths, lora_set, eval_set, lora_id={"lora_sha256": "aaa"})
    ev.run_eval_setting(pipe, cfg, paths, base_set, eval_set, lora_id={"lora_sha256": "aaa"})
    assert pipe.on_per_call == [True] * 5 + [False] * 5 and pipe.lora_on is False
    # A retrained LoRA (new hash) regenerates the LoRA images but not the base ones.
    ev.run_eval_setting(pipe, cfg, paths, lora_set, eval_set, lora_id={"lora_sha256": "bbb"})
    ev.run_eval_setting(pipe, cfg, paths, base_set, eval_set, lora_id={"lora_sha256": "bbb"})
    assert len(pipe.calls) == 15 and pipe.on_per_call[10:] == [True] * 5


def test_lora_setting_without_weights_fails_clearly(cfg, tmp_path):
    eval_set, _ = ev.eval_and_reference_records(cfg, _records())
    with pytest.raises(ValueError, match="notebook 08"):
        ev.run_eval_setting(_LoraPipe(), cfg, _paths(tmp_path),
                            {"id": "lora_s7.5", "encoder": "clip_lora", "guidance_scale": 7.5}, eval_set)


def test_lora_identity_hashes_the_weights(tmp_path):
    paths = {"lora_dir": tmp_path}
    assert ev.lora_identity(paths) is None
    (tmp_path / ev.LORA_WEIGHTS).write_bytes(b"weights v1")
    a = ev.lora_identity(paths)
    (tmp_path / ev.LORA_WEIGHTS).write_bytes(b"weights v2")
    assert a and a != ev.lora_identity(paths)


def test_probes_include_lora_only_when_trained(cfg, tmp_path):
    cfg["milestone3"]["probe_prompts"] = cfg["milestone3"]["probe_prompts"][:2]
    cfg["milestone3"]["probe_seeds"] = [0]
    bert = LazyBertEmbeds(cfg, tmp_path / "missing.pt", encoder=_FakeBert())
    rows = ev.run_probes(_LoraPipe(), cfg, _paths(tmp_path), bert=bert)
    assert {r["encoder"] for r in rows} == {"clip", "bert_projected"}
    pipe = _LoraPipe()
    rows = ev.run_probes(pipe, cfg, _paths(tmp_path / "b"), bert=bert, lora_id={"lora_sha256": "x"})
    assert [r["encoder"] for r in rows][:3] == ["clip", "bert_projected", "clip_lora"]
    assert sum(pipe.on_per_call) == 2 and pipe.lora_on is False


def test_label_sheet_appends_new_rows_and_keeps_labels(cfg, tmp_path):
    sheet = tmp_path / "labels.csv"
    old = [{"prompt_id": "a1", "category": "c", "prompt_text": "p", "encoder": "clip", "seed": 42, "path": "x.png"}]
    assert ev.write_label_sheet(old, sheet) == 1
    df = pd.read_csv(sheet)
    df.loc[0, "objects_correct"] = 1
    df.to_csv(sheet, index=False)
    new = old + [{**old[0], "encoder": "clip_lora", "path": "y.png"}]
    assert ev.write_label_sheet(new, sheet) == 1
    df = pd.read_csv(sheet)
    assert len(df) == 2 and df.loc[0, "objects_correct"] == 1 and df.loc[1, "encoder"] == "clip_lora"
    assert ev.write_label_sheet(new, sheet) == 0


def test_sampler_comparison_includes_lora_rows(cfg):
    settings = cfg["milestone3"]["settings"]
    rows = [{"setting": s["id"], "fid": 80.0, "kid_x1000": 5.0, "is_mean": 17.0, "clip_score_mean": 31.0,
             "elapsed_sec_mean": 5.0} for s in settings]
    df = ev.sampler_comparison(pd.DataFrame(rows), cfg, settings)
    assert {"lora_s7.5", "lora_s3"} <= set(df["setting"]) and "bert_s7.5" not in set(df["setting"])


def test_label_sheet_survives_bom_and_keeps_extra_columns(tmp_path):
    sheet = tmp_path / "labels.csv"
    sheet.write_bytes("﻿prompt_id,category,prompt,encoder,seed,path,objects_correct,reviewer\n"
                      "a1,c,p,clip,42,x.png,1,hanisha\n".encode("utf-8"))
    rows = [{"prompt_id": "a1", "category": "c", "prompt_text": "p", "encoder": "clip", "seed": 42, "path": "x.png"},
            {"prompt_id": "a1", "category": "c", "prompt_text": "p", "encoder": "clip_lora", "seed": 42, "path": "y.png"}]
    assert ev.write_label_sheet(rows, sheet) == 1
    df = pd.read_csv(sheet)
    assert list(df["reviewer"].fillna("")) == ["hanisha", ""] and df.loc[0, "objects_correct"] == 1
    assert not (tmp_path / "labels.csv.part").exists()


def test_lora_is_switched_off_even_if_generation_is_interrupted(cfg, tmp_path):
    eval_set, _ = ev.eval_and_reference_records(cfg, _records())

    class Interrupting(_LoraPipe):
        def __call__(self, **kw):
            if len(self.calls) == 2:
                raise KeyboardInterrupt
            return super().__call__(**kw)

    pipe = Interrupting()
    with pytest.raises(KeyboardInterrupt):
        ev.run_eval_setting(pipe, cfg, _paths(tmp_path), {"id": "lora_s7.5", "encoder": "clip_lora",
                                                          "guidance_scale": 7.5}, eval_set, lora_id={"lora_sha256": "a"})
    assert pipe.lora_on is False
