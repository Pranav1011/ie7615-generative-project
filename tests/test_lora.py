"""CPU tests for LoRA training on tiny real diffusers/transformers models (no downloads)."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from src import lora
from src.utils import load_config


class _Tok:
    """Deterministic stand-in for the CLIP tokenizer: hashes words into a small vocab, pads to 77."""

    def __call__(self, texts, padding=None, max_length=77, truncation=True, return_tensors="pt"):
        rows = []
        for t in texts:
            ids = [1] + [hash(w) % 90 + 5 for w in t.split()][: max_length - 2] + [2]
            rows.append(ids + [0] * (max_length - len(ids)))
        return SimpleNamespace(input_ids=torch.tensor(rows))


def _components():
    from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
    from transformers import CLIPTextConfig, CLIPTextModel

    torch.manual_seed(0)
    unet = UNet2DConditionModel(sample_size=8, in_channels=4, out_channels=4, layers_per_block=1,
                                block_out_channels=(32, 64), down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"),
                                up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"), cross_attention_dim=32,
                                attention_head_dim=8, norm_num_groups=8)
    vae = AutoencoderKL(in_channels=3, out_channels=3, block_out_channels=(32,), latent_channels=4,
                        down_block_types=("DownEncoderBlock2D",), up_block_types=("UpDecoderBlock2D",),
                        norm_num_groups=8)
    te = CLIPTextModel(CLIPTextConfig(vocab_size=100, hidden_size=32, num_hidden_layers=1, num_attention_heads=4,
                                      intermediate_size=37, max_position_embeddings=77))
    return {"unet": unet, "vae": vae, "text_encoder": te, "tokenizer": _Tok(),
            "noise_scheduler": DDPMScheduler(num_train_timesteps=100)}


def _records(root: Path, n=6, size=8):
    recs = []
    for i in range(n):
        fp = f"coco/train2017_512/{i}.jpg"
        (root / fp).parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (size, size), (i * 30 % 255, 100, 200)).save(root / fp)
        recs.append({"image_id": 100 + i, "file_path": fp, "file_name": f"{i}.jpg",
                     "captions": [{"clean": f"a photo of thing {i}"}, {"clean": f"another view of thing {i}"}]})
    return recs


@pytest.fixture
def cfg():
    c = load_config()
    c["lora"].update(rank=4, alpha=4, batch_size=2, log_every=1, save_every=1, preview_every=0, warmup_steps=1,
                     gradient_checkpointing=False)
    return c


def _paths(tmp_path):
    return {"root": tmp_path, "lora_latents": tmp_path / "lat.pt", "lora_dir": tmp_path / "lora",
            "lora_logs": tmp_path / "logs"}


def test_only_lora_weights_train(cfg, tmp_path):
    c = _components()
    base = {k: v.clone() for k, v in c["unet"].state_dict().items()}
    recs = _records(tmp_path)
    summary = lora.train_lora(cfg, _paths(tmp_path), recs, components=c, max_steps=3, device="cpu")
    after = c["unet"].state_dict()
    changed_lora = [k for k in after if "lora" in k and (k not in base or not torch.equal(after[k], base[k]))]

    def after_key(k):  # peft renames an adapted layer's frozen weight to <module>.base_layer.<param>
        if k in after:
            return k
        mod, param = k.rsplit(".", 1)
        return f"{mod}.base_layer.{param}"

    changed_base = [k for k in base if not torch.equal(after[after_key(k)], base[k])]
    assert changed_lora and not changed_base
    assert any("base_layer" in k for k in after)  # the adapter really wrapped attention layers
    assert summary["steps_done"] == 3 and summary["resumed_from"] == 0
    assert Path(summary["final_weights"]).exists()
    log = [json.loads(l) for l in (tmp_path / "logs" / "train_log.jsonl").read_text().splitlines()]
    assert [r["step"] for r in log] == [1, 2, 3] and all(r["loss"] > 0 for r in log)


def test_resume_matches_an_uninterrupted_run(cfg, tmp_path):
    recs = _records(tmp_path / "data")
    straight, resumed = tmp_path / "a", tmp_path / "b"
    for p in (straight, resumed):
        (p).mkdir()
    pa = {**_paths(straight), "root": tmp_path / "data"}
    pb = {**_paths(resumed), "root": tmp_path / "data"}
    c1 = _components()
    torch.manual_seed(1)
    lora.train_lora(cfg, pa, recs, components=c1, max_steps=4, device="cpu")
    c2 = _components()
    torch.manual_seed(1)
    lora.train_lora(cfg, pb, recs, components=c2, max_steps=2, device="cpu")
    c3 = _components()  # a fresh process after a disconnect
    torch.manual_seed(99)  # different init: the checkpoint must override it
    s = lora.train_lora(cfg, pb, recs, components=c3, max_steps=4, device="cpu")
    assert s["resumed_from"] == 2
    a = lora._lora_state(c1["unet"], cfg["lora"]["adapter_name"])
    b = lora._lora_state(c3["unet"], cfg["lora"]["adapter_name"])
    assert a.keys() == b.keys() and all(torch.allclose(a[k], b[k], atol=1e-6) for k in a)


def test_timing_run_then_full_run_on_the_same_model(cfg, tmp_path):
    """Notebook 08 calls train_lora twice on one loaded U-Net; the second call must continue, not re-attach."""
    c = _components()
    recs = _records(tmp_path)
    first = lora.train_lora(cfg, _paths(tmp_path), recs, components=c, max_steps=2, device="cpu")
    second = lora.train_lora(cfg, _paths(tmp_path), recs, components=c, max_steps=4, device="cpu")
    assert first["steps_done"] == 2 and second["resumed_from"] == 2 and second["steps_done"] == 4
    n_lora = sum(1 for n, _ in c["unet"].named_parameters() if "lora_" in n)
    assert n_lora > 0 and len(c["unet"].peft_config) == 1
    # Exporting at the current step (stopping early) writes final weights without training further.
    third = lora.train_lora(cfg, _paths(tmp_path), recs, components=c, max_steps=4, device="cpu")
    assert third["resumed_from"] == 4 and Path(third["final_weights"]).exists()


def test_step_batch_is_deterministic_and_drops_captions():
    recs = [{"captions": [{"clean": f"c{i}"}]} for i in range(10)]
    assert lora.step_batch(recs, 5, 42, 4, 0.1) == lora.step_batch(recs, 5, 42, 4, 0.1)
    assert lora.step_batch(recs, 5, 42, 4, 0.1) != lora.step_batch(recs, 6, 42, 4, 0.1)
    texts = [t for s in range(400) for t in lora.step_batch(recs, s, 42, 4, 0.1)[1]]
    assert 0.06 < texts.count("") / len(texts) < 0.14
    assert all(t == "" for t in lora.step_batch(recs, 0, 42, 8, 1.0)[1])


def test_latent_cache_reuse_and_invalidation(cfg, tmp_path):
    c = _components()
    recs = _records(tmp_path)
    cache = tmp_path / "lat.pt"
    a = lora.cached_latents(c["vae"], recs, tmp_path, cache, "cpu")
    assert a.shape[0] == len(recs) and a.dtype == torch.float16
    mtime = cache.stat().st_mtime_ns
    b = lora.cached_latents(c["vae"], recs, tmp_path, cache, "cpu")
    assert torch.equal(a, b) and cache.stat().st_mtime_ns == mtime
    lora.cached_latents(c["vae"], recs[:-1], tmp_path, cache, "cpu")
    assert cache.stat().st_mtime_ns != mtime


def test_saved_weights_load_back_in_diffusers_format(cfg, tmp_path):
    from diffusers import StableDiffusionPipeline

    c = _components()
    s = lora.train_lora(cfg, _paths(tmp_path), _records(tmp_path), components=c, max_steps=1, device="cpu")
    sd = StableDiffusionPipeline.lora_state_dict(str(Path(s["final_weights"]).parent),
                                                 weight_name="pytorch_lora_weights.safetensors")
    state = sd[0] if isinstance(sd, tuple) else sd
    assert state and all(k.startswith("unet.") for k in state)


def test_set_lora_without_weights_fails_clearly():
    pipe = SimpleNamespace()
    with pytest.raises(RuntimeError, match="No LoRA"):
        lora.set_lora(pipe, True)
    lora.set_lora(pipe, False)
    assert pipe._ie7615_lora_on is False


def test_eta():
    assert lora.eta_minutes(1.5, 2000) == 50.0


def test_train_subset_preparation_with_mocked_downloads(tmp_path, monkeypatch):
    from src import data
    from src.utils import get_paths

    monkeypatch.setenv("IE7615_ARTIFACT_ROOT", str(tmp_path))
    cfg = load_config()
    paths = get_paths(cfg)
    assert paths["train_manifest"].parent.is_dir() and not paths["train_manifest"].exists()
    assert not paths["lora_latents"].is_dir()
    anns = {"images": [{"id": i, "file_name": f"{i:012d}.jpg", "width": 64, "height": 48} for i in range(1, 13)],
            "annotations": [{"id": 1000 + i, "image_id": i, "caption": f"a test photo number {i} here"}
                            for i in range(1, 13)]}
    cap = paths["annotations"] / cfg["data"]["train_captions_file"]
    cap.parent.mkdir(parents=True, exist_ok=True)
    cap.write_text(json.dumps(anns))
    fetched = []

    def fake_fetch(url, dest, retries=3, timeout=30):
        fetched.append(url)
        if url.endswith("000000000003.jpg"):
            return False  # one image fails to download and must be left out
        Image.new("RGB", (64, 48), (10, 20, 30)).save(dest, "JPEG")
        return True

    monkeypatch.setattr(data, "_fetch_image", fake_fetch)
    recs = data.prepare_train_subset(cfg, paths, n=8, workers=2)
    assert all("/train2017/" in u for u in fetched) and len(fetched) == 8
    ids = {r["image_id"] for r in recs}
    if any(u.endswith("000000000003.jpg") for u in fetched):
        assert 3 not in ids and len(recs) == 7  # the failed download is left out
    else:
        assert len(recs) == 8
    assert all((tmp_path / r["file_path"]).exists() for r in recs)
    again = data.prepare_train_subset(cfg, paths, n=8, workers=2)
    assert [r["image_id"] for r in again] == [r["image_id"] for r in recs]
    smaller = data.prepare_train_subset(cfg, paths, n=4, workers=2)  # changed settings rebuild, not reuse
    assert len(smaller) <= 4


def test_resume_does_not_duplicate_log_rows(cfg, tmp_path):
    c = _components()
    recs = _records(tmp_path)
    cfg["lora"]["save_every"] = 2
    lora.train_lora(cfg, _paths(tmp_path), recs, components=c, max_steps=3, device="cpu")  # checkpoints at 2 and 3
    log = tmp_path / "logs" / "train_log.jsonl"
    lines = log.read_text().splitlines()
    log.write_text("\n".join(lines + [json.dumps({"step": 4, "loss": 1.0, "loss_ema": 1.0})]) + "\n")  # unsaved step
    lora.train_lora(cfg, _paths(tmp_path), recs, components=_components(), max_steps=5, device="cpu")
    steps = [json.loads(l)["step"] for l in log.read_text().splitlines()]
    assert steps == [1, 2, 3, 4, 5]


def test_alpha_must_equal_rank(cfg):
    cfg["lora"]["alpha"] = cfg["lora"]["rank"] * 2
    with pytest.raises(ValueError, match="must equal"):
        lora.add_lora(_components()["unet"], cfg)


def test_timing_rerun_after_checkpoint_past_timing_steps(cfg, tmp_path):
    c = _components()
    recs = _records(tmp_path)
    lora.train_lora(cfg, _paths(tmp_path), recs, components=c, max_steps=4, device="cpu")
    again = lora.train_lora(cfg, _paths(tmp_path), recs, components=_components(), max_steps=2, device="cpu")
    assert again["steps_done"] == 4 and again["resumed_from"] == 4 and again["sec_per_step"] is None


def test_lora_config_is_sane():
    lc = load_config()["lora"]
    assert lc["rank"] > 0 and lc["alpha"] > 0 and 0 <= lc["caption_dropout"] < 1
    assert lc["save_every"] <= lc["max_steps"] and lc["timing_steps"] < lc["max_steps"]
    assert set(lc["target_modules"]) <= {"to_q", "to_k", "to_v", "to_out.0"}


def test_ensure_compatible_torchao(monkeypatch):
    import importlib.util
    from importlib import metadata

    from src import utils

    calls = []
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None if name == "torchao" else object())
    assert utils.ensure_compatible_torchao(run=calls.append) == "torchao not installed" and calls == []
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(metadata, "version", lambda name: "0.10.0")
    msg = utils.ensure_compatible_torchao(run=lambda cmd, check: calls.append(cmd))
    assert msg.startswith("removed torchao 0.10.0") and calls and calls[0][-1] == "torchao"
    calls.clear()
    monkeypatch.setattr(metadata, "version", lambda name: "0.18.0")
    assert "compatible" in utils.ensure_compatible_torchao(run=lambda cmd, check: calls.append(cmd)) and calls == []
