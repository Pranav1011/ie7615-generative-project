"""Milestone 3 evaluation: FID, KID and Inception Score on held-out COCO captions, plus CLIP score.

Data
- Eval captions: one caption for each of the BERT adapter's validation images,
  using the same seeded split as notebook 04. Projected BERT is therefore never
  scored on captions it was trained on. Caption i is generated with seed
  (seed + i) in every setting, so settings are compared on identical captions
  and identical starting noise.
- FID reference: every manifest image that is neither an adapter-validation
  image nor a prompt image (about 4,500 real photos).
- Real-photo reference ("real_eval"): the eval images' own real photos scored
  against the same reference set. It is an approximate floor, one random draw
  of real images at the same n, which separates small-sample bias from
  generation quality.

Metrics
Inception features come from torch-fidelity's "inception-v3-compat" extractor
(the original TF FID/IS weights). FID, KID and IS are computed by
torch-fidelity's own functions on cached features, so every number can be
recomputed from the .npz files without touching the GPU. The real images are
512 px JPEG (quality 95) crops, so generated PNGs are JPEG-encoded at the same
quality before feature extraction. Otherwise the compression difference alone
would separate them in Inception space.
"""

from __future__ import annotations

import io
import random
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm.auto import tqdm

from .bert_adapter import excluded_image_ids, split_by_image
from .embeddings import flatten_captions
from .generate import set_scheduler
from .preprocess import cached_path
from .sweeps import LazyBertEmbeds, _run_one, _save_grid, write_csv

ENCODERS = ("clip", "bert_projected", "clip_lora")  # clip_lora = SD's CLIP encoder + our COCO LoRA on the U-Net
LORA_WEIGHTS = "pytorch_lora_weights.safetensors"


def lora_identity(paths: dict) -> dict | None:
    """{lora_sha256: ...} for the trained LoRA weights, or None if notebook 08 hasn't produced them.

    _run_one reuses a LoRA image only when this hash matches, so retraining regenerates LoRA images.
    """
    from .sweeps import file_sha256

    f = Path(paths["lora_dir"]) / LORA_WEIGHTS
    return {"lora_sha256": file_sha256(f)} if f.exists() else None


def _use_lora(pipe, on: bool) -> None:
    from .lora import set_lora

    if on or getattr(pipe, "_ie7615_lora", None):
        set_lora(pipe, on)

# ---------------------------------------------------------------- caption and image sets


def adapter_val_image_ids(cfg: dict, records: list[dict]) -> list[int]:
    """The image ids notebook 04 held out for validation (same caption rows, split and exclusions)."""
    _, index = flatten_captions(records)
    image_ids = torch.tensor([i for i, _ in index])
    _, val_rows = split_by_image(image_ids, cfg["bert_adapter"]["val_split"], cfg["seed"], excluded_image_ids(cfg))
    return sorted(set(image_ids[val_rows].tolist()))


def eval_and_reference_records(cfg: dict, records: list[dict]) -> tuple[list[dict], list[dict]]:
    """(eval set, FID reference records).

    Eval: the first n_eval adapter-validation images in a seeded order, one caption
    each. Reference: every record outside the validation split and the prompt
    images, whatever n_eval is, so a dry run and the full run share a reference.
    """
    seed, n_eval = cfg["seed"], cfg["milestone3"]["n_eval"]
    val_ids = adapter_val_image_ids(cfg, records)
    if n_eval > len(val_ids):
        raise ValueError(f"n_eval={n_eval} but the adapter validation split has {len(val_ids)} images")
    order = list(val_ids)
    random.Random(seed).shuffle(order)
    by_id = {r["image_id"]: r for r in records}
    eval_set = []
    for i, iid in enumerate(order[:n_eval]):
        r = by_id[iid]
        caption = random.Random(seed + iid).choice(r["captions"])["clean"]
        eval_set.append({"index": i, "image_id": iid, "name": f"{i:04d}_{iid}", "caption": caption,
                         "seed": seed + i, "file_path": r["file_path"]})
    held_out = set(val_ids) | set(excluded_image_ids(cfg))
    reference = [r for r in records if r["image_id"] not in held_out]
    return eval_set, reference


def check_split_matches_adapter(cfg: dict, ckpt_path: Path, val_ids: list[int],
                                adapter_metrics: dict | None = None) -> tuple[list[str], list[str]]:
    """(errors, warnings) comparing the rebuilt validation split with the one the adapter was trained on.

    Checkpoints written since Milestone 3 store the split (seed, exclusions, val image
    ids) and are checked exactly. Older ones only store the adapter config, so the
    check uses val_split and the exclusions from the checkpoint plus notebook 04's
    bert_adapter_metrics.json, and the seed can't be verified.
    """
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    errors, warnings = [], []
    excluded = excluded_image_ids(cfg)
    saved = state.get("split")
    if saved:
        if saved.get("seed") != cfg["seed"]:
            errors.append(f"seed: checkpoint {saved.get('seed')} vs config {cfg['seed']}")
        if sorted(saved.get("excluded_image_ids", [])) != excluded:
            errors.append(f"excluded images: checkpoint {saved.get('excluded_image_ids')} vs config {excluded}")
        if sorted(saved.get("val_image_ids", [])) != sorted(val_ids):
            errors.append("the rebuilt validation image ids differ from the checkpoint's")
        return errors, warnings
    acfg = state.get("config") or {}
    if acfg.get("val_split") != cfg["bert_adapter"]["val_split"]:
        errors.append(f"val_split: checkpoint {acfg.get('val_split')} vs config {cfg['bert_adapter']['val_split']}")
    if sorted(acfg.get("exclude_image_ids", [])) != sorted(cfg["bert_adapter"].get("exclude_image_ids", [])):
        errors.append("bert_adapter.exclude_image_ids changed since the adapter was trained")
    if adapter_metrics is None:
        warnings.append("bert_adapter_metrics.json not found, so the exclusions and val-image count weren't checked")
    else:
        if sorted(adapter_metrics.get("excluded_image_ids", [])) != excluded:
            errors.append(f"excluded images: training {adapter_metrics.get('excluded_image_ids')} vs now {excluded}")
        if adapter_metrics.get("n_val_images") != len(val_ids):
            errors.append(f"val images: training {adapter_metrics.get('n_val_images')} vs rebuilt {len(val_ids)}")
    warnings.append("this checkpoint predates stored splits, so the split seed can't be verified; "
                    "it matches only if `seed` is unchanged since notebook 04")
    return errors, warnings


# ---------------------------------------------------------------- Inception features


class InceptionFeatures:
    """2048-d pool features (FID, KID) and unbiased logits (IS) from torch-fidelity's Inception-v3."""

    FEATURES = ("2048", "logits_unbiased")

    def __init__(self, name: str = "inception-v3-compat", device: str | None = None, batch_size: int = 32,
                 extractor=None):
        self.name, self.batch_size = name, batch_size
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._extractor = extractor

    def _model(self):
        if self._extractor is None:
            from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3

            self._extractor = FeatureExtractorInceptionV3(self.name, list(self.FEATURES)).eval().to(self.device)
        return self._extractor

    @torch.no_grad()
    def extract(self, image_paths: list[Path], desc: str = "inception",
                jpeg_quality: int | None = None) -> dict[str, np.ndarray]:
        """jpeg_quality re-encodes each image as JPEG in memory first (to match JPEG reference images)."""
        model = self._model()
        pools, logits = [], []
        for start in tqdm(range(0, len(image_paths), self.batch_size), desc=desc, leave=False):
            batch = []
            for p in image_paths[start : start + self.batch_size]:
                with Image.open(p) as im:
                    batch.append(np.asarray(_maybe_jpeg(im.convert("RGB"), jpeg_quality), dtype=np.uint8))
            x = torch.from_numpy(np.stack(batch)).permute(0, 3, 1, 2).contiguous().to(self.device)
            pool, logit = model(x)
            pools.append(pool.double().cpu().numpy())
            logits.append(logit.double().cpu().numpy())
        return {"pool": np.concatenate(pools), "logits": np.concatenate(logits)}


def _maybe_jpeg(img: Image.Image, quality: int | None) -> Image.Image:
    if quality is None:
        return img
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    buf.seek(0)
    with Image.open(buf) as out:
        return out.convert("RGB")


def file_keys(image_paths: list[Path]) -> list[str]:
    """Cache keys that change whenever a file is rewritten: name, size and modification time.

    A regenerated image keeps its name, so name-only keys would reuse stale features.
    """
    keys = []
    for p in image_paths:
        st = Path(p).stat()
        keys.append(f"{Path(p).name}:{st.st_size}:{st.st_mtime_ns}")
    return keys


def cached_features(extractor: InceptionFeatures, image_paths: list[Path], cache_file: Path,
                    keys: list[str], desc: str = "inception", jpeg_quality: int | None = None) -> dict[str, np.ndarray]:
    """Extract features once per image set.

    The cache is reused only if it holds exactly these keys in order, from the same
    extractor and JPEG setting. Pass file_keys(paths) as keys so regenerated images
    invalidate it. An unreadable cache file is re-extracted.
    """
    cache_file = Path(cache_file)
    tag = f"{extractor.name}|jpeg={jpeg_quality}"
    if cache_file.exists():
        try:
            with np.load(cache_file, allow_pickle=False) as z:
                if list(z["keys"]) == list(keys) and str(z["extractor"]) == tag:
                    return {"pool": z["pool"], "logits": z["logits"]}
            print(f"[re-extract] {cache_file.name}: image set or extractor changed")
        except (OSError, KeyError, ValueError, EOFError, zipfile.BadZipFile) as e:
            print(f"[re-extract] {cache_file.name}: unreadable cache ({type(e).__name__})")
    feats = extractor.extract([Path(p) for p in image_paths], desc=desc, jpeg_quality=jpeg_quality)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_file.with_name(cache_file.stem + ".part.npz")
    np.savez(tmp, pool=feats["pool"], logits=feats["logits"], keys=np.array(keys), extractor=np.array(tag))
    tmp.replace(cache_file)
    return feats


def subset_features(feats: dict[str, np.ndarray], idx) -> dict[str, np.ndarray]:
    idx = np.asarray(idx, dtype=int)
    return {k: v[idx] for k, v in feats.items()}


# ---------------------------------------------------------------- image-quality metrics


def fid(pool_a: np.ndarray, pool_b: np.ndarray) -> float:
    from torch_fidelity.metric_fid import fid_features_to_statistics, fid_statistics_to_metric

    stats = [fid_features_to_statistics(torch.from_numpy(np.asarray(p, dtype=np.float64))) for p in (pool_a, pool_b)]
    return float(fid_statistics_to_metric(stats[0], stats[1], verbose=False)["frechet_inception_distance"])


def kid(pool_a: np.ndarray, pool_b: np.ndarray, subsets: int, subset_size: int, seed: int) -> tuple[float, float]:
    """KID mean and std over random subsets (polynomial kernel, degree 3). Subset size is capped at the smaller set."""
    from torch_fidelity.metric_kid import kid_features_to_metric

    size = min(subset_size, len(pool_a), len(pool_b))
    out = kid_features_to_metric(torch.from_numpy(np.asarray(pool_a)), torch.from_numpy(np.asarray(pool_b)),
                                 kid_subsets=subsets, kid_subset_size=size, rng_seed=seed, verbose=False)
    return float(out["kernel_inception_distance_mean"]), float(out["kernel_inception_distance_std"])


def inception_score(logits: np.ndarray, splits: int, seed: int) -> tuple[float, float]:
    from torch_fidelity.metric_isc import isc_features_to_metric

    out = isc_features_to_metric(torch.from_numpy(np.asarray(logits)), splits=splits, shuffle=True, rng_seed=seed)
    return float(out["inception_score_mean"]), float(out["inception_score_std"])


def image_metrics(gen: dict[str, np.ndarray], ref: dict[str, np.ndarray], cfg: dict) -> dict:
    """FID and KID against the reference set, and IS of the set itself. KID is also reported x1000."""
    m3, seed = cfg["milestone3"], cfg["seed"]
    kid_mean, kid_std = kid(gen["pool"], ref["pool"], m3["kid_subsets"], m3["kid_subset_size"], seed)
    is_mean, is_std = inception_score(gen["logits"], m3["is_splits"], seed)
    return {"n": len(gen["pool"]), "fid": round(fid(gen["pool"], ref["pool"]), 3),
            "kid_x1000": round(kid_mean * 1000, 3), "kid_x1000_std": round(kid_std * 1000, 3),
            "is_mean": round(is_mean, 3), "is_std": round(is_std, 3)}


# ---------------------------------------------------------------- paired statistics


def paired_bootstrap(a, b, n_resamples: int, seed: int) -> dict:
    """Mean of (a - b) over matched items with a 95% percentile bootstrap CI and a sign-flip check."""
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    if diff.ndim != 1 or len(diff) < 2:
        raise ValueError("need two matched 1-D arrays with at least 2 items")
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, len(diff), size=(n_resamples, len(diff)))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"n": len(diff), "mean_diff": round(float(diff.mean()), 4), "ci95_low": round(float(lo), 4),
            "ci95_high": round(float(hi), 4), "share_a_better": round(float((diff > 0).mean()), 4),
            "share_tied": round(float((diff == 0).mean()), 4), "ci_excludes_zero": bool(lo > 0 or hi < 0)}


def nsfw_flagged_indices(gen_rows: dict[str, list[dict]]) -> dict[str, set[int]]:
    """Per setting, the eval indices whose image the safety checker blacked out."""
    return {sid: {r["index"] for r in rows if r.get("nsfw_flagged")} for sid, rows in gen_rows.items()}


def common_clean_indices(n: int, flagged: dict[str, set[int]]) -> list[int]:
    """Eval indices with no flagged image in any setting, so every setting is scored on the same captions."""
    bad = set().union(*flagged.values()) if flagged else set()
    return [i for i in range(n) if i not in bad]


# ---------------------------------------------------------------- generation


def _encoder_kwargs(encoder: str, text: str, bert: LazyBertEmbeds | None, lora_id: dict | None = None) -> dict:
    if encoder not in ENCODERS:
        raise ValueError(f"Unknown encoder {encoder!r}; choose from {ENCODERS}")
    if encoder == "clip":
        return {}
    if encoder == "clip_lora":
        if not lora_id:
            raise ValueError("A clip_lora setting needs the trained LoRA (run notebook 08, then pass lora_identity)")
        return {"identity": lora_id}
    if bert is None:
        raise ValueError("A bert_projected setting needs a LazyBertEmbeds")
    return {"embeds_fn": bert.embeds_fn(text), "identity": bert.identity}


def setting_sampler(cfg: dict, setting: dict) -> tuple[str, int]:
    """(scheduler, steps) for a setting: its own override, else the Milestone 3 default."""
    m3 = cfg["milestone3"]
    return setting.get("scheduler", m3["scheduler"]), int(setting.get("steps", m3["steps"]))


def is_default_sampler(cfg: dict, setting: dict) -> bool:
    return setting_sampler(cfg, setting) == (cfg["milestone3"]["scheduler"], int(cfg["milestone3"]["steps"]))


def run_eval_setting(pipe, cfg: dict, paths: dict, setting: dict, eval_set: list[dict],
                     bert: LazyBertEmbeds | None = None, lora_id: dict | None = None) -> list[dict]:
    """Generate (or reuse) one image per eval caption for one setting. Returns one log row per image."""
    g = cfg["generation"]
    root = Path(paths["milestone3_samples"])
    scheduler, steps = setting_sampler(cfg, setting)
    set_scheduler(pipe, scheduler)
    _encoder_kwargs(setting["encoder"], "", bert, lora_id)  # fail early on a missing BERT encoder or LoRA
    rows = []
    try:
        _use_lora(pipe, setting["encoder"] == "clip_lora")
        for r in tqdm(eval_set, desc=setting["id"]):
            prompt = {"id": r["name"], "prompt": r["caption"]}
            _, meta = _run_one(pipe, root, f"eval/{setting['id']}", r["name"], sweep="m3_eval",
                               encoder=setting["encoder"], prompt=prompt, seed=r["seed"], steps=steps,
                               guidance=setting["guidance_scale"], height=g["height"], width=g["width"],
                               **_encoder_kwargs(setting["encoder"], r["caption"], bert, lora_id))
            rows.append({**meta, "setting": setting["id"], "image_id": r["image_id"], "index": r["index"]})
    finally:
        _use_lora(pipe, False)  # even after an interrupt, later 'stock' images must not use the LoRA
    return rows


def run_probes(pipe, cfg: dict, paths: dict, bert: LazyBertEmbeds | None = None,
               lora_id: dict | None = None) -> list[dict]:
    """Every probe prompt x encoder x probe seed, at the Milestone 3 sampler settings.

    The clip_lora probes run only when a trained LoRA is given (lora_id); otherwise they are skipped.
    """
    m3, g = cfg["milestone3"], cfg["generation"]
    root = Path(paths["milestone3_samples"])
    set_scheduler(pipe, m3["scheduler"])
    encoders = [e for e in m3["probe_encoders"] if e != "clip_lora" or lora_id]
    rows = []
    try:
        for enc in encoders:
            _use_lora(pipe, enc == "clip_lora")
            for p in tqdm(m3["probe_prompts"], desc=f"probes [{enc}]"):
                for k in m3["probe_seeds"]:
                    seed = cfg["seed"] + k
                    _, meta = _run_one(pipe, root, f"probe/{enc}", f"{p['id']}_seed{seed}", sweep="m3_probe",
                                       encoder=enc, prompt=p, seed=seed, steps=m3["steps"],
                                       guidance=m3["probe_guidance_scale"], height=g["height"], width=g["width"],
                                       **_encoder_kwargs(enc, p["prompt"], bert, lora_id))
                    rows.append({**meta, "category": p["category"], "probe_seed": k})
    finally:
        _use_lora(pipe, False)
    order = {e: i for i, e in enumerate(m3["probe_encoders"])}
    pids = {p["id"]: i for i, p in enumerate(m3["probe_prompts"])}
    rows.sort(key=lambda r: (pids[r["prompt_id"]], order[r["encoder"]], r["probe_seed"]))
    return rows


# ---------------------------------------------------------------- tables, grids and the label sheet

LABEL_COLUMNS = ["objects_correct", "attributes_correct", "count_correct", "spatial_correct", "style_correct",
                 "artifacts"]
LABEL_GUIDE = ("Fill each column with 1 (yes) or 0 (no). Leave a column blank when the prompt doesn't test it. "
               "artifacts: 1 if the image has visible artifacts (noise texture, smeared or melted shapes).")


def write_label_sheet(probe_rows: list[dict], path: Path) -> int:
    """Write the labeling sheet, or append rows for probe images it doesn't have yet. Returns rows added.

    Existing rows, and the labels in them, are never changed.
    """
    import csv

    path = Path(path)
    fields = ["prompt_id", "category", "prompt", "encoder", "seed", "path", *LABEL_COLUMNS, "notes"]
    existing = []
    if path.exists():
        # utf-8-sig: a sheet re-saved from Excel or Google Sheets may start with a byte-order mark.
        with open(path, newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            existing = list(reader)
            fields += [c for c in (reader.fieldnames or []) if c not in fields]  # keep columns the team added
    have = {(r["prompt_id"], r["encoder"], str(r["seed"])) for r in existing}
    new = [{"prompt_id": r["prompt_id"], "category": r["category"], "prompt": r["prompt_text"],
            "encoder": r["encoder"], "seed": r["seed"], "path": r["path"], **{c: "" for c in LABEL_COLUMNS},
            "notes": ""} for r in probe_rows if (r["prompt_id"], r["encoder"], str(r["seed"])) not in have]
    if not new:
        print(f"[keep] {path.name} already has every probe image; labels untouched")
        return 0
    tmp = path.with_name(path.name + ".part")
    write_csv(existing + new, tmp, fields)
    tmp.replace(path)  # atomic: an interrupted write never truncates the existing labels
    print(f"{path.name}: added {len(new)} unlabeled rows, kept {len(existing)} existing rows")
    return len(new)


def summarize_labels(path: Path):
    """Share of 'yes' per category x encoder for each label column, over the rows labeled so far."""
    import pandas as pd

    df = pd.read_csv(path)
    for c in LABEL_COLUMNS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    out = df.groupby(["category", "encoder"])[LABEL_COLUMNS].agg(["mean", "count"])
    return out.round(3)


def clip_summary(rows: list[dict], key: str = "setting"):
    import pandas as pd

    df = pd.DataFrame(rows)
    out = (df.groupby(key).agg(n=("clip_score", "size"), clip_score_mean=("clip_score", "mean"),
                              clip_score_std=("clip_score", "std"), elapsed_sec_mean=("elapsed_sec", "mean"))
             .reset_index())
    return out.round(4)


def probe_clip_summary(rows: list[dict]):
    """CLIP score per probe prompt and encoder: mean and std over seeds."""
    import pandas as pd

    df = pd.DataFrame(rows)
    out = (df.groupby(["category", "prompt_id", "encoder"])
             .agg(n=("clip_score", "size"), mean=("clip_score", "mean"), std=("clip_score", "std"))
             .reset_index())
    return out.round(3)


def comparison_grid(eval_set: list[dict], settings: list[dict], paths: dict, image_root: Path, out_path: Path,
                    n: int, cell: int = 192) -> Path:
    """Rows = the first n eval captions; columns = the real photo, then each setting."""
    root = Path(paths["milestone3_samples"])
    images, captions = [], []
    for r in eval_set[:n]:
        with Image.open(cached_path(r, image_root)) as im:
            images.append(im.convert("RGB"))
        captions.append(f"real | {r['caption'][:40]}")
        for s in settings:
            with Image.open(root / "eval" / s["id"] / f"{r['name']}.png") as im:
                images.append(im.convert("RGB"))
            captions.append(s["id"])
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    return _save_grid(images, captions, 1 + len(settings), Path(out_path), cell=cell)


def probe_grids(probe_rows: list[dict], paths: dict, out_dir: Path, cell: int = 192) -> list[Path]:
    """One grid per probe category: a row per prompt x encoder, a column per seed."""
    root = Path(paths["milestone3_samples"])
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    out = []
    for cat in dict.fromkeys(r["category"] for r in probe_rows):
        rows = [r for r in probe_rows if r["category"] == cat]
        ncols = len({r["probe_seed"] for r in rows})
        images, captions = [], []
        for r in rows:
            with Image.open(root / r["path"]) as im:
                images.append(im.convert("RGB"))
            captions.append(f"{r['prompt_id']} | {r['encoder']} | seed {r['seed']}")
        slug = cat.replace(" ", "_")
        out.append(_save_grid(images, captions, ncols, Path(out_dir) / f"grid_probe_{slug}.jpg", cell=cell))
    return out


def sampler_comparison(summary_df, cfg: dict, settings: list[dict]):
    """Stock SD 1.5 (the sd_default_setting) vs every other CLIP setting, with each metric's change.

    Columns: setting, scheduler, steps, guidance, the metrics, and the difference from
    stock SD (negative FID/KID/time = better, positive IS/CLIP = better).
    """
    import pandas as pd

    ref = cfg["milestone3"]["sd_default_setting"]
    s = summary_df.set_index("setting")
    if ref not in s.index:
        raise ValueError(f"{ref!r} has no results yet; run it in notebook 06")
    rows = []
    for st in settings:
        if st["encoder"] not in ("clip", "clip_lora") or st["id"] not in s.index:
            continue
        sched, steps = setting_sampler(cfg, st)
        r = s.loc[st["id"]]
        row = {"setting": st["id"], "scheduler": sched, "steps": steps, "guidance_scale": st["guidance_scale"]}
        for col in ("fid", "kid_x1000", "is_mean", "clip_score_mean", "elapsed_sec_mean"):
            row[col] = r[col]
            row[f"{col}_vs_sd_default"] = round(float(r[col]) - float(s.loc[ref, col]), 3)
        rows.append(row)
    out = pd.DataFrame(rows)
    return out.sort_values(["setting"], key=lambda x: x.map(lambda v: (v != ref, v))).reset_index(drop=True)


def plot_sensitivity(metrics_df, clip_df, settings: list[dict], floor: dict, out_path: Path):
    """Four panels: FID, KID and IS against guidance scale (CLIP), with BERT marked, plus FID vs CLIP score."""
    import matplotlib.pyplot as plt

    gs = {s["id"]: s["guidance_scale"] for s in settings}
    enc = {s["id"]: s["encoder"] for s in settings}
    m = metrics_df.set_index("setting")
    c = clip_df.set_index("setting")
    # The guidance curve uses only CLIP settings on the default sampler; settings with
    # their own sampler/steps (e.g. stock SD's PNDM-50) are drawn as separate markers.
    override = {s["id"] for s in settings if "scheduler" in s or "steps" in s}
    clip_ids = sorted((i for i in gs if enc[i] == "clip" and i in m.index and i not in override), key=gs.get)
    lora_ids = sorted((i for i in gs if enc[i] == "clip_lora" and i in m.index and i not in override), key=gs.get)
    bert_ids = [i for i in gs if enc[i] == "bert_projected" and i in m.index]
    extra_ids = [i for i in gs if enc[i] in ("clip", "clip_lora") and i in m.index and i in override]

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    panels = [("fid", None, "FID (lower is better)"), ("kid_x1000", "kid_x1000_std", "KID x1000 (lower is better)"),
              ("is_mean", "is_std", "Inception Score (higher is better)")]
    for ax, (col, err, title) in zip(axes.flat, panels):
        x = [gs[i] for i in clip_ids]
        ax.errorbar(x, m.loc[clip_ids, col], yerr=m.loc[clip_ids, err] if err else None, marker="o", capsize=3,
                    label="CLIP")
        if lora_ids:
            ax.errorbar([gs[i] for i in lora_ids], m.loc[lora_ids, col], yerr=m.loc[lora_ids, err] if err else None,
                        marker="D", color="C2", capsize=3, label="CLIP + COCO LoRA")
        for i in bert_ids:
            ax.errorbar([gs[i]], [m.loc[i, col]], yerr=[m.loc[i, err]] if err else None, marker="s", color="C3",
                        capsize=3, linestyle="none", label=f"BERT -> adapter ({i})")
        for k, i in enumerate(extra_ids):
            # Offset sideways so markers at the same guidance scale don't hide each other.
            ax.errorbar([gs[i] + 0.35 * (k + 1)], [m.loc[i, col]], yerr=[m.loc[i, err]] if err else None,
                        marker="^D"[k % 2],
                        color=f"C{4 + k}", capsize=3, linestyle="none", label=i)
        if col in floor:
            ax.axhline(floor[col], color="grey", linestyle="--", label="real photos, same n")
        ax.set(title=title, xlabel="guidance scale s")
        ax.legend(fontsize=8)

    ax = axes.flat[3]
    ax.plot(c.loc[clip_ids, "clip_score_mean"], m.loc[clip_ids, "fid"], "-o", label="CLIP")
    for i in clip_ids:
        ax.annotate(f"s={gs[i]:g}", (c.loc[i, "clip_score_mean"], m.loc[i, "fid"]), textcoords="offset points",
                    xytext=(5, 5), fontsize=8)
    if lora_ids:
        ax.plot(c.loc[lora_ids, "clip_score_mean"], m.loc[lora_ids, "fid"], "-D", color="C2", label="CLIP + COCO LoRA")
        for i in lora_ids:
            ax.annotate(f"s={gs[i]:g}", (c.loc[i, "clip_score_mean"], m.loc[i, "fid"]), textcoords="offset points",
                        xytext=(5, -10), fontsize=8, color="C2")
    for i in bert_ids:
        ax.plot(c.loc[i, "clip_score_mean"], m.loc[i, "fid"], "s", color="C3", label=f"BERT -> adapter ({i})")
    for k, i in enumerate(extra_ids):
        ax.plot(c.loc[i, "clip_score_mean"], m.loc[i, "fid"], "^D"[k % 2], color=f"C{4 + k}", label=i)
    ax.set(title="Fidelity vs alignment", xlabel="CLIP score (higher = better aligned)", ylabel="FID")
    ax.legend(fontsize=8)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
