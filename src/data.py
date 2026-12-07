"""COCO 2017 val: download, caption parsing and cleaning, manifest building.

Re-running is safe: downloads, extraction and the manifest are skipped when
their outputs already exist (pass force=True to rebuild).
"""

from __future__ import annotations

import hashlib
import json
import re
import zipfile
from collections import Counter
from pathlib import Path
from typing import Iterable

import requests
from tqdm.auto import tqdm

_WS = re.compile(r"\s+")


# ---------------------------------------------------------------- download / extract


def md5sum(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def verify_md5(path: Path, expected: str | None, label: str | None = None) -> None:
    """Raise if path's MD5 differs from expected. Skipped when expected is None."""
    if not expected:
        return
    actual = md5sum(path)
    if actual != expected:
        name = label or Path(path).name
        raise IOError(
            f"MD5 mismatch for {name}: got {actual}, expected {expected}. Delete {path} and rerun "
            f"to re-download. If the official file really changed, set data.md5['{name}'] to null "
            "in configs/config.yaml."
        )


def download(url: str, dest: Path, md5: str | None = None, chunk: int = 1 << 20, timeout: int = 60) -> Path:
    """Stream url to dest, verifying the MD5 when one is given.

    The data goes to dest.part and is renamed only after the size and checksum
    match, so an interrupted or tampered download never looks complete. An
    existing dest is re-verified before reuse.
    """
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        verify_md5(dest, md5)
        print(f"[skip] {dest.name} already downloaded")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    with requests.get(url, stream=True, timeout=timeout) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0)) or None
        with open(tmp, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc=dest.name) as bar:
            for block in r.iter_content(chunk_size=chunk):
                f.write(block)
                bar.update(len(block))
    if total is not None and tmp.stat().st_size != total:
        raise IOError(f"Incomplete download of {url}: {tmp.stat().st_size} of {total} bytes")
    try:
        verify_md5(tmp, md5, label=dest.name)
    except IOError:
        tmp.unlink()
        raise
    tmp.replace(dest)
    return dest


def safe_extract(zip_path: Path, out_dir: Path, members: Iterable[str] | None = None) -> list[Path]:
    """Extract a zip, refusing any member that would land outside out_dir (zip-slip)."""
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    with zipfile.ZipFile(zip_path) as zf:
        names = list(members) if members is not None else zf.namelist()
        for name in names:
            target = (out_dir / name).resolve()
            if target != out_dir and out_dir not in target.parents:
                raise ValueError(f"Unsafe path in archive {zip_path.name}: {name!r}")
            if name.endswith("/"):
                target.mkdir(parents=True, exist_ok=True)
                continue
            if target.exists():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_name(target.name + ".part")
            with zf.open(name) as src, open(tmp, "wb") as dst:
                while block := src.read(1 << 20):
                    dst.write(block)
            tmp.replace(target)  # an interrupted extraction never leaves a file that looks finished
            written.append(target)
    return written


def download_coco_val(cfg: dict, paths: dict[str, Path], images: bool = True) -> dict[str, Path]:
    """Fetch captions_val2017.json and (optionally) the 5,000 val2017 images."""
    d = cfg["data"]
    base = d["base_url"].rstrip("/")
    md5 = d.get("md5") or {}

    captions_path = paths["annotations"] / d["captions_file"]
    if not captions_path.exists():
        ann_name = Path(d["annotations_zip"]).name
        ann_zip = download(f"{base}/{d['annotations_zip']}", paths["raw"] / ann_name, md5=md5.get(ann_name))
        # Only the val captions file is needed. The archive stores it under annotations/.
        safe_extract(ann_zip, paths["annotations"].parent, members=[f"annotations/{d['captions_file']}"])
    else:
        print(f"[skip] {captions_path.name} already extracted")

    if images:
        if paths["images"].is_dir() and sum(1 for _ in paths["images"].glob("*.jpg")) >= 5000:
            print("[skip] val2017 images already extracted")
        else:
            img_name = Path(d["images_zip"]).name
            img_zip = download(f"{base}/{d['images_zip']}", paths["raw"] / img_name, md5=md5.get(img_name))
            safe_extract(img_zip, paths["images"].parent)
    return {"captions": captions_path, "images": paths["images"]}


# ---------------------------------------------------------------- caption cleaning


def clean_caption(text: str) -> str:
    """Strip and collapse internal whitespace (COCO captions contain stray newlines and spaces)."""
    return _WS.sub(" ", text).strip()


def word_count(text: str) -> int:
    return len(text.split())


def load_captions(captions_path: Path) -> tuple[dict, list]:
    with open(captions_path, encoding="utf-8") as f:
        raw = json.load(f)
    return {img["id"]: img for img in raw["images"]}, raw["annotations"]


def build_manifest(
    captions_path: Path,
    cache_rel_dir: str = "coco/val2017_512",
    min_words: int = 4,
    max_words: int = 40,
) -> tuple[list[dict], dict]:
    """Group cleaned captions by image.

    Each record looks like this:
        {image_id, file_name, file_path, width, height,
         captions: [{caption_id, raw, clean, lower, n_words}]}
    file_name is the original COCO file. file_path is the preprocessed 512x512
    JPEG, relative to the artifact root, so the manifest stays valid on any
    machine or Drive mount. width and height are the original dimensions.
    Captions outside [min_words, max_words] are dropped. Images left with no
    caption are dropped too. Returns (records, stats).
    """
    images, anns = load_captions(captions_path)
    by_image: dict[int, list[dict]] = {}
    reasons: Counter = Counter()
    for a in anns:
        clean = clean_caption(a["caption"])
        n = word_count(clean)
        if n < min_words:
            reasons["too_short"] += 1
            continue
        if n > max_words:
            reasons["too_long"] += 1
            continue
        by_image.setdefault(a["image_id"], []).append(
            {"caption_id": a["id"], "raw": a["caption"], "clean": clean, "lower": clean.lower(), "n_words": n}
        )

    records = []
    for image_id in sorted(images):
        caps = by_image.get(image_id)
        if not caps:
            reasons["image_without_captions"] += 1
            continue
        img = images[image_id]
        if Path(img["file_name"]).name != img["file_name"]:
            raise ValueError(f"Unexpected file_name in captions JSON: {img['file_name']!r}")
        records.append(
            {
                "image_id": image_id,
                "file_name": img["file_name"],
                "file_path": f"{cache_rel_dir.rstrip('/')}/{img['file_name']}",
                "width": img["width"],
                "height": img["height"],
                "captions": sorted(caps, key=lambda c: c["caption_id"]),
            }
        )
    stats = {
        "n_images_total": len(images),
        "n_captions_total": len(anns),
        "n_images_kept": len(records),
        "n_captions_kept": sum(len(r["captions"]) for r in records),
        "dropped": dict(reasons),
        "min_words": min_words,
        "max_words": max_words,
        "cache_rel_dir": cache_rel_dir,
    }
    return records, stats


def save_manifest(records: list[dict], path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)
    return path


def load_manifest(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def manifest_to_frame(records: list[dict]):
    """One row per caption, which is the convenient shape for EDA."""
    import pandas as pd

    rows = [
        {"image_id": r["image_id"], "file_name": r["file_name"], **c}
        for r in records
        for c in r["captions"]
    ]
    return pd.DataFrame(rows)


def prepare_manifest(cfg: dict, paths: dict[str, Path], force: bool = False) -> tuple[list[dict], dict]:
    """Build and save the manifest, plus a stats JSON next to it.

    An existing manifest is reused only if it was built with the current
    filter and cache settings. Otherwise it is rebuilt.
    """
    from .utils import load_json, save_json

    stats_path = paths["manifest"].with_suffix(".stats.json")
    wanted = {"min_words": cfg["data"]["min_words"], "max_words": cfg["data"]["max_words"],
              "cache_rel_dir": cfg["paths"]["cache"]}
    if paths["manifest"].exists() and stats_path.exists() and not force:
        stats = load_json(stats_path)
        if all(stats.get(k) == v for k, v in wanted.items()):
            print(f"[skip] manifest exists at {paths['manifest']}")
            return load_manifest(paths["manifest"]), stats
        print("[rebuild] manifest settings changed:", {k: (stats.get(k), v) for k, v in wanted.items()})
    records, stats = build_manifest(
        paths["annotations"] / cfg["data"]["captions_file"],
        cfg["paths"]["cache"],
        cfg["data"]["min_words"],
        cfg["data"]["max_words"],
    )
    save_manifest(records, paths["manifest"])
    save_json(stats, stats_path, add_env=True)
    return records, stats


# ---------------------------------------------------------------- COCO train2017 subset (LoRA training data)


def _fetch_image(url: str, dest: Path, retries: int = 3, timeout: int = 30) -> bool:
    """Download one image to dest (via dest.part), check it decodes, retry on failure. Quiet."""
    from PIL import Image

    import time

    if dest.exists() and dest.stat().st_size > 0:
        return True
    tmp = dest.with_name(dest.name + ".part")
    for attempt in range(retries):
        try:
            r = requests.get(url, timeout=timeout)
            if 400 <= r.status_code < 500:
                return False  # missing or forbidden: retrying won't help
            r.raise_for_status()
            tmp.write_bytes(r.content)
            with Image.open(tmp) as im:
                im.verify()
            tmp.replace(dest)
            return True
        except Exception:
            tmp.unlink(missing_ok=True)
            time.sleep(2**attempt)  # back off: 1 s, 2 s, 4 s
    return False


def prepare_train_subset(cfg: dict, paths: dict[str, Path], n: int | None = None, workers: int = 16,
                         force: bool = False) -> list[dict]:
    """A seeded subset of COCO train2017 for LoRA training, cached as 512x512 crops like the val images.

    The captions come from the annotations zip we already download for val. Only the
    chosen images are fetched, one by one, from images.cocodataset.org. An image that
    can't be downloaded or decoded is left out. These images are disjoint from val2017,
    so the eval captions and the FID reference stay untouched.
    """
    import random
    from concurrent.futures import ThreadPoolExecutor

    from .preprocess import cache_resized, cached_path

    from .utils import load_json, save_json

    d, n = cfg["data"], n or cfg["lora"]["n_train_images"]
    settings = {"n": n, "seed": cfg["seed"], "min_words": d["min_words"], "max_words": d["max_words"],
                "cache_rel_dir": cfg["paths"]["train_cache"]}
    settings_path = paths["train_manifest"].with_suffix(".settings.json")
    if paths["train_manifest"].exists() and settings_path.exists() and not force:
        if load_json(settings_path) == settings:
            records = load_manifest(paths["train_manifest"])
            print(f"[skip] train manifest has {len(records)} images (built with the same settings)")
            return records
        print("[rebuild] train subset settings changed")
    cap_path = paths["annotations"] / d["train_captions_file"]
    if not cap_path.exists():
        ann_name = Path(d["annotations_zip"]).name
        ann_zip = download(f"{d['base_url'].rstrip('/')}/{d['annotations_zip']}", paths["raw"] / ann_name,
                           md5=(d.get("md5") or {}).get(ann_name))
        safe_extract(ann_zip, paths["annotations"].parent, members=[f"annotations/{d['train_captions_file']}"])
    all_records, _ = build_manifest(cap_path, cfg["paths"]["train_cache"], d["min_words"], d["max_words"])
    all_records.sort(key=lambda r: r["image_id"])
    random.Random(cfg["seed"]).shuffle(all_records)
    chosen = all_records[:n]

    src = Path(paths["train_originals"])
    src.mkdir(parents=True, exist_ok=True)
    base = f"{d['base_url'].rstrip('/')}/{d['train_images_dir']}"
    todo = [r for r in chosen if not cached_path(r, paths["root"]).exists()]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        ok = list(tqdm(pool.map(lambda r: _fetch_image(f"{base}/{r['file_name']}", src / r["file_name"]), todo),
                       total=len(todo), desc="train2017 images"))
    print(f"downloaded {sum(ok)} of {len(todo)} missing images")
    print(cache_resized(chosen, src, paths["root"], size=cfg["image"]["size"], quality=cfg["image"]["jpeg_quality"]))
    records = [r for r in chosen if cached_path(r, paths["root"]).exists()]
    save_manifest(records, paths["train_manifest"])
    save_json(settings, settings_path)
    print(f"train subset: {len(records)} of {n} images cached")
    return records
