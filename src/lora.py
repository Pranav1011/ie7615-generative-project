"""LoRA fine-tuning of the Stable Diffusion 1.5 U-Net on COCO train2017, with CLIP conditioning.

This is our "enhanced model". The base SD 1.5 weights stay frozen; only rank-r LoRA
matrices on the U-Net's attention projections (self- and cross-attention) are trained,
with the standard denoising objective: predict the noise added to VAE latents of COCO
images, conditioned on CLIP embeddings of their captions.

- Data: a seeded subset of COCO train2017 (data.prepare_train_subset), disjoint from every
  val2017 image we evaluate on or use as the FID reference.
- Latents are encoded once and cached. A caption is picked at random per image per step,
  and replaced by "" with probability caption_dropout, so classifier-free guidance keeps working.
- Every step's image and caption choice comes from a generator seeded by (seed, step), so a
  run resumed from a checkpoint continues exactly where it stopped.
- Checkpoints (LoRA + optimizer + scaler + step) are written every save_every steps; the final
  weights are saved in the diffusers LoRA format, loadable with pipe.load_lora_weights().
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

STATE_FILE = "train_state.pt"


# ---------------------------------------------------------------- model pieces


def load_components(cfg: dict, device: str):
    """unet, vae, text_encoder, tokenizer and the DDPM noise scheduler of SD 1.5, pinned to the config revision."""
    from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
    from transformers import CLIPTextModel, CLIPTokenizer

    m = cfg["models"]
    rev = (m.get("revisions") or {}).get("diffusion")
    dtype = torch.float16 if device == "cuda" else torch.float32
    variant = m.get("diffusion_variant") if dtype == torch.float16 else None
    kw = {"revision": rev, "torch_dtype": dtype}
    unet = UNet2DConditionModel.from_pretrained(m["diffusion"], subfolder="unet", variant=variant, **kw).to(device)
    vae = AutoencoderKL.from_pretrained(m["diffusion"], subfolder="vae", variant=variant, **kw).to(device)
    text_encoder = CLIPTextModel.from_pretrained(m["diffusion"], subfolder="text_encoder", variant=variant,
                                                 **kw).to(device)
    tokenizer = CLIPTokenizer.from_pretrained(m["diffusion"], subfolder="tokenizer", revision=rev)
    noise_scheduler = DDPMScheduler.from_pretrained(m["diffusion"], subfolder="scheduler", revision=rev)
    return {"unet": unet, "vae": vae, "text_encoder": text_encoder, "tokenizer": tokenizer,
            "noise_scheduler": noise_scheduler}


def add_lora(unet, cfg: dict) -> list[torch.nn.Parameter]:
    """Freeze the U-Net, attach the LoRA adapter, keep its weights in fp32. Returns the trainable parameters."""
    from peft import LoraConfig

    lc = cfg["lora"]
    if lc["alpha"] != lc["rank"]:
        # diffusers' save_lora_weights doesn't store alpha, and loading assumes alpha == rank, so a
        # different alpha would silently change the LoRA's strength between training and evaluation.
        raise ValueError(f"lora.alpha ({lc['alpha']}) must equal lora.rank ({lc['rank']})")
    if lc["adapter_name"] in (getattr(unet, "peft_config", None) or {}):
        # Already attached (e.g. the notebook's timing run, then the full run, on the same model).
        params = [p for n, p in unet.named_parameters() if "lora_" in n]
        for p in params:
            p.requires_grad_(True)
            p.data = p.data.float()
        return params
    unet.requires_grad_(False)
    unet.add_adapter(LoraConfig(r=lc["rank"], lora_alpha=lc["alpha"], init_lora_weights="gaussian",
                                target_modules=list(lc["target_modules"])), adapter_name=lc["adapter_name"])
    params = [p for p in unet.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()
    return params


@torch.no_grad()
def encode_text(tokenizer, text_encoder, texts: list[str], device) -> torch.Tensor:
    """CLIP last hidden state [B, 77, 768], encoded exactly as the SD pipeline encodes prompts (no attention mask)."""
    ids = tokenizer(list(texts), padding="max_length", max_length=77, truncation=True,
                    return_tensors="pt").input_ids.to(device)
    return text_encoder(ids)[0]


@torch.no_grad()
def encode_latents(vae, image_paths: list[Path], device, batch_size: int = 8) -> torch.Tensor:
    """VAE latents [N, 4, 64, 64] (fp16, already multiplied by the VAE scaling factor)."""
    from PIL import Image

    from .preprocess import to_model_tensor

    out = []
    for start in tqdm(range(0, len(image_paths), batch_size), desc="vae latents", leave=False):
        batch = []
        for p in image_paths[start : start + batch_size]:
            with Image.open(p) as im:
                batch.append(to_model_tensor(im.convert("RGB")))
        x = torch.stack(batch).to(device, vae.dtype)
        lat = vae.encode(x).latent_dist.sample() * vae.config.scaling_factor
        out.append(lat.half().cpu())
    return torch.cat(out)


def cached_latents(vae, records: list[dict], root: Path, cache_file: Path, device) -> torch.Tensor:
    """Encode once; reuse the cache only if it holds exactly these images in this order."""
    from .preprocess import cached_path

    keys = [r["file_path"] for r in records]
    cache_file = Path(cache_file)
    if cache_file.exists():
        state = torch.load(cache_file, map_location="cpu", weights_only=True)
        if state.get("keys") == keys:
            return state["latents"]
        print(f"[re-encode] {cache_file.name}: image set changed")
    lat = encode_latents(vae, [cached_path(r, root) for r in records], device)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_file.with_name(cache_file.name + ".part")
    torch.save({"keys": keys, "latents": lat}, tmp)
    tmp.replace(cache_file)
    return lat


# ---------------------------------------------------------------- batches


def step_batch(records: list[dict], step: int, seed: int, batch_size: int, dropout: float) -> tuple[list[int], list[str]]:
    """Image indices and captions for one step, drawn from a generator seeded by (seed, step)."""
    g = torch.Generator().manual_seed(seed * 1_000_003 + step)
    idx = torch.randint(0, len(records), (batch_size,), generator=g).tolist()
    texts = []
    for i in idx:
        caps = records[i]["captions"]
        c = caps[int(torch.randint(0, len(caps), (1,), generator=g))]["clean"]
        texts.append("" if float(torch.rand(1, generator=g)) < dropout else c)
    return idx, texts


# ---------------------------------------------------------------- checkpoints


def _lora_state(unet, adapter: str) -> dict:
    from peft.utils import get_peft_model_state_dict

    return {k: v.detach().cpu() for k, v in get_peft_model_state_dict(unet, adapter_name=adapter).items()}


def save_state(unet, adapter, optimizer, scaler, sched, step: int, out_dir: Path, ema: float | None = None) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / (STATE_FILE + ".part")
    torch.save({"step": step, "lora": _lora_state(unet, adapter), "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(), "sched": sched.state_dict(), "ema": ema}, tmp)
    tmp.replace(out_dir / STATE_FILE)
    return out_dir / STATE_FILE


def read_state(out_dir: Path) -> dict | None:
    """The saved checkpoint (tensors and plain values only), or None. Loaded with weights_only=True."""
    f = Path(out_dir) / STATE_FILE
    return torch.load(f, map_location="cpu", weights_only=True) if f.exists() else None


def load_state(unet, adapter, optimizer, scaler, sched, out_dir: Path) -> tuple[int, float | None]:
    """Restore a checkpoint if there is one. Returns (step to resume from, loss EMA at that step)."""
    from peft.utils import set_peft_model_state_dict

    state = read_state(out_dir)
    if state is None:
        return 0, None
    set_peft_model_state_dict(unet, state["lora"], adapter_name=adapter)
    for p in (p for p in unet.parameters() if p.requires_grad):
        p.data = p.data.float()
    optimizer.load_state_dict(state["optimizer"])
    scaler.load_state_dict(state["scaler"])
    sched.load_state_dict(state["sched"])
    print(f"[resume] from step {state['step']}")
    return int(state["step"]), state.get("ema")


def truncate_log(log_path: Path, step: int) -> None:
    """Drop log rows after `step`: those steps were not checkpointed and will be trained (and logged) again."""
    log_path = Path(log_path)
    if not log_path.exists():
        return
    rows = [l for l in log_path.read_text().splitlines() if l.strip() and json.loads(l)["step"] <= step]
    log_path.write_text("".join(r + "\n" for r in rows))


def save_final(unet, adapter: str, out_dir: Path) -> Path:
    """Diffusers-format LoRA weights (pytorch_lora_weights.safetensors), loadable with pipe.load_lora_weights()."""
    from diffusers import StableDiffusionPipeline
    from diffusers.utils import convert_state_dict_to_diffusers
    from peft.utils import get_peft_model_state_dict

    layers = convert_state_dict_to_diffusers(get_peft_model_state_dict(unet, adapter_name=adapter))
    StableDiffusionPipeline.save_lora_weights(str(out_dir), unet_lora_layers=layers, safe_serialization=True)
    return Path(out_dir) / "pytorch_lora_weights.safetensors"


# ---------------------------------------------------------------- training


def train_lora(cfg: dict, paths: dict, records: list[dict], components: dict | None = None,
               max_steps: int | None = None, device: str | None = None, preview_fn=None) -> dict:
    """Train (or resume) the LoRA up to max_steps (default: cfg.lora.max_steps). Returns a summary.

    preview_fn(unet, step), if given, is called at step 0 and every preview_every steps
    (notebook 08 uses it to render a few fixed prompts).
    """
    lc, seed = cfg["lora"], cfg["seed"]
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device == "cuda"
    c = components or load_components(cfg, device)
    unet, vae, te, tok, noise_sched = c["unet"], c["vae"], c["text_encoder"], c["tokenizer"], c["noise_scheduler"]
    if noise_sched.config.prediction_type not in ("epsilon", "v_prediction"):
        raise ValueError(f"unsupported prediction type {noise_sched.config.prediction_type}")
    vae.requires_grad_(False)
    te.requires_grad_(False)
    adapter = lc["adapter_name"]
    if lc.get("gradient_checkpointing") and hasattr(unet, "enable_gradient_checkpointing"):
        unet.enable_gradient_checkpointing()
    params = add_lora(unet, cfg)
    latents = cached_latents(vae, records, paths["root"], paths["lora_latents"], device)

    optimizer = torch.optim.AdamW(params, lr=lc["learning_rate"], weight_decay=lc["weight_decay"])
    warm = max(1, int(lc["warmup_steps"]))
    sched = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1.0, (s + 1) / warm))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    out_dir, log_dir = Path(paths["lora_dir"]), Path(paths["lora_logs"])
    log_dir.mkdir(parents=True, exist_ok=True)
    start, ema = load_state(unet, adapter, optimizer, scaler, sched, out_dir)
    total = int(max_steps if max_steps is not None else lc["max_steps"])

    if preview_fn is not None and start == 0:
        preview_fn(unet, 0)
    unet.train()
    log_path = log_dir / "train_log.jsonl"
    truncate_log(log_path, start)
    step_times = []
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for step in tqdm(range(start, total), initial=start, total=total, desc="lora"):
        t0 = time.perf_counter()
        idx, texts = step_batch(records, step, seed, lc["batch_size"], lc["caption_dropout"])
        lat = latents[idx].to(device, unet.dtype)
        g = torch.Generator(device=device).manual_seed(seed * 7919 + step)
        noise = torch.randn(lat.shape, generator=g, device=device, dtype=lat.dtype)
        t = torch.randint(0, noise_sched.config.num_train_timesteps, (lat.shape[0],), generator=g,
                          device=device).long()
        noisy = noise_sched.add_noise(lat, noise, t)
        target = noise if noise_sched.config.prediction_type == "epsilon" else noise_sched.get_velocity(lat, noise, t)
        enc = encode_text(tok, te, texts, device).to(unet.dtype)
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            pred = unet(noisy, t, enc).sample
        loss = F.mse_loss(pred.float(), target.float())
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scale_before = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        if not use_amp or scaler.get_scale() >= scale_before:  # the step wasn't skipped for inf/NaN grads
            sched.step()
        if device == "cuda":
            torch.cuda.synchronize()
        step_times.append(time.perf_counter() - t0)
        ema = loss.item() if ema is None else 0.98 * ema + 0.02 * loss.item()
        done = step + 1
        if done % lc["log_every"] == 0 or done == total:
            rec = {"step": done, "loss": round(loss.item(), 5), "loss_ema": round(ema, 5),
                   "lr": sched.get_last_lr()[0], "sec_per_step": round(sum(step_times[-lc["log_every"]:]) /
                                                                      len(step_times[-lc["log_every"]:]), 3),
                   "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if device == "cuda" else None}
            with open(log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
        if done % lc["save_every"] == 0 or done == total:
            save_state(unet, adapter, optimizer, scaler, sched, done, out_dir, ema=ema)
        if preview_fn is not None and lc.get("preview_every") and done % lc["preview_every"] == 0:
            unet.eval()
            preview_fn(unet, done)
            unet.train()
    unet.eval()
    final = save_final(unet, adapter, out_dir)  # always reflects the latest step, so it is never stale
    tail = step_times[3:] or step_times  # skip warm-up steps in the timing estimate
    summary = {"steps_done": max(start, total), "resumed_from": start, "n_train_images": len(records),
               "sec_per_step": round(sum(tail) / len(tail), 3) if tail else None,
               "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if device == "cuda" else None,
               "final_weights": str(final), "loss_ema": round(ema, 5) if ema is not None else None}
    return summary


def eta_minutes(sec_per_step: float, steps: int) -> float:
    return round(sec_per_step * steps / 60, 1)


# ---------------------------------------------------------------- inference helpers


def load_lora(pipe, lora_dir: Path, adapter_name: str) -> None:
    """Attach the trained LoRA to an SD pipeline (off by default; switch it with set_lora)."""
    pipe.load_lora_weights(str(lora_dir), weight_name="pytorch_lora_weights.safetensors", adapter_name=adapter_name)
    pipe._ie7615_lora = adapter_name
    set_lora(pipe, False)


def set_lora(pipe, enabled: bool) -> None:
    """Turn the loaded LoRA on or off. Turning it on without one loaded is an error."""
    if enabled and not getattr(pipe, "_ie7615_lora", None):
        raise RuntimeError("No LoRA is loaded on this pipeline")
    if getattr(pipe, "_ie7615_lora", None):
        pipe.enable_lora() if enabled else pipe.disable_lora()
    pipe._ie7615_lora_on = bool(enabled)
