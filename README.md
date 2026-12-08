# From Words to Worlds: Text-to-Image with Transformer Encoders + Diffusion

IE 7615 Deep Learning for AI group project. We condition **Stable Diffusion v1.5** on Transformer text embeddings (**CLIP ViT-L/14**, plus **BERT-base** for comparison). Captions and images come from **COCO 2017 val**. Then we study how guidance scale, sampling steps, noise schedulers and encoder choice affect image quality (FID, IS) and prompt alignment (CLIP score).

- **Proposal:** [`docs/proposal.md`](docs/proposal.md)
- **Milestone 1 samples:** [`outputs/milestone1_samples/`](outputs/milestone1_samples/)
- **Milestone 2 results:** [`outputs/milestone2/`](outputs/milestone2/) (training log, sweep logs, grids, baseline samples), summarized [below](#milestone-2-model-integration-and-baseline-results)

## Repo layout
```
configs/config.yaml          every path, model ID, seed and generation setting
src/
  utils.py                   seeding, Drive-aware paths, JSON run logs, image grids
  data.py                    COCO download, caption cleaning, manifest
  preprocess.py              resize + center-crop to 512, [-1, 1] tensors, JPEG cache, Dataset
  embeddings.py              CLIP + BERT batch encoders, cosine similarity, save to .pt
  generate.py                SD 1.5 pipeline (fp16, attention slicing), seeded generate() + JSON sidecar
  bert_adapter.py            BERT -> CLIP-L token projection: training, split by image, baselines
  sweeps.py                  Milestone 2 sweeps (CLIP vs BERT, guidance, scheduler, steps), resumable
  metrics.py                 CLIP score (ViT-B/32) and per-setting summaries
  evaluation.py              Milestone 3: held-out eval set, FID / KID / IS (torch-fidelity), paired bootstrap, probes, plots
  demo.py                    Live demo: DemoEngine (CLIP / projected BERT / side by side, presets, CLIP score) + Gradio app
  lora.py                    LoRA fine-tuning of the SD 1.5 U-Net on COCO train2017 (resumable), load/toggle helpers
notebooks/
  00_colab_setup.ipynb       mount Drive, clone repo, install, GPU + version check
  01_data_prep.ipynb         download, clean, EDA, manifest + 512px cache to Drive
  02_text_embeddings.ipynb   CLIP/BERT embeddings, similarity checks, save to Drive
  03_baseline_generation.ipynb  5 prompts -> images, grid, prompts.json
  04_bert_projection_training.ipynb  train the BERT -> CLIP adapter, compare it to baselines
  05_milestone2_sweeps.ipynb  100 seeded generations + CLIP score, plots, results zip
  06_milestone3_evaluation.ipynb  FID / KID / IS + CLIP score on 500 held-out captions x 7 settings, probes, plots, results zip
  07_demo.ipynb              live Gradio demo with a public share link, plus a rehearsal grid of unseen prompts
  08_lora_training.ipynb     LoRA fine-tune on 5,000 COCO train2017 images: timing run, full run, previews, loss curve
docs/proposal.md             1-page Milestone 1 proposal
outputs/milestone1_samples/  committed Milestone 1 images + logs (small files only)
tests/                       fast CPU tests (no model downloads)
```

## Running in Google Colab
1. In Colab, go to **File → Open notebook → GitHub**, paste this repo's URL and open `notebooks/00_colab_setup.ipynb`.
2. Under **Runtime → Change runtime type**, choose **GPU** (a T4 is enough).
3. Run all cells. The first cell of every notebook mounts Drive, clones or pulls the repo to `/content/ie7615-generative-project` and installs `requirements.txt`, so each notebook also runs standalone.
4. Run the notebooks in order: **00 → 01 → 02 → 03** for Milestone 1, then **04 → 05** for Milestone 2, then **06** for Milestone 3. **07** runs the live demo. **08** trains the LoRA (our enhanced model). Notebook 04 needs the manifest from 01, and 05 and 06 need the adapter checkpoint from 04. Every step skips work whose output already exists, so it's safe to rerun cells or restart the runtime.
5. **Don't save notebooks back to GitHub from Colab.** That commits all their outputs. Change code locally, and put new settings or paths in `configs/config.yaml`, never in notebook cells.

**Private repo?** Add a Colab secret named `GITHUB_TOKEN` (key icon in the left sidebar) holding a fine-grained, read-only token for this repo. The setup cell uses it for clone and pull, and it never saves the token to `.git/config`.

### Approximate runtimes on a T4
- **01:** the first run downloads the 778 MB image zip and writes 5,000 cached JPEGs to Drive. After that it's seconds.
- **02:** loads CLIP ViT-L/14 and BERT-base, then encodes all 25,012 captions with each.
- **03:** a few seconds per 512×512 image at 30 steps. Each image's JSON sidecar records the measured time and peak VRAM.
- **06:** with `milestone3.n_eval: 500`, the five DPM-Solver++ 20-step settings (2,500 images) took 3.2 h of generation in the reference run (about 5.1 s per image, 3.0 s at s = 1). The stock-SD and 10-step settings took another 1.9 h (11.5 s and 2.3 s per image). Set `n_eval: 100` for a dry run of roughly 50 min; its images are reused by the full run.

## Where artifacts live
Large files never go into git. On Colab they live on Google Drive:
```
/content/drive/MyDrive/ie7615-generative/
  coco/raw/                 annotations + val2017 zips (downloaded once)
  coco/annotations/         captions_val2017.json
  coco/val2017_512/         512x512 center-cropped JPEG cache (about 300 MB)
  coco/manifest.jsonl       one record per image: image_id, file_name, file_path, width, height, captions
  embeddings/               clip_coco_val2017.pt, bert_coco_val2017.pt, embeddings_summary.json
  outputs/                  EDA figures, env logs, Drive mirror of generated samples
```
The original images are extracted to the Colab VM's local disk (`/content/scratch`), which is faster than Drive. They're re-extracted from the zip on Drive whenever the 512px cache needs rebuilding. When you run locally, everything goes under `./data/`. Set `IE7615_ARTIFACT_ROOT` to override the location.

## Reproducibility
- `configs/config.yaml` holds every setting. Notebooks read it instead of hard-coding values.
- `set_seed()` seeds Python, NumPy and torch. Every image is drawn from its own `torch.Generator` seeded with the configured seed (42).
- Every generated image gets a JSON sidecar. It records the prompt, seed, steps, guidance, scheduler, model ID, dtype, elapsed time, peak VRAM, library versions and GPU.
- **Pinned versions:** `requirements.txt` pins diffusers 0.42.1, transformers 5.22.1, accelerate 1.15.0 and safetensors 0.8.0. Colab's own CUDA build of torch is used as-is.
- **Integrity:** COCO zips are checked against their MD5s, and a mismatch stops the run. Each model is pinned to a Hub commit SHA (`models.revisions` in the config), and that SHA is logged in every sidecar.
- **CLIP embeddings:** saved embeddings are encoded without an attention mask, exactly as the SD pipeline encodes prompts, so they can be passed straight back in as `prompt_embeds`.
- **Model IDs** (checked on the Hugging Face Hub 2026-11-02):
  - `stable-diffusion-v1-5/stable-diffusion-v1-5` (the `runwayml/` repo was taken down in 2024 and now redirects here)
  - `openai/clip-vit-large-patch14`
  - `google-bert/bert-base-uncased`

## Milestone 1 prompts
Seed 42, 30 steps, guidance 7.5, PNDM. Two prompts are real COCO captions and three are custom prompts of increasing difficulty. The second table previews the later analysis.

**Real COCO captions**

| id | prompt | source |
|---|---|---|
| p1_coco_zebra | Herd of zebra grazing on dried grasses in open field. | COCO image 508586 |
| p2_coco_train | A train traveling down tracks next to a brick building. | COCO image 201148 |

**Custom prompts**

| id | prompt | difficulty |
|---|---|---|
| p3_single_object | a red apple on a white wooden table | single object |
| p4_spatial | a cat sitting to the left of a dog on a park bench | multiple objects + spatial relation |
| p5_style | a lighthouse on a rocky cliff at sunset, watercolor painting | scene + style descriptor |

### Results

![Milestone 1 samples](outputs/milestone1_samples/grid.png)

These come from one run with seed 42: a Colab T4, Python 3.13.16, torch 2.11.0+cu130, about 6.5–9 s per image and 3.4 GB peak VRAM. No image was flagged by the safety checker.

| Prompt | Result |
|---|---|
| p1 zebra | Faithful to the caption (see `coco_real_vs_generated.png`). |
| p2 train | Train and tracks are correct, but it shows modern towers instead of a brick building. The modifier was dropped. |
| p3 apple | The object is right, but the table is dark wood, not white. The attribute was not bound to its object. |
| p4 cat + dog | Two cats and no dog, so one object replaced another, and the left/right relation was lost. |
| p5 lighthouse | The watercolor style was applied well. |

The failures in p2–p4 are the known compositional limits of SD 1.5's CLIP conditioning. Later milestones will measure them with guidance-scale sweeps and CLIP score.

## Milestone 2: model integration and baseline results
Notebook 04 trains the BERT → CLIP adapter. Notebook 05 runs 100 seeded generations (the same 5 prompts, seed 42) across four sweeps and scores every image with CLIP score. All files are in [`outputs/milestone2/`](outputs/milestone2/). One run on 2026-11-18: a Colab T4, Python 3.13.16, torch 2.14.1+cu130, diffusers 0.42.1, transformers 5.22.1, 3.71 GB peak VRAM. No image was flagged by the safety checker.

### BERT → CLIP adapter
SD 1.5's U-Net cross-attends to CLIP ViT-L/14 hidden states (`[77, 768]`). BERT-base has the same shape but a different embedding space and tokenizer, so we train an adapter that maps BERT's last hidden state into CLIP space. The architecture is Linear → LayerNorm → GELU, then 2 pre-norm Transformer encoder layers (8 heads, feed-forward 3072, dropout 0.1), then Linear. The loss is `MSE + 0.5 · (1 − cosine)`, trained for 15 epochs with AdamW (lr 3e-4, weight decay 0.01, cosine decay) and batch size 128.

- **Data:** 25,012 caption pairs from COCO 2017 val. The split is by image (seeded), so all captions of an image fall on one side: 22,500 training pairs from 4,498 images and 2,502 validation pairs from 500 images.
- **No leakage:** the two images whose captions are generation prompts (508586, 201148) are excluded from both sides.
- **Epoch selection:** by validation loss on content tokens (CLIP BOS through EOS). Padding positions look alike for every caption and would dominate an all-token metric.

| Method (validation) | MSE, content | Cosine, content | MSE, all 77 | Cosine, all 77 |
|---|---|---|---|---|
| Mean CLIP embedding (per position) | 0.7425 | 0.4786 | 0.7349 | 0.5207 |
| Linear map per position | 0.6822 | 0.5957 | 0.5236 | 0.6988 |
| **Adapter (epoch 15)** | **0.3755** | **0.7815** | **0.2507** | **0.8649** |

Validation loss fell every epoch, from 0.7421 at epoch 1 to 0.4847 at epoch 15, the best epoch. Train and validation content cosine stay close (0.7807 vs 0.7815), so the adapter is not overfitting. Log and curve: [`bert_training_log.csv`](outputs/milestone2/logs/bert_training_log.csv), [`bert_training_curve.png`](outputs/milestone2/logs/bert_training_curve.png).

### Sweeps
Each setting is scored over the 5 prompts with **CLIP score** = 100 · max(cos(image, text), 0), using **CLIP ViT-B/32**. That's a different checkpoint from the ViT-L/14 encoder SD conditions on, so the generator isn't scored by its own text encoder. The table shows the mean ± standard deviation over the 5 prompts, plus mean seconds per image.

| Sweep | Setting | CLIP score | s / image |
|---|---|---|---|
| Encoder (PNDM, 30 steps, s = 7.5) | CLIP (native) | 32.56 ± 3.67 | 6.76 |
| | BERT → adapter | 28.98 ± 5.59 | 6.31 |
| Guidance scale s (CLIP, PNDM, 30 steps) | 1.0 | 31.37 ± 4.46 | 3.98 |
| | 3.0 | 32.17 ± 2.63 | 6.59 |
| | 5.0 | 32.39 ± 2.49 | 6.60 |
| | 7.5 | 32.56 ± 3.67 | 6.60 |
| | 10.0 | 32.59 ± 3.27 | 6.61 |
| | 15.0 | 32.10 ± 4.09 | 6.59 |
| Scheduler (CLIP, 30 steps, s = 7.5) | PNDM | 32.56 ± 3.67 | 6.60 |
| | DDIM | 32.72 ± 3.15 | 6.40 |
| | DPM-Solver++ | 32.89 ± 1.77 | 6.38 |
| | Euler | 32.83 ± 2.13 | 6.38 |
| Steps, DDIM (CLIP, s = 7.5) | 10 / 20 / 30 / 50 | 33.05 / 32.29 / 32.72 / 32.37 | 2.29 / 4.34 / 6.39 / 10.49 |
| Steps, DPM-Solver++ (CLIP, s = 7.5) | 10 / 20 / 30 / 50 | 33.05 / 32.70 / 32.89 / 33.27 | 2.29 / 4.33 / 6.37 / 10.46 |

Guidance 1.0 runs one U-Net pass per step instead of two, which is why it's faster. Grids: [`grid_clip_vs_bert.jpg`](outputs/milestone2/samples/grid_clip_vs_bert.jpg), [`grid_cfg_sweep.jpg`](outputs/milestone2/samples/grid_cfg_sweep.jpg), [`grid_scheduler_sweep.jpg`](outputs/milestone2/samples/grid_scheduler_sweep.jpg), [`grid_steps_sweep.jpg`](outputs/milestone2/samples/grid_steps_sweep.jpg). Every run is in [`sweep_runs_log.csv`](outputs/milestone2/logs/sweep_runs_log.csv).

**CLIP vs BERT, per prompt**

| Prompt | CLIP | BERT → adapter | Difference |
|---|---|---|---|
| p1 zebra | 32.39 | 29.65 | +2.74 |
| p2 train | 27.98 | 28.92 | −0.94 |
| p3 apple | 30.18 | 36.33 | −6.15 |
| p4 cat + dog | 35.22 | 29.45 | +5.77 |
| p5 lighthouse | 37.04 | 20.58 | +16.46 |

### Observations
- **The adapter learns the mapping, but not closely enough for SD.** It clearly beats both baselines (content cosine 0.78 vs 0.60). Yet every BERT-conditioned image shows heavy artifacts: oversaturated colour, noise-like texture, smeared shapes. The U-Net was trained on exact CLIP states, so a 0.78-cosine approximation is still off-distribution for it.
- **CLIP score misses image quality.** CLIP wins on mean score by 3.6 points, but the per-prompt gap ranges from −6.2 to +16.5, and BERT wins on two prompts. On p3, BERT scores 36.33 against CLIP's 30.18 with an image that looks like a tomato on a plate. CLIP score measures text–image alignment, not fidelity, which is why Milestone 3 adds FID and IS.
- **Guidance:** s = 1.0 is the only clearly worse setting (31.37), and its images are washed out and nearly grey. From 3 to 15, the means lie within 0.5 of each other, well inside the spread across prompts. Visually, s = 7.5–10 looks best. At s = 15, colours oversaturate (purple-tinted zebras, a cartoon-coloured train, a blown-out sun).
- **Schedulers:** all four score within 0.33 of each other. DPM-Solver++ has the smallest spread across prompts (± 1.77).
- **Steps:** CLIP score doesn't rise with steps, while time grows linearly (2.3 s at 10 steps vs 10.5 s at 50). DPM-Solver++ keeps the same composition from 10 to 50 steps. DDIM's composition shifts: p4 goes from one cat at 10–30 steps to two cats at 50, and at 10 steps p3 puts the apple on a plate.
- **Compositional failures persist under every setting.** p4 never shows a dog: it's one cat at s = 3–5 and two cats at s ≥ 7.5. p2's brick building is mostly missing, though it appears at DPM-Solver++ 30 and 50 steps. These are limits of SD 1.5's conditioning, not of sampling.
- **Reproducibility:** settings that recur across sweeps were generated independently and compared pixel by pixel. There are 15 groups: for each of the 5 prompts, the default image from the baseline, guidance and scheduler sweeps, plus DDIM and DPM-Solver++ at 30 steps from the scheduler and step sweeps. All 15 were identical (max absolute pixel difference 0).

### Limits and next steps (Milestone 3)
These results use 5 prompts and one seed, so the differences inside the guidance, scheduler and step sweeps are not statistically meaningful. Only the adapter-vs-baseline gap and the visual failure modes are firm findings. Milestone 3 adds FID and Inception Score on a larger set of COCO captions, several seeds per prompt, and a closer look at the adapter's off-distribution artifacts.

## Milestone 3: evaluation and analysis
Notebook 06 generates one image for each of 500 held-out COCO captions, under each of seven settings. The captions come from the 500 images the BERT adapter never trained on.

The settings are:
- CLIP at guidance s = 1, 3, 7.5 and 15, and projected BERT at s = 7.5, all with DPM-Solver++ at 20 steps;
- **stock Stable Diffusion 1.5** (PNDM, 50 steps, s = 7.5) as the "before" baseline;
- DPM-Solver++ at 10 steps.

Caption *i* uses seed 42 + *i* in every setting.

Every image is scored with FID, KID and Inception Score against the other 4,498 real COCO val images, and with CLIP score (ViT-B/32). For FID and KID, generated images are JPEG-encoded at quality 95 to match the real photos. The "real photos" row scores the evaluation images' own photos the same way, which gives an approximate floor at this sample size.

The safety checker blacked out 33 captions in at least one setting, so every row is scored on the same 467 captions. The run used one Colab T4. Peak VRAM was 6.19 GB, in the stock-SD (PNDM-50) run; the DPM-Solver++ runs peaked at 3.71 GB. All files are in [`outputs/milestone3/`](outputs/milestone3/).

| Setting | Sampler | FID ↓ | KID ×10³ ↓ | IS ↑ | CLIP score ↑ | s / image | NSFW-flagged |
|---|---|---|---|---|---|---|---|
| Real photos (same captions) | – | 77.64 | -0.29 ± 1.05 | 16.83 ± 1.65 | 30.68 ± 3.30 | – | 0 |
| Stock SD 1.5: PNDM-50, s = 7.5 | PNDM, 50 | 84.80 | 4.97 ± 2.47 | 17.34 ± 1.81 | 31.20 ± 2.83 | 11.49 | 0 |
| CLIP, s = 1 | DPM++, 20 | 99.80 | 12.30 ± 4.04 | 11.94 ± 0.87 | 27.06 ± 3.21 | 2.96 | 2 |
| CLIP, s = 3 | DPM++, 20 | 81.91 | 1.75 ± 1.12 | 17.18 ± 2.46 | 30.61 ± 2.83 | 5.10 | 3 |
| CLIP, s = 7.5 | DPM++, 20 | 86.12 | 5.45 ± 2.22 | 17.15 ± 2.36 | 31.22 ± 2.88 | 5.09 | 1 |
| CLIP, s = 15 | DPM++, 20 | 87.66 | 7.19 ± 2.03 | 16.20 ± 1.74 | 31.33 ± 2.88 | 5.09 | 4 |
| CLIP, s = 7.5, 10 steps | DPM++, 10 | 85.56 | 5.79 ± 2.01 | 16.23 ± 1.76 | 31.04 ± 2.91 | 2.32 | 1 |
| BERT → adapter, s = 7.5 | DPM++, 20 | 120.13 | 30.11 ± 3.59 | 10.46 ± 1.28 | 27.09 ± 3.75 | 5.05 | 25 |

KID's ± is the std over 100 random subsets, IS's is over 10 splits, and CLIP score's is over captions. The NSFW count is the number of captions flagged in that setting before the shared subset was taken.

**Paired CLIP-score differences against CLIP s = 7.5** (DPM++, 20 steps; same captions and seeds; 2,000-resample bootstrap):

| Setting vs CLIP s = 7.5 (DPM++, 20) | Mean CLIP-score difference | 95% CI | Captions where it scores higher |
|---|---|---|---|
| Stock SD 1.5: PNDM-50, s = 7.5 | -0.02 | [-0.13, +0.10] | 53.1% |
| CLIP, s = 1 | -4.16 | [-4.49, -3.83] | 12.8% |
| CLIP, s = 3 | -0.60 | [-0.77, -0.43] | 37.5% |
| CLIP, s = 15 | +0.11 | [-0.05, +0.27] | 52.9% |
| CLIP, s = 7.5, 10 steps | -0.17 | [-0.31, -0.03] | 44.3% |
| BERT → adapter, s = 7.5 | -4.13 | [-4.50, -3.77] | 16.1% |
| Real photos (same captions) | -0.53 | [-0.79, -0.23] | 42.8% |

![Sensitivity: FID, KID and IS against guidance scale, and FID against CLIP score](outputs/milestone3/logs/sensitivity.png)

### Stock SD 1.5 vs our tuned pipeline, and sampling steps
The change from stock SD is shown in brackets ([`sd_default_vs_tuned.csv`](outputs/milestone3/logs/sd_default_vs_tuned.csv)):

| Pipeline | FID | KID ×10³ | IS | CLIP score | s / image | Speed-up vs stock |
|---|---|---|---|---|---|---|
| Stock SD 1.5 (PNDM, 50 steps, s = 7.5) | 84.80 | 4.97 | 17.34 | 31.20 | 11.49 | 1.0× |
| Tuned for alignment (DPM++, 20 steps, s = 7.5) | 86.12 (+1.32) | 5.45 (+0.48) | 17.15 (-0.19) | 31.22 (+0.02) | 5.09 | 2.3× |
| Tuned for fidelity (DPM++, 20 steps, s = 3) | 81.91 (-2.89) | 1.75 (-3.22) | 17.18 (-0.16) | 30.61 (-0.59) | 5.10 | 2.3× |
| Fast (DPM++, 10 steps, s = 7.5) | 85.56 (+0.77) | 5.79 (+0.81) | 16.23 (-1.11) | 31.04 (-0.15) | 2.32 | 4.9× |

- **Same quality, 2.3× faster.**
  - At stock SD's guidance, our DPM-Solver++ 20-step pipeline matches it on alignment (paired CLIP-score difference −0.02, CI [−0.13, +0.10]).
  - Its KID difference (+0.48) is well inside either setting's ±2.2–2.5 spread.
  - It runs in 5.09 s per image instead of 11.49 s. The improvement at s = 7.5 is speed, not image quality.
- **Better fidelity when tuned for it.** At s = 3, the same pipeline beats stock SD on FID (−2.89) and KID (−3.22), still 2.3× faster, at a cost of 0.59 CLIP-score points.
- **Sampling steps barely matter with DPM-Solver++.**
  - FID is 85.56 at 10 steps, 86.12 at 20, and 84.80 for stock SD's 50 PNDM steps. The differences are small and don't fall with more steps.
  - Going from 20 to 10 steps costs 0.17 CLIP-score points (CI excludes zero, but the effect is tiny) and halves the time again (2.32 s, 4.9× faster than stock).
  - The 50-step row changes the sampler as well, so it isn't a clean steps-only comparison.

### Findings
- **Guidance trades fidelity for alignment.**
  - Image quality is best at s = 3: FID 81.91 and KID 1.75 ± 1.12, the closest of any setting to the real photos. It worsens as guidance rises (FID 86.12 at s = 7.5, 87.66 at s = 15).
  - Alignment moves the other way: CLIP score at s = 3 is 0.60 below s = 7.5 (CI excludes zero). Going from 7.5 to 15 adds nothing (+0.11, CI includes zero) while costing image quality.
  - Without guidance (s = 1), both suffer: FID 99.80 and a CLIP score 4.16 lower.
- **Guided images out-score real photos on CLIP score.** At s = 7.5, generated images score 0.53 higher than the real photos of the same captions (CI excludes zero). Guidance pushes images toward whatever CLIP associates with the text, so CLIP score is not a ceiling set by real data. It has to be read alongside FID/KID.
- **The BERT adapter is worst on every metric.**
  - Its FID is 120.13 and KID 30.11, against 86.12 and 5.45 for CLIP at the same guidance. Its IS is 10.46.
  - Its CLIP score is 4.13 below CLIP (CI −4.50 to −3.77), about the same as running CLIP without guidance.
  - It triggered the safety checker 25 times, against 0–4 for the CLIP settings, which is consistent with its artifact-heavy images.
  - This confirms at n = 467 what Milestone 2 saw on 5 prompts.
- **Visual comparison** ([`grid_eval_comparison.jpg`](outputs/milestone3/samples/grid_eval_comparison.jpg)):
  - At s = 1, scenes are muddled and desaturated; s = 3 looks the most photographic.
  - From s = 7.5, objects match the caption more literally, with rising contrast and saturation.
  - BERT images keep the noise-like texture and oversaturation, and sometimes substitute objects: a "burgundy low-rider" becomes a box truck.
  - Text on signs is garbled in every setting.

### Alignment probes
Each of the 11 probe prompts targets one skill. Each ran with 4 seeds and both encoders at s = 7.5 (DPM++, 20 steps). The table shows CLIP score as mean ± std over the seeds.

| Category | Probe | CLIP | BERT → adapter | Gap |
|---|---|---|---|---|
| attribute binding | a1_color_binding | 32.52 ± 0.94 | 30.97 ± 1.02 | +1.55 |
| attribute binding | a2_two_objects_colors | 32.95 ± 1.97 | 26.11 ± 1.58 | +6.84 |
| attribute binding | a3_material | 30.98 ± 1.34 | 30.07 ± 3.33 | +0.91 |
| counting | c1_three | 30.76 ± 1.45 | 28.41 ± 3.38 | +2.36 |
| counting | c2_two | 31.21 ± 2.85 | 27.83 ± 3.21 | +3.38 |
| real caption | r1_coco_zebra | 31.59 ± 1.48 | 28.08 ± 1.87 | +3.51 |
| real caption | r2_coco_train | 29.38 ± 1.02 | 25.17 ± 1.74 | +4.21 |
| spatial relation | s1_left_of | 32.27 ± 2.52 | 28.12 ± 3.08 | +4.14 |
| spatial relation | s2_on_top | 30.96 ± 1.53 | 27.92 ± 3.26 | +3.03 |
| style | t1_watercolor | 34.78 ± 1.24 | 21.16 ± 2.38 | +13.62 |
| style | t2_pixel_art | 33.63 ± 0.60 | 27.54 ± 2.75 | +6.09 |

- **CLIP scores higher on all 11 probes.** The clearest gaps are style (watercolor +13.62, pixel art +6.09) and the two-object colour prompt (+6.84). With 4 seeds, the small gaps (a1, a3) fall within seed-to-seed spread.
- **Files:** grids for each category are in [`outputs/milestone3/samples/`](outputs/milestone3/samples/).

**Rubric labels** (correct / judged):

| Category | Encoder | Objects | Attributes | Count | Spatial | Style | Artifacts ↓ |
|---|---|---|---|---|---|---|---|
| attribute binding | CLIP | 6/12 | 2/12 | – | 2/8 | – | 0/12 |
| attribute binding | BERT → adapter | 1/12 | 0/12 | – | 0/8 | – | 8/12 |
| counting | CLIP | 8/8 | – | 3/8 | – | – | 0/8 |
| counting | BERT → adapter | 3/8 | – | 4/8 | – | – | 7/8 |
| spatial relation | CLIP | 5/8 | – | – | 4/8 | – | 0/8 |
| spatial relation | BERT → adapter | 2/8 | – | – | 1/8 | – | 7/8 |
| style | CLIP | 8/8 | – | – | – | 8/8 | 0/8 |
| style | BERT → adapter | 4/8 | – | – | – | 0/8 | 8/8 |
| real caption | CLIP | 7/8 | 7/8 | – | – | – | 0/8 |
| real caption | BERT → adapter | 1/8 | 1/8 | – | – | – | 8/8 |
| **All 11 probes** | **CLIP** | **34/44** | **9/20** | **3/8** | **6/16** | **8/8** | **0/44** |
| **All 11 probes** | **BERT → adapter** | **11/44** | **1/20** | **4/8** | **1/16** | **0/8** | **38/44** |

Each of the 88 probe images was labeled 1/0 on the rubric items its prompt tests; items it doesn't test are left out (– in the table). **The labels were assigned by an LLM (Claude) from visual inspection of the probe grids, then reviewed against the images by a team member, who reached the same conclusions.** They are a structured qualitative check, not a measured benchmark. Every label and its one-line reason is in [`probe_labels.csv`](outputs/milestone3/logs/probe_labels.csv), and the counts in [`probe_label_summary.csv`](outputs/milestone3/logs/probe_label_summary.csv).

- **CLIP draws the right objects in 34/44 images, but gets the named attributes right in only 9/20, and in only 2/12 on the attribute-binding probes themselves (the other 7 correct are real-caption attributes such as 'dried grasses'). It gets spatial relations right in 6/16.**
  - Attribute binding is the clearest failure: "a red cube on top of a blue sphere" never shows a blue sphere (0/4), and colour moves to the wrong object on "a yellow car next to a green bicycle".
  - "A cat to the left of a dog" fails on all 4 seeds; "a cup on top of a stack of books" succeeds on all 4.
- **Counting is weak for both encoders.** "Three apples on a plate" is never exactly right (CLIP 0/4: four or more apples). "Two dogs in the snow" is right on 3/4 (CLIP) and 4/4 (BERT).
- **CLIP follows style every time (8/8), and none of its 44 images has visible artifacts.**
- **BERT → adapter fails differently.** It draws the right objects in only 11/44, follows style 0/8 (the watercolor prompt never shows a lighthouse), and has visible artifacts in 38/44.
- **These labels agree with the CLIP-score gaps,** but they also show what CLIP score can't. CLIP's cube prompt scores 32.52 while failing the rubric on every seed.

### Limits
- **Sample size:** FID at n = 467 is biased upward, so these values are comparable only with each other and with the real-photo row, not with published FID-30k numbers. KID is unbiased at this size.
- **Seeds:** each setting uses one seed per caption. The paired design controls for caption and noise, but not for seed-to-seed variance within a setting.
- **Inception Score** uses ImageNet classes and is a weak measure for COCO scenes. It is reported for completeness.
- **The adapter's safety flags** (25) shrink the shared subset more than any other setting. The dropped captions are likely among BERT's worst images, so dropping them probably makes BERT's scores look slightly better, not worse.

## Live demo
Notebook 07 opens a Gradio page on a Colab T4 and prints a public `https://….gradio.live` link. The page has one prompt box and one button.

**What you see:** two images from Stable Diffusion 1.5 with the same seed:
- **a**: the model as shipped;
- **b**: the model with our COCO-trained LoRA (notebook 08).

Each image is captioned with its CLIP score (ViT-B/32) and generation time.

**Settings:** every prompt uses DPM-Solver++ at 20 steps with guidance 7.5. In Milestone 3 that setting matched stock SD's alignment at 2.3× its speed. Each image takes about 5 s, so about 10 s per prompt.

**Known-limit notes:** prompts that hit one get a short note backed by our Milestone 3 probe rubric:
- counting: CLIP drew the right count in 3/8 probe images;
- left/right and "on top of": 6/16;
- two colours on two objects: attributes right in 2/12 attribute-binding probe images;
- text inside images: garbled in every setting.

**How it behaves:**
- **Bad input:** an empty or overlong prompt returns a message instead of an error.
- **Long prompts:** prompts longer than CLIP's 77 tokens get a truncation warning.
- **Safety checker:** if it blacks out an image, the page says so.
- **Concurrency:** one generation runs at a time.
- **Records:** every image is saved with a JSON sidecar to `outputs/demo/` on Drive.
- **Access:** without a Colab secret `DEMO_PASSWORD`, the link is open to anyone who has it.

**Rehearsal:** before launching, the notebook renders the 10 example prompts in `demo.example_prompts`, none of them used in evaluation, as base-vs-LoRA pairs.

**Under the hood:** `DemoEngine` also supports LoRA-only, base-only and base-vs-BERT views (`demo.MODES`), but the page doesn't expose them. The engine is UI-free and unit-tested on CPU with a fake pipeline (`tests/test_demo.py`). The page was driven in Chrome with Playwright against that pipeline.

### Running the demo on a Mac (no Colab)
The same page runs locally on an Apple-silicon Mac, using its GPU (MPS) in fp16. Download `pytorch_lora_weights.safetensors` from `ie7615-generative/checkpoints/lora_coco/` on Drive into a folder, then:
```bash
.venv/bin/python scripts/run_demo_local.py --lora-dir ~/Downloads/lora_coco
```
It warms up with one pair, then opens `http://127.0.0.1:7860`.

**Speed:** measured on an M3 Pro at the demo settings (DPM-Solver++, 20 steps), after a warm-up image:
- **Stock SD 1.5:** 9.9 s per image.
- **With a rank-16 LoRA attached:** 10.3 s per image.
- **Per prompt:** about 20 s.
- **Images:** none came out black in fp16.

### Static gallery (GitHub Pages)
`docs/gallery/` is a static page of base-vs-LoRA pairs for the 18 prompts in config `gallery`, all with seed 7. The prompts cover four groups: everyday scenes, animals, style and imagination, and four known-limit probes. Every prompt is shown and nothing is regenerated. It needs no server, so it is the fallback if no live demo is available.
```bash
.venv/bin/python scripts/build_gallery.py --lora-dir ~/Downloads/lora_coco   # resumable
.venv/bin/python scripts/build_gallery.py --render-only                     # rebuild index.html only
```
`tests/test_gallery.py` covers these cases:
- every pair uses one seed, with the LoRA only on the right;
- a rerun reuses finished pairs, unless the seed or settings changed;
- editing or reordering the prompt list never pairs an image with the wrong prompt;
- an interrupted rerun keeps pairs it hadn't reached yet;
- building refuses to run without the LoRA;
- the page isn't rendered from a partial gallery, since it claims every prompt is shown;
- prompts are HTML-escaped on the page.

The live demo and gallery load SD 1.5 in fp16 on an Apple GPU. All other code keeps fp32 off CUDA, so evaluation numbers don't depend on the machine.

## Enhanced model: LoRA fine-tune on COCO (in progress)
Notebook 08 trains a LoRA for Stable Diffusion 1.5 with its own CLIP text encoder. The base weights stay frozen.

**Model and training:**
- **Adapters:** rank 16, on the query/key/value/output projections of every U-Net attention layer (self- and cross-attention).
- **Objective:** the standard noise-prediction loss on VAE latents.
- **Data:** 5,000 COCO **train2017** images with their captions.
- **Optimizer and steps:** AdamW at lr 1e-4 with 100 warm-up steps; batch 4; 2,000 steps.
- **Speed and memory:** fp16 autocast with gradient checkpointing.
- **Caption dropout:** 10%, so classifier-free guidance keeps working.

**The comparison is fair.** The training images are disjoint from all val2017 images, so the 500 evaluation captions and the 4,498-image FID reference are never seen in training. Notebook 08 asserts that there is no overlap.

**Reproducibility:**
- Every step's images, captions, noise and timesteps come from a generator seeded by the step number.
- A run resumed from a checkpoint (saved every 250 steps) continues exactly where it stopped; a CPU test checks that resumed and uninterrupted runs produce identical weights.
- Preview renders of three fixed prompts are saved at step 0 (the base model) and every 500 steps.

The LoRA will be evaluated in notebook 06 on the same 500 captions and probes as every other setting, and shown next to the base model in the demo. Results will be added here once that run exists.

## Local development (optional, CPU only)
```bash
uv venv .venv && uv pip install --python .venv/bin/python torch torchvision --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/bin/python -r requirements.txt pytest
.venv/bin/python -m pytest -q
```
