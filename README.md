# Video Prompt Inversion

Given an AI-generated video, recover the text prompt that produced it.

Final project for COMS W4995 Deep Learning for Computer Vision (Columbia, Fall 2026). Report: [PDF](report/Video_Prompt_Inversion.pdf).

We train on 52,189 (video, prompt) pairs from VidProM (ModelScope generations). Each video is encoded with a frozen CLIP ViT-B/32. A small temporal encoder pools the 16 frame embeddings into one video embedding, which is aligned with the CLIP text embedding of the true prompt (InfoNCE) and mapped to prefix tokens for a fine-tuned GPT-2 that writes the prompt.

![Architecture](figures/architecture.jpeg)

## Results (test set, 1,000 videos)

| Method | R@1 | R@5 | CLIP-T | CLIP-T (shuffled video) |
|---|---|---|---|---|
| Zero-shot CLIP (mean of frames) | 0.642 | 0.835 | — | — |
| Nearest training prompt | — | — | 0.643 | — |
| Ours, temporal, λ = 0 | 0.657 | 0.850 | **0.699** | 0.538 |
| Ours, temporal, λ = 0.1 | 0.656 | **0.857** | 0.691 | 0.529 |
| Ours, temporal, λ = 1 | 0.623 | 0.837 | 0.689 | 0.528 |
| Ours, mean-only, λ = 0.1 | 0.642 | 0.835 | 0.696 | 0.535 |
| Ours, + patches, λ = 0.1 | **0.661** | 0.851 | 0.696 | 0.542 |

- R@k: retrieval of the true prompt among the 1,000 test prompts using the video embedding.
- CLIP-T: CLIP text similarity between the generated and true prompt.
- Shuffled video: each video's generated prompt is scored against a different video's true prompt. The drop from about 0.69 to about 0.53 shows that generation depends on the video.
- Generation beats copying the nearest training prompt by about 0.05 CLIP-T. Differences between our model variants are within noise (single seed).

Full results: `results/test_results.csv`. Per-video predictions: `results/preds.csv`.

## Setup

Python 3.11. Install PyTorch with the CUDA build for your GPU from [pytorch.org](https://pytorch.org), then:

```bash
pip install -r requirements.txt
```

Tested on one RTX 4070 Laptop GPU (8 GB).

## Pipeline

Run every step from the repo root. Each step writes the files the next one reads, and all defaults match the runs in the report.

### 1. Download the data

Downloads the VidProM prompt CSV (`VidProM_unique.csv`) and the first ModelScope video archive (`ms_videos/ms_videos_1.tar`) from Hugging Face into `data/raw/`, plus small example files.

```bash
python -m src.download_data
```

### 2. Clean and filter prompts

Cleans the prompts (HTML, Discord artifacts, generator flags) and keeps pairs with an NSFW score ≤ 0.7, 2–60 words and P(English) ≥ 0.1. Writes `data/splits/ms1_filtered.csv` and the per-filter counts in `results/filter_counts_ms1.json`.

```bash
python -m src.filter_prompts
```

### 3. Extract the videos

Extracts the kept videos from the archive to `data/videos/ms1/<uuid>.mp4`.

```bash
python -m src.extract_videos
```

### 4. Extract CLIP features

Encodes all 16 frames of every video and every prompt with frozen CLIP ViT-B/32. Writes `uuids.txt`, `text.npy`, `cls.npy` and `frames.npy` to `data/features/ms1/`. Takes about 17 minutes on an RTX 4070 Laptop; `frames.npy` is about 64 GB.

```bash
python -m src.extract_features
```

### 5. Train

Each run takes about 35 minutes and writes `best.pt`, `args.json`, `log.csv` and `splits.npz` to `checkpoints/<run_name>/`.

Main model (temporal encoder, λ = 0.1):

```bash
python -m src.train --run_name temporal_lam0.1 --temporal --lam 0.1
```

Ablations: without the temporal encoder, and with patch tokens:

```bash
python -m src.train --run_name mean_lam0.1 --lam 0.1
python -m src.train --run_name patches_lam0.1 --temporal --patches --lam 0.1
```

Contrastive weight ablations: no InfoNCE (λ = 0) and a large weight (λ = 1):

```bash
python -m src.train --run_name temporal_lam0 --temporal --lam 0
python -m src.train --run_name temporal_lam1 --temporal --lam 1
```

The rest of the λ sweep for the λ curve:

```bash
for lam in 0.01 0.03 0.05 0.2 0.3 0.5; do
    python -m src.train --run_name temporal_lam$lam --temporal --lam $lam
done
```

### 6. Evaluate

Scores the baselines and the five main runs on the 1,000 test videos. Writes `results/test_results.csv` and the per-video predictions in `results/preds.csv`.

```bash
python -m src.evaluate --runs checkpoints/temporal_lam0 checkpoints/temporal_lam0.1 \
    checkpoints/temporal_lam1 checkpoints/mean_lam0.1 checkpoints/patches_lam0.1
```

### 7. Make the figures

Writes the report figures to `figures/`.

```bash
python -m src.figures
```

## Demo

Predict the prompt for one video (needs a GPU):

```bash
python demo.py --video data/videos/ms1/559026f2-0405-5c81-9b82-bf45a1d604ff.mp4
```

```
Predicted: wolf running in the forest at night
True: werewolf jumping off a cliff in the woods with a full moon in the background
```

Input must be a 16-frame clip, like the VidProM ModelScope videos (256×256, 8 fps). The true prompt is printed only when the video's uuid is in `data/splits/ms1_filtered.csv`.

To use the trained model without retraining, download `temporal_lam0.1.zip` from the [v1.0 release](https://github.com/adilarya/video-prompt-inversion/releases/tag/v1.0) and run:

```bash
unzip temporal_lam0.1.zip -d checkpoints/
```

`--run` selects the checkpoint (default `checkpoints/temporal_lam0.1`).

## Repository layout

```
src/
  download_data.py     VidProM download
  utils.py             prompt cleaning helpers
  filter_prompts.py    NSFW / length / language filters
  extract_videos.py    video extraction from the tar
  extract_features.py  frozen CLIP frame and text features
  dataset.py           near-duplicate grouping, leakage-aware split, Dataset
  model.py             temporal encoder, MLP mapper, Q-Former-lite, GPT-2
  losses.py            InfoNCE
  train.py             training loop
  evaluate.py          test-set metrics and predictions
  figures.py           report figures
demo.py                end-to-end prediction for one video
figures/               figures used in the report and this README
results/               test-set results
```

`data/` and `checkpoints/` are not tracked.

## Data

VidProM (Wang & Yang, 2024). Videos and prompts are not redistributed here; see the VidProM license.

## AI use

- **Claude Opus 5.5 (Medium, Auto)** was used throughout with explicit instructions to guide the author through the project step by step, explaining approaches, pointing out bugs in the author's code and suggesting API calls, rather than writing the code. All code in `src/` and `demo.py` was written by the author.
- **`figures.py`:** AI was used for help with generating the plots.
- **README:** a first draft of this README was written with Claude and then edited by the author.
- **Architecture figure:** generated with **SciDraw AI**, then enhanced and simplified with **Gemini Nano Banana 3**.