# Optimizing EEG Channel Selection for EEG-to-Image Generation

Capstone project CPG 2026-278, Computer Science and Engineering Department, Thapar Institute of
Engineering and Technology (TIET).

EEG decoders that recognise which image a person is looking at normally read all 63 electrodes of a
research cap, which is slow to fit. This project lets the model **learn which electrodes to keep**:
every electrode gets a trainable on/off gate, a bi-level search picks the best 16, and a
16-electrode student learns from a 63-electrode teacher (knowledge distillation). The decoded EEG
is also used to generate images with Stable Diffusion.

## Results (THINGS-EEG2, all 10 participants, one shared model)

200-way zero-shot retrieval: pick the right image out of 200 test images whose concepts never
appear in training. Chance is 0.5% top-1 and 2.5% top-5.

| Electrodes | Top-1 (%) | Top-5 (%) |
|---|---|---|
| **16 learned + distillation** (mean ± sd, 3 seeds) | **21.53 ± 1.48** | **52.03 ± 2.65** |
| All 63 (teacher) | 23.30 | 53.15 |
| 16 learned, no distillation | 17.30 | 44.85 |
| 16 random (mean ± sd, 3 draws) | 5.88 ± 3.05 | 20.47 ± 9.77 |
| 20 learned + distillation | 22.05 | 51.55 |
| 24 learned + distillation | 22.70 | 52.85 |

- 16 electrodes (25.4% of the cap) keep **92.4% of top-1** and **97.9% of top-5** accuracy.
- The learned 16 are 3.7× better than 16 random electrodes.
- Electrodes chosen, in rank order: TP9, P7, O1, **Oz**, O2, P4, P8, TP10, P5, PO7, PO3, POz,
  PO4, PO8, P6, TP8. All sit at the back of the head over the visual cortex; the model was given
  no anatomy.

Image generation (200 test images, Stable Diffusion 1.5 + IP-Adapter):

| Model | CLIP top-1 (%) ↑ | CLIP top-5 (%) ↑ | FID ↓ | SSIM ↑ | LPIPS ↓ | CLIP score ↑ |
|---|---|---|---|---|---|---|
| 16 learned + distillation | 4.5 | 12.0 | 180.6 | 0.155 | 0.732 | 0.594 |
| All 63 | 3.5 | 16.0 | 185.3 | 0.169 | 0.738 | 0.597 |

Per-participant numbers and the comparison with published methods are in
[results/SUMMARY.md](results/SUMMARY.md).

## Repository layout

```
src/            all code (run every script from inside src/)
results/        result JSON of every final run, plus SUMMARY.md
figures/        final figures
requirements.txt
```

Not in the repository (too large; recreated by the scripts): `official/` raw THINGS-EEG2 data,
`data/` prepared arrays, `runs/` checkpoints, `generated/` images.

| File | Purpose |
|---|---|
| `config.py` | paths and every hyper-parameter |
| `download_subjects.py` | downloads THINGS-EEG2 participants into `official/` |
| `data_prep.py` | raw files → normalised arrays and train/val/test splits |
| `clip_features.py` | CLIP ViT-H/14 embeddings of all stimulus images (training targets) |
| `graph.py` | scalp graph and Laplacian from real electrode positions |
| `dataset.py`, `model.py`, `losses.py` | data loading; encoder (gate → graph conv → attention → transformer → CLIP space); losses |
| `train.py` | bi-level electrode search, retraining and evaluation (training engine) |
| `ten_subject.py` | runs every 10-participant experiment |
| `prior.py`, `generate.py`, `metrics.py`, `gallery.py` | EEG → image generation and image-quality scores |
| `demo.py` | reloads a saved model and reproduces its accuracy |
| `smoke_test.py` | correctness checks, including "removed electrodes have zero effect" |
| `paper_figures.py`, `arch_figure.py`, `brain_figure.py`, `figures_uml.py`, `figure_console.py`, `figures.py` | figures |

## How to run

Tested on Windows 11, Python 3.12, one RTX 4050 (6 GB).

```bash
pip install torch==2.13.0 torchvision==0.28.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
cd src
```

1. **Data.** Put the THINGS-EEG2 63-channel preprocessed EEG (`sub-XX__63_channels`), the stimulus
   images and `image_metadata.npy` from <https://osf.io/3jk45/> into `official/`
   (`python download_subjects.py` fetches the EEG), then:
   ```bash
   python data_prep.py
   python clip_features.py
   python smoke_test.py
   ```
2. **Teacher, all 63 electrodes** → `ten_all63_seed0`
   ```bash
   python ten_subject.py --all63
   ```
3. **Electrode search on all 10 participants** → `ten_search16_w6_seed0` (also the no-distillation result)
   ```bash
   python ten_subject.py --search --k 16 --search-epochs 14 --search-warmup 6
   ```
4. **16-electrode student with distillation**, three seeds → `ten_k16_from_ten_search16_w6_seed0_kd_seed{0,1,2}`
   ```bash
   python ten_subject.py --k 16 --alpha-from ten_search16_w6_seed0 --kd 1.0 --seed 0
   ```
5. **Controls**
   ```bash
   python ten_subject.py --random-draw 0      # also 1 and 2
   python ten_subject.py --k 20 --kd 1.0      # and --k 24
   ```
   The 20- and 24-electrode runs rank electrodes with `results/full_seed0.json`, the search run
   during development on participants 1 and 2 (the script's default `--alpha-from`).
6. **Image generation** (median distilled seed)
   ```bash
   python prior.py --run-id ten_k16_from_ten_search16_w6_seed0_kd_seed1
   python generate.py --run-id ten_k16_from_ten_search16_w6_seed0_kd_seed1 --prior --steps 25
   python metrics.py --run-id ten_k16_from_ten_search16_w6_seed0_kd_seed1_prior
   ```
7. **Demo**: reload the saved student and re-test all 10 participants
   ```bash
   python demo.py                          # 16 learned electrodes
   python demo.py --run ten_all63_seed0    # full cap, for comparison
   ```

## Data and references

- A. T. Gifford, K. Dwivedi, G. Roig, R. M. Cichy, "A large and rich EEG dataset for modeling human
  visual object recognition," *NeuroImage*, vol. 264, 2022 (THINGS-EEG2).
- Y. Song et al., "Decoding natural images from EEG for object recognition," ICLR 2024 (NICE).
- D. Li et al., "Visual decoding and reconstruction via EEG embeddings with guided diffusion,"
  NeurIPS 2024 (ATM).
- A. Radford et al., "Learning transferable visual models from natural language supervision,"
  ICML 2021 (CLIP).

## Team

Kenpreet Singh Thukral (102303365), Ishit Garg (102303152), Aryan Saini, Kavish Jakhu, Yashodhan.
Mentor: Mr. Sumit Miglani. Co-mentor: Dr. Stuti Chug.
