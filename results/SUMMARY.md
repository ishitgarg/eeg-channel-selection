# Final results (10 participants)

All numbers are read from the JSON files in this folder. 200-way zero-shot retrieval on the
THINGS-EEG2 test set (200 concepts not used in training), one model shared by all 10 participants.

## Main runs

| Result file(s) | What it is | Top-1 (%) | Top-5 (%) |
|---|---|---|---|
| `ten_k16_from_ten_search16_w6_seed0_kd_seed{0,1,2}` | 16 learned + distillation | 19.90 / 21.90 / 22.80 → **21.53 ± 1.48** | 49.20 / 52.45 / 54.45 → **52.03 ± 2.65** |
| `ten_all63_seed0` | all 63 electrodes (teacher) | 23.30 | 53.15 |
| `ten_search16_w6_seed0` | electrode search, 16 kept, no distillation | 17.30 | 44.85 |
| `ten_random16_d{0,1,2}_seed0` | 16 random electrodes | 8.10 / 2.40 / 7.15 → 5.88 ± 3.05 | 27.10 / 9.25 / 25.05 → 20.47 ± 9.77 |
| `ten_k20_kd_seed0` | 20 learned + distillation | 22.05 | 51.55 |
| `ten_k24_kd_seed0` | 24 learned + distillation | 22.70 | 52.85 |
| `ten_search16_seed0` | search with a 2-epoch warm-up (failed; kept for the search-dynamics figure) | 13.25 | 37.50 |
| `full_seed0` | development search on participants 1–2; ranks the electrodes of the 20/24 runs | – | – |

Retention with 16 electrodes: 21.53 / 23.30 = 92.4% of top-1, 52.03 / 53.15 = 97.9% of top-5.

## Per participant, top-1 (%)

| | S01 | S02 | S03 | S04 | S05 | S06 | S07 | S08 | S09 | S10 |
|---|---|---|---|---|---|---|---|---|---|---|
| 16 learned + KD (mean of 3 seeds) | 22.0 | 19.8 | 24.0 | 23.7 | 16.7 | 19.2 | 19.8 | 24.3 | 20.5 | 25.3 |
| All 63 | 22.0 | 22.0 | 25.5 | 24.5 | 21.5 | 19.5 | 18.0 | 31.5 | 20.0 | 28.5 |

## Selected electrodes (rank order)

TP9, P7, O1, Oz, O2, P4, P8, TP10, P5, PO7, PO3, POz, PO4, PO8, P6, TP8

## Image generation (`*_prior_image_metrics.json`, 200 test images)

| Model | CLIP top-1 (%) | CLIP top-5 (%) | FID ↓ | SSIM ↑ | LPIPS ↓ | CLIP score ↑ |
|---|---|---|---|---|---|---|
| 16 learned + KD (seed 1) | 4.5 | 12.0 | 180.6 | 0.155 | 0.732 | 0.594 |
| All 63 | 3.5 | 16.0 | 185.3 | 0.169 | 0.738 | 0.597 |

## Published methods on the same benchmark (top-1 / top-5 %, 63 electrodes)

| Method | Top-1 | Top-5 | Source |
|---|---|---|---|
| ATM-S | 28.64 | 58.47 | ATM, NeurIPS 2024, Table 8 (arXiv v7) |
| ATM-E | 22.40 | 50.59 | same |
| NICE (re-run by ATM) | 19.32 | 49.26 | same |
| NICE-GA | 15.6 | 42.8 | NICE, ICLR 2024, Table 2 |
| NICE-SA | 14.7 | 41.7 | same |
| NICE | 13.8 | 39.5 | same |
| BraVL | 5.8 | 17.5 | as listed in NICE, Table 2 |

Published methods train one model per participant; ours is one model for all ten.
