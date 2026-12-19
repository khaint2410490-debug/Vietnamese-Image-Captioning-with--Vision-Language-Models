# Archived run: combined_random_v2

This folder preserves the training histories, evaluation reports, and model
weights for the `combined_random_v2` run evaluated on 2026-12-19.

- `evaluation/`: per-image and summary CSV reports and plots
- `weights/`: baseline, DnCNN v2, and end-to-end v2 checkpoints
- `training_history/`: baseline, DnCNN v2, and end-to-end v2 histories
- `inputs/`: train/validation/test splits, tokenizer, and noisy-image map
- `benchmark_code/`: benchmark scripts used for this run
- `training_times_v2.csv`: timing rows for the v2 run

## Training configuration

| Model | Max epochs | Batch size | Learning rate | Patience | Other |
| --- | ---: | ---: | --- | ---: | --- |
| DnCNN | 15 | 8 | `1.25e-4` | 5 | Patch 64; 20 layers for random noise level |
| End-to-end | 20 | 8 | Decoder `2.5e-5`; encoder `1e-5` | 5 | Fine-tune 2 encoder stages |

Degradation was `combined`, with Gaussian sigma 15–50, Poisson peak 20–80,
speckle sigma 0.03–0.15, quantization levels 8–32, Gaussian blur kernel 3
and sigma 0.8, and motion blur kernel 5 with random angle. Seed: 42.
Baseline weights were shared from the clean baseline run and were not retrained
for v2.

## Evaluation summary

The test set contains 809 unique images. The reported mean BLEU-4 values were:

| Pipeline | BLEU-4 mean | PSNR mean | SSIM mean |
| --- | ---: | ---: | ---: |
| Baseline, clean upper bound | 0.2328 | — | — |
| Baseline on noisy images | 0.1763 | 26.2287 dB | 0.7015 |
| DnCNN + baseline captioner | 0.1717 | 26.1956 dB | 0.7014 |
| End-to-end captioner | 0.2019 | — | — |

The end-to-end validation loss was lowest at epoch 16 (`2.4884`) and rose
slightly through epoch 20 while training loss continued to fall.

The generated `NoisyImages_combined_random_v2` directory was not present when
this archive was assembled. Its map and the benchmark inputs are preserved,
but exact rerunning of the evaluation requires regenerating or restoring the
noisy images.
