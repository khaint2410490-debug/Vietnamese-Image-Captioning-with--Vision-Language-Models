# Archived evaluation: combined_random v1

This folder preserves the evaluation report and the exact model weights used
for the `combined_random` evaluation produced on 2026-12-18.

- Source revision: `4964355`
- Evaluation test set: 809 unique images, 4,045 caption rows
- Evaluation rows: 3,236 (809 per pipeline)
- Evaluation report: `evaluation/`
- Model checkpoints: `weights/`
- Training histories: `training_history/`
- Inputs and vocabulary: `inputs/`
- Benchmark scripts: `benchmark_code/`

## Run configuration

The v1 training settings recorded in `main.py` were:

| Model | Epochs | Batch size | Learning rate | Patience | Other |
| --- | ---: | ---: | --- | ---: | --- |
| DnCNN | 15 | 8 | `2.5e-4` | 5 | Patch 64; 20 layers for random noise level |
| End-to-end | 15 | 8 | Decoder `5e-5`; encoder `1e-5` | 3 | Fine-tune 2 encoder stages |

Degradation was `combined`, with Gaussian sigma 15–50, Poisson peak 20–80,
speckle sigma 0.03–0.15, quantization levels 8–32, Gaussian blur kernel 3,
and motion blur kernel 5 with random angle. Seed: 42.

## Evaluation summary

| Pipeline | BLEU-4 mean | PSNR mean | SSIM mean |
| --- | ---: | ---: | ---: |
| Baseline, clean upper bound | 0.2328 | — | — |
| Baseline on noisy images | 0.1763 | 26.2287 dB | 0.7015 |
| DnCNN + baseline captioner | 0.1716 | 26.2855 dB | 0.7026 |
| End-to-end captioner | 0.2118 | — | — |

The `NoisyImages_combined_random` directory was not present in the checkout
when this archive was created. The reports, weights, noise map, test CSV,
tokenizer, histories, and benchmark source are preserved here, but reproducing
the exact evaluation requires regenerating or restoring those noisy images.
