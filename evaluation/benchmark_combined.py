"""Benchmark the 3 pipelines on the pre-generated combined_random noisy test images.

Run from the project root:  py -u evaluation\\benchmark_combined.py
"""
import argparse
import importlib.util
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from evaluation.denoise_metrics import compute_psnr_ssim
from evaluation.generate_caption import load_model
from preprocessing.dataset import normalize_imagenet_batch
from project_paths import IMAGES_DIR, PROCESSED_DATA_DIR, VOCAB_PATH, WEIGHTS_PATH
from training.train import load_captions

_spec = importlib.util.spec_from_file_location("bench_v7", ROOT / "evaluation" / "benchmark.v7.py")
v7 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(v7)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="combined_random_v3")
    p.add_argument("--test_csv", default=str(PROCESSED_DATA_DIR / "test.csv"))
    p.add_argument("--output_dir", default=str(PROCESSED_DATA_DIR / "eval_results_combined_v3"))
    p.add_argument("--limit", type=int, default=None, help="evaluate only the first N test images")
    return p.parse_args()


def row(image_id, model, tag, cap, bleu, ms, psnr=np.nan, ssim=np.nan):
    return {"image_id": image_id, "model_name": model, "degradation": tag, "caption": cap,
            "bleu_1": bleu["BLEU-1"], "bleu_2": bleu["BLEU-2"], "bleu_3": bleu["BLEU-3"],
            "bleu_4": bleu["BLEU-4"], "psnr": psnr, "ssim": ssim, "latency_ms": round(ms, 3)}


def timed(fn):
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return out, (time.perf_counter() - t0) * 1000.0


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tag = args.tag
    noisy_dir = PROCESSED_DATA_DIR / f"NoisyImages_{tag}"
    dncnn_ckpt = PROCESSED_DATA_DIR / f"dncnn_weights_{tag}.pt"
    e2e_ckpt = PROCESSED_DATA_DIR / f"end2end_caption_weights_{tag}.pt"
    for f in (noisy_dir, dncnn_ckpt, e2e_ckpt, WEIGHTS_PATH):
        if not Path(f).exists():
            sys.exit(f"Missing: {f}")
    print(f"Device: {device}\nNoisy images: {noisy_dir}")

    base = load_model(weights_path=WEIGHTS_PATH, vocab_path=str(VOCAB_PATH), device=device)
    dncnn = v7.load_dncnn_model(dncnn_ckpt, device)
    e2e = v7.load_end2end_model(e2e_ckpt, device)

    refs = {}
    for img_path, cap in load_captions(args.test_csv, str(IMAGES_DIR)):
        refs.setdefault(img_path, []).append(cap)
    items = list(refs.items())[: args.limit] if args.limit else list(refs.items())
    print(f"Test images: {len(items)}")

    rows = []
    with torch.no_grad():
        for i, (img_path, ref_caps) in enumerate(items, 1):
            name = Path(img_path).name
            noisy_path = noisy_dir / name
            if not noisy_path.is_file():
                print(f"  skip {name}: no noisy image")
                continue
            clean = v7.load_image_tensor(img_path, device)
            noisy = v7.load_image_tensor(str(noisy_path), device)

            cap, ms = timed(lambda: base.generate_caption_text(normalize_imagenet_batch(clean)))
            rows.append(row(name, "Baseline_Clean (upper bound)", "clean", cap, v7.score_caption(ref_caps, cap), ms))

            cap, ms = timed(lambda: base.generate_caption_text(normalize_imagenet_batch(noisy)))
            m = compute_psnr_ssim(clean, noisy)
            rows.append(row(name, "Baseline_Noisy", tag, cap, v7.score_caption(ref_caps, cap), ms, m["psnr"], m["ssim"]))

            def p1():
                den = dncnn.denoise(noisy.unsqueeze(0) if noisy.ndim == 3 else noisy)
                if noisy.ndim == 3 and den.ndim == 4:
                    den = den.squeeze(0)
                return den, base.generate_caption_text(normalize_imagenet_batch(den))
            (den, cap), ms = timed(p1)
            m = compute_psnr_ssim(clean, den)
            rows.append(row(name, "Pipeline_DnCNN", tag, cap, v7.score_caption(ref_caps, cap), ms, m["psnr"], m["ssim"]))

            cap, ms = timed(lambda: e2e.generate_caption_text(normalize_imagenet_batch(noisy)))
            rows.append(row(name, "End2End_FineTuned", tag, cap, v7.score_caption(ref_caps, cap), ms))

            if i % 50 == 0 or i == len(items):
                print(f"  {i}/{len(items)} images")

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "per_image_results.csv", index=False, encoding="utf-8-sig")
    cols = ["bleu_1", "bleu_2", "bleu_3", "bleu_4", "psnr", "ssim", "latency_ms"]
    order = ["Baseline_Clean (upper bound)", "Baseline_Noisy", "Pipeline_DnCNN", "End2End_FineTuned"]
    summary = df.groupby("model_name")[cols].agg(["mean", "std"]).reindex(order)
    summary.columns = ["_".join(c) for c in summary.columns]
    summary.reset_index().to_csv(out / "summary_metrics.csv", index=False, encoding="utf-8-sig")

    print("\n=== Mean results ===")
    print(df.groupby("model_name")[cols].mean().reindex(order).round(4).to_string())

    means = df.groupby("model_name")[["bleu_1", "bleu_2", "bleu_3", "bleu_4"]].mean().reindex(order)
    ax = means.plot(kind="bar", figsize=(10, 6), rot=0)
    ax.set_title(f"BLEU on test set ({tag} degradation)")
    ax.set_ylabel("BLEU")
    ax.set_xlabel("")
    plt.tight_layout()
    plt.savefig(out / "bleu_comparison.png", dpi=150)
    plt.close()

    lat = df.groupby("model_name")["latency_ms"].mean().reindex(order)
    ax = lat.plot(kind="bar", figsize=(9, 5), rot=0, color="gray")
    ax.set_title("Mean inference latency per image")
    ax.set_ylabel("ms")
    ax.set_xlabel("")
    plt.tight_layout()
    plt.savefig(out / "latency_comparison.png", dpi=150)
    plt.close()
    print(f"\nSaved results to {out}")


if __name__ == "__main__":
    main()
