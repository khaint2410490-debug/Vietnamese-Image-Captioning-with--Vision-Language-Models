"""Train the baseline and both noisy-captioning approaches."""

import io
import random
import sys

import torch

from logsave import save_history
from model.captioning.image_captioning import ImageCaptioningModel
from preprocessing.noise_generator import generate_noisy_dataset
from preprocessing.tokenizer import Tokenizer
from project_paths import (
    CAPTIONS_PATH,
    IMAGES_DIR,
    PROCESSED_DATA_DIR,
    VOCAB_PATH,
    WEIGHTS_PATH,
)
from split import split_dataset
from training.train import encode_captions, load_captions, train
from training.train_dncnn import train_dncnn
from training.train_end2end import train_end2end
from training_timer import TrainingTimer

# Adjust experiment settings here; no command-line arguments are required.
DEGRADATION_MODE = "combined"
NOISE_LEVEL = "random"
DEGRADATION_KWARGS = {
    "sigma_range": (15.0, 50.0),
    "poisson_peak_range": (20.0, 80.0),
    "speckle_sigma_range": (0.03, 0.15),
    "quantization_levels_range": (8, 32),
    "gaussian_blur_kernel_size": 3,
    "gaussian_blur_sigma": 0.8,
    "motion_blur_kernel_size": 5,
    "motion_blur_angle": None,
}
RUN_VERSION = "v2"
DEGRADATION_TAG = f"{DEGRADATION_MODE}_{NOISE_LEVEL}_{RUN_VERSION}"
EPOCHS = 15
BATCH_SIZE = 8
LEARNING_RATE = 5e-5
BACKBONE_LEARNING_RATE = 1e-5
FINE_TUNE_AFTER_EPOCH = 3
FINE_TUNE_LAST_N_STAGES = 2
EARLY_STOPPING_PATIENCE = 3
MAX_LENGTH = 20
MIN_WORD_FREQUENCY = 1
FEATURE_DIM = 256
WORD_EMBEDDING_DIM = 256
TRAINING_LIMIT = None
RANDOM_SEED = 42

DNCNN_EPOCHS = 15
DNCNN_BATCH_SIZE = 8
DNCNN_LEARNING_RATE = 1.25e-4
DNCNN_PATIENCE = 5
DNCNN_PATCH_SIZE = 64

END2END_EPOCHS = 20
END2END_BATCH_SIZE = 8
END2END_DECODER_LEARNING_RATE = 2.5e-5
END2END_ENCODER_LEARNING_RATE = 1e-5
END2END_PATIENCE = 5
END2END_FINE_TUNE_STAGES = 2


def train_baseline(device: torch.device) -> None:
    print("\n[Baseline] Chia dữ liệu")
    train_path, validation_path, _ = split_dataset(
        captions_path=CAPTIONS_PATH,
        output_dir=PROCESSED_DATA_DIR,
        images_dir=IMAGES_DIR,
        seed=RANDOM_SEED,
    )

    print("\n[Baseline] Xây vocabulary và mã hóa caption")
    pairs = load_captions(str(train_path), str(IMAGES_DIR))
    validation_pairs = load_captions(str(validation_path), str(IMAGES_DIR))
    if TRAINING_LIMIT is not None:
        pairs = pairs[:TRAINING_LIMIT]
    tokenizer = Tokenizer()
    tokenizer.build_vocab(
        [caption for _, caption in pairs],
        min_freq=MIN_WORD_FREQUENCY,
    )
    tokenizer.save(str(VOCAB_PATH))
    samples = encode_captions(pairs, tokenizer, MAX_LENGTH)
    validation_samples = encode_captions(
        validation_pairs, tokenizer, MAX_LENGTH
    )

    print("\n[Baseline] Huấn luyện captioning trên ảnh sạch")
    model = ImageCaptioningModel(
        tokenizer,
        feature_dim=FEATURE_DIM,
        word_embed_dim=WORD_EMBEDDING_DIM,
        pretrained=True,
        freeze_backbone=True,
    ).to(device)
    with TrainingTimer("clean", "baseline", device=device):
        history = train(
            model=model,
            samples=samples,
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            learning_rate=LEARNING_RATE,
            device=device,
            weights_path=str(WEIGHTS_PATH),
            max_length=MAX_LENGTH,
            val_samples=validation_samples,
            patience=EARLY_STOPPING_PATIENCE,
            fine_tune_after_epoch=FINE_TUNE_AFTER_EPOCH,
            fine_tune_last_n_stages=FINE_TUNE_LAST_N_STAGES,
            backbone_learning_rate=BACKBONE_LEARNING_RATE,
        )
    history_path = save_history(history, model_name="baseline")
    print(f"[Baseline] Training history: {history_path}")
    print(f"[Baseline] Checkpoint: {WEIGHTS_PATH}")


def train_noisy_approaches(device: torch.device) -> None:
    print(
        f"\n[Tạo dữ liệu] Sinh ảnh nhiễu mode={DEGRADATION_MODE}, "
        f"cấu hình={DEGRADATION_KWARGS}"
    )
    noisy_dir = generate_noisy_dataset(
        captions_csv=CAPTIONS_PATH,
        clean_images_dir=IMAGES_DIR,
        noise_level=NOISE_LEVEL,
        seed=RANDOM_SEED,
        output_dir=PROCESSED_DATA_DIR / f"NoisyImages_{DEGRADATION_TAG}",
        map_path=PROCESSED_DATA_DIR / f"noisy_image_map_{DEGRADATION_TAG}.csv",
        degradation_mode=DEGRADATION_MODE,
        degradation_kwargs=DEGRADATION_KWARGS,
    )

    train_csv = PROCESSED_DATA_DIR / "train.csv"
    validation_csv = PROCESSED_DATA_DIR / "validation.csv"
    dncnn_weights_path = PROCESSED_DATA_DIR / f"dncnn_weights_{DEGRADATION_TAG}.pt"
    end2end_weights_path = (
        PROCESSED_DATA_DIR / f"end2end_caption_weights_{DEGRADATION_TAG}.pt"
    )

    print("\n[Phương án 1] Huấn luyện DnCNN khử nhiễu")
    with TrainingTimer(DEGRADATION_TAG, "dncnn", device=device):
        dncnn_history = train_dncnn(
            train_csv=train_csv,
            val_csv=validation_csv,
            clean_images_dir=IMAGES_DIR,
            noisy_images_dir=noisy_dir,
            weights_save_path=dncnn_weights_path,
            noise_level=NOISE_LEVEL,
            epochs=DNCNN_EPOCHS,
            batch_size=DNCNN_BATCH_SIZE,
            learning_rate=DNCNN_LEARNING_RATE,
            patience=DNCNN_PATIENCE,
            patch_size=DNCNN_PATCH_SIZE,
            limit=TRAINING_LIMIT,
            device=str(device),
        )
    dncnn_history_path = save_history(
        dncnn_history,
        model_name="dncnn",
        noise_level=DEGRADATION_TAG,
    )
    print(f"[DnCNN] Training history: {dncnn_history_path}")

    print("\n[Phương án 2] Train captioner trực tiếp trên ảnh nhiễu")
    with TrainingTimer(DEGRADATION_TAG, "end2end", device=device):
        end2end_history = train_end2end(
            noise_level=NOISE_LEVEL,
            noisy_dir=noisy_dir,
            save_path=end2end_weights_path,
            vocab_path=VOCAB_PATH,
            train_csv=train_csv,
            val_csv=validation_csv,
            epochs=END2END_EPOCHS,
            batch_size=END2END_BATCH_SIZE,
            lr_decoder=END2END_DECODER_LEARNING_RATE,
            lr_encoder=END2END_ENCODER_LEARNING_RATE,
            fine_tune_stages=END2END_FINE_TUNE_STAGES,
            patience=END2END_PATIENCE,
            max_length=MAX_LENGTH,
            limit=TRAINING_LIMIT,
            seed=RANDOM_SEED,
            device=device,
        )
    end2end_history_path = save_history(
        end2end_history,
        model_name="end2end",
        noise_level=DEGRADATION_TAG,
    )
    print(f"[End-to-end] Training history: {end2end_history_path}")


def main() -> None:
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8")
    random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Thiết bị: {device}")

    with TrainingTimer(DEGRADATION_TAG, "full_noisy_run", device=device):
        train_noisy_approaches(device)

    print("\nĐã hoàn thành baseline và cả hai phương án noisy-captioning.")


if __name__ == "__main__":
    main()
