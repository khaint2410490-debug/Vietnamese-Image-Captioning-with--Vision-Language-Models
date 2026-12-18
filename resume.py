import random, sys
import torch
import main as M
from logsave import save_history
from project_paths import IMAGES_DIR, PROCESSED_DATA_DIR, VOCAB_PATH
from training.train_dncnn import train_dncnn
from training.train_end2end import train_end2end
from training_timer import TrainingTimer

what = sys.argv[1] if len(sys.argv) > 1 else "both"
sys.stdout.reconfigure(encoding="utf-8")
random.seed(M.RANDOM_SEED); torch.manual_seed(M.RANDOM_SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tag = M.DEGRADATION_TAG
noisy_dir = PROCESSED_DATA_DIR / f"NoisyImages_{tag}"
n = len(list(noisy_dir.glob("*.jpg")))
print(f"Device: {device} | TRAINING_LIMIT={M.TRAINING_LIMIT} | noisy images: {n}")
if n < 8000: sys.exit("Not enough noisy images - run main.py instead.")
train_csv = PROCESSED_DATA_DIR / "train.csv"; val_csv = PROCESSED_DATA_DIR / "validation.csv"

if what in ("dncnn", "both"):
    with TrainingTimer(tag, "dncnn", device=device):
        h = train_dncnn(train_csv=train_csv, val_csv=val_csv, clean_images_dir=IMAGES_DIR,
            noisy_images_dir=noisy_dir, weights_save_path=PROCESSED_DATA_DIR / f"dncnn_weights_{tag}.pt",
            noise_level=M.NOISE_LEVEL, epochs=M.DNCNN_EPOCHS, batch_size=M.DNCNN_BATCH_SIZE,
            learning_rate=M.DNCNN_LEARNING_RATE, patience=M.DNCNN_PATIENCE,
            patch_size=M.DNCNN_PATCH_SIZE, limit=M.TRAINING_LIMIT, device=str(device))
    print("[DnCNN] history:", save_history(h, model_name="dncnn", noise_level=tag))

if what in ("end2end", "both"):
    with TrainingTimer(tag, "end2end", device=device):
        h = train_end2end(noise_level=M.NOISE_LEVEL, noisy_dir=noisy_dir,
            save_path=PROCESSED_DATA_DIR / f"end2end_caption_weights_{tag}.pt",
            vocab_path=VOCAB_PATH, train_csv=train_csv, val_csv=val_csv,
            epochs=M.END2END_EPOCHS, batch_size=M.END2END_BATCH_SIZE,
            lr_decoder=M.END2END_DECODER_LEARNING_RATE, lr_encoder=M.END2END_ENCODER_LEARNING_RATE,
            fine_tune_stages=M.END2END_FINE_TUNE_STAGES, patience=M.END2END_PATIENCE,
            max_length=M.MAX_LENGTH, limit=M.TRAINING_LIMIT, seed=M.RANDOM_SEED, device=device)
    print("[End-to-end] history:", save_history(h, model_name="end2end", noise_level=tag))
