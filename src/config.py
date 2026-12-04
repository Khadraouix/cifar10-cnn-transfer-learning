"""Central configuration: paths, constants and the hyper-parameters of each training run.

This module must be imported before `keras`, because it selects the Keras backend.
"""
import os
from pathlib import Path

# Keras 3 is multi-backend. We run it on PyTorch so it can use a CUDA GPU on Windows.
# Set KERAS_BACKEND=tensorflow before launching to run the same code on TensorFlow (e.g. Colab).
os.environ.setdefault("KERAS_BACKEND", "torch")

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUTPUTS_DIR = ROOT / "outputs"
FIGURES_DIR = ROOT / "figures"

DATASET_URL = "https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip?download=1"
DATASET_ZIP = DATA_DIR / "EuroSAT_RGB.zip"
DATASET_NPZ = DATA_DIR / "eurosat_rgb.npz"

CLASS_NAMES = [
    "AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
    "Pasture", "PermanentCrop", "Residential", "River", "SeaLake",
]
NUM_CLASSES = len(CLASS_NAMES)
IMG_SIZE = 64            # EuroSAT images are 64x64 RGB
SEED = 42
VAL_FRACTION = 0.15      # 70 % train / 15 % validation / 15 % test, stratified
TEST_FRACTION = 0.15

# Training settings shared by every run.
BATCH_SIZE = 64
MAX_EPOCHS = 200         # deliberately very large: early stopping decides when to stop
EARLY_STOPPING_PATIENCE = 10
LR_PATIENCE = 4          # ReduceLROnPlateau: halve the learning rate after 4 stagnating epochs

# One entry per training run (4 runs, the assignment allows 5 at most).
RUNS = {
    "baseline_cnn": {
        "description": "Plain CNN, no regularization (reference that overfits)",
        "learning_rate": 1e-3,
    },
    "regularized_cnn": {
        "description": "CNN + data augmentation, batch norm, dropout, L2 weight decay",
        "learning_rate": 1e-3,
        "dropout": 0.4,
        "l2": 1e-4,
    },
    "mobilenet_frozen": {
        "description": "Transfer learning: frozen ImageNet MobileNetV2 + new classifier head",
        "learning_rate": 1e-3,
        "dropout": 0.3,
        "backbone_input_size": 128,
    },
    "mobilenet_finetuned": {
        "description": "Transfer learning: fine-tuning the top of MobileNetV2",
        "learning_rate": 1e-4,
        "dropout": 0.3,
        "backbone_input_size": 128,
        "fine_tune_at": 100,              # backbone layers before this index stay frozen
        "init_from": "mobilenet_frozen",  # starts from the best weights of that run
    },
}

# Display names used in figures and tables.
RUN_LABELS = {
    "baseline_cnn": "Baseline CNN",
    "regularized_cnn": "Regularized CNN",
    "mobilenet_frozen": "MobileNetV2 (frozen)",
    "mobilenet_finetuned": "MobileNetV2 (fine-tuned)",
}
