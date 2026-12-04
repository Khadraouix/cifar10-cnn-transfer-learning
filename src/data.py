"""Dataset download, caching and train / validation / test split.

Run `python -m src.data` once to download EuroSAT and build the cached array file.
"""
import io
import urllib.request
import zipfile

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

from . import config


def download_dataset():
    """Download the EuroSAT RGB archive (about 90 MB) if it is not already there."""
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not config.DATASET_ZIP.exists():
        print(f"Downloading {config.DATASET_URL} ...")
        urllib.request.urlretrieve(config.DATASET_URL, config.DATASET_ZIP)


def build_npz():
    """Decode every JPEG of the archive into one uint8 array and cache it as .npz.

    27,000 images of 64x64x3 bytes are only 332 MB, so the whole dataset fits in memory.
    """
    download_dataset()
    images, labels = [], []
    with zipfile.ZipFile(config.DATASET_ZIP) as archive:
        names = sorted(n for n in archive.namelist() if n.lower().endswith(".jpg"))
        for name in names:
            class_name = name.split("/")[-2]
            image = Image.open(io.BytesIO(archive.read(name))).convert("RGB")
            images.append(np.asarray(image, dtype=np.uint8))
            labels.append(config.CLASS_NAMES.index(class_name))
    x = np.stack(images)
    y = np.asarray(labels, dtype=np.int64)
    np.savez_compressed(config.DATASET_NPZ, x=x, y=y)
    print(f"Saved {config.DATASET_NPZ}: x={x.shape}, y={y.shape}")


def load_dataset():
    """Return all images (N, 64, 64, 3) uint8 and integer labels (N,)."""
    if not config.DATASET_NPZ.exists():
        build_npz()
    data = np.load(config.DATASET_NPZ)
    return data["x"], data["y"]


def load_splits():
    """Stratified 70 / 15 / 15 split with a fixed seed, so every run sees the same sets.

    Returns three (x, y) tuples: train, validation, test.
    The test set is only used once, by `src.evaluate`, after all trainings are finished.
    """
    x, y = load_dataset()
    holdout = config.VAL_FRACTION + config.TEST_FRACTION
    x_train, x_tmp, y_train, y_tmp = train_test_split(
        x, y, test_size=holdout, stratify=y, random_state=config.SEED)
    x_val, x_test, y_val, y_test = train_test_split(
        x_tmp, y_tmp, test_size=config.TEST_FRACTION / holdout, stratify=y_tmp,
        random_state=config.SEED)
    return (x_train, y_train), (x_val, y_val), (x_test, y_test)


if __name__ == "__main__":
    train, val, test = load_splits()
    for name, (x, y) in {"train": train, "val": val, "test": test}.items():
        print(f"{name:5s} x={x.shape} class counts={np.bincount(y).tolist()}")
