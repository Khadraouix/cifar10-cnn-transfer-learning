"""Crée data/cifar10.npz à partir du miroir GitHub de CIFAR-10 (images JPEG rangées par classe).
   git clone --depth 1 https://github.com/YoongiKim/CIFAR-10-images.git data/cifar_src
   python prepare_data.py
Sur Colab, on peut aussi simplement utiliser keras.datasets.cifar10.load_data()."""
import numpy as np, os
from PIL import Image
SRC = "data/cifar_src"
classes = sorted(os.listdir(f"{SRC}/train"))
def load(split):
    X, y = [], []
    for i, c in enumerate(classes):
        d = f"{SRC}/{split}/{c}"
        for f in sorted(os.listdir(d)):
            X.append(np.array(Image.open(os.path.join(d, f)).convert("RGB"))); y.append(i)
    return np.stack(X).astype(np.uint8), np.array(y, dtype=np.int64)
xtr, ytr = load("train"); xte, yte = load("test")
np.savez_compressed("data/cifar10.npz", x_train=xtr, y_train=ytr, x_test=xte, y_test=yte, classes=np.array(classes))
print(xtr.shape, xte.shape)
