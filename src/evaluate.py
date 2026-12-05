"""Evaluate every trained run on the test set and produce all figures of the report.

Usage:  python -m src.evaluate

Writes:
    outputs/<run>/test_metrics.json         accuracy, macro F1, per-class report
    outputs/ranking.csv                     runs ranked by test accuracy
    figures/*.png                           dataset, training curves, ranking,
                                            confusion matrix, example predictions
"""
import json

from . import config, data
from . import models  # noqa: F401  (registers the custom augmentation layer for load_model)

import keras
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)

plt.rcParams.update({"figure.dpi": 130, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False})
COLORS = {"baseline_cnn": "#d95f02", "regularized_cnn": "#1b9e77",
          "mobilenet_frozen": "#7570b3", "mobilenet_finetuned": "#e7298a"}


def save(fig, name):
    config.FIGURES_DIR.mkdir(exist_ok=True)
    fig.savefig(config.FIGURES_DIR / name, bbox_inches="tight")
    plt.close(fig)
    print(f"  figures/{name}")


def finished_runs():
    return [r for r in config.RUNS if (config.OUTPUTS_DIR / r / "config.json").exists()]


# ----------------------------------------------------------------------------- dataset

def plot_dataset(splits):
    (x_train, y_train), (x_val, y_val), (x_test, y_test) = splits
    rng = np.random.default_rng(config.SEED)

    # Five random training images per class.
    fig, axes = plt.subplots(5, config.NUM_CLASSES, figsize=(15, 7.8))
    for c, name in enumerate(config.CLASS_NAMES):
        for row, i in enumerate(rng.choice(np.flatnonzero(y_train == c), 5, replace=False)):
            axes[row, c].imshow(x_train[i])
            axes[row, c].axis("off")
        axes[0, c].set_title(name, fontsize=9)
    fig.suptitle("EuroSAT: random training examples of each class (64x64 px, Sentinel-2)")
    save(fig, "dataset_examples.png")

    # Class distribution in each split.
    counts = pd.DataFrame({
        "train": np.bincount(y_train), "validation": np.bincount(y_val),
        "test": np.bincount(y_test)}, index=config.CLASS_NAMES)
    counts.to_csv(config.OUTPUTS_DIR / "class_distribution.csv")
    ax = counts.plot.bar(stacked=True, figsize=(9, 4.2),
                         color=["#4c72b0", "#dd8452", "#55a868"], width=0.75)
    for c, total in enumerate(counts.sum(axis=1)):
        ax.text(c, total + 30, str(total), ha="center", fontsize=8)
    ax.set_ylabel("number of images")
    ax.set_title(f"Class distribution ({int(counts.values.sum()):,} images, 70/15/15 stratified split)")
    ax.set_xticklabels(config.CLASS_NAMES, rotation=35, ha="right")
    save(ax.figure, "class_distribution.png")


# ----------------------------------------------------------------------- training curves

def plot_training_curves(runs):
    histories = {r: pd.read_csv(config.OUTPUTS_DIR / r / "history.csv") for r in runs}
    configs = {r: json.loads((config.OUTPUTS_DIR / r / "config.json").read_text()) for r in runs}

    # One figure per run: loss and accuracy, train vs validation.
    for run, h in histories.items():
        epochs = h["epoch"] + 1
        best = configs[run]["best_epoch"]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.8))
        for ax, metric in ((ax1, "loss"), (ax2, "accuracy")):
            ax.plot(epochs, h[metric], label="train", color="#4c72b0")
            ax.plot(epochs, h[f"val_{metric}"], label="validation", color="#dd8452")
            ax.axvline(best, color="gray", ls=":", label=f"best epoch ({best})")
            ax.set_xlabel("epoch")
            ax.set_ylabel(metric)
            ax.legend()
        fig.suptitle(f"{config.RUN_LABELS[run]}: training curves")
        save(fig, f"curves_{run}.png")

    # All runs together: validation loss and accuracy.
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.8))
    for run, h in histories.items():
        ax1.plot(h["epoch"] + 1, h["val_loss"], label=config.RUN_LABELS[run], color=COLORS[run])
        ax2.plot(h["epoch"] + 1, h["val_accuracy"], label=config.RUN_LABELS[run], color=COLORS[run])
    ax1.set(xlabel="epoch", ylabel="validation loss")
    ax1.set_ylim(0, min(1.0, ax1.get_ylim()[1]))
    ax2.set(xlabel="epoch", ylabel="validation accuracy")
    ax2.set_ylim(max(0.6, ax2.get_ylim()[0]), 1.0)
    ax2.legend()
    fig.suptitle("Validation curves of all runs")
    save(fig, "curves_all_runs.png")
    return configs


# --------------------------------------------------------------------------- test set

def evaluate_runs(runs, configs, x_test, y_test):
    rows, probabilities = [], {}
    for run in runs:
        model = keras.saving.load_model(config.OUTPUTS_DIR / run / "best.keras")
        proba = model.predict(x_test, batch_size=128, verbose=0)
        pred = proba.argmax(axis=1)
        probabilities[run] = proba
        metrics = {
            "test_accuracy": float(accuracy_score(y_test, pred)),
            "test_macro_f1": float(f1_score(y_test, pred, average="macro")),
            "per_class": classification_report(
                y_test, pred, target_names=config.CLASS_NAMES, output_dict=True),
        }
        (config.OUTPUTS_DIR / run / "test_metrics.json").write_text(json.dumps(metrics, indent=2))
        c = configs[run]
        rows.append({
            "run": run, "model": config.RUN_LABELS[run],
            "test_accuracy": metrics["test_accuracy"],
            "test_macro_f1": metrics["test_macro_f1"],
            "best_val_accuracy": c["best_val_accuracy"],
            "trainable_params": c["trainable_params"],
            "total_params": c["trainable_params"] + c["non_trainable_params"],
            "best_epoch": c["best_epoch"], "epochs_run": c["epochs_run"],
            "training_minutes": c["training_minutes"],
        })
    ranking = pd.DataFrame(rows).sort_values("test_accuracy", ascending=False).reset_index(drop=True)
    ranking.to_csv(config.OUTPUTS_DIR / "ranking.csv", index=False)
    print(ranking.to_string(index=False))

    fig, ax = plt.subplots(figsize=(8, 3.2))
    ordered = ranking.iloc[::-1]
    bars = ax.barh(ordered["model"], ordered["test_accuracy"] * 100,
                   color=[COLORS[r] for r in ordered["run"]])
    for bar, acc, f1 in zip(bars, ordered["test_accuracy"], ordered["test_macro_f1"]):
        ax.text(bar.get_width() + 0.15, bar.get_y() + bar.get_height() / 2,
                f"{acc * 100:.2f} %  (macro F1 {f1:.3f})", va="center", fontsize=9)
    low = np.floor(ranking["test_accuracy"].min() * 100 - 3)
    ax.set_xlim(low, 100 + (100 - low) * 0.45)
    ax.set_xlabel("test accuracy (%)")
    ax.set_title(f"Ranking on the test set ({len(y_test):,} images never seen in training)")
    ax.grid(axis="y", visible=False)
    save(fig, "ranking.png")
    return ranking, probabilities


# ------------------------------------------------------------------------- best model

def analyse_best(run, proba, x_test, y_test):
    label = config.RUN_LABELS[run]
    pred = proba.argmax(axis=1)
    confidence = proba.max(axis=1)
    cm = confusion_matrix(y_test, pred)

    # Confusion matrix: counts, colored by the row-normalized rate.
    rates = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    image = ax.imshow(rates, cmap="Blues", vmin=0, vmax=1)
    for i in range(config.NUM_CLASSES):
        for j in range(config.NUM_CLASSES):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                        color="white" if rates[i, j] > 0.5 else "black")
    ax.set_xticks(range(config.NUM_CLASSES), config.CLASS_NAMES, rotation=40, ha="right")
    ax.set_yticks(range(config.NUM_CLASSES), config.CLASS_NAMES)
    ax.set(xlabel="predicted class", ylabel="true class",
           title=f"{label}: confusion matrix on the test set")
    ax.grid(False)
    fig.colorbar(image, ax=ax, fraction=0.046, label="fraction of the true class")
    save(fig, "confusion_matrix_best.png")

    # Most frequent confusions (true -> predicted).
    off_diagonal = cm.copy()
    np.fill_diagonal(off_diagonal, 0)
    pairs = [(config.CLASS_NAMES[i], config.CLASS_NAMES[j], int(off_diagonal[i, j]))
             for i, j in zip(*np.unravel_index(np.argsort(-off_diagonal, axis=None), cm.shape))
             if off_diagonal[i, j] > 0][:8]
    confusions = pd.DataFrame(pairs, columns=["true", "predicted", "count"])
    confusions.to_csv(config.OUTPUTS_DIR / "top_confusions_best.csv", index=False)
    print(confusions.to_string(index=False))

    def grid(indices, title, name):
        fig, axes = plt.subplots(2, 6, figsize=(14, 5.4))
        for ax in axes.ravel():
            ax.axis("off")
        for ax, i in zip(axes.ravel(), indices):
            ax.imshow(x_test[i])
            ok = pred[i] == y_test[i]
            ax.set_title(f"true: {config.CLASS_NAMES[y_test[i]]}\n"
                         f"pred: {config.CLASS_NAMES[pred[i]]} ({confidence[i]:.0%})",
                         fontsize=8.5, color="#1b7837" if ok else "#b2182b")
        fig.suptitle(title)
        save(fig, name)

    rng = np.random.default_rng(config.SEED)
    correct = np.flatnonzero(pred == y_test)
    wrong = np.flatnonzero(pred != y_test)
    grid(rng.choice(correct, 12, replace=False),
         f"{label}: correctly classified test images", "examples_correct.png")
    grid(wrong[np.argsort(-confidence[wrong])][:12],
         f"{label}: misclassified test images (most confident errors first)",
         "examples_misclassified.png")
    print(f"{label}: {len(wrong)} errors out of {len(y_test)} test images")


def main():
    splits = data.load_splits()
    x_test, y_test = splits[2]
    print("Dataset figures:")
    plot_dataset(splits)
    runs = finished_runs()
    if not runs:
        print("No finished run found in outputs/. Train first: python -m src.train --run all")
        return
    print("Training curves:")
    configs = plot_training_curves(runs)
    print("Test set evaluation:")
    ranking, probabilities = evaluate_runs(runs, configs, x_test, y_test)
    best = ranking.loc[0, "run"]
    print(f"Best model: {best}")
    analyse_best(best, probabilities[best], x_test, y_test)


if __name__ == "__main__":
    main()
