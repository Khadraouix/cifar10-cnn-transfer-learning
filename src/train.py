"""Train one run and save everything needed to reuse it later.

Usage:  python -m src.train --run baseline_cnn
        python -m src.train --run all

For each run, outputs/<run>/ receives:
    best.keras    best model (lowest validation loss): architecture + weights
    history.csv   loss / accuracy on train and validation sets, one row per epoch
    config.json   hyper-parameters, parameter counts, training time, best epoch
"""
import argparse
import json
import time

from . import config, data, models

import keras


def train(run_name, max_epochs=config.MAX_EPOCHS):
    params = config.RUNS[run_name]
    run_dir = config.OUTPUTS_DIR / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    keras.utils.set_random_seed(config.SEED)

    (x_train, y_train), (x_val, y_val), _ = data.load_splits()

    model = models.build_model(run_name)
    if "init_from" in params:  # fine-tuning starts from the trained frozen model
        model.load_weights(config.OUTPUTS_DIR / params["init_from"] / "best.keras")
    model.compile(
        optimizer=keras.optimizers.Adam(params["learning_rate"]),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()
    trainable, frozen = models.count_params(model)

    callbacks = [
        # Keep on disk the model with the lowest validation loss.
        keras.callbacks.ModelCheckpoint(run_dir / "best.keras", monitor="val_loss",
                                        save_best_only=True),
        # Stop when the validation loss has not improved for `patience` epochs.
        keras.callbacks.EarlyStopping(monitor="val_loss",
                                      patience=config.EARLY_STOPPING_PATIENCE,
                                      restore_best_weights=True, verbose=1),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                          patience=config.LR_PATIENCE, min_lr=1e-6,
                                          verbose=1),
        keras.callbacks.CSVLogger(run_dir / "history.csv"),
    ]

    start = time.time()
    history = model.fit(
        x_train, y_train,
        validation_data=(x_val, y_val),
        batch_size=config.BATCH_SIZE,
        epochs=max_epochs,
        callbacks=callbacks,
        verbose=2,
    )
    minutes = (time.time() - start) / 60

    val_loss = history.history["val_loss"]
    best_epoch = val_loss.index(min(val_loss)) + 1
    summary = {
        "run": run_name,
        **params,
        "batch_size": config.BATCH_SIZE,
        "max_epochs": max_epochs,
        "early_stopping_patience": config.EARLY_STOPPING_PATIENCE,
        "optimizer": "Adam",
        "loss": "sparse_categorical_crossentropy",
        "seed": config.SEED,
        "train_images": int(len(x_train)),
        "val_images": int(len(x_val)),
        "trainable_params": trainable,
        "non_trainable_params": frozen,
        "epochs_run": len(val_loss),
        "best_epoch": best_epoch,
        "best_val_loss": float(min(val_loss)),
        "best_val_accuracy": float(history.history["val_accuracy"][best_epoch - 1]),
        "training_minutes": round(minutes, 1),
        "keras_backend": keras.backend.backend(),
    }
    (run_dir / "config.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, choices=[*config.RUNS, "all"])
    parser.add_argument("--max-epochs", type=int, default=config.MAX_EPOCHS)
    args = parser.parse_args()
    for name in (config.RUNS if args.run == "all" else [args.run]):
        train(name, args.max_epochs)
