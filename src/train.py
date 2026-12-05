"""Train one run and save everything needed to reuse it later.

Usage:  python -m src.train --run baseline_cnn
        python -m src.train --run all

For each run, outputs/<run>/ receives:
    best.keras    best model (lowest validation loss): architecture + weights
    history.csv   loss / accuracy on train and validation sets, one row per epoch
    config.json   hyper-parameters, parameter counts, training time, best epoch

Training is resumable: the full training state is saved after every epoch
(last.keras + resume.json). If the process is interrupted, launching the same
command again continues from the last completed epoch.
"""
import argparse
import json
import time

from . import config, data, models

import keras
import pandas as pd


class SaveResumeState(keras.callbacks.Callback):
    """After each epoch, save the model (with optimizer state) and the time spent."""

    def __init__(self, run_dir, minutes_before):
        super().__init__()
        self.run_dir = run_dir
        self.minutes_before = minutes_before
        self.start = time.time()

    def minutes(self):
        return self.minutes_before + (time.time() - self.start) / 60

    def on_epoch_end(self, epoch, logs=None):
        self.model.save(self.run_dir / "last.keras")
        (self.run_dir / "resume.json").write_text(json.dumps(
            {"epochs_done": epoch + 1, "minutes": self.minutes()}))


def train(run_name, max_epochs=config.MAX_EPOCHS, force=False):
    params = config.RUNS[run_name]
    run_dir = config.OUTPUTS_DIR / run_name
    if (run_dir / "config.json").exists() and not force:
        print(f"{run_name}: already trained, skipping (use --force to retrain)")
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    keras.utils.set_random_seed(config.SEED)

    (x_train, y_train), (x_val, y_val), _ = data.load_splits()

    resume_file = run_dir / "resume.json"
    resuming = resume_file.exists() and (run_dir / "last.keras").exists() and not force
    if resuming:
        # Continue an interrupted run: model, optimizer state and learning rate
        # are restored exactly as they were at the end of the last completed epoch.
        state = json.loads(resume_file.read_text())
        model = keras.saving.load_model(run_dir / "last.keras")
        past = pd.read_csv(run_dir / "history.csv").iloc[:state["epochs_done"]]
        past.to_csv(run_dir / "history.csv", index=False)
        best_so_far = float(past["val_loss"].min())
        print(f"{run_name}: resuming after epoch {state['epochs_done']}")
    else:
        state = {"epochs_done": 0, "minutes": 0.0}
        best_so_far = None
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

    resume_state = SaveResumeState(run_dir, state["minutes"])
    callbacks = [
        # Keep on disk the model with the lowest validation loss.
        keras.callbacks.ModelCheckpoint(run_dir / "best.keras", monitor="val_loss",
                                        save_best_only=True,
                                        initial_value_threshold=best_so_far),
        # Stop when the validation loss has not improved for `patience` epochs.
        keras.callbacks.EarlyStopping(monitor="val_loss",
                                      patience=config.EARLY_STOPPING_PATIENCE,
                                      verbose=1),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                          patience=config.LR_PATIENCE, min_lr=1e-6,
                                          verbose=1),
        keras.callbacks.CSVLogger(run_dir / "history.csv", append=resuming),
        resume_state,
    ]

    model.fit(
        x_train, y_train,
        validation_data=(x_val, y_val),
        batch_size=config.BATCH_SIZE,
        initial_epoch=state["epochs_done"],
        epochs=max_epochs,
        callbacks=callbacks,
        verbose=2,
    )

    history = pd.read_csv(run_dir / "history.csv")  # full history, including resumed parts
    best_row = history.loc[history["val_loss"].idxmin()]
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
        "epochs_run": int(len(history)),
        "best_epoch": int(best_row["epoch"]) + 1,
        "best_val_loss": float(best_row["val_loss"]),
        "best_val_accuracy": float(best_row["val_accuracy"]),
        "training_minutes": round(resume_state.minutes(), 1),
        "keras_backend": keras.backend.backend(),
    }
    (run_dir / "config.json").write_text(json.dumps(summary, indent=2))
    (run_dir / "last.keras").unlink(missing_ok=True)   # only best.keras is kept
    resume_file.unlink(missing_ok=True)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, choices=[*config.RUNS, "all"])
    parser.add_argument("--max-epochs", type=int, default=config.MAX_EPOCHS)
    parser.add_argument("--force", action="store_true", help="retrain finished runs")
    args = parser.parse_args()
    for name in (config.RUNS if args.run == "all" else [args.run]):
        train(name, args.max_epochs, args.force)
