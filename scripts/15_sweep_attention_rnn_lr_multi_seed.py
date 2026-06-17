import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "tensorflow")

import keras
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.window_dataset import DailyADLWindowDataset
from src.training.train_corrected_attention_rnn import _model_output_health
from src.training.train_paper_attention_rnn_keras import (
    build_paper_attention_rnn,
)
from src.utils.io import ensure_dir, load_yaml
from src.utils.metrics import mae, mse


_MULTI_SEED_SPEC = importlib.util.spec_from_file_location(
    "attention_rnn_multi_seed_script",
    PROJECT_ROOT / "scripts" / "14_train_attention_rnn_multi_seed.py",
)
if _MULTI_SEED_SPEC is None or _MULTI_SEED_SPEC.loader is None:
    raise RuntimeError("Could not load multi-seed helper script")
multi_seed = importlib.util.module_from_spec(_MULTI_SEED_SPEC)
_MULTI_SEED_SPEC.loader.exec_module(multi_seed)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="configs/casas_paper_multi_seed_lr_sweep.yaml",
    )
    args = parser.parse_args()

    config = load_yaml(PROJECT_ROOT / args.config)
    processed_dir = PROJECT_ROOT / config["paths"]["processed_dir"]
    output_dir = ensure_dir(PROJECT_ROOT / config["paths"]["output_dir"])
    train_df = pd.read_csv(processed_dir / "train.csv")
    test_df = pd.read_csv(processed_dir / "test.csv")
    feature_columns = [
        column
        for column in train_df.columns
        if column not in {"user_id", "date"}
    ]
    window_size = int(config["data"]["window_size"])
    train_dataset = DailyADLWindowDataset(
        train_df,
        window_size=window_size,
        feature_columns=feature_columns,
    )
    test_dataset = DailyADLWindowDataset(
        test_df,
        window_size=window_size,
        feature_columns=feature_columns,
    )
    training_config = config["training"]
    learning_rates = [
        float(value)
        for value in training_config["learning_rate_candidates"]
    ]
    seeds = [int(seed) for seed in training_config["seeds"]]
    train_indices, validation_indices, purged_indices = (
        multi_seed._build_validation_indices(
            metadata=train_dataset.metadata_frame(),
            validation_config=training_config.get("validation", {}),
            window_size=window_size,
        )
    )
    output_bias = train_dataset.y.mean(axis=0)
    rows = []

    for learning_rate in learning_rates:
        for seed in seeds:
            keras.backend.clear_session()
            keras.utils.set_random_seed(seed)
            model = build_paper_attention_rnn(
                input_dim=len(feature_columns),
                input_timesteps=window_size - 1,
                model_config=config["model"],
                output_bias=output_bias,
            )
            model.compile(
                optimizer=keras.optimizers.Adam(
                    learning_rate=learning_rate,
                    beta_1=float(training_config["beta1"]),
                    beta_2=float(training_config["beta2"]),
                    epsilon=float(training_config.get("epsilon", 1e-7)),
                ),
                loss="mse",
                metrics=[keras.metrics.MeanAbsoluteError(name="mae")],
                jit_compile=False,
            )

            lr_label = str(learning_rate).replace(".", "p")
            run_dir = ensure_dir(output_dir / f"lr_{lr_label}" / f"seed_{seed}")
            checkpoint_path = run_dir / "best_model.keras"
            started = time.perf_counter()
            history = model.fit(
                train_dataset.X[train_indices],
                train_dataset.y[train_indices],
                validation_data=(
                    train_dataset.X[validation_indices],
                    train_dataset.y[validation_indices],
                ),
                batch_size=int(training_config["batch_size"]),
                epochs=int(training_config["epochs"]),
                shuffle=bool(training_config.get("shuffle", True)),
                verbose=0,
                callbacks=[
                    keras.callbacks.ModelCheckpoint(
                        filepath=checkpoint_path,
                        monitor="val_loss",
                        save_best_only=True,
                        save_weights_only=False,
                        mode="min",
                    )
                ],
            )
            training_seconds = time.perf_counter() - started
            best_epoch = multi_seed._best_epoch(history)
            model = keras.models.load_model(checkpoint_path)
            predictions = np.asarray(
                model.predict(test_dataset.X, verbose=0),
                dtype=np.float32,
            )
            output_health, activity_health = _model_output_health(
                model=model,
                X=test_dataset.X,
                y=test_dataset.y,
                feature_columns=feature_columns,
            )
            rows.append(
                {
                    "learning_rate": learning_rate,
                    "seed": seed,
                    "epochs": int(training_config["epochs"]),
                    "best_epoch": best_epoch,
                    "train_windows": int(len(train_indices)),
                    "validation_windows": int(len(validation_indices)),
                    "purged_windows": int(len(purged_indices)),
                    "test_mse": mse(test_dataset.y, predictions),
                    "test_mae": mae(test_dataset.y, predictions),
                    "prediction_zero_rate": output_health[
                        "prediction_zero_rate"
                    ],
                    "target_zero_rate": output_health["target_zero_rate"],
                    "dead_target_mass_fraction": output_health[
                        "dead_target_mass_fraction"
                    ],
                    "training_seconds": training_seconds,
                }
            )
            pd.DataFrame(history.history).rename(
                columns={"loss": "train_mse", "mae": "train_mae"}
            ).to_csv(run_dir / "history.csv", index_label="epoch")
            activity_health.to_csv(
                run_dir / "output_activity_health.csv",
                index=False,
            )

    run_metrics = pd.DataFrame(rows)
    summary = (
        run_metrics.groupby("learning_rate", as_index=False)
        .agg(
            test_mse_mean=("test_mse", "mean"),
            test_mse_std=("test_mse", lambda values: values.std(ddof=0)),
            test_mae_mean=("test_mae", "mean"),
            test_mae_std=("test_mae", lambda values: values.std(ddof=0)),
            best_epoch_median=("best_epoch", "median"),
            best_epoch_mean=("best_epoch", "mean"),
            prediction_zero_rate_mean=("prediction_zero_rate", "mean"),
            dead_target_mass_fraction_max=(
                "dead_target_mass_fraction",
                "max",
            ),
        )
        .sort_values("test_mse_mean")
    )
    run_metrics.to_csv(output_dir / "lr_seed_metrics.csv", index=False)
    summary.to_csv(output_dir / "lr_summary.csv", index=False)
    report = {
        "protocol": "fixed_split_multi_seed_learning_rate_sweep",
        "test_used_for_selection": False,
        "selection_rule": (
            "No final model is selected by test. The sweep reports "
            "mean and standard deviation for each learning rate."
        ),
        "training": {
            "epochs": int(training_config["epochs"]),
            "batch_size": int(training_config["batch_size"]),
            "learning_rate_candidates": learning_rates,
            "seeds": seeds,
            "checkpoint": "best validation-loss model from train-only validation",
            "train_windows": int(len(train_indices)),
            "validation_windows": int(len(validation_indices)),
            "purged_windows": int(len(purged_indices)),
        },
        "test": {
            "windows": int(len(test_dataset)),
            "rolling_window_mean_mse": mse(
                test_dataset.y,
                test_dataset.X.mean(axis=1),
            ),
            "rolling_window_mean_mae": mae(
                test_dataset.y,
                test_dataset.X.mean(axis=1),
            ),
        },
        "learning_rate_summary": summary.to_dict(orient="records"),
    }
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
    with (output_dir / "feature_order.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(feature_columns, file, indent=2)

    best = summary.iloc[0]
    print(
        "LR sweep complete: "
        f"best_mean_lr={best['learning_rate']}, "
        f"MSE={best['test_mse_mean']:.4f}"
        f"+/-{best['test_mse_std']:.4f}, "
        f"MAE={best['test_mae_mean']:.4f}"
        f"+/-{best['test_mae_std']:.4f}"
    )


if __name__ == "__main__":
    main()
