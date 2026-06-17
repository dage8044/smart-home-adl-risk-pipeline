import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "tensorflow")

import keras
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--artifact-dir",
        default="artifacts/attention_rnn_casas_paper_keras",
    )
    args = parser.parse_args()

    artifact_dir = PROJECT_ROOT / args.artifact_dir
    with (artifact_dir / "model_manifest.json").open(
        "r",
        encoding="utf-8",
    ) as file:
        manifest = json.load(file)

    for filename, expected in manifest["files"].items():
        actual = _sha256(artifact_dir / filename)
        if actual.lower() != expected["sha256"].lower():
            raise RuntimeError(f"Checksum mismatch: {filename}")

    model = keras.models.load_model(artifact_dir / "model.keras")
    contract = manifest["input_contract"]
    sample = np.zeros(
        (
            2,
            int(contract["input_timesteps"]),
            int(contract["input_dim"]),
        ),
        dtype=np.float32,
    )
    prediction = np.asarray(model.predict(sample, verbose=0))
    expected_shape = (2, int(contract["input_dim"]))
    if prediction.shape != expected_shape:
        raise RuntimeError(
            f"Unexpected output shape: {prediction.shape} != {expected_shape}"
        )
    if np.any(prediction < 0):
        raise RuntimeError("ReLU output contract failed")
    attention_layer = model.get_layer("temporal_attention")
    attention_model = keras.Model(model.input, attention_layer.output[1])
    attention = np.asarray(attention_model.predict(sample, verbose=0))
    expected_attention_shape = (
        2,
        int(contract["input_timesteps"]),
        int(contract["input_timesteps"]),
    )
    if attention.shape != expected_attention_shape:
        raise RuntimeError(
            "Unexpected attention shape: "
            f"{attention.shape} != {expected_attention_shape}"
        )
    if not np.allclose(attention.sum(axis=-1), 1.0, atol=1e-6):
        raise RuntimeError("Attention score rows do not sum to 1")

    print(
        "Paper AttentionRNN artifact verification: "
        f"PASS ({artifact_dir}, output_shape={prediction.shape}, "
        f"attention_shape={attention.shape})"
    )


if __name__ == "__main__":
    main()
