import hashlib
import argparse
import json
import sys
from pathlib import Path

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.base_predictor import BaseADLPredictor


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--artifact-dir",
        default="artifacts/attention_rnn",
    )
    args = parser.parse_args()
    artifact_dir = PROJECT_ROOT / args.artifact_dir
    manifest = _load_manifest(artifact_dir / "model_manifest.json")
    _verify_hashes(artifact_dir, manifest["files"])

    contract = manifest["input_contract"]
    architecture = manifest["architecture"]
    model = BaseADLPredictor(
        input_dim=int(contract["input_dim"]),
        hidden_dim=int(architecture["hidden_dim"]),
        num_layers=int(architecture["num_layers"]),
        dropout=float(architecture["dropout"]),
        bidirectional=bool(architecture["bidirectional"]),
    )
    model.encoder.load_state_dict(_load_state_dict(artifact_dir / "encoder.pt"))
    model.prediction_head.load_state_dict(
        _load_state_dict(artifact_dir / "prediction_head.pt")
    )
    model.eval()

    sample = torch.zeros(
        1,
        int(contract["input_timesteps"]),
        int(contract["input_dim"]),
        dtype=torch.float32,
    )
    with torch.no_grad():
        prediction, attention = model(sample)

    if tuple(prediction.shape) != (1, int(contract["input_dim"])):
        raise RuntimeError(f"Unexpected prediction shape: {tuple(prediction.shape)}")
    if tuple(attention.shape) != (1, int(contract["input_timesteps"])):
        raise RuntimeError(f"Unexpected attention shape: {tuple(attention.shape)}")
    if not torch.allclose(attention.sum(dim=1), torch.ones(1), atol=1e-6):
        raise RuntimeError("Attention weights do not sum to 1")

    print(f"AttentionRNN artifact verification: PASS ({artifact_dir})")
    print(f"prediction_shape={tuple(prediction.shape)}")
    print(f"attention_shape={tuple(attention.shape)}")


def _load_manifest(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def _verify_hashes(artifact_dir: Path, files: dict) -> None:
    for filename, metadata in files.items():
        path = artifact_dir / filename
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        expected = str(metadata["sha256"]).lower()
        if actual != expected:
            raise RuntimeError(f"Checksum mismatch: {filename}")


def _load_state_dict(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


if __name__ == "__main__":
    main()
