"""Zero-dependency pure NumPy MLP policy inference for Raspberry Pi 5 (Python 3.13).

Loads exported .npz weights (including embedded observation normalization statistics)
and runs forward pass in < 0.2 ms on Raspberry Pi 5 without requiring PyTorch or ONNX Runtime.
"""

from __future__ import annotations

import json
from collections import deque
from pathlib import Path
from typing import Any, Dict, List

import numpy as np


class TermMajorHistoryBuffer:
    """Exact NumPy replica of Isaac Lab ObservationManager's per-term CircularBuffer."""

    def __init__(self, term_specs: List[tuple[str, int]], history_length: int) -> None:
        self.term_specs = list(term_specs)
        self.history_length = max(1, int(history_length))
        self._buffers: Dict[str, deque[np.ndarray]] = {
            name: deque(maxlen=self.history_length) for name, _ in self.term_specs
        }
        self._initialized = False

    def reset(self) -> None:
        for buf in self._buffers.values():
            buf.clear()
        self._initialized = False

    def append_and_flatten(self, term_values: Dict[str, np.ndarray]) -> np.ndarray:
        chunks: List[np.ndarray] = []
        for name, dim in self.term_specs:
            val = np.asarray(term_values[name], dtype=np.float32).reshape(dim)
            buf = self._buffers[name]
            if not self._initialized:
                buf.clear()
                for _ in range(self.history_length):
                    buf.append(val.copy())
            else:
                buf.append(val.copy())
            # Oldest -> newest flattened per term (matches CircularBuffer.buffer.reshape(N, -1))
            chunks.append(np.concatenate(list(buf), axis=0))
        self._initialized = True
        return np.concatenate(chunks, axis=0)


def _elu(x: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    return np.where(x > 0.0, x, alpha * (np.exp(np.minimum(x, 0.0)) - 1.0))


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0)


def _tanh(x: np.ndarray) -> np.ndarray:
    return np.tanh(x)


_ACTIVATIONS = {
    "elu": _elu,
    "relu": _relu,
    "tanh": _tanh,
}


class NumpyMLPPolicy:
    """Deterministic MLP actor exported from RSL-RL 5.0."""

    def __init__(self, weights_path: str | Path, config_path: str | Path | None = None) -> None:
        self.weights_path = Path(weights_path)
        data = np.load(self.weights_path, allow_pickle=False)

        self.use_obs_norm = bool(int(data["use_obs_norm"]))
        self.obs_mean = data["obs_mean"].astype(np.float32) if self.use_obs_norm else None
        self.obs_std = data["obs_std"].astype(np.float32) if self.use_obs_norm else None
        self.obs_eps = float(data["obs_eps"]) if "obs_eps" in data else 1e-8

        self.activation_name = str(data["activation"])
        if self.activation_name not in _ACTIVATIONS:
            raise ValueError(f"Unsupported activation: {self.activation_name}")
        self._act = _ACTIVATIONS[self.activation_name]

        num_layers = int(data["num_layers"])
        self.weights = [data[f"w_{i}"].astype(np.float32) for i in range(num_layers)]
        self.biases = [data[f"b_{i}"].astype(np.float32) for i in range(num_layers)]

        self.obs_dim = int(self.weights[0].shape[1])
        self.action_dim = int(self.weights[-1].shape[0])

        self.deploy_cfg: Dict[str, Any] = {}
        if config_path is None:
            candidate = self.weights_path.with_name("deploy_config.json")
            if candidate.is_file():
                config_path = candidate
        if config_path is not None and Path(config_path).is_file():
            with Path(config_path).open("r", encoding="utf-8") as f:
                self.deploy_cfg = json.load(f)

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        x = np.asarray(obs, dtype=np.float32)
        if x.ndim == 1:
            if x.shape[0] != self.obs_dim:
                raise ValueError(f"Expected obs dim {self.obs_dim}, got {x.shape[0]}")
        elif x.ndim == 2:
            if x.shape[1] != self.obs_dim:
                raise ValueError(f"Expected obs dim {self.obs_dim}, got {x.shape[1]}")
        else:
            raise ValueError(f"Expected 1D or 2D obs, got shape {x.shape}")

        if self.use_obs_norm:
            x = (x - self.obs_mean) / (self.obs_std + self.obs_eps)

        for i in range(len(self.weights) - 1):
            x = x @ self.weights[i].T + self.biases[i]
            x = self._act(x)

        out = x @ self.weights[-1].T + self.biases[-1]
        return out.astype(np.float32)
