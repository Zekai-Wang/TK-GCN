#!/usr/bin/env python3
"""
Zero-shot time-series foundation-model benchmark for 3-D cardiac field forecasting.

Models
------
1. Amazon Chronos-2 (amazon/chronos-2)
2. Google TimesFM 2.5 (google/timesfm-2.5-200m-pytorch)

Three-dataset benchmark protocol
--------------------------------
1. U_3d_unhealthy_0328.mat : unhealthy,
2. U_3d_1981.mat           : unhealthy, 
3. U_3d_health.mat         : healthy,   

There is NO skipped gap after the historical/training region. Every dataset is
evaluated on exactly the next 300 time steps. The pretrained foundation models
are used zero-shot; "training/history" here means the observed context supplied
to the pretrained model, not parameter training on these cardiac datasets.

Data convention
---------------
U has shape [num_nodes, num_time_steps]. Each mesh node is treated as one
univariate time series. The foundation models do not receive mesh coordinates,
edges, or the cardiac PDE. This is intentional: it evaluates how general-purpose
long-horizon time-series foundation models perform when applied directly to the
same cardiac signals.

Leakage-free split
------------------
The historical context ends at train_end - 1 and evaluation begins immediately
at train_end. The generic single-dataset mode still supports batch_index, but the
three-dataset benchmark always forces batch_index=0 and a 300-step horizon.

Long-horizon protocol
---------------------
Both models are rolled forward in common blocks. After each block, the predicted
block—not ground truth—is appended to the context. This gives both models the
same autoregressive block-rollout protocol beyond their native direct horizon.

The script saves MATLAB reconstruction datasets, per-time-step relative error/MSE/MAE
and additional metrics, 100-step interval summaries, cumulative horizon tables, per-node
metrics, forecast snapshots, inference diagnostics, per-dataset manifests, and cross-dataset
summary tables.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import pickle
import random
import time
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from scipy.io import loadmat, savemat


PROJECT_ROOT = Path(__file__).resolve().parents[1]


CHRONOS2_MODEL_ID = "amazon/chronos-2"
TIMESFM_MODEL_ID = "google/timesfm-2.5-200m-pytorch"


# label, filename, clinical group, train_end.  The three-dataset benchmark
# always uses batch_index=0 and evaluates exactly the next 300 frames.
THREE_DATASET_SPECS: Tuple[Tuple[str, str, str, int], ...] = (
    ("unhealthy_0328", "U_3d_unhealthy_0328.mat", "unhealthy", 1200),
    ("unhealthy_1981", "U_3d_1981.mat", "unhealthy", 1200),
    ("health", "U_3d_health.mat", "health", 1400),
)
THREE_DATASET_FORECAST_HORIZON = 300


@dataclass(frozen=True)
class BenchmarkConfig:
    u_path: str
    output_dir: str
    mesh_path: Optional[str] = None
    u_key: str = "U"
    mesh_key: str = "Ven"
    u_layout: str = "nodes_time"

    train_end: int = 1200
    batch_index: int = 0
    max_forecast_horizon: int = 0
    context_length: int = 1400
    rollout_block_size: int = 1024

    models: Tuple[str, ...] = ("chronos2", "timesfm")
    node_stride: int = 1
    max_nodes: int = 0

    outer_batch_size: int = 64
    chronos_inner_batch_size: int = 64
    timesfm_batch_size: int = 64
    chronos_cross_learning: bool = False
    chronos_dtype: str = "float32"
    device: str = "auto"

    snapshot_indices: Tuple[int, ...] = (0, 49, 99, 149, 199, 249, 299)
    horizon_checkpoints: Tuple[int, ...] = (1, 50, 100, 150, 200, 250, 300)
    bootstrap_samples: int = 1000
    seed: int = 123456

    reference_prediction_path: Optional[str] = None
    reference_model_name: str = "Proposed"
    reference_mat_key: Optional[str] = None


@dataclass
class CardiacDataset:
    U: np.ndarray  # [nodes, time]
    coordinates: Optional[np.ndarray]
    faces_zero_based: Optional[np.ndarray]

    @property
    def num_nodes(self) -> int:
        return int(self.U.shape[0])

    @property
    def num_times(self) -> int:
        return int(self.U.shape[1])


# -----------------------------------------------------------------------------
# Utilities
# -----------------------------------------------------------------------------


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_csv_ints(text: str) -> Tuple[int, ...]:
    text = text.strip()
    if not text:
        return tuple()
    try:
        return tuple(int(piece.strip()) for piece in text.split(",") if piece.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected comma-separated integers.") from exc


def parse_models(text: str) -> Tuple[str, ...]:
    models = tuple(piece.strip().lower() for piece in text.split(",") if piece.strip())
    allowed = {"chronos2", "timesfm"}
    unknown = sorted(set(models) - allowed)
    if unknown:
        raise argparse.ArgumentTypeError(f"Unknown models: {unknown}; allowed={sorted(allowed)}")
    if not models:
        raise argparse.ArgumentTypeError("At least one model must be selected.")
    return models


def resolve_device(requested: str) -> str:
    requested = requested.lower()
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False.")
    if requested not in {"cpu", "cuda"} and not requested.startswith("cuda:"):
        raise ValueError("device must be auto, cpu, cuda, or cuda:N")
    return requested


def safe_to_csv(df: pd.DataFrame, path: Path, index: bool = False) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        df.to_csv(path, index=index)
        return path
    except PermissionError:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        alternative = path.with_name(f"{path.stem}_{stamp}{path.suffix}")
        warnings.warn(f"Could not overwrite {path}; saving to {alternative}.")
        df.to_csv(alternative, index=index)
        return alternative


def _extract_mesh(mat_dict: Dict[str, Any], key: str) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    if key not in mat_dict:
        available = sorted(k for k in mat_dict if not k.startswith("__"))
        raise KeyError(f"Mesh key {key!r} not found. Available keys: {available}")
    raw = mat_dict[key]
    try:
        pair = raw[0][0]
        coordinates = np.asarray(pair[0], dtype=np.float64)
        faces = np.asarray(pair[1], dtype=np.int64)
        if coordinates.ndim == 2 and coordinates.shape[1] == 3:
            return coordinates, faces
    except Exception:
        pass

    squeezed = np.asarray(raw).squeeze()
    dtype = getattr(squeezed, "dtype", None)
    if dtype is not None and dtype.names:
        names = dtype.names
        coord_name = next(
            (n for n in names if n.lower() in {"cor", "coord", "coords", "coordinates", "vertices"}),
            None,
        )
        face_name = next(
            (n for n in names if n.lower() in {"face", "faces", "tri", "triangles"}),
            None,
        )
        if coord_name is not None:
            coord_value = squeezed[coord_name]
            while isinstance(coord_value, np.ndarray) and coord_value.size == 1:
                coord_value = coord_value.item()
            coordinates = np.asarray(coord_value, dtype=np.float64)
            faces = None
            if face_name is not None:
                face_value = squeezed[face_name]
                while isinstance(face_value, np.ndarray) and face_value.size == 1:
                    face_value = face_value.item()
                faces = np.asarray(face_value, dtype=np.int64)
            if coordinates.ndim == 2 and coordinates.shape[1] == 3:
                return coordinates, faces
    raise ValueError("Could not parse mesh; expected a structure equivalent to cor, face = Ven[0][0].")


def load_cardiac_dataset(
    u_path: str,
    u_key: str,
    u_layout: str,
    mesh_path: Optional[str],
    mesh_key: str,
) -> CardiacDataset:
    u_file = Path(u_path)
    if not u_file.exists():
        raise FileNotFoundError(f"U file not found: {u_file}")
    mat = loadmat(u_file)
    if u_key not in mat:
        available = sorted(k for k in mat if not k.startswith("__"))
        raise KeyError(f"U key {u_key!r} not found. Available keys: {available}")
    U = np.asarray(mat[u_key], dtype=np.float64)
    if U.ndim != 2:
        raise ValueError(f"U must be 2-D; got {U.shape}")
    if u_layout == "time_nodes":
        U = U.T
    elif u_layout != "nodes_time":
        raise ValueError("u_layout must be nodes_time or time_nodes")

    coordinates: Optional[np.ndarray] = None
    faces_zero_based: Optional[np.ndarray] = None
    if mesh_path:
        mesh_file = Path(mesh_path)
        if not mesh_file.exists():
            raise FileNotFoundError(f"Mesh file not found: {mesh_file}")
        coordinates, faces = _extract_mesh(loadmat(mesh_file), mesh_key)
        if U.shape[0] != coordinates.shape[0] and U.shape[1] == coordinates.shape[0]:
            warnings.warn(f"Transposing U from {U.shape} to {U.T.shape} to match mesh nodes.")
            U = U.T
        if U.shape[0] != coordinates.shape[0]:
            raise ValueError(
                f"Node mismatch: U has {U.shape[0]} rows; mesh has {coordinates.shape[0]} vertices."
            )
        if faces is not None and faces.size:
            faces = np.asarray(faces, dtype=np.int64)
            faces_zero_based = faces - 1 if np.min(faces) >= 1 else faces
            if np.min(faces_zero_based) < 0 or np.max(faces_zero_based) >= U.shape[0]:
                warnings.warn("Mesh faces are out of range; 3-D snapshots will be skipped.")
                faces_zero_based = None

    if not np.all(np.isfinite(U)):
        raise ValueError("U contains NaN or infinity.")
    return CardiacDataset(
        U=np.ascontiguousarray(U),
        coordinates=None if coordinates is None else np.ascontiguousarray(coordinates),
        faces_zero_based=faces_zero_based,
    )


def choose_nodes(num_nodes: int, stride: int, max_nodes: int) -> np.ndarray:
    if stride <= 0:
        raise ValueError("node_stride must be positive.")
    indices = np.arange(0, num_nodes, stride, dtype=np.int64)
    if max_nodes > 0:
        indices = indices[:max_nodes]
    if indices.size == 0:
        raise ValueError("No nodes selected.")
    return indices


def prepare_split(
    U_selected: np.ndarray,
    train_end: int,
    batch_index: int,
    max_forecast_horizon: int,
    context_length: int,
) -> Dict[str, np.ndarray | int]:
    n_nodes, n_times = U_selected.shape
    if not 1 <= train_end < n_times:
        raise ValueError(f"train_end must lie in [1, T-1]; got train_end={train_end}, T={n_times}")
    if batch_index < 0:
        raise ValueError("batch_index must be non-negative.")
    eval_start = train_end + batch_index
    if eval_start >= n_times:
        raise ValueError(f"train_end + batch_index = {eval_start} leaves no evaluation frames.")
    available_eval = n_times - eval_start
    eval_horizon = available_eval if max_forecast_horizon <= 0 else min(max_forecast_horizon, available_eval)
    full_rollout_horizon = batch_index + eval_horizon
    effective_context = min(context_length, train_end)
    if effective_context <= 0:
        raise ValueError("context_length must be positive.")

    # Strictly no test labels enter the context.
    initial_context = U_selected[:, train_end - effective_context : train_end].astype(np.float32)
    ground_truth_eval = U_selected[:, eval_start : eval_start + eval_horizon].T.astype(np.float64)
    global_time_indices = np.arange(eval_start, eval_start + eval_horizon, dtype=np.int64)
    return {
        "initial_context": initial_context,
        "ground_truth_eval": ground_truth_eval,
        "global_time_indices": global_time_indices,
        "eval_start": eval_start,
        "eval_horizon": eval_horizon,
        "full_rollout_horizon": full_rollout_horizon,
        "effective_context": effective_context,
    }


# -----------------------------------------------------------------------------
# Model adapters
# -----------------------------------------------------------------------------


class ForecastAdapter:
    name: str
    model_id: str
    native_context_limit: int
    native_prediction_limit: int

    def forecast_block(self, context: np.ndarray, horizon: int) -> np.ndarray:
        raise NotImplementedError

    def close(self) -> None:
        pass


class Chronos2Adapter(ForecastAdapter):
    name = "Chronos-2"
    model_id = CHRONOS2_MODEL_ID
    native_context_limit = 8192
    native_prediction_limit = 1024

    def __init__(
        self,
        device: str,
        dtype_name: str,
        context_length: int,
        outer_batch_size: int,
        inner_batch_size: int,
        cross_learning: bool,
    ) -> None:
        try:
            from chronos import Chronos2Pipeline
        except ImportError as exc:
            raise ImportError(
                'Chronos-2 is not installed. Run: pip install "chronos-forecasting>=2.2,<3"'
            ) from exc

        if dtype_name == "float32":
            dtype = torch.float32
        elif dtype_name == "bfloat16":
            dtype = torch.bfloat16
        elif dtype_name == "float16":
            dtype = torch.float16
        else:
            raise ValueError("chronos_dtype must be float32, bfloat16, or float16")

        self.context_length = min(context_length, self.native_context_limit)
        self.outer_batch_size = outer_batch_size
        self.inner_batch_size = inner_batch_size
        self.cross_learning = cross_learning
        load_start = time.perf_counter()
        self.pipeline = Chronos2Pipeline.from_pretrained(
            self.model_id,
            device_map=device,
            torch_dtype=dtype,
        )
        self.load_seconds = time.perf_counter() - load_start

    def forecast_block(self, context: np.ndarray, horizon: int) -> np.ndarray:
        if horizon > self.native_prediction_limit:
            raise ValueError(
                f"External rollout block {horizon} exceeds Chronos-2 native limit "
                f"{self.native_prediction_limit}."
            )
        outputs: List[np.ndarray] = []
        for start in range(0, context.shape[0], self.outer_batch_size):
            chunk = np.asarray(
                context[start : start + self.outer_batch_size, -self.context_length :],
                dtype=np.float32,
            )
            # [batch, variates=1, history]
            inputs = chunk[:, None, :]
            quantiles, _ = self.pipeline.predict_quantiles(
                inputs=inputs,
                prediction_length=horizon,
                quantile_levels=[0.5],
                batch_size=min(self.inner_batch_size, len(chunk)),
                context_length=self.context_length,
                cross_learning=self.cross_learning,
                limit_prediction_length=True,
            )
            # Each item is [1, horizon, 1].
            block = np.stack(
                [np.asarray(item.detach().cpu(), dtype=np.float32).squeeze(0).squeeze(-1) for item in quantiles],
                axis=0,
            )
            if block.shape != (len(chunk), horizon):
                raise RuntimeError(f"Unexpected Chronos-2 output shape: {block.shape}")
            outputs.append(block)
        return np.concatenate(outputs, axis=0)

    def close(self) -> None:
        del self.pipeline
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class TimesFMAdapter(ForecastAdapter):
    name = "TimesFM-2.5"
    model_id = TIMESFM_MODEL_ID
    native_context_limit = 16384
    native_prediction_limit = 1024

    def __init__(
        self,
        context_length: int,
        rollout_block_size: int,
        outer_batch_size: int,
    ) -> None:
        try:
            import timesfm
        except ImportError as exc:
            raise ImportError('TimesFM is not installed. Run: pip install "timesfm[torch]==2.0.2"') from exc

        self.timesfm = timesfm
        self.context_length = min(context_length, self.native_context_limit)
        self.outer_batch_size = outer_batch_size
        torch.set_float32_matmul_precision("high")
        load_start = time.perf_counter()
        self.model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(self.model_id)
        self.load_seconds = time.perf_counter() - load_start
        self.model.compile(
            timesfm.ForecastConfig(
                max_context=self.context_length,
                max_horizon=rollout_block_size,
                normalize_inputs=True,
                use_continuous_quantile_head=True,
                force_flip_invariance=True,
                # Cardiac potentials may be signed; do not impose positivity.
                infer_is_positive=False,
                fix_quantile_crossing=True,
            )
        )

    def forecast_block(self, context: np.ndarray, horizon: int) -> np.ndarray:
        if horizon > self.native_prediction_limit:
            raise ValueError(
                f"External rollout block {horizon} exceeds TimesFM native limit "
                f"{self.native_prediction_limit}."
            )
        outputs: List[np.ndarray] = []
        for start in range(0, context.shape[0], self.outer_batch_size):
            chunk = np.asarray(
                context[start : start + self.outer_batch_size, -self.context_length :],
                dtype=np.float32,
            )
            inputs = [row for row in chunk]
            point, _ = self.model.forecast(horizon=horizon, inputs=inputs)
            block = np.asarray(point, dtype=np.float32)
            if block.shape != (len(chunk), horizon):
                raise RuntimeError(f"Unexpected TimesFM output shape: {block.shape}")
            outputs.append(block)
        return np.concatenate(outputs, axis=0)

    def close(self) -> None:
        del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# -----------------------------------------------------------------------------
# Forecasting and evaluation
# -----------------------------------------------------------------------------


def block_rollout(
    adapter: ForecastAdapter,
    initial_context: np.ndarray,
    total_horizon: int,
    context_length: int,
    block_size: int,
) -> Tuple[np.ndarray, List[Dict[str, float]]]:
    if total_horizon <= 0:
        raise ValueError("total_horizon must be positive.")
    if block_size <= 0:
        raise ValueError("rollout_block_size must be positive.")
    if block_size > adapter.native_prediction_limit:
        raise ValueError(
            f"rollout_block_size={block_size} exceeds {adapter.name} native limit "
            f"{adapter.native_prediction_limit}."
        )

    history = np.asarray(initial_context, dtype=np.float32).copy()
    predictions: List[np.ndarray] = []
    timings: List[Dict[str, float]] = []
    produced = 0
    block_number = 0
    while produced < total_horizon:
        block_number += 1
        h = min(block_size, total_horizon - produced)
        block_start = time.perf_counter()
        pred = adapter.forecast_block(history[:, -context_length:], h)
        elapsed = time.perf_counter() - block_start
        if pred.shape != (history.shape[0], h):
            raise RuntimeError(f"{adapter.name} returned {pred.shape}; expected {(history.shape[0], h)}")
        if not np.all(np.isfinite(pred)):
            raise FloatingPointError(f"{adapter.name} produced NaN or infinity.")
        predictions.append(pred)
        history = np.concatenate([history, pred], axis=1)[:, -context_length:]
        timings.append(
            {
                "block": block_number,
                "start_forecast_step": produced,
                "block_horizon": h,
                "seconds": elapsed,
                "seconds_per_frame": elapsed / h,
            }
        )
        produced += h
        print(
            f"[{adapter.name}] block {block_number}: forecast steps "
            f"{produced - h}..{produced - 1}, {elapsed:.1f}s"
        )
    return np.concatenate(predictions, axis=1), timings


def spatial_correlation(pred: np.ndarray, truth: np.ndarray) -> np.ndarray:
    pred_centered = pred - pred.mean(axis=1, keepdims=True)
    truth_centered = truth - truth.mean(axis=1, keepdims=True)
    numerator = np.sum(pred_centered * truth_centered, axis=1)
    denominator = np.linalg.norm(pred_centered, axis=1) * np.linalg.norm(truth_centered, axis=1)
    return np.divide(
        numerator,
        denominator,
        out=np.full_like(numerator, np.nan, dtype=np.float64),
        where=denominator > 1e-12,
    )


def cosine_similarity_per_frame(pred: np.ndarray, truth: np.ndarray) -> np.ndarray:
    numerator = np.sum(pred * truth, axis=1)
    denominator = np.linalg.norm(pred, axis=1) * np.linalg.norm(truth, axis=1)
    return np.divide(
        numerator,
        denominator,
        out=np.full_like(numerator, np.nan, dtype=np.float64),
        where=denominator > 1e-12,
    )


def r2_per_frame(pred: np.ndarray, truth: np.ndarray) -> np.ndarray:
    truth_mean = truth.mean(axis=1, keepdims=True)
    ss_tot = np.sum((truth - truth_mean) ** 2, axis=1)
    ss_res = np.sum((truth - pred) ** 2, axis=1)
    return np.divide(
        ss_tot - ss_res,
        ss_tot,
        out=np.full_like(ss_tot, np.nan, dtype=np.float64),
        where=ss_tot > 1e-12,
    )


def _safe_pearson_1d(pred: np.ndarray, truth: np.ndarray) -> float:
    pred = np.asarray(pred, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.float64)
    if pred.size < 2 or np.std(pred) <= 1e-12 or np.std(truth) <= 1e-12:
        return float("nan")
    return float(np.corrcoef(pred, truth)[0, 1])


def evaluate_predictions(
    predicted: np.ndarray,
    truth: np.ndarray,
    global_time_indices: np.ndarray,
    model_name: str,
) -> pd.DataFrame:
    """Compute per-forecast-time metrics across all selected cardiac mesh nodes."""
    if predicted.shape != truth.shape:
        raise ValueError(f"Prediction and truth shapes differ: {predicted.shape} vs {truth.shape}")
    error = predicted - truth
    mse = np.mean(error**2, axis=1)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(error), axis=1)
    max_abs_error = np.max(np.abs(error), axis=1)
    bias = np.mean(error, axis=1)
    rel_l2 = np.linalg.norm(error, axis=1) / np.maximum(np.linalg.norm(truth, axis=1), 1e-12)
    corr = spatial_correlation(predicted, truth)
    cosine = cosine_similarity_per_frame(predicted, truth)
    r2 = r2_per_frame(predicted, truth)
    return pd.DataFrame(
        {
            "model": model_name,
            "forecast_step": np.arange(len(global_time_indices), dtype=np.int64),
            "global_time_index": global_time_indices,
            # Requested name plus backward-compatible alias.
            "relative_error": rel_l2,
            "relative_l2": rel_l2,
            "mse": mse,
            "rmse": rmse,
            "mae": mae,
            "max_abs_error": max_abs_error,
            "bias": bias,
            "spatial_pearson": corr,
            "cosine_similarity": cosine,
            "r2": r2,
            "prediction_max": np.max(predicted, axis=1),
            "prediction_min": np.min(predicted, axis=1),
            "prediction_std": np.std(predicted, axis=1),
            "truth_max": np.max(truth, axis=1),
            "truth_min": np.min(truth, axis=1),
            "truth_std": np.std(truth, axis=1),
        }
    )

def summarize_forecast_intervals(
    metrics: pd.DataFrame,
    intervals: Sequence[Tuple[int, int]] = ((0, 100), (100, 200), (200, 300)),
) -> pd.DataFrame:
    """Summarize per-time metrics over fixed forecast-step intervals for each model."""
    rows: List[Dict[str, Any]] = []
    metric_columns = (
        "relative_error", "mse", "rmse", "mae", "max_abs_error", "bias",
        "spatial_pearson", "cosine_similarity", "r2",
    )
    for model_name, group in metrics.groupby("model", sort=False):
        for lo, hi in intervals:
            subset = group[(group["forecast_step"] >= lo) & (group["forecast_step"] < hi)]
            if subset.empty:
                continue
            row: Dict[str, Any] = {
                "model": model_name,
                "forecast_interval": f"[{lo}, {hi})",
                "start_step": int(lo),
                "end_step_exclusive": int(hi),
                "num_frames": int(len(subset)),
                "global_start_index": int(subset["global_time_index"].iloc[0]),
                "global_end_index": int(subset["global_time_index"].iloc[-1]),
            }
            for column in metric_columns:
                values = subset[column].to_numpy(dtype=float)
                row[f"mean_{column}"] = float(np.nanmean(values))
                row[f"std_{column}"] = float(np.nanstd(values))
            rows.append(row)
    return pd.DataFrame(rows)


def bootstrap_mean_ci(values: np.ndarray, samples: int, seed: int) -> Tuple[float, float]:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0 or samples <= 0:
        return math.nan, math.nan
    rng = np.random.default_rng(seed)
    means = np.empty(samples, dtype=np.float64)
    for i in range(samples):
        means[i] = np.mean(rng.choice(values, size=values.size, replace=True))
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def make_model_summary(
    model_name: str,
    model_id: str,
    predicted: np.ndarray,
    truth: np.ndarray,
    metrics: pd.DataFrame,
    runtime_seconds: float,
    load_seconds: float,
    context_length: int,
    rollout_block_size: int,
    bootstrap_samples: int,
    seed: int,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    error = predicted - truth
    per_node_mse = np.mean(error**2, axis=0)
    low, high = bootstrap_mean_ci(per_node_mse, bootstrap_samples, seed)
    per_node_relative = np.linalg.norm(error, axis=0) / np.maximum(
        np.linalg.norm(truth, axis=0), 1e-12
    )
    temporal_pearson = np.asarray(
        [
            _safe_pearson_1d(predicted[:, node], truth[:, node])
            for node in range(predicted.shape[1])
        ],
        dtype=np.float64,
    )
    per_node = pd.DataFrame(
        {
            "model": model_name,
            "selected_node_position": np.arange(predicted.shape[1], dtype=np.int64),
            "relative_error": per_node_relative,
            "relative_l2": per_node_relative,
            "mse": per_node_mse,
            "rmse": np.sqrt(per_node_mse),
            "mae": np.mean(np.abs(error), axis=0),
            "temporal_pearson": temporal_pearson,
        }
    )
    summary = {
        "model": model_name,
        "model_id": model_id,
        "num_nodes": int(predicted.shape[1]),
        "forecast_horizon": int(predicted.shape[0]),
        "context_length": int(context_length),
        "rollout_block_size": int(rollout_block_size),
        "mean_mse_over_time": float(metrics["mse"].mean()),
        "mean_rmse_over_time": float(metrics["rmse"].mean()),
        "mean_mae_over_time": float(metrics["mae"].mean()),
        "mean_relative_error_over_time": float(metrics["relative_error"].mean()),
        "mean_relative_l2_over_time": float(metrics["relative_l2"].mean()),
        "mean_spatial_pearson": float(metrics["spatial_pearson"].mean(skipna=True)),
        "mean_cosine_similarity": float(metrics["cosine_similarity"].mean(skipna=True)),
        "mean_r2": float(metrics["r2"].mean(skipna=True)),
        "global_mse": float(np.mean(error**2)),
        "global_rmse": float(np.sqrt(np.mean(error**2))),
        "global_mae": float(np.mean(np.abs(error))),
        "global_relative_error": float(np.linalg.norm(error) / max(np.linalg.norm(truth), 1e-12)),
        "global_relative_l2": float(np.linalg.norm(error) / max(np.linalg.norm(truth), 1e-12)),
        "global_bias": float(np.mean(error)),
        "global_max_abs_error": float(np.max(np.abs(error))),
        "global_cosine_similarity": float(
            np.dot(predicted.reshape(-1), truth.reshape(-1))
            / max(np.linalg.norm(predicted) * np.linalg.norm(truth), 1e-12)
        ),
        "global_r2": float(
            1.0 - np.sum(error**2)
            / max(np.sum((truth - np.mean(truth))**2), 1e-12)
        ),
        "mean_node_mse": float(per_node_mse.mean()),
        "mean_node_mse_ci95_low": low,
        "mean_node_mse_ci95_high": high,
        "model_load_seconds": float(load_seconds),
        "forecast_runtime_seconds": float(runtime_seconds),
        "seconds_per_evaluated_frame": float(runtime_seconds / predicted.shape[0]),
    }
    return summary, per_node


def make_horizon_table(
    model_name: str,
    predicted: np.ndarray,
    truth: np.ndarray,
    checkpoints: Sequence[int],
) -> pd.DataFrame:
    horizons = sorted({int(h) for h in checkpoints if 1 <= int(h) <= len(predicted)} | {len(predicted)})
    rows: List[Dict[str, float | int | str]] = []
    per_step = evaluate_predictions(
        predicted,
        truth,
        np.arange(len(predicted), dtype=np.int64),
        model_name,
    )
    for h in horizons:
        e = predicted[:h] - truth[:h]
        rows.append(
            {
                "model": model_name,
                "horizon": h,
                "cumulative_mse": float(np.mean(e**2)),
                "cumulative_rmse": float(np.sqrt(np.mean(e**2))),
                "cumulative_mae": float(np.mean(np.abs(e))),
                "cumulative_relative_l2": float(np.linalg.norm(e) / max(np.linalg.norm(truth[:h]), 1e-12)),
                "endpoint_mse": float(per_step.iloc[h - 1]["mse"]),
                "endpoint_rmse": float(per_step.iloc[h - 1]["rmse"]),
                "endpoint_relative_l2": float(per_step.iloc[h - 1]["relative_l2"]),
                "endpoint_spatial_pearson": float(per_step.iloc[h - 1]["spatial_pearson"]),
            }
        )
    return pd.DataFrame(rows)


# -----------------------------------------------------------------------------
# Reference prediction loader
# -----------------------------------------------------------------------------


def _first_numeric_2d(mat: Dict[str, Any]) -> Tuple[str, np.ndarray]:
    for key, value in mat.items():
        if key.startswith("__"):
            continue
        array = np.asarray(value)
        if array.ndim == 2 and np.issubdtype(array.dtype, np.number):
            return key, array
    raise ValueError("No numeric 2-D array was found in the MAT file.")


def load_reference_prediction(
    path: str,
    mat_key: Optional[str],
    total_num_nodes: int,
    selected_nodes: np.ndarray,
    full_rollout_horizon: int,
    batch_index: int,
    eval_horizon: int,
) -> np.ndarray:
    file = Path(path)
    if not file.exists():
        raise FileNotFoundError(f"Reference prediction file not found: {file}")
    if file.suffix.lower() == ".npy":
        array = np.load(file)
    elif file.suffix.lower() == ".mat":
        mat = loadmat(file)
        if mat_key:
            if mat_key not in mat:
                available = sorted(k for k in mat if not k.startswith("__"))
                raise KeyError(f"MAT key {mat_key!r} not found. Available: {available}")
            array = np.asarray(mat[mat_key])
        else:
            found_key, array = _first_numeric_2d(mat)
            print(f"Reference MAT key selected automatically: {found_key}")
    else:
        raise ValueError("Reference prediction must be .npy or .mat")

    array = np.asarray(array, dtype=np.float64).squeeze()
    if array.ndim != 2:
        raise ValueError(f"Reference prediction must be 2-D; got {array.shape}")

    # Normalize to [time, full_nodes] or [time, selected_nodes].
    if array.shape[1] == total_num_nodes:
        time_node = array
    elif array.shape[0] == total_num_nodes:
        time_node = array.T
    elif array.shape[1] == len(selected_nodes):
        time_node = array
    elif array.shape[0] == len(selected_nodes):
        time_node = array.T
    else:
        raise ValueError(
            f"Could not identify reference layout from shape {array.shape}; expected one axis to equal "
            f"total nodes {total_num_nodes} or selected nodes {len(selected_nodes)}."
        )

    if time_node.shape[1] == total_num_nodes:
        time_node = time_node[:, selected_nodes]

    if time_node.shape[0] >= full_rollout_horizon:
        eval_pred = time_node[batch_index : batch_index + eval_horizon]
    elif time_node.shape[0] >= eval_horizon:
        eval_pred = time_node[:eval_horizon]
    else:
        raise ValueError(
            f"Reference has only {time_node.shape[0]} forecast frames; need at least {eval_horizon}."
        )
    if eval_pred.shape != (eval_horizon, len(selected_nodes)):
        raise RuntimeError(f"Reference normalized to unexpected shape {eval_pred.shape}")
    return eval_pred


# -----------------------------------------------------------------------------
# Output and plots
# -----------------------------------------------------------------------------


def sanitize_name(text: str) -> str:
    return "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in text).strip("_") or "dataset"


def save_metric_comparison(all_metrics: pd.DataFrame, path: Path) -> None:
    if all_metrics.empty:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 5.5))
    for model_name, group in all_metrics.groupby("model", sort=False):
        ax.plot(group["forecast_step"], group["mse"], label=model_name)
    ax.set_xlabel("Forecast step")
    ax.set_ylabel("Node-mean MSE")
    ax.set_title("Long-horizon cardiac field forecasting")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def save_forecast_metric_plots(all_metrics: pd.DataFrame, output_dir: Path) -> None:
    """Save model-comparison curves for the most useful per-time forecasting metrics."""
    if all_metrics.empty:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    specs = (
        ("relative_error", "Relative L2 error", "relative_error_comparison.png"),
        ("mse", "Node-mean MSE", "mse_comparison.png"),
        ("mae", "Node-mean MAE", "mae_comparison.png"),
        ("spatial_pearson", "Spatial Pearson correlation", "spatial_pearson_comparison.png"),
    )
    for column, ylabel, filename in specs:
        if column not in all_metrics:
            continue
        fig, ax = plt.subplots(figsize=(9, 5.5))
        for model_name, group in all_metrics.groupby("model", sort=False):
            ax.plot(group["forecast_step"], group[column], label=model_name)
        ax.axvline(100, linewidth=1, linestyle="--")
        ax.axvline(200, linewidth=1, linestyle="--")
        ax.set_xlabel("Forecast step")
        ax.set_ylabel(ylabel)
        ax.set_title(f"Foundation-model {ylabel} over 300-step forecast")
        ax.legend()
        fig.tight_layout()
        fig.savefig(output_dir / filename, dpi=200)
        plt.close(fig)


def save_horizon_comparison(horizon_df: pd.DataFrame, path: Path) -> None:
    if horizon_df.empty:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5.5))
    for model_name, group in horizon_df.groupby("model", sort=False):
        ax.plot(group["horizon"], group["cumulative_rmse"], marker="o", label=model_name)
    ax.set_xlabel("Forecast horizon")
    ax.set_ylabel("Cumulative RMSE")
    ax.set_title("Cumulative long-horizon error")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def save_snapshot_plot(
    data: CardiacDataset,
    predicted: np.ndarray,
    truth: np.ndarray,
    snapshot_indices: Sequence[int],
    output_path: Path,
    model_name: str,
) -> None:
    if data.coordinates is None or data.faces_zero_based is None:
        return
    if predicted.shape[1] != data.num_nodes:
        warnings.warn("Snapshots require all mesh nodes; skipping because a node subset was used.")
        return
    valid = [int(i) for i in snapshot_indices if 0 <= int(i) < len(predicted)]
    if not valid:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    coords = data.coordinates
    faces = data.faces_zero_based
    vertices = coords[faces]
    fig = plt.figure(figsize=(3.2 * len(valid), 6.0))
    for col, index in enumerate(valid):
        pred = predicted[index]
        target = truth[index]
        common_min = float(min(pred.min(), target.min()))
        common_max = float(max(pred.max(), target.max()))
        if common_max <= common_min:
            common_max = common_min + 1e-6
        norm = plt.Normalize(0,1)
        cmap = plt.get_cmap("jet")
        for row, field, title in (
            (0, pred, f"{model_name} prediction (h={index})"),
            (1, target, f"Ground truth (h={index})"),
        ):
            ax = fig.add_subplot(2, len(valid), row * len(valid) + col + 1, projection="3d")
            node_colors = cmap(norm(field))
            face_colors = node_colors[faces].mean(axis=1)
            collection = Poly3DCollection(vertices, facecolors=face_colors, edgecolors="black", linewidths=0.05)
            ax.add_collection3d(collection)
            ax.set_xlim(coords[:, 0].min(), coords[:, 0].max())
            ax.set_ylim(coords[:, 1].min(), coords[:, 1].max())
            ax.set_zlim(coords[:, 2].min(), coords[:, 2].max())
            ax.set_title(title, fontsize=8)
            ax.view_init(elev=30, azim=45)
            ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def save_model_outputs(
    output_dir: Path,
    model_slug: str,
    model_name: str,
    dataset_name: str,
    full_forecast_node_time: Optional[np.ndarray],
    eval_prediction: np.ndarray,
    ground_truth: np.ndarray,
    global_time_indices: np.ndarray,
    metrics: pd.DataFrame,
    per_node: pd.DataFrame,
    timings: pd.DataFrame,
    node_indices: np.ndarray,
) -> None:
    model_dir = output_dir / model_slug
    model_dir.mkdir(parents=True, exist_ok=True)
    if full_forecast_node_time is not None:
        np.save(model_dir / "forecast_full_from_train_end_node_by_time.npy", full_forecast_node_time)
    np.save(model_dir / "forecast_eval_time_by_node.npy", eval_prediction)
    np.save(model_dir / "selected_node_indices.npy", node_indices)
    safe_to_csv(metrics, model_dir / "forecast_metrics.csv", index=False)
    safe_to_csv(metrics, model_dir / "forecast_metrics_per_time.csv", index=False)
    safe_to_csv(per_node, model_dir / "per_node_metrics.csv", index=False)
    if not timings.empty:
        safe_to_csv(timings, model_dir / "inference_block_timings.csv", index=False)

    mat_key = f"recon_array_{sanitize_name(model_name)}_{dataset_name}"
    savemat(
        model_dir / f"{mat_key}.mat",
        {
            # Backward-compatible reconstruction key: [nodes, forecast_time].
            mat_key: eval_prediction.T,
            "predicted_u": eval_prediction.T,
            "ground_truth_u": ground_truth.T,
            "absolute_error": np.abs(eval_prediction - ground_truth).T,
            "global_time_indices_zero_based": np.asarray(global_time_indices, dtype=np.int64).reshape(1, -1),
            "selected_node_indices_zero_based": node_indices.reshape(1, -1),
        },
    )
    with open(model_dir / f"{sanitize_name(model_name)}_test_recon_error_list_{dataset_name}.pkl", "wb") as file:
        pickle.dump(metrics["mse"].astype(float).tolist(), file)


# -----------------------------------------------------------------------------
# End-to-end run
# -----------------------------------------------------------------------------


def build_adapter(model_key: str, config: BenchmarkConfig, device: str, context_length: int) -> ForecastAdapter:
    if model_key == "chronos2":
        return Chronos2Adapter(
            device=device,
            dtype_name=config.chronos_dtype,
            context_length=context_length,
            outer_batch_size=config.outer_batch_size,
            inner_batch_size=config.chronos_inner_batch_size,
            cross_learning=config.chronos_cross_learning,
        )
    if model_key == "timesfm":
        return TimesFMAdapter(
            context_length=context_length,
            rollout_block_size=config.rollout_block_size,
            outer_batch_size=config.timesfm_batch_size,
        )
    raise ValueError(f"Unsupported model: {model_key}")


def run(args: argparse.Namespace) -> Dict[str, Any]:
    config = BenchmarkConfig(
        u_path=args.u_path,
        output_dir=args.output_dir,
        mesh_path=args.mesh_path,
        u_key=args.u_key,
        mesh_key=args.mesh_key,
        u_layout=args.u_layout,
        train_end=args.train_end,
        batch_index=args.batch_index,
        max_forecast_horizon=args.max_forecast_horizon,
        context_length=args.context_length,
        rollout_block_size=args.rollout_block_size,
        models=tuple(args.models),
        node_stride=args.node_stride,
        max_nodes=args.max_nodes,
        outer_batch_size=args.outer_batch_size,
        chronos_inner_batch_size=args.chronos_inner_batch_size,
        timesfm_batch_size=args.timesfm_batch_size,
        chronos_cross_learning=args.chronos_cross_learning,
        chronos_dtype=args.chronos_dtype,
        device=args.device,
        snapshot_indices=tuple(args.snapshot_indices),
        horizon_checkpoints=tuple(args.horizon_checkpoints),
        bootstrap_samples=args.bootstrap_samples,
        seed=args.seed,
        reference_prediction_path=args.reference_prediction_path,
        reference_model_name=args.reference_model_name,
        reference_mat_key=args.reference_mat_key,
    )
    if config.rollout_block_size > 1024:
        raise ValueError("Use rollout_block_size <= 1024 so both selected models use a supported native block.")
    if config.context_length <= 0:
        raise ValueError("context_length must be positive.")
    if config.outer_batch_size <= 0 or config.chronos_inner_batch_size <= 0 or config.timesfm_batch_size <= 0:
        raise ValueError("All batch sizes must be positive.")

    set_seed(config.seed)
    device = resolve_device(config.device)
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading cardiac data...")
    data = load_cardiac_dataset(
        config.u_path,
        config.u_key,
        config.u_layout,
        config.mesh_path,
        config.mesh_key,
    )
    selected_nodes = choose_nodes(data.num_nodes, config.node_stride, config.max_nodes)
    U_selected = data.U[selected_nodes]
    split = prepare_split(
        U_selected,
        train_end=config.train_end,
        batch_index=config.batch_index,
        max_forecast_horizon=config.max_forecast_horizon,
        context_length=config.context_length,
    )
    initial_context = np.asarray(split["initial_context"])
    truth = np.asarray(split["ground_truth_eval"])
    global_indices = np.asarray(split["global_time_indices"])
    eval_horizon = int(split["eval_horizon"])
    total_horizon = int(split["full_rollout_horizon"])
    effective_context = int(split["effective_context"])

    print(f"U shape [nodes,time]: {data.U.shape}")
    print(f"Selected nodes: {len(selected_nodes)} / {data.num_nodes}")
    print(f"Historical labels available only through global index {config.train_end - 1}")
    print(f"Rollout starts at {config.train_end}; evaluation starts at {split['eval_start']}")
    print(f"Full rollout horizon: {total_horizon}; evaluated horizon: {eval_horizon}")
    print(f"Common context length: {effective_context}; block size: {config.rollout_block_size}")
    print(f"Device request for Chronos-2: {device}")

    dataset_name = sanitize_name(Path(config.u_path).stem)
    all_metrics: List[pd.DataFrame] = []
    all_horizons: List[pd.DataFrame] = []
    summaries: List[Dict[str, Any]] = []
    predictions_for_plot: Dict[str, np.ndarray] = {}

    for model_key in config.models:
        print(f"\nLoading {model_key}...")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        adapter = build_adapter(model_key, config, device, effective_context)
        try:
            forecast_start = time.perf_counter()
            full_forecast_node_time, timing_rows = block_rollout(
                adapter,
                initial_context=initial_context,
                total_horizon=total_horizon,
                context_length=effective_context,
                block_size=config.rollout_block_size,
            )
            runtime = time.perf_counter() - forecast_start
            eval_node_time = full_forecast_node_time[
                :, config.batch_index : config.batch_index + eval_horizon
            ]
            eval_prediction = eval_node_time.T.astype(np.float64)
            metrics = evaluate_predictions(eval_prediction, truth, global_indices, adapter.name)
            summary, per_node = make_model_summary(
                model_name=adapter.name,
                model_id=adapter.model_id,
                predicted=eval_prediction,
                truth=truth,
                metrics=metrics,
                runtime_seconds=runtime,
                load_seconds=float(getattr(adapter, "load_seconds", math.nan)),
                context_length=effective_context,
                rollout_block_size=config.rollout_block_size,
                bootstrap_samples=config.bootstrap_samples,
                seed=config.seed,
            )
            if torch.cuda.is_available():
                summary["peak_cuda_memory_bytes"] = int(torch.cuda.max_memory_allocated())
            else:
                summary["peak_cuda_memory_bytes"] = 0
            summary["chronos_cross_learning"] = (
                config.chronos_cross_learning if model_key == "chronos2" else False
            )
            horizon_table = make_horizon_table(
                adapter.name,
                eval_prediction,
                truth,
                config.horizon_checkpoints,
            )
            timing_df = pd.DataFrame(timing_rows)
            model_slug = sanitize_name(adapter.name)
            save_model_outputs(
                output_dir,
                model_slug,
                adapter.name,
                dataset_name,
                full_forecast_node_time,
                eval_prediction,
                truth,
                global_indices,
                metrics,
                per_node.assign(global_node_index=selected_nodes),
                timing_df,
                selected_nodes,
            )
            save_snapshot_plot(
                data,
                eval_prediction,
                truth,
                config.snapshot_indices,
                output_dir / model_slug / "forecast_snapshots.png",
                adapter.name,
            )
            all_metrics.append(metrics)
            all_horizons.append(horizon_table)
            summaries.append(summary)
            predictions_for_plot[adapter.name] = eval_prediction
            print(
                f"{adapter.name}: global RMSE={summary['global_rmse']:.6e}, "
                f"relative L2={summary['global_relative_l2']:.6e}, "
                f"runtime={runtime:.1f}s"
            )
        finally:
            adapter.close()

    if config.reference_prediction_path:
        reference_prediction = load_reference_prediction(
            config.reference_prediction_path,
            config.reference_mat_key,
            total_num_nodes=data.num_nodes,
            selected_nodes=selected_nodes,
            full_rollout_horizon=total_horizon,
            batch_index=config.batch_index,
            eval_horizon=eval_horizon,
        )
        reference_name = config.reference_model_name
        metrics = evaluate_predictions(reference_prediction, truth, global_indices, reference_name)
        summary, per_node = make_model_summary(
            model_name=reference_name,
            model_id="user-supplied prediction",
            predicted=reference_prediction,
            truth=truth,
            metrics=metrics,
            runtime_seconds=math.nan,
            load_seconds=math.nan,
            context_length=effective_context,
            rollout_block_size=config.rollout_block_size,
            bootstrap_samples=config.bootstrap_samples,
            seed=config.seed,
        )
        summary["peak_cuda_memory_bytes"] = math.nan
        summary["chronos_cross_learning"] = False
        horizon_table = make_horizon_table(
            reference_name,
            reference_prediction,
            truth,
            config.horizon_checkpoints,
        )
        save_model_outputs(
            output_dir,
            sanitize_name(reference_name),
            reference_name,
            dataset_name,
            None,
            reference_prediction,
            truth,
            global_indices,
            metrics,
            per_node.assign(global_node_index=selected_nodes),
            pd.DataFrame(),
            selected_nodes,
        )
        save_snapshot_plot(
            data,
            reference_prediction,
            truth,
            config.snapshot_indices,
            output_dir / sanitize_name(reference_name) / "forecast_snapshots.png",
            reference_name,
        )
        all_metrics.append(metrics)
        all_horizons.append(horizon_table)
        summaries.append(summary)
        predictions_for_plot[reference_name] = reference_prediction

    metrics_df = pd.concat(all_metrics, ignore_index=True)
    horizon_df = pd.concat(all_horizons, ignore_index=True)
    summary_df = pd.DataFrame(summaries)
    interval_df = summarize_forecast_intervals(metrics_df)
    safe_to_csv(metrics_df, output_dir / "all_models_forecast_metrics.csv", index=False)
    safe_to_csv(horizon_df, output_dir / "horizon_comparison.csv", index=False)
    safe_to_csv(summary_df, output_dir / "benchmark_summary.csv", index=False)
    safe_to_csv(interval_df, output_dir / "forecast_interval_summary.csv", index=False)
    save_forecast_metric_plots(metrics_df, output_dir)
    save_horizon_comparison(horizon_df, output_dir / "cumulative_rmse_comparison.png")
    np.save(output_dir / "ground_truth_eval_time_by_node.npy", truth)
    np.save(output_dir / "evaluation_global_time_indices.npy", global_indices)
    np.save(output_dir / "selected_node_indices.npy", selected_nodes)

    markdown_columns = [
        "model",
        "global_rmse",
        "global_mae",
        "global_relative_error",
        "global_relative_l2",
        "mean_spatial_pearson",
        "forecast_runtime_seconds",
    ]
    with open(output_dir / "benchmark_table.md", "w", encoding="utf-8") as file:
        try:
            file.write(summary_df[markdown_columns].to_markdown(index=False))
        except ImportError:
            file.write(summary_df[markdown_columns].to_csv(index=False))
        file.write("\n")

    manifest = {
        "protocol": {
            "history_global_indices": [0, config.train_end - 1],
            "rollout_global_start": config.train_end,
            "evaluation_global_indices": [int(global_indices[0]), int(global_indices[-1])],
            "batch_index_predictions_discarded_before_evaluation": config.batch_index,
            "ground_truth_used_during_rollout": False,
            "nodewise_univariate_application": True,
            "mesh_used_by_foundation_models": False,
            "pde_used_by_foundation_models": False,
        },
        "data_shape_nodes_by_time": list(data.U.shape),
        "selected_nodes": int(len(selected_nodes)),
        "uses_all_nodes": bool(len(selected_nodes) == data.num_nodes),
        "config": asdict(config),
        "summary": summaries,
        "forecast_interval_summary_path": str(output_dir / "forecast_interval_summary.csv"),
        "software": {
            "python": os.sys.version,
            "torch": torch.__version__,
        },
    }
    with open(output_dir / "run_manifest.json", "w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2, ensure_ascii=False)

    print("\nBenchmark complete")
    print(summary_df[markdown_columns].to_string(index=False))
    print(f"Outputs saved to: {output_dir.resolve()}")
    return manifest


def run_three_dataset_benchmark(
    data_dir: str | Path = str(PROJECT_ROOT / "data"),
    mesh_path: Optional[str | Path] = None,
    output_root: str | Path = str(PROJECT_ROOT / "runs" / "foundation_model_three_dataset_benchmark"),
    overrides: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run the requested zero-shot benchmark on all three cardiac datasets.

    Fixed split rules:
      * U_3d_unhealthy_0328.mat: 
      * U_3d_1981.mat:          
      * U_3d_health.mat:         
      * batch_index=0 for every dataset
      * exactly 300 evaluation frames for every dataset

    ``overrides`` may change model/inference settings (context length, node subset,
    batch sizes, selected foundation models, etc.). Split-defining fields are
    re-applied after overrides so the three datasets remain directly comparable.
    """
    data_dir = Path(data_dir)
    output_root = Path(output_root)
    mesh_path = Path(mesh_path) if mesh_path is not None else data_dir / "Ven.mat"
    overrides = dict(overrides or {})

    all_manifests: Dict[str, Any] = {}
    combined_summary_rows: List[Dict[str, Any]] = []
    combined_interval_frames: List[pd.DataFrame] = []

    for dataset_label, filename, clinical_group, train_end in THREE_DATASET_SPECS:
        print("\n" + "=" * 92)
        print(
            f"Dataset: {dataset_label} | group={clinical_group} | "
            f"history=[0,{train_end}) | forecast=[{train_end},{train_end + THREE_DATASET_FORECAST_HORIZON})"
        )
        print("=" * 92)

        parser = build_arg_parser()
        args = parser.parse_args(["--u_path", str(data_dir / filename)])
        for key, value in overrides.items():
            if not hasattr(args, key):
                raise KeyError(f"Unknown override {key!r}.")
            setattr(args, key, value)

        # Enforce the requested dataset-specific split after optional overrides.
        args.u_path = str(data_dir / filename)
        args.mesh_path = str(mesh_path)
        args.output_dir = str(output_root / dataset_label)
        args.train_end = int(train_end)
        args.batch_index = 0
        args.max_forecast_horizon = THREE_DATASET_FORECAST_HORIZON
        # A single reference prediction path generally cannot apply to all datasets.
        args.reference_prediction_path = None

        manifest = run(args)
        all_manifests[dataset_label] = manifest

        eval_start = train_end
        eval_end_inclusive = train_end + THREE_DATASET_FORECAST_HORIZON - 1
        for model_summary in manifest.get("summary", []):
            row = {
                "dataset": dataset_label,
                "clinical_group": clinical_group,
                "source_file": filename,
                "train_start": 0,
                "train_end_exclusive": train_end,
                "batch_index": 0,
                "forecast_start": eval_start,
                "forecast_end_inclusive": eval_end_inclusive,
                "forecast_horizon": THREE_DATASET_FORECAST_HORIZON,
            }
            row.update(model_summary)
            combined_summary_rows.append(row)

        interval_path = output_root / dataset_label / "forecast_interval_summary.csv"
        if interval_path.exists():
            interval_frame = pd.read_csv(interval_path)
            interval_frame.insert(0, "clinical_group", clinical_group)
            interval_frame.insert(0, "dataset", dataset_label)
            combined_interval_frames.append(interval_frame)

    output_root.mkdir(parents=True, exist_ok=True)
    combined_summary = pd.DataFrame(combined_summary_rows)
    safe_to_csv(
        combined_summary,
        output_root / "benchmark_summary_all_datasets.csv",
        index=False,
    )

    if combined_interval_frames:
        combined_intervals = pd.concat(combined_interval_frames, ignore_index=True)
        safe_to_csv(
            combined_intervals,
            output_root / "benchmark_interval_summary_all_datasets.csv",
            index=False,
        )

    suite_manifest = {
        "protocol": {
            "datasets": [
                {
                    "label": label,
                    "file": filename,
                    "clinical_group": group,
                    "history_global_indices": [0, train_end - 1],
                    "evaluation_global_indices": [
                        train_end,
                        train_end + THREE_DATASET_FORECAST_HORIZON - 1,
                    ],
                    "batch_index": 0,
                    "forecast_horizon": THREE_DATASET_FORECAST_HORIZON,
                }
                for label, filename, group, train_end in THREE_DATASET_SPECS
            ],
            "ground_truth_used_during_rollout": False,
        },
        "dataset_manifests": all_manifests,
    }
    with open(output_root / "benchmark_manifest_all_datasets.json", "w", encoding="utf-8") as file:
        json.dump(suite_manifest, file, indent=2, ensure_ascii=False)

    print("\n" + "=" * 92)
    print("All three foundation-model datasets completed.")
    if not combined_summary.empty:
        display_columns = [
            c for c in (
                "dataset", "clinical_group", "model", "train_end_exclusive",
                "forecast_start", "forecast_end_inclusive", "global_rmse",
                "global_mae", "global_relative_error", "global_relative_l2", "mean_spatial_pearson",
            ) if c in combined_summary.columns
        ]
        print(combined_summary[display_columns].to_string(index=False))
    print(f"Combined outputs saved to: {output_root.resolve()}")
    return suite_manifest


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Chronos-2 and TimesFM-2.5 benchmark for cardiac field forecasting."
    )
    parser.add_argument("--u_path", default=str(PROJECT_ROOT / "data" / "U_3d_unhealthy_0328.mat"), help="MAT file containing U.")
    parser.add_argument("--output_dir", default=str(PROJECT_ROOT / "runs" / "foundation_model_benchmark"))
    parser.add_argument("--mesh_path", default=None, help="Optional Ven.mat for 3-D snapshot plots.")
    parser.add_argument(
        "--run_all_three",
        action="store_true",
        help="Run U_3d_unhealthy_0328, U_3d_1981, and U_3d_health with the fixed 300-step protocol.",
    )
    parser.add_argument("--data_dir", default=str(PROJECT_ROOT / "data"))
    parser.add_argument("--output_root", default=str(PROJECT_ROOT / "runs" / "foundation_model_three_dataset_benchmark"))
    parser.add_argument("--u_key", default="U")
    parser.add_argument("--mesh_key", default="Ven")
    parser.add_argument("--u_layout", choices=["nodes_time", "time_nodes"], default="nodes_time")

    parser.add_argument("--train_end", type=int, default=1200)
    parser.add_argument("--batch_index", type=int, default=0)
    parser.add_argument(
        "--max_forecast_horizon",
        type=int,
        default=0,
        help="0 evaluates every available frame after train_end+batch_index.",
    )
    parser.add_argument(
        "--context_length",
        type=int,
        default=1400,
        help="Common historical context given to both models; capped by train_end. Default 1400 uses all available history in the three-dataset protocol.",
    )
    parser.add_argument(
        "--rollout_block_size",
        type=int,
        default=1024,
        help="Common direct-forecast block, maximum 1024 for these checkpoints.",
    )
    parser.add_argument("--models", type=parse_models, default=("chronos2", "timesfm"))

    parser.add_argument("--node_stride", type=int, default=1)
    parser.add_argument("--max_nodes", type=int, default=0, help="0 uses all selected nodes.")
    parser.add_argument("--outer_batch_size", type=int, default=64)
    parser.add_argument("--chronos_inner_batch_size", type=int, default=64)
    parser.add_argument("--timesfm_batch_size", type=int, default=64)
    parser.add_argument(
        "--chronos_cross_learning",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Disabled by default for nodewise fairness; enable only as a sensitivity analysis.",
    )
    parser.add_argument(
        "--chronos_dtype",
        choices=["float32", "bfloat16", "float16"],
        default="float32",
    )
    parser.add_argument("--device", default="auto", help="Chronos-2 device: auto, cpu, cuda, cuda:N")

    parser.add_argument(
        "--snapshot_indices",
        type=parse_csv_ints,
        default=(0, 49, 99, 149, 199, 249, 299),
    )
    parser.add_argument(
        "--horizon_checkpoints",
        type=parse_csv_ints,
        default=(1, 50, 100, 150, 200, 250, 300),
    )
    parser.add_argument("--bootstrap_samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=123456)

    parser.add_argument(
        "--reference_prediction_path",
        default=None,
        help="Optional proposed-model prediction (.npy or .mat) to add to the same tables.",
    )
    parser.add_argument("--reference_model_name", default="Proposed")
    parser.add_argument("--reference_mat_key", default=None)
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    if args.run_all_three:
        override_keys = [
            "u_key", "mesh_key", "u_layout", "context_length", "rollout_block_size",
            "models", "node_stride", "max_nodes", "outer_batch_size",
            "chronos_inner_batch_size", "timesfm_batch_size", "chronos_cross_learning",
            "chronos_dtype", "device", "snapshot_indices", "horizon_checkpoints",
            "bootstrap_samples", "seed", "reference_model_name", "reference_mat_key",
        ]
        overrides = {key: getattr(args, key) for key in override_keys}
        run_three_dataset_benchmark(
            data_dir=args.data_dir,
            mesh_path=args.mesh_path if args.mesh_path else None,
            output_root=args.output_root,
            overrides=overrides,
        )
    else:
        run(args)


if __name__ == "__main__":
    main()
