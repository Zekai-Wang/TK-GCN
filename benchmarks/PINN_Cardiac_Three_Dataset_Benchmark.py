#!/usr/bin/env python3
"""
End-to-end PyTorch PINN benchmark for cardiac field forecasting.

This version adds a reproducible three-dataset benchmark for:
    1) U_3d_unhealthy_0328.mat  
    2) U_3d_1981.mat            
    3) U_3d_health.mat         
All datasets forecast exactly the next 300 frames immediately after training.

Data convention follows the supplied TK-GCN / Transformer / GraphWaveNet notebooks:
    U:            [num_nodes, num_time_steps]
    coordinates:  [num_nodes, 3], loaded from Ven.mat via cor, face = Ven[0][0]

The PINN is a continuous neural field
    (x, y, z, t) -> (u, v)
where u is the observed cardiac potential and v is the latent recovery variable.

IMPORTANT DIFFERENCE FROM THE ORIGINAL UPLOADED PINN
----------------------------------------------------
The original TensorFlow solver used a precomputed discrete matrix Delta:
    Delta @ u
This implementation does NOT load or use Mesh_Edge_Laplacian.mat. Instead it
uses PyTorch automatic differentiation to calculate the Cartesian Laplacian:
    laplacian_u = u_xx + u_yy + u_zz

The residuals retain the signs and Aliev-Panfilov-style reaction terms used in
PINN_cardiac_DataFusion_Solver.py:
    f_u = u_t - c*u*(u-a)*(1-u) + u*v - D*(u_xx+u_yy+u_zz)
    f_v = v_t - (e0 + mu1*v/(u+mu2))*(-v-c*u*(u-a-1))

Forecasting is direct neural-field extrapolation, not autoregressive rollout.

STABLE TRAINING STRATEGY
------------------------
1. Data-only pretraining.
2. Low-learning-rate physics fine-tuning.
3. Optional gradient-ratio calibration of the physics coefficient.
4. Physics is applied only every N optimizer steps by default.
5. f_u and f_v can be normalized and weighted separately.

The script saves per-time-step MSE in a pickle file and predictions in a MATLAB
file in formats compatible with the supplied benchmark notebooks.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import random
import re
import time
import warnings
from datetime import datetime
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.io import loadmat, savemat


PROJECT_ROOT = Path(__file__).resolve().parents[1]


# -----------------------------------------------------------------------------
# Configuration and data containers
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class PhysicsParameters:
    """Aliev-Panfilov-style parameters used by the uploaded PINN residual."""

    a: float = 0.1
    c: float = 8.0
    e0: float = 0.01
    D: float = 0.1
    mu1: float = 0.2
    mu2: float = 0.3
    denominator_epsilon: float = 1e-6


@dataclass(frozen=True)
class RunConfiguration:
    u_path: str
    mesh_path: str
    output_dir: str
    resume_data_checkpoint: Optional[str] = None
    u_key: str = "U"
    mesh_key: str = "Ven"
    train_end: int = 1200
    # Number of frames skipped after the training region before evaluation begins.
    batch_index: int = 0
    validation_length: int = 300
    input_len: int = 8
    dt: float = 1.0

    # Stage 1: data-only pretraining.
    base_iterations: int = 20_000
    learning_rate: float = 1e-3

    # Stage 2: data-dominant physics fine-tuning.
    physics_iterations: int = 5_000
    physics_learning_rate: float = 1e-4
    physics_update_every: int = 10

    # Optional context assimilation after the two base stages.
    context_iterations: int = 2_000
    context_learning_rate: float = 1e-4
    context_use_physics: bool = False

    hidden_layers: int = 5
    hidden_width: int = 10
    data_batch_size: int = 4096
    physics_batch_size: int = 2048
    future_physics_fraction: float = 0.0

    lambda_data: float = 1.0
    lambda_physics: float = 1e-8
    adaptive_loss_weight: bool = False

    # Gradient-ratio calibration.  The target means that the weighted physics
    # gradient should initially be roughly 1% of the data gradient.
    auto_balance_physics: bool = True
    physics_target_grad_ratio: float = 0.01
    physics_balance_every: int = 100
    lambda_physics_min: float = 1e-12
    lambda_physics_max: float = 1e-8
    physics_lambda_smoothing: float = 0.9

    # Normalize f_u and f_v using their values at the start of physics fine-tuning.
    normalize_physics_residuals: bool = True
    physics_fu_weight: float = 1.0
    physics_fv_weight: float = 0.1

    # Fixed monitor-batch guard: reduce the physics coefficient if data fit worsens.
    data_guard_tolerance: float = 0.05
    data_guard_decay: float = 0.1

    condition_on_context: bool = False
    context_fraction: float = 0.75
    gradient_clip_norm: float = 1.0
    log_every: int = 100
    predict_time_batch: int = 8
    seed: int = 123456
    dtype: str = "float32"
    device: str = "auto"
    time_bound_mode: str = "full"
    snapshot_indices: Tuple[int, ...] = (0, 49, 99, 149, 199, 249, 299)

@dataclass
class CardiacData:
    U: np.ndarray  # [N, T]
    coordinates: np.ndarray  # [N, 3]
    faces_zero_based: Optional[np.ndarray]

    @property
    def num_nodes(self) -> int:
        return int(self.U.shape[0])

    @property
    def num_times(self) -> int:
        return int(self.U.shape[1])


# -----------------------------------------------------------------------------
# Reproducibility and device helpers
# -----------------------------------------------------------------------------


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Deterministic algorithms can be much slower and some second-order ops may
    # not have deterministic kernels. Keep cuDNN deterministic where possible.
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def resolve_device(requested: str) -> torch.device:
    requested = requested.lower()
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False.")
    if device.type == "mps" and not (
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    ):
        raise RuntimeError("MPS was requested but is not available.")
    return device


def resolve_dtype(name: str) -> torch.dtype:
    if name == "float32":
        return torch.float32
    if name == "float64":
        return torch.float64
    raise ValueError("dtype must be 'float32' or 'float64'.")


# -----------------------------------------------------------------------------
# MATLAB data loading
# -----------------------------------------------------------------------------


def _extract_mesh(mat_dict: Dict[str, Any], key: str) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    if key not in mat_dict:
        available = sorted(k for k in mat_dict if not k.startswith("__"))
        raise KeyError(f"Mesh key {key!r} not found. Available keys: {available}")

    raw = mat_dict[key]

    # Exact structure used in the supplied notebooks:
    #     Ven = loadmat(...)["Ven"]
    #     cor, face = Ven[0][0]
    try:
        pair = raw[0][0]
        coordinates = np.asarray(pair[0], dtype=np.float64)
        faces = np.asarray(pair[1], dtype=np.int64)
        if coordinates.ndim == 2 and coordinates.shape[1] == 3:
            return coordinates, faces
    except Exception:
        pass

    # Fallback for a MATLAB struct loaded as a NumPy structured array.
    squeezed = np.asarray(raw).squeeze()
    dtype = getattr(squeezed, "dtype", None)
    if dtype is not None and dtype.names:
        names = dtype.names
        coord_name = next(
            (
                n
                for n in names
                if n.lower() in {"cor", "coord", "coords", "coordinates", "vertices"}
            ),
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
            faces: Optional[np.ndarray] = None
            if face_name is not None:
                face_value = squeezed[face_name]
                while isinstance(face_value, np.ndarray) and face_value.size == 1:
                    face_value = face_value.item()
                faces = np.asarray(face_value, dtype=np.int64)
            if coordinates.ndim == 2 and coordinates.shape[1] == 3:
                return coordinates, faces

    raise ValueError(
        f"Could not parse mesh key {key!r}. Expected a structure equivalent to "
        "`cor, face = Ven[0][0]`."
    )


def load_cardiac_data(
    u_path: Union[str, Path],
    mesh_path: Union[str, Path],
    u_key: str = "U",
    mesh_key: str = "Ven",
) -> CardiacData:
    """Load only U and mesh coordinates; no Delta/Laplacian file is used."""

    u_path = Path(u_path)
    mesh_path = Path(mesh_path)
    for path in (u_path, mesh_path):
        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path}")

    u_mat = loadmat(u_path)
    if u_key not in u_mat:
        available = sorted(k for k in u_mat if not k.startswith("__"))
        raise KeyError(f"U key {u_key!r} not found in {u_path}. Available keys: {available}")
    U = np.asarray(u_mat[u_key], dtype=np.float64)
    if U.ndim != 2:
        raise ValueError(f"U must have rank 2; received shape {U.shape}.")

    coordinates, faces = _extract_mesh(loadmat(mesh_path), mesh_key)
    if coordinates.ndim != 2 or coordinates.shape[1] != 3:
        raise ValueError(f"Coordinates must have shape [N,3]; received {coordinates.shape}.")

    # Supplied notebooks use U=[nodes,time]. Transpose only when the mesh makes
    # the intended orientation unambiguous.
    if U.shape[0] != coordinates.shape[0] and U.shape[1] == coordinates.shape[0]:
        warnings.warn(
            f"Transposing U from {U.shape} to {(U.shape[1], U.shape[0])} to match mesh nodes.",
            RuntimeWarning,
        )
        U = U.T
    if U.shape[0] != coordinates.shape[0]:
        raise ValueError(
            f"Node mismatch: U has {U.shape[0]} rows but the mesh has "
            f"{coordinates.shape[0]} vertices."
        )

    if not np.all(np.isfinite(U)):
        raise ValueError("U contains NaN or infinity.")
    if not np.all(np.isfinite(coordinates)):
        raise ValueError("Coordinates contain NaN or infinity.")

    faces_zero_based: Optional[np.ndarray]
    if faces is None or faces.size == 0:
        faces_zero_based = None
    else:
        faces = np.asarray(faces, dtype=np.int64)
        faces_zero_based = faces - 1 if np.min(faces) >= 1 else faces
        if np.min(faces_zero_based) < 0 or np.max(faces_zero_based) >= coordinates.shape[0]:
            warnings.warn("Face indices fall outside the vertex range; snapshot plots are disabled.")
            faces_zero_based = None

    return CardiacData(
        U=np.ascontiguousarray(U),
        coordinates=np.ascontiguousarray(coordinates),
        faces_zero_based=faces_zero_based,
    )


# -----------------------------------------------------------------------------
# PINN model
# -----------------------------------------------------------------------------


class OriginalPINN(nn.Module):
    """PyTorch translation of the uploaded fully connected PINN architecture."""

    def __init__(
        self,
        lb: np.ndarray,
        ub: np.ndarray,
        dtype: torch.dtype,
        adaptive_loss_weight: bool = True,
        output_dim: int = 2,
        num_hidden_layers: int = 5,
        num_neurons_per_layer: int = 10,
    ) -> None:
        super().__init__()
        if num_hidden_layers < 1:
            raise ValueError("num_hidden_layers must be at least 1.")
        if num_neurons_per_layer < 1:
            raise ValueError("num_neurons_per_layer must be positive.")

        lb_tensor = torch.as_tensor(lb, dtype=dtype).reshape(1, 4)
        ub_tensor = torch.as_tensor(ub, dtype=dtype).reshape(1, 4)
        if torch.any(ub_tensor <= lb_tensor):
            raise ValueError(f"Every upper bound must exceed lower bound. lb={lb}, ub={ub}")
        self.register_buffer("lb", lb_tensor)
        self.register_buffer("ub", ub_tensor)

        self.act_par = nn.Parameter(torch.tensor(0.1, dtype=dtype))
        self.hidden = nn.ModuleList()
        in_features = 4
        for _ in range(num_hidden_layers):
            layer = nn.Linear(in_features, num_neurons_per_layer, dtype=dtype)
            nn.init.uniform_(layer.weight, a=-0.5, b=0.5)
            nn.init.zeros_(layer.bias)
            self.hidden.append(layer)
            in_features = num_neurons_per_layer

        self.out = nn.Linear(in_features, output_dim, dtype=dtype)
        nn.init.uniform_(self.out.weight, a=-0.5, b=0.5)
        nn.init.zeros_(self.out.bias)

        # Use unconstrained raw values and softplus to keep sigma positive.
        inverse_softplus_one = math.log(math.expm1(1.0))
        self.raw_sigma_data = nn.Parameter(
            torch.tensor(inverse_softplus_one, dtype=dtype),
            requires_grad=adaptive_loss_weight,
        )
        self.raw_sigma_physics = nn.Parameter(
            torch.tensor(inverse_softplus_one, dtype=dtype),
            requires_grad=adaptive_loss_weight,
        )
        self.adaptive_loss_weight = bool(adaptive_loss_weight)

    @property
    def sigma_data(self) -> torch.Tensor:
        return torch.nn.functional.softplus(self.raw_sigma_data) + 1e-6

    @property
    def sigma_physics(self) -> torch.Tensor:
        return torch.nn.functional.softplus(self.raw_sigma_physics) + 1e-6

    def self_activation(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(5.0 * self.act_par * x)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        # X contains raw physical coordinates/time. Because derivatives are taken
        # with respect to raw X outside this function, autograd automatically
        # applies the chain rule through this normalization.
        Z = 2.0 * (X - self.lb) / (self.ub - self.lb) - 1.0
        for layer in self.hidden:
            Z = self.self_activation(layer(Z))
        return self.out(Z)


# -----------------------------------------------------------------------------
# Automatic differentiation and physics residuals
# -----------------------------------------------------------------------------


def autograd_derivative(outputs: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
    """Return d(outputs)/d(inputs) while retaining a graph for higher derivatives."""

    derivative = torch.autograd.grad(
        outputs=outputs,
        inputs=inputs,
        grad_outputs=torch.ones_like(outputs),
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
        allow_unused=False,
    )[0]
    return derivative


class CardiacPINNTrainer:
    def __init__(
        self,
        model: OriginalPINN,
        data: CardiacData,
        train_end: int,
        dt: float,
        physics: PhysicsParameters,
        lambda_data: float,
        lambda_physics: float,
        data_batch_size: int,
        physics_batch_size: int,
        future_physics_fraction: float,
        gradient_clip_norm: float,
        device: torch.device,
        dtype: torch.dtype,
        seed: int,
        normalize_physics_residuals: bool = True,
        physics_fu_weight: float = 1.0,
        physics_fv_weight: float = 0.1,
    ) -> None:
        self.model = model
        self.data = data
        self.train_end = int(train_end)
        self.dt = float(dt)
        self.physics = physics
        self.lambda_data = float(lambda_data)
        self.current_lambda_physics = float(lambda_physics)
        self.data_batch_size = int(data_batch_size)
        self.physics_batch_size = int(physics_batch_size)
        self.future_physics_fraction = float(future_physics_fraction)
        self.gradient_clip_norm = float(gradient_clip_norm)
        self.device = device
        self.dtype = dtype
        self.rng = np.random.default_rng(seed)
        self.normalize_physics_residuals = bool(normalize_physics_residuals)
        self.physics_fu_weight = float(physics_fu_weight)
        self.physics_fv_weight = float(physics_fv_weight)

        if not 1 <= self.train_end < data.num_times:
            raise ValueError(
                f"train_end must be in [1,T-1]. Received {self.train_end}, T={data.num_times}."
            )
        if self.dt <= 0:
            raise ValueError("dt must be positive.")
        if self.data_batch_size <= 0 or self.physics_batch_size <= 0:
            raise ValueError("data_batch_size and physics_batch_size must be positive.")
        if not 0.0 <= self.future_physics_fraction <= 1.0:
            raise ValueError("future_physics_fraction must be in [0,1].")
        if self.physics_fu_weight < 0 or self.physics_fv_weight < 0:
            raise ValueError("physics_fu_weight and physics_fv_weight must be non-negative.")

        self.U_np = np.asarray(data.U, dtype=np.float64)
        self.coordinates_np = np.asarray(data.coordinates, dtype=np.float64)
        self.base_time_indices = np.arange(self.train_end, dtype=np.int64)
        self.context_time_indices = np.empty((0,), dtype=np.int64)
        self.context_fraction = 0.0
        self.fu_scale: Optional[torch.Tensor] = None
        self.fv_scale: Optional[torch.Tensor] = None

    def set_context(self, context_indices: Sequence[int], context_fraction: float) -> None:
        indices = np.asarray(context_indices, dtype=np.int64)
        if indices.size == 0:
            self.context_time_indices = np.empty((0,), dtype=np.int64)
            self.context_fraction = 0.0
            return
        if np.min(indices) < 0 or np.max(indices) >= self.data.num_times:
            raise ValueError("Context indices are outside the available time range.")
        if not 0.0 <= context_fraction <= 1.0:
            raise ValueError("context_fraction must be in [0,1].")
        self.context_time_indices = indices
        self.context_fraction = float(context_fraction)

    def reset_physics_scales(self) -> None:
        """Re-estimate residual scales at the next physics evaluation."""
        self.fu_scale = None
        self.fv_scale = None

    def _sample_supervised_times(self, count: int) -> np.ndarray:
        if self.context_time_indices.size == 0 or self.context_fraction <= 0.0:
            return self.rng.choice(self.base_time_indices, size=count, replace=True)

        choose_context = self.rng.random(count) < self.context_fraction
        result = np.empty(count, dtype=np.int64)
        n_context = int(np.sum(choose_context))
        if n_context > 0:
            result[choose_context] = self.rng.choice(
                self.context_time_indices, size=n_context, replace=True
            )
        n_base = count - n_context
        if n_base > 0:
            result[~choose_context] = self.rng.choice(
                self.base_time_indices, size=n_base, replace=True
            )
        return result

    def sample_data_batch(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sample independent supervised node-time pairs from available U labels."""

        node_indices = self.rng.integers(0, self.data.num_nodes, size=self.data_batch_size)
        time_indices = self._sample_supervised_times(self.data_batch_size)
        coords = self.coordinates_np[node_indices]
        times = (time_indices.astype(np.float64) * self.dt).reshape(-1, 1)
        X = np.concatenate([coords, times], axis=1)
        y = self.U_np[node_indices, time_indices].reshape(-1, 1)
        return (
            torch.as_tensor(X, dtype=self.dtype, device=self.device),
            torch.as_tensor(y, dtype=self.dtype, device=self.device),
        )

    def _sample_physics_time_values(self, count: int) -> np.ndarray:
        n_future = int(round(count * self.future_physics_fraction))
        n_future = min(max(n_future, 0), count)
        n_train = count - n_future

        train_max = (self.train_end - 1) * self.dt
        future_min = self.train_end * self.dt
        future_max = (self.data.num_times - 1) * self.dt

        chunks: List[np.ndarray] = []
        if n_train > 0:
            if train_max <= 0:
                chunks.append(np.zeros(n_train, dtype=np.float64))
            else:
                chunks.append(self.rng.uniform(0.0, train_max, size=n_train))
        if n_future > 0:
            if future_max <= future_min:
                chunks.append(np.full(n_future, future_min, dtype=np.float64))
            else:
                chunks.append(self.rng.uniform(future_min, future_max, size=n_future))
        values = np.concatenate(chunks).astype(np.float64)
        self.rng.shuffle(values)
        return values

    def sample_physics_batch(self) -> torch.Tensor:
        """Sample mesh coordinates and continuous times for PDE collocation."""

        node_indices = self.rng.integers(
            0, self.data.num_nodes, size=self.physics_batch_size
        )
        coords = self.coordinates_np[node_indices]
        times = self._sample_physics_time_values(self.physics_batch_size).reshape(-1, 1)
        X = np.concatenate([coords, times], axis=1)
        return torch.as_tensor(
            X, dtype=self.dtype, device=self.device
        ).requires_grad_(True)

    def physics_residual(
        self, X_phys: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """Compute PDE residuals using Cartesian second spatial derivatives."""

        if not X_phys.requires_grad:
            X_phys = X_phys.requires_grad_(True)

        pred = self.model(X_phys)
        u = pred[:, 0:1]
        v = pred[:, 1:2]

        grad_u = autograd_derivative(u, X_phys)
        grad_v = autograd_derivative(v, X_phys)
        u_x, u_y, u_z, u_t = (
            grad_u[:, 0:1],
            grad_u[:, 1:2],
            grad_u[:, 2:3],
            grad_u[:, 3:4],
        )
        v_t = grad_v[:, 3:4]

        u_xx = autograd_derivative(u_x, X_phys)[:, 0:1]
        u_yy = autograd_derivative(u_y, X_phys)[:, 1:2]
        u_zz = autograd_derivative(u_z, X_phys)[:, 2:3]
        laplacian_u = u_xx + u_yy + u_zz

        p = self.physics
        denominator = u + p.mu2
        eps = torch.as_tensor(p.denominator_epsilon, dtype=self.dtype, device=self.device)
        denominator = torch.where(
            denominator.abs() < eps,
            torch.where(denominator >= 0, eps, -eps),
            denominator,
        )

        f_u = (
            u_t
            - p.c * u * (u - p.a) * (1.0 - u)
            + u * v
            - p.D * laplacian_u
        )
        f_v = v_t - (p.e0 + p.mu1 * v / denominator) * (
            -v - p.c * u * (u - p.a - 1.0)
        )

        derivative_terms = {
            "u_t": u_t,
            "v_t": v_t,
            "u_xx": u_xx,
            "u_yy": u_yy,
            "u_zz": u_zz,
            "laplacian_u": laplacian_u,
        }
        return f_u, f_v, derivative_terms

    def compute_data_loss(
        self, X_data: torch.Tensor, y_data: torch.Tensor
    ) -> torch.Tensor:
        data_pred = self.model(X_data)[:, 0:1]
        return torch.mean((data_pred - y_data) ** 2)

    def compute_physics_terms(self, X_phys: torch.Tensor) -> Dict[str, torch.Tensor]:
        f_u, f_v, derivative_terms = self.physics_residual(X_phys)
        loss_fu = torch.mean(f_u**2)
        loss_fv = torch.mean(f_v**2)
        raw_physics = loss_fu + loss_fv

        eps = torch.as_tensor(1e-12, dtype=self.dtype, device=self.device)
        if self.normalize_physics_residuals:
            if self.fu_scale is None:
                self.fu_scale = loss_fu.detach().clamp_min(eps)
            if self.fv_scale is None:
                self.fv_scale = loss_fv.detach().clamp_min(eps)
            normalized_physics = (
                self.physics_fu_weight * loss_fu / self.fu_scale
                + self.physics_fv_weight * loss_fv / self.fv_scale
            )
        else:
            normalized_physics = (
                self.physics_fu_weight * loss_fu
                + self.physics_fv_weight * loss_fv
            )

        return {
            "physics_raw": raw_physics,
            "physics_normalized": normalized_physics,
            "f_u": loss_fu,
            "f_v": loss_fv,
            "mean_abs_laplacian": derivative_terms["laplacian_u"].abs().mean(),
        }

    @staticmethod
    def _gradient_norm(
        loss: torch.Tensor, parameters: Sequence[torch.nn.Parameter]
    ) -> torch.Tensor:
        grads = torch.autograd.grad(
            loss,
            parameters,
            retain_graph=True,
            create_graph=False,
            allow_unused=True,
        )
        total = torch.zeros((), dtype=loss.dtype, device=loss.device)
        for grad in grads:
            if grad is not None:
                total = total + grad.detach().pow(2).sum()
        return torch.sqrt(total)

    def fit(
        self,
        iterations: int,
        learning_rate: float,
        log_every: int,
        stage_name: str,
        use_physics: bool = False,
        physics_update_every: int = 1,
        auto_balance_physics: bool = False,
        physics_target_grad_ratio: float = 0.01,
        physics_balance_every: int = 100,
        lambda_physics_min: float = 1e-12,
        lambda_physics_max: float = 1e-8,
        physics_lambda_smoothing: float = 0.9,
        data_guard_tolerance: float = 0.05,
        data_guard_decay: float = 0.1,
    ) -> pd.DataFrame:
        """Train one stage.

        Data-only stages do not evaluate the PDE at all.  During a physics stage,
        PDE gradients are applied only every ``physics_update_every`` iterations.
        When auto balancing is enabled, lambda_physics is calibrated so that the
        weighted physics gradient is approximately a requested fraction of the
        data gradient.
        """
        if iterations <= 0:
            return pd.DataFrame()
        if physics_update_every <= 0 or physics_balance_every <= 0:
            raise ValueError("physics_update_every and physics_balance_every must be positive.")
        if not 0.0 <= physics_lambda_smoothing < 1.0:
            raise ValueError("physics_lambda_smoothing must be in [0,1).")
        if lambda_physics_min < 0 or lambda_physics_max < lambda_physics_min:
            raise ValueError("Invalid lambda_physics bounds.")
        if auto_balance_physics and self.model.adaptive_loss_weight:
            raise ValueError(
                "Do not combine auto_balance_physics with adaptive_loss_weight. "
                "Use --no-adaptive_loss_weight for stable staged training."
            )

        trainable_parameters = [p for p in self.model.parameters() if p.requires_grad]
        optimizer = torch.optim.Adam(trainable_parameters, lr=learning_rate)
        lambda_ceiling = float(lambda_physics_max)
        history: List[Dict[str, float]] = []
        stage_start = time.time()
        self.model.train()

        X_guard: Optional[torch.Tensor] = None
        y_guard: Optional[torch.Tensor] = None
        best_guard_loss = math.inf
        if use_physics and data_guard_tolerance >= 0:
            X_guard, y_guard = self.sample_data_batch()
            with torch.no_grad():
                best_guard_loss = float(self.compute_data_loss(X_guard, y_guard).cpu())

        last_physics: Dict[str, torch.Tensor] = {}
        last_data_grad_norm = math.nan
        last_physics_grad_norm = math.nan
        last_guard_loss = best_guard_loss

        for iteration in range(1, iterations + 1):
            X_data, y_data = self.sample_data_batch()
            optimizer.zero_grad(set_to_none=True)
            loss_data = self.compute_data_loss(X_data, y_data)

            calibration_step = (
                use_physics
                and auto_balance_physics
                and (iteration == 1 or iteration % physics_balance_every == 0)
            )
            log_step = iteration == 1 or iteration % log_every == 0 or iteration == iterations
            apply_physics = use_physics and (
                iteration == 1
                or iteration % physics_update_every == 0
                or calibration_step
                or log_step
            )

            if apply_physics:
                X_phys = self.sample_physics_batch()
                last_physics = self.compute_physics_terms(X_phys)

                if calibration_step:
                    data_grad_norm = self._gradient_norm(
                        self.lambda_data * loss_data, trainable_parameters
                    )
                    physics_grad_norm = self._gradient_norm(
                        last_physics["physics_normalized"], trainable_parameters
                    )
                    suggested = (
                        physics_target_grad_ratio
                        * data_grad_norm
                        / (physics_grad_norm + 1e-12)
                    )
                    suggested_value = float(suggested.detach().cpu())
                    suggested_value = min(
                        max(suggested_value, lambda_physics_min), lambda_ceiling
                    )
                    if iteration == 1:
                        self.current_lambda_physics = suggested_value
                    else:
                        self.current_lambda_physics = (
                            physics_lambda_smoothing * self.current_lambda_physics
                            + (1.0 - physics_lambda_smoothing) * suggested_value
                        )
                    last_data_grad_norm = float(data_grad_norm.detach().cpu())
                    last_physics_grad_norm = float(physics_grad_norm.detach().cpu())

                weighted_data = self.lambda_data * loss_data
                weighted_physics = (
                    self.current_lambda_physics
                    * last_physics["physics_normalized"]
                )
                total = weighted_data + weighted_physics
            else:
                weighted_data = self.lambda_data * loss_data
                weighted_physics = torch.zeros_like(weighted_data)
                total = weighted_data

            total.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                trainable_parameters, max_norm=self.gradient_clip_norm
            )
            optimizer.step()

            # A fixed monitor batch detects actual loss of data fidelity instead of
            # reacting to stochastic mini-batch noise.
            if use_physics and X_guard is not None and (calibration_step or log_step):
                with torch.no_grad():
                    last_guard_loss = float(self.compute_data_loss(X_guard, y_guard).cpu())
                if last_guard_loss < best_guard_loss:
                    best_guard_loss = last_guard_loss
                elif (
                    data_guard_tolerance >= 0
                    and last_guard_loss > best_guard_loss * (1.0 + data_guard_tolerance)
                ):
                    old_lambda = self.current_lambda_physics
                    lambda_ceiling = max(
                        lambda_physics_min, lambda_ceiling * data_guard_decay
                    )
                    self.current_lambda_physics = min(
                        lambda_ceiling,
                        max(
                            lambda_physics_min,
                            self.current_lambda_physics * data_guard_decay,
                        ),
                    )
                    if self.current_lambda_physics < old_lambda:
                        print(
                            f"[{stage_name}] data guard reduced lambda_physics "
                            f"from {old_lambda:.3e} to {self.current_lambda_physics:.3e}."
                        )

            if log_step:
                physics_raw = (
                    float(last_physics["physics_raw"].detach().cpu())
                    if last_physics else math.nan
                )
                physics_normalized = (
                    float(last_physics["physics_normalized"].detach().cpu())
                    if last_physics else math.nan
                )
                loss_fu = (
                    float(last_physics["f_u"].detach().cpu())
                    if last_physics else math.nan
                )
                loss_fv = (
                    float(last_physics["f_v"].detach().cpu())
                    if last_physics else math.nan
                )
                mean_abs_laplacian = (
                    float(last_physics["mean_abs_laplacian"].detach().cpu())
                    if last_physics else math.nan
                )
                record = {
                    "stage": stage_name,
                    "iteration": iteration,
                    "total": float(total.detach().cpu()),
                    "data": float(loss_data.detach().cpu()),
                    "weighted_data": float(weighted_data.detach().cpu()),
                    "physics_raw": physics_raw,
                    "physics_normalized": physics_normalized,
                    "weighted_physics": float(weighted_physics.detach().cpu()),
                    "f_u": loss_fu,
                    "f_v": loss_fv,
                    "mean_abs_laplacian": mean_abs_laplacian,
                    "lambda_physics_effective": (
                        self.current_lambda_physics if use_physics else 0.0
                    ),
                    "data_grad_norm": last_data_grad_norm,
                    "physics_grad_norm_unweighted": last_physics_grad_norm,
                    "weighted_physics_grad_norm": (
                        self.current_lambda_physics * last_physics_grad_norm
                        if np.isfinite(last_physics_grad_norm) else math.nan
                    ),
                    "data_guard_loss": last_guard_loss if use_physics else math.nan,
                    "grad_norm": float(torch.as_tensor(grad_norm).detach().cpu()),
                    "sigma_data": float(self.model.sigma_data.detach().cpu()),
                    "sigma_physics": float(self.model.sigma_physics.detach().cpu()),
                    "act_par": float(self.model.act_par.detach().cpu()),
                    "elapsed_seconds": time.time() - stage_start,
                }
                finite_required = [
                    record["total"], record["data"], record["grad_norm"],
                    record["act_par"],
                ]
                if not np.all(np.isfinite(finite_required)):
                    raise FloatingPointError(
                        f"Non-finite value at {stage_name} iteration {iteration}: {record}"
                    )
                history.append(record)
                if use_physics:
                    print(
                        f"[{stage_name}] It {iteration:06d} | "
                        f"data={record['data']:.4e} | raw_phys={physics_raw:.3e} | "
                        f"norm_phys={physics_normalized:.3e} | "
                        f"weighted_phys={record['weighted_physics']:.3e} | "
                        f"lambda_p={self.current_lambda_physics:.3e} | "
                        f"g_d={last_data_grad_norm:.3e} | g_p={last_physics_grad_norm:.3e} | "
                        f"guard={record['data_guard_loss']:.3e} | "
                        f"{record['elapsed_seconds']:.1f}s"
                    )
                else:
                    print(
                        f"[{stage_name}] It {iteration:06d} | "
                        f"data={record['data']:.4e} | total={record['total']:.4e} | "
                        f"{record['elapsed_seconds']:.1f}s"
                    )

        return pd.DataFrame(history)

    @torch.no_grad()
    def predict_time_indices(
        self,
        time_indices: Sequence[int],
        time_batch: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return u and v with shape [requested_times, nodes]."""

        indices = np.asarray(time_indices, dtype=np.int64)
        if indices.size == 0:
            empty = np.empty((0, self.data.num_nodes), dtype=np.float64)
            return empty, empty.copy()
        if np.min(indices) < 0 or np.max(indices) >= self.data.num_times:
            raise ValueError("Prediction indices are outside the available time range.")
        if time_batch <= 0:
            raise ValueError("time_batch must be positive.")

        self.model.eval()
        u_chunks: List[np.ndarray] = []
        v_chunks: List[np.ndarray] = []
        for start in range(0, len(indices), time_batch):
            chunk = indices[start : start + time_batch]
            coords = np.tile(self.coordinates_np, (len(chunk), 1))
            times = np.repeat(chunk.astype(np.float64) * self.dt, self.data.num_nodes)
            X_np = np.column_stack([coords, times])
            X = torch.as_tensor(X_np, dtype=self.dtype, device=self.device)
            pred = self.model(X).reshape(len(chunk), self.data.num_nodes, 2)
            u_chunks.append(pred[:, :, 0].cpu().numpy())
            v_chunks.append(pred[:, :, 1].cpu().numpy())
        return np.concatenate(u_chunks, axis=0), np.concatenate(v_chunks, axis=0)


# -----------------------------------------------------------------------------
# Evaluation and output
# -----------------------------------------------------------------------------


def make_bounds(
    data: CardiacData,
    dt: float,
    train_end: int,
    time_bound_mode: str,
) -> Tuple[np.ndarray, np.ndarray]:
    xyz_lb = np.min(data.coordinates, axis=0)
    xyz_ub = np.max(data.coordinates, axis=0)
    # Protect against a degenerate coordinate axis.
    xyz_ub = np.where(xyz_ub <= xyz_lb, xyz_lb + 1.0, xyz_ub)
    if time_bound_mode == "full":
        t_ub = (data.num_times - 1) * dt
    elif time_bound_mode == "train":
        t_ub = max((train_end - 1) * dt, dt)
    else:
        raise ValueError("time_bound_mode must be 'full' or 'train'.")
    lb = np.concatenate([xyz_lb, [0.0]]).astype(np.float64)
    ub = np.concatenate([xyz_ub, [t_ub]]).astype(np.float64)
    return lb, ub


def _safe_pearson_r(pred: np.ndarray, truth: np.ndarray) -> float:
    pred = np.asarray(pred, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.float64)
    if pred.size < 2 or np.std(pred) <= 1e-12 or np.std(truth) <= 1e-12:
        return float("nan")
    return float(np.corrcoef(pred, truth)[0, 1])


def _safe_cosine_similarity(pred: np.ndarray, truth: np.ndarray) -> float:
    denominator = np.linalg.norm(pred) * np.linalg.norm(truth)
    if denominator <= 1e-12:
        return float("nan")
    return float(np.dot(pred, truth) / denominator)


def _safe_r2(pred: np.ndarray, truth: np.ndarray) -> float:
    truth_mean = np.mean(truth)
    ss_tot = np.sum((truth - truth_mean) ** 2)
    if ss_tot <= 1e-12:
        return float("nan")
    ss_res = np.sum((truth - pred) ** 2)
    return float(1.0 - ss_res / ss_tot)


def evaluate_predictions(
    predicted_u: np.ndarray,
    ground_truth_u: np.ndarray,
    global_time_indices: np.ndarray,
) -> pd.DataFrame:
    """Compute per-forecast-frame metrics across all cardiac mesh nodes.

    ``relative_error`` is the relative L2 error ||pred-truth||_2 / ||truth||_2.
    The alias ``relative_l2`` is retained for backward compatibility.
    """
    if predicted_u.shape != ground_truth_u.shape:
        raise ValueError(
            f"Prediction and target shapes differ: {predicted_u.shape} vs {ground_truth_u.shape}."
        )
    if predicted_u.shape[0] != len(global_time_indices):
        raise ValueError("Number of forecast frames does not match global_time_indices.")

    error = predicted_u - ground_truth_u
    mse = np.mean(error**2, axis=1)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(error), axis=1)
    max_abs_error = np.max(np.abs(error), axis=1)
    bias = np.mean(error, axis=1)
    denominator = np.linalg.norm(ground_truth_u, axis=1)
    relative_error = np.linalg.norm(error, axis=1) / np.maximum(denominator, 1e-12)

    pearson_r = np.asarray(
        [_safe_pearson_r(pred, truth) for pred, truth in zip(predicted_u, ground_truth_u)],
        dtype=np.float64,
    )
    cosine_similarity = np.asarray(
        [_safe_cosine_similarity(pred, truth) for pred, truth in zip(predicted_u, ground_truth_u)],
        dtype=np.float64,
    )
    r2 = np.asarray(
        [_safe_r2(pred, truth) for pred, truth in zip(predicted_u, ground_truth_u)],
        dtype=np.float64,
    )

    return pd.DataFrame(
        {
            "forecast_step": np.arange(len(global_time_indices), dtype=np.int64),
            "global_time_index": global_time_indices,
            "relative_error": relative_error,
            "relative_l2": relative_error,
            "mse": mse,
            "rmse": rmse,
            "mae": mae,
            "max_abs_error": max_abs_error,
            "bias": bias,
            "pearson_r": pearson_r,
            "cosine_similarity": cosine_similarity,
            "r2": r2,
        }
    )


def evaluate_predictions_by_node(
    predicted_u: np.ndarray,
    ground_truth_u: np.ndarray,
) -> pd.DataFrame:
    """Aggregate each mesh node's forecasting error over the full horizon."""
    if predicted_u.shape != ground_truth_u.shape:
        raise ValueError("Prediction and ground truth shapes must match for node metrics.")
    error = predicted_u - ground_truth_u
    mse = np.mean(error**2, axis=0)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(error), axis=0)
    relative_error = np.linalg.norm(error, axis=0) / np.maximum(
        np.linalg.norm(ground_truth_u, axis=0), 1e-12
    )
    temporal_pearson_r = np.asarray(
        [
            _safe_pearson_r(predicted_u[:, node], ground_truth_u[:, node])
            for node in range(predicted_u.shape[1])
        ],
        dtype=np.float64,
    )
    return pd.DataFrame(
        {
            "node_index": np.arange(predicted_u.shape[1], dtype=np.int64),
            "relative_error": relative_error,
            "mse": mse,
            "rmse": rmse,
            "mae": mae,
            "temporal_pearson_r": temporal_pearson_r,
        }
    )


def summarize_training_diagnostics(history: pd.DataFrame) -> Dict[str, float]:
    """Compact diagnostics for understanding PINN optimization behavior."""
    if history.empty:
        return {}
    diagnostics: Dict[str, float] = {}
    numeric_columns = [
        "total", "data", "physics_raw", "physics_normalized", "weighted_physics",
        "lambda_physics_effective", "data_grad_norm", "physics_grad_norm_unweighted",
        "weighted_physics_grad_norm", "data_guard_loss", "grad_norm", "act_par",
    ]
    for column in numeric_columns:
        if column not in history:
            continue
        values = history[column].to_numpy(dtype=float)
        finite = values[np.isfinite(values)]
        if finite.size:
            diagnostics[f"training_final_{column}"] = float(finite[-1])
            diagnostics[f"training_min_{column}"] = float(np.min(finite))
    if "elapsed_seconds" in history and "stage" in history:
        elapsed_total = 0.0
        for _, group in history.groupby("stage", sort=False):
            vals = group["elapsed_seconds"].to_numpy(dtype=float)
            vals = vals[np.isfinite(vals)]
            if vals.size:
                elapsed_total += float(vals[-1])
        diagnostics["training_logged_elapsed_seconds"] = elapsed_total
    return diagnostics


def summarize_forecast_intervals(
    metrics: pd.DataFrame,
    intervals: Sequence[Tuple[int, int]] = ((0, 100), (100, 200), (200, 300)),
) -> pd.DataFrame:
    """Average forecast metrics over requested half-open forecast-step intervals."""
    rows: List[Dict[str, Any]] = []
    metric_columns = [
        "relative_error", "mse", "rmse", "mae", "max_abs_error",
        "bias", "pearson_r", "cosine_similarity", "r2",
    ]
    for lo, hi in intervals:
        subset = metrics[(metrics["forecast_step"] >= lo) & (metrics["forecast_step"] < hi)]
        if subset.empty:
            continue
        row: Dict[str, Any] = {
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


def compute_overall_forecast_metrics(
    predicted_u: np.ndarray,
    ground_truth_u: np.ndarray,
    per_time_metrics: pd.DataFrame,
) -> Dict[str, float]:
    """Metrics over the complete [forecast_time, node] evaluation tensor."""
    pred = np.asarray(predicted_u, dtype=np.float64).reshape(-1)
    truth = np.asarray(ground_truth_u, dtype=np.float64).reshape(-1)
    error = pred - truth
    mse = float(np.mean(error**2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(error)))
    relative_error = float(np.linalg.norm(error) / max(np.linalg.norm(truth), 1e-12))
    truth_std = float(np.std(truth))
    nrmse_std = float(rmse / max(truth_std, 1e-12))

    steps = per_time_metrics["forecast_step"].to_numpy(dtype=float)
    rel = per_time_metrics["relative_error"].to_numpy(dtype=float)
    finite = np.isfinite(steps) & np.isfinite(rel)
    rel_slope = float(np.polyfit(steps[finite], rel[finite], 1)[0]) if np.sum(finite) >= 2 else float("nan")

    first100 = per_time_metrics.loc[
        (per_time_metrics["forecast_step"] >= 0) & (per_time_metrics["forecast_step"] < 100),
        "relative_error",
    ].mean()
    last100 = per_time_metrics.loc[
        (per_time_metrics["forecast_step"] >= 200) & (per_time_metrics["forecast_step"] < 300),
        "relative_error",
    ].mean()
    degradation_ratio = float(last100 / max(first100, 1e-12)) if np.isfinite(first100) and np.isfinite(last100) else float("nan")

    return {
        "global_relative_error": relative_error,
        "global_mse": mse,
        "global_rmse": rmse,
        "global_mae": mae,
        "global_nrmse_by_truth_std": nrmse_std,
        "global_pearson_r": _safe_pearson_r(pred, truth),
        "global_cosine_similarity": _safe_cosine_similarity(pred, truth),
        "global_r2": _safe_r2(pred, truth),
        "mean_per_time_relative_error": float(np.nanmean(per_time_metrics["relative_error"])),
        "mean_per_time_mse": float(np.nanmean(per_time_metrics["mse"])),
        "mean_per_time_mae": float(np.nanmean(per_time_metrics["mae"])),
        "mean_per_time_pearson_r": float(np.nanmean(per_time_metrics["pearson_r"])),
        "relative_error_horizon_slope": rel_slope,
        "last100_to_first100_relative_error_ratio": degradation_ratio,
    }


def save_loss_plot(history: pd.DataFrame, output_path: Path) -> None:
    if history.empty:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 5.5))
    columns = (
        "data",
        "physics_raw",
        "physics_normalized",
        "weighted_physics",
    )
    for column in columns:
        if column in history and np.any(np.isfinite(history[column].to_numpy(dtype=float))):
            values = history[column].to_numpy(dtype=float)
            valid = np.isfinite(values) & (values > 0)
            if np.any(valid):
                ax.semilogy(np.where(valid)[0], values[valid], label=column)
    ax.set_xlabel("logged training point")
    ax.set_ylabel("loss / weighted contribution")
    ax.set_title("PyTorch PINN staged training")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def save_forecast_plots(metrics: pd.DataFrame, output_dir: Path) -> None:
    if metrics.empty:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot_specs = (
        ("relative_error", "Relative L2 error", "forecast_relative_error.png"),
        ("mse", "Node-mean MSE", "forecast_mse.png"),
        ("mae", "Node-mean MAE", "forecast_mae.png"),
        ("pearson_r", "Spatial Pearson r", "forecast_pearson_r.png"),
    )
    for column, ylabel, filename in plot_specs:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(metrics["forecast_step"], metrics[column])
        ax.axvline(100, linewidth=1, linestyle="--")
        ax.axvline(200, linewidth=1, linestyle="--")
        ax.set_xlabel("forecast step")
        ax.set_ylabel(ylabel)
        ax.set_title(f"PINN {ylabel} over 300-step forecast horizon")
        fig.tight_layout()
        fig.savefig(output_dir / filename, dpi=200)
        plt.close(fig)


def save_snapshot_plot(
    data: CardiacData,
    predicted_u: np.ndarray,
    ground_truth_u: np.ndarray,
    snapshot_indices: Sequence[int],
    output_path: Path,
) -> None:
    """Save Prediction / Ground Truth / Absolute Error mesh snapshots."""
    if data.faces_zero_based is None or predicted_u.size == 0:
        return
    valid = [int(i) for i in snapshot_indices if 0 <= int(i) < predicted_u.shape[0]]
    if not valid:
        return

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    coords = data.coordinates
    faces = data.faces_zero_based
    vertices = coords[faces]
    fig = plt.figure(figsize=(3.1 * len(valid), 8.8))

    for col, index in enumerate(valid):
        pred = predicted_u[index]
        truth = ground_truth_u[index]
        abs_error = np.abs(pred - truth)
        #common_min = float(min(np.min(pred), np.min(truth)))
        #common_max = float(max(np.max(pred), np.max(truth)))
        #if common_max <= common_min:
        #    common_max = common_min + 1e-6
        field_norm = plt.Normalize(0, 1)
        error_norm = plt.Normalize(0, 1)
        #error_norm = plt.Normalize(0.0, max(float(np.max(abs_error)), 1e-12))
        cmap = plt.get_cmap("jet")

        row_specs = (
            (0, pred, f"Prediction (h={index})", field_norm),
            (1, truth, f"Ground truth (h={index})", field_norm),
            (2, abs_error, f"Abs. error (h={index})", error_norm),
        )
        for row, field, title, norm in row_specs:
            ax = fig.add_subplot(3, len(valid), row * len(valid) + col + 1, projection="3d")
            node_colors = cmap(norm(field))
            face_colors = node_colors[faces].mean(axis=1)
            collection = Poly3DCollection(
                vertices, facecolors=face_colors, edgecolors="black", linewidths=0.05
            )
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


def sanitize_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]+", "_", text).strip("_") or "dataset"


def parse_snapshot_indices(text: str) -> Tuple[int, ...]:
    if not text.strip():
        return tuple()
    try:
        return tuple(int(piece.strip()) for piece in text.split(",") if piece.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "snapshot_indices must be comma-separated integers, e.g. 0,49,99,199,299"
        ) from exc


def _timestamped_alternative(path: Path) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return path.with_name(f"{path.stem}_{stamp}{path.suffix}")


def safe_to_csv(dataframe: pd.DataFrame, path: Path, index: bool = False) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        dataframe.to_csv(path, index=index)
        return path
    except PermissionError:
        alternative = _timestamped_alternative(path)
        warnings.warn(
            f"Could not overwrite {path}; it may be open in another Windows program. "
            f"Saving to {alternative} instead.",
            RuntimeWarning,
        )
        dataframe.to_csv(alternative, index=index)
        return alternative


def safe_torch_save(payload: Dict[str, Any], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
        return path
    except PermissionError:
        if temporary.exists():
            temporary.unlink(missing_ok=True)
        alternative = _timestamped_alternative(path)
        torch.save(payload, alternative)
        warnings.warn(f"Could not overwrite {path}; saved to {alternative} instead.")
        return alternative


def save_stage_checkpoint(
    output_dir: Path,
    filename: str,
    model: OriginalPINN,
    config: RunConfiguration,
    physics: PhysicsParameters,
    stage: str,
    effective_lambda_physics: float,
) -> Path:
    return safe_torch_save(
        {
            "model_state_dict": model.state_dict(),
            "config": asdict(config),
            "physics": asdict(physics),
            "stage": stage,
            "effective_lambda_physics": effective_lambda_physics,
        },
        output_dir / filename,
    )


def save_outputs(
    output_dir: Path,
    config: RunConfiguration,
    physics: PhysicsParameters,
    data: CardiacData,
    model: OriginalPINN,
    history: pd.DataFrame,
    metrics: pd.DataFrame,
    interval_metrics: pd.DataFrame,
    node_metrics: pd.DataFrame,
    overall_metrics: Dict[str, float],
    training_diagnostics: Dict[str, float],
    forecast_indices: np.ndarray,
    predicted_u: np.ndarray,
    predicted_v: np.ndarray,
    ground_truth_u: np.ndarray,
    device: torch.device,
    effective_lambda_physics: float,
    fu_scale: Optional[torch.Tensor],
    fv_scale: Optional[torch.Tensor],
) -> Dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset_name = sanitize_name(Path(config.u_path).stem)

    model_path = safe_torch_save(
        {
            "model_state_dict": model.state_dict(),
            "config": asdict(config),
            "physics": asdict(physics),
            "effective_lambda_physics": effective_lambda_physics,
            "fu_scale": None if fu_scale is None else float(fu_scale.detach().cpu()),
            "fv_scale": None if fv_scale is None else float(fv_scale.detach().cpu()),
        },
        output_dir / "PINN_model.pt",
    )
    np.save(output_dir / "PINN_forecast_u_time_by_node.npy", predicted_u)
    np.save(output_dir / "PINN_forecast_v_time_by_node.npy", predicted_v)
    np.save(output_dir / "forecast_ground_truth_u_time_by_node.npy", ground_truth_u)
    np.save(output_dir / "forecast_global_time_indices.npy", forecast_indices)

    history_path = safe_to_csv(history, output_dir / "training_history.csv", index=False)
    metrics_path = safe_to_csv(metrics, output_dir / "forecast_metrics_per_time.csv", index=False)
    interval_path = safe_to_csv(interval_metrics, output_dir / "forecast_metrics_by_100step_interval.csv", index=False)
    node_metrics_path = safe_to_csv(node_metrics, output_dir / "forecast_metrics_by_node.csv", index=False)
    combined_overall = {**overall_metrics, **training_diagnostics}
    overall_path = safe_to_csv(pd.DataFrame([combined_overall]), output_dir / "forecast_metrics_overall.csv", index=False)

    # MATLAB reconstruction output: preserve the benchmark-compatible recon_array key,
    # while also storing ground truth, v, error, and exact global indices for analysis.
    mat_key = f"recon_array_PINN_{dataset_name}"
    reconstruction_mat_path = output_dir / f"recon_array_PINN_{dataset_name}.mat"
    savemat(
        reconstruction_mat_path,
        {
            mat_key: predicted_u.T,                    # [nodes, 300]
            "predicted_u": predicted_u.T,
            "predicted_v": predicted_v.T,
            "ground_truth_u": ground_truth_u.T,
            "absolute_error_u": np.abs(predicted_u - ground_truth_u).T,
            "forecast_global_time_indices": forecast_indices.reshape(1, -1),
        },
    )

    # Backward-compatible pickle for existing comparison code.
    mse_list = metrics["mse"].astype(float).tolist()
    with open(output_dir / f"PINN_test_recon_error_list_{dataset_name}.pkl", "wb") as file:
        pickle.dump(mse_list, file)

    savemat(
        output_dir / f"PINN_forecast_metrics_{dataset_name}.mat",
        {
            column: metrics[column].to_numpy().reshape(1, -1)
            for column in metrics.columns
            if np.issubdtype(metrics[column].dtype, np.number)
        },
    )

    save_loss_plot(history, output_dir / "training_losses.png")
    save_forecast_plots(metrics, output_dir)
    save_snapshot_plot(
        data,
        predicted_u,
        ground_truth_u,
        config.snapshot_indices,
        output_dir / "forecast_snapshots.png",
    )

    summary: Dict[str, Any] = {
        "dataset": dataset_name,
        "framework": "PyTorch",
        "torch_version": torch.__version__,
        "device": str(device),
        "laplacian_implementation": "u_xx + u_yy + u_zz via torch.autograd",
        "uses_precomputed_delta": False,
        "training_strategy": "data-only pretraining followed by guarded physics fine-tuning",
        "effective_lambda_physics": float(effective_lambda_physics),
        "fu_scale": None if fu_scale is None else float(fu_scale.detach().cpu()),
        "fv_scale": None if fv_scale is None else float(fv_scale.detach().cpu()),
        "data_shape_nodes_by_time": list(data.U.shape),
        "coordinate_shape": list(data.coordinates.shape),
        "training_global_indices": [0, config.train_end - 1],
        "batch_index_skip_after_training": int(config.batch_index),
        "forecast_global_indices": [int(forecast_indices[0]), int(forecast_indices[-1])],
        "num_forecast_frames": int(len(forecast_indices)),
        **overall_metrics,
        **training_diagnostics,
        "saved_model_path": str(model_path),
        "reconstruction_mat_path": str(reconstruction_mat_path),
        "training_history_path": str(history_path),
        "forecast_metrics_per_time_path": str(metrics_path),
        "forecast_interval_metrics_path": str(interval_path),
        "forecast_node_metrics_path": str(node_metrics_path),
        "forecast_overall_metrics_path": str(overall_path),
        "config": asdict(config),
        "physics": asdict(physics),
    }
    summary_path = output_dir / "run_summary.json"
    try:
        with open(summary_path, "w", encoding="utf-8") as file:
            json.dump(summary, file, indent=2, ensure_ascii=False)
    except PermissionError:
        summary_path = _timestamped_alternative(summary_path)
        with open(summary_path, "w", encoding="utf-8") as file:
            json.dump(summary, file, indent=2, ensure_ascii=False)
    return summary


# -----------------------------------------------------------------------------
# CLI and end-to-end run
# -----------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Stable staged PyTorch cardiac PINN benchmark using autograd second "
            "spatial derivatives instead of a precomputed Delta matrix."
        )
    )
    parser.add_argument(
        "--u_path",
        default=str(PROJECT_ROOT / "data" / "U_3d_unhealthy_0328.mat"),
        help="MAT file containing U with shape [nodes,time].",
    )
    parser.add_argument("--mesh_path", default=str(PROJECT_ROOT / "data" / "Ven.mat"))
    parser.add_argument("--output_dir", default=str(PROJECT_ROOT / "runs" / "PINN_forecasting_pytorch_stable"))
    parser.add_argument(
        "--resume_data_checkpoint", default=None,
        help="Optional PINN_data_pretrained.pt path. When supplied, stage 1 is skipped.",
    )
    parser.add_argument("--u_key", default="U")
    parser.add_argument("--mesh_key", default="Ven")

    parser.add_argument("--train_end", type=int, default=1200)
    parser.add_argument(
        "--batch_index",
        type=int,
        default=0,
        help="Number of frames skipped after train_end before the 300-step evaluation window.",
    )
    parser.add_argument("--validation_length", type=int, default=300)
    parser.add_argument("--input_len", type=int, default=8)
    parser.add_argument("--dt", type=float, default=1.0)

    parser.add_argument(
        "--base_iterations", type=int, default=20_000,
        help="Stage-1 data-only pretraining iterations.",
    )
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument(
        "--physics_iterations", type=int, default=5_000,
        help="Stage-2 data+physics fine-tuning iterations.",
    )
    parser.add_argument("--physics_learning_rate", type=float, default=1e-4)
    parser.add_argument(
        "--physics_update_every", type=int, default=10,
        help="Apply physics on one optimizer step out of every N steps.",
    )
    parser.add_argument("--context_iterations", type=int, default=2_000)
    parser.add_argument("--context_learning_rate", type=float, default=1e-4)
    parser.add_argument(
        "--context_use_physics", action=argparse.BooleanOptionalAction, default=False
    )

    parser.add_argument("--hidden_layers", type=int, default=5)
    parser.add_argument(
        "--hidden_width", type=int, default=10,
        help="10 matches the original PINN; 64 or 128 is recommended for a capacity study.",
    )
    parser.add_argument("--data_batch_size", type=int, default=4096)
    parser.add_argument("--physics_batch_size", type=int, default=2048)
    parser.add_argument("--future_physics_fraction", type=float, default=0.0)

    parser.add_argument("--lambda_data", type=float, default=1.0)
    parser.add_argument(
        "--lambda_physics", type=float, default=1e-8,
        help="Initial/fixed physics coefficient. Auto balancing may replace it.",
    )
    parser.add_argument(
        "--adaptive_loss_weight", action=argparse.BooleanOptionalAction, default=False,
        help="Disabled by default; do not combine with gradient-ratio auto balancing.",
    )
    parser.add_argument(
        "--auto_balance_physics", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--physics_target_grad_ratio", type=float, default=0.01)
    parser.add_argument("--physics_balance_every", type=int, default=100)
    parser.add_argument("--lambda_physics_min", type=float, default=1e-12)
    parser.add_argument("--lambda_physics_max", type=float, default=1e-8)
    parser.add_argument("--physics_lambda_smoothing", type=float, default=0.9)

    parser.add_argument(
        "--normalize_physics_residuals", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--physics_fu_weight", type=float, default=1.0)
    parser.add_argument("--physics_fv_weight", type=float, default=0.1)
    parser.add_argument("--data_guard_tolerance", type=float, default=0.05)
    parser.add_argument("--data_guard_decay", type=float, default=0.1)

    parser.add_argument(
        "--condition_on_context", action=argparse.BooleanOptionalAction, default=False
    )
    parser.add_argument("--context_fraction", type=float, default=0.75)
    parser.add_argument("--gradient_clip_norm", type=float, default=1.0)
    parser.add_argument("--log_every", type=int, default=100)
    parser.add_argument("--predict_time_batch", type=int, default=8)
    parser.add_argument("--seed", type=int, default=123456)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0, or mps")
    parser.add_argument("--dtype", choices=["float32", "float64"], default="float32")
    parser.add_argument(
        "--time_bound_mode", choices=["full", "train"], default="full"
    )
    parser.add_argument(
        "--snapshot_indices", type=parse_snapshot_indices,
        default=(0, 49, 99, 149, 199, 249, 299),
    )

    # Three-dataset benchmark convenience arguments.
    parser.add_argument("--run_all_three", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--data_dir", default=str(PROJECT_ROOT / "data"))
    parser.add_argument("--output_root", default=str(PROJECT_ROOT / "runs" / "PINN_three_dataset_benchmark"))

    parser.add_argument("--a", type=float, default=0.1)
    parser.add_argument("--c", type=float, default=8.0)
    parser.add_argument("--e0", type=float, default=0.01)
    parser.add_argument("--D", type=float, default=0.1)
    parser.add_argument("--mu1", type=float, default=0.2)
    parser.add_argument("--mu2", type=float, default=0.3)
    parser.add_argument("--denominator_epsilon", type=float, default=1e-6)
    return parser


def run(args: argparse.Namespace) -> Dict[str, Any]:
    config = RunConfiguration(
        u_path=args.u_path,
        mesh_path=args.mesh_path,
        output_dir=args.output_dir,
        resume_data_checkpoint=args.resume_data_checkpoint,
        u_key=args.u_key,
        mesh_key=args.mesh_key,
        train_end=args.train_end,
        batch_index=args.batch_index,
        validation_length=args.validation_length,
        input_len=args.input_len,
        dt=args.dt,
        base_iterations=args.base_iterations,
        learning_rate=args.learning_rate,
        physics_iterations=args.physics_iterations,
        physics_learning_rate=args.physics_learning_rate,
        physics_update_every=args.physics_update_every,
        context_iterations=args.context_iterations,
        context_learning_rate=args.context_learning_rate,
        context_use_physics=args.context_use_physics,
        hidden_layers=args.hidden_layers,
        hidden_width=args.hidden_width,
        data_batch_size=args.data_batch_size,
        physics_batch_size=args.physics_batch_size,
        future_physics_fraction=args.future_physics_fraction,
        lambda_data=args.lambda_data,
        lambda_physics=args.lambda_physics,
        adaptive_loss_weight=args.adaptive_loss_weight,
        auto_balance_physics=args.auto_balance_physics,
        physics_target_grad_ratio=args.physics_target_grad_ratio,
        physics_balance_every=args.physics_balance_every,
        lambda_physics_min=args.lambda_physics_min,
        lambda_physics_max=args.lambda_physics_max,
        physics_lambda_smoothing=args.physics_lambda_smoothing,
        normalize_physics_residuals=args.normalize_physics_residuals,
        physics_fu_weight=args.physics_fu_weight,
        physics_fv_weight=args.physics_fv_weight,
        data_guard_tolerance=args.data_guard_tolerance,
        data_guard_decay=args.data_guard_decay,
        condition_on_context=args.condition_on_context,
        context_fraction=args.context_fraction,
        gradient_clip_norm=args.gradient_clip_norm,
        log_every=args.log_every,
        predict_time_batch=args.predict_time_batch,
        seed=args.seed,
        dtype=args.dtype,
        device=args.device,
        time_bound_mode=args.time_bound_mode,
        snapshot_indices=tuple(args.snapshot_indices),
    )
    physics = PhysicsParameters(
        a=args.a,
        c=args.c,
        e0=args.e0,
        D=args.D,
        mu1=args.mu1,
        mu2=args.mu2,
        denominator_epsilon=args.denominator_epsilon,
    )

    if config.auto_balance_physics and config.adaptive_loss_weight:
        raise ValueError(
            "Use either adaptive_loss_weight or auto_balance_physics, not both. "
            "The recommended stable setting is --no-adaptive_loss_weight "
            "--auto_balance_physics."
        )

    set_global_seed(config.seed)
    device = resolve_device(config.device)
    dtype = resolve_dtype(config.dtype)
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading cardiac data (no precomputed Delta/Laplacian file is read)...")
    data = load_cardiac_data(
        config.u_path, config.mesh_path, u_key=config.u_key, mesh_key=config.mesh_key
    )
    print(f"U shape [nodes,time]: {data.U.shape}")
    print(f"Coordinates shape: {data.coordinates.shape}")
    print(f"U range: [{data.U.min():.6g}, {data.U.max():.6g}]")
    print(f"Device: {device}; dtype: {dtype}")
    print("Spatial diffusion term: u_xx + u_yy + u_zz via torch.autograd")

    if config.batch_index < 0:
        raise ValueError("batch_index must be non-negative.")
    if config.validation_length <= 0:
        raise ValueError("validation_length must be positive.")

    # Required benchmark split:
    #   training = [0, train_end)
    #   skipped gap = [train_end, train_end + batch_index)
    #   evaluation = exactly validation_length frames after the gap.
    forecast_start_requested = config.train_end + config.batch_index
    forecast_stop_requested = forecast_start_requested + config.validation_length
    if forecast_stop_requested > data.num_times:
        raise ValueError(
            f"Requested forecast window [{forecast_start_requested},{forecast_stop_requested}) "
            f"exceeds T={data.num_times}. Need at least {forecast_stop_requested} frames."
        )

    # Optional context assimilation is retained for experimentation only. To avoid
    # leaking validation labels, context frames are taken before the requested
    # forecast start and do not change the 300-frame evaluation window.
    context_end = forecast_start_requested
    context_start = max(config.train_end, context_end - config.input_len)

    lb, ub = make_bounds(data, config.dt, config.train_end, config.time_bound_mode)
    model = OriginalPINN(
        lb=lb,
        ub=ub,
        dtype=dtype,
        adaptive_loss_weight=config.adaptive_loss_weight,
        output_dim=2,
        num_hidden_layers=config.hidden_layers,
        num_neurons_per_layer=config.hidden_width,
    ).to(device)
    num_parameters = sum(p.numel() for p in model.parameters())
    num_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"PINN parameters: {num_parameters:,} total; {num_trainable:,} trainable")

    resumed_data_model = False
    if config.resume_data_checkpoint:
        checkpoint_path = Path(config.resume_data_checkpoint)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Data checkpoint not found: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=device)
        state_dict = checkpoint.get("model_state_dict", checkpoint)
        model.load_state_dict(state_dict)
        resumed_data_model = True
        print(f"Loaded data-pretrained checkpoint: {checkpoint_path.resolve()}")

    trainer = CardiacPINNTrainer(
        model=model,
        data=data,
        train_end=config.train_end,
        dt=config.dt,
        physics=physics,
        lambda_data=config.lambda_data,
        lambda_physics=config.lambda_physics,
        data_batch_size=config.data_batch_size,
        physics_batch_size=config.physics_batch_size,
        future_physics_fraction=config.future_physics_fraction,
        gradient_clip_norm=config.gradient_clip_norm,
        device=device,
        dtype=dtype,
        seed=config.seed,
        normalize_physics_residuals=config.normalize_physics_residuals,
        physics_fu_weight=config.physics_fu_weight,
        physics_fv_weight=config.physics_fv_weight,
    )

    print("\nImportant: replace dt and PDE parameters with the simulator values.")
    print(f"Physics parameters: {asdict(physics)}")
    histories: List[pd.DataFrame] = []
    if resumed_data_model:
        print("\nStage 1 skipped: using the supplied data-pretrained checkpoint.")
    else:
        print("\nStage 1: data-only pretraining")
        histories.append(
            trainer.fit(
                iterations=config.base_iterations,
                learning_rate=config.learning_rate,
                log_every=config.log_every,
                stage_name="data_pretrain",
                use_physics=False,
            )
        )
        data_checkpoint = save_stage_checkpoint(
            output_dir,
            "PINN_data_pretrained.pt",
            model,
            config,
            physics,
            stage="data_pretrain",
            effective_lambda_physics=0.0,
        )
        print(f"Data-pretrained checkpoint: {data_checkpoint}")

    if config.physics_iterations > 0:
        print("\nStage 2: guarded physics fine-tuning")
        trainer.reset_physics_scales()
        histories.append(
            trainer.fit(
                iterations=config.physics_iterations,
                learning_rate=config.physics_learning_rate,
                log_every=config.log_every,
                stage_name="physics_finetune",
                use_physics=True,
                physics_update_every=config.physics_update_every,
                auto_balance_physics=config.auto_balance_physics,
                physics_target_grad_ratio=config.physics_target_grad_ratio,
                physics_balance_every=config.physics_balance_every,
                lambda_physics_min=config.lambda_physics_min,
                lambda_physics_max=config.lambda_physics_max,
                physics_lambda_smoothing=config.physics_lambda_smoothing,
                data_guard_tolerance=config.data_guard_tolerance,
                data_guard_decay=config.data_guard_decay,
            )
        )
        physics_checkpoint = save_stage_checkpoint(
            output_dir,
            "PINN_physics_finetuned.pt",
            model,
            config,
            physics,
            stage="physics_finetune",
            effective_lambda_physics=trainer.current_lambda_physics,
        )
        print(f"Physics-finetuned checkpoint: {physics_checkpoint}")

    if config.condition_on_context and context_end > context_start:
        context_indices = np.arange(context_start, context_end, dtype=np.int64)
        print(
            f"\nOptional context assimilation uses pre-evaluation observed frames "
            f"[{context_start},{context_end - 1}]."
        )
        trainer.set_context(context_indices, config.context_fraction)
        if config.context_use_physics:
            trainer.reset_physics_scales()
        histories.append(
            trainer.fit(
                iterations=config.context_iterations,
                learning_rate=config.context_learning_rate,
                log_every=config.log_every,
                stage_name="context",
                use_physics=config.context_use_physics,
                physics_update_every=config.physics_update_every,
                auto_balance_physics=(
                    config.auto_balance_physics and config.context_use_physics
                ),
                physics_target_grad_ratio=config.physics_target_grad_ratio,
                physics_balance_every=config.physics_balance_every,
                lambda_physics_min=config.lambda_physics_min,
                lambda_physics_max=config.lambda_physics_max,
                physics_lambda_smoothing=config.physics_lambda_smoothing,
                data_guard_tolerance=config.data_guard_tolerance,
                data_guard_decay=config.data_guard_decay,
            )
        )
        save_stage_checkpoint(
            output_dir,
            "PINN_context_assimilated.pt",
            model,
            config,
            physics,
            stage="context",
            effective_lambda_physics=(
                trainer.current_lambda_physics if config.context_use_physics else 0.0
            ),
        )

    forecast_start = forecast_start_requested
    forecast_stop = forecast_stop_requested
    forecast_indices = np.arange(forecast_start, forecast_stop, dtype=np.int64)
    print(
        f"\nForecasting exactly {len(forecast_indices)} frames: global indices "
        f"[{forecast_indices[0]},{forecast_indices[-1]}] "
        f"(train_end={config.train_end}, skipped={config.batch_index})."
    )
    predicted_u, predicted_v = trainer.predict_time_indices(
        forecast_indices, time_batch=config.predict_time_batch
    )
    ground_truth_u = data.U[:, forecast_indices].T
    metrics = evaluate_predictions(predicted_u, ground_truth_u, forecast_indices)
    interval_metrics = summarize_forecast_intervals(metrics)
    node_metrics = evaluate_predictions_by_node(predicted_u, ground_truth_u)
    overall_metrics = compute_overall_forecast_metrics(
        predicted_u, ground_truth_u, metrics
    )
    history = pd.concat(histories, ignore_index=True) if histories else pd.DataFrame()
    training_diagnostics = summarize_training_diagnostics(history)

    summary = save_outputs(
        output_dir=output_dir,
        config=config,
        physics=physics,
        data=data,
        model=model,
        history=history,
        metrics=metrics,
        interval_metrics=interval_metrics,
        node_metrics=node_metrics,
        overall_metrics=overall_metrics,
        training_diagnostics=training_diagnostics,
        forecast_indices=forecast_indices,
        predicted_u=predicted_u,
        predicted_v=predicted_v,
        ground_truth_u=ground_truth_u,
        device=device,
        effective_lambda_physics=trainer.current_lambda_physics,
        fu_scale=trainer.fu_scale,
        fv_scale=trainer.fv_scale,
    )

    print("\nForecast summary")
    print(f"Global MSE:            {summary['global_mse']:.6e}")
    print(f"Global MAE:            {summary['global_mae']:.6e}")
    print(f"Global relative error: {summary['global_relative_error']:.6e}")
    print(f"Global Pearson r:      {summary['global_pearson_r']:.6f}")
    print(f"Final lambda_p:        {summary['effective_lambda_physics']:.6e}")
    print("\n100-step interval averages:")
    print(interval_metrics[[
        "forecast_interval", "mean_relative_error", "mean_mse", "mean_mae", "mean_pearson_r"
    ]].to_string(index=False))
    print(f"Outputs saved to: {output_dir.resolve()}")
    return summary


# (dataset_label, filename, train_end, batch_index)
# batch_index is fixed at 0 so forecasting begins immediately after training.
THREE_DATASET_SPECS: Tuple[Tuple[str, str, int, int], ...] = (
    ("unhealthy_0328", "U_3d_unhealthy_0328.mat", 1200, 0),
    ("unhealth_1981", "U_3d_1981.mat", 1200, 0),
    ("health", "U_3d_health.mat", 1400, 0),
)


def run_three_dataset_benchmark(
    data_dir: Union[str, Path] = str(PROJECT_ROOT / "data"),
    mesh_path: Optional[Union[str, Path]] = None,
    output_root: Union[str, Path] = str(PROJECT_ROOT / "runs" / "PINN_three_dataset_benchmark"),
    overrides: Optional[Dict[str, Any]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Train and evaluate independent PINNs for all three requested datasets.

    Fixed benchmark rules:
      * U_3d_unhealthy_0328.mat: train 
      * U_3d_1981.mat:         
      * U_3d_health.mat:        
      * validation_length = 300 for every dataset
      * batch_index = 0 for every dataset (no skipped frames after training)

    ``overrides`` may change training hyperparameters such as iterations, batch sizes,
    PDE coefficients, dtype, or device. Split-defining fields above are intentionally
    reset after overrides so the benchmark stays comparable.
    """
    data_dir = Path(data_dir)
    output_root = Path(output_root)
    mesh_path = Path(mesh_path) if mesh_path is not None else data_dir / "Ven.mat"
    overrides = dict(overrides or {})

    results: Dict[str, Dict[str, Any]] = {}
    overall_rows: List[Dict[str, Any]] = []
    interval_rows: List[pd.DataFrame] = []

    for dataset_label, filename, train_end, batch_index in THREE_DATASET_SPECS:
        print("\n" + "=" * 88)
        print(f"Running dataset: {dataset_label} ({filename})")
        print("=" * 88)
        args = build_arg_parser().parse_args([])
        for key, value in overrides.items():
            if not hasattr(args, key):
                raise KeyError(f"Unknown override {key!r}.")
            setattr(args, key, value)

        # Enforce the requested benchmark split after optional overrides.
        args.u_path = str(data_dir / filename)
        args.mesh_path = str(mesh_path)
        args.output_dir = str(output_root / dataset_label)
        args.train_end = train_end
        args.batch_index = batch_index
        args.validation_length = 300
        args.condition_on_context = False
        args.resume_data_checkpoint = None

        summary = run(args)
        results[dataset_label] = summary

        row = {
            "dataset": dataset_label,
            "source_file": filename,
            "train_end": train_end,
            "batch_index": batch_index,
            "forecast_start": summary["forecast_global_indices"][0],
            "forecast_end_inclusive": summary["forecast_global_indices"][1],
            "num_forecast_frames": summary["num_forecast_frames"],
        }
        for key, value in summary.items():
            if key.startswith("global_") or key.startswith("mean_per_time_") or key in {
                "relative_error_horizon_slope",
                "last100_to_first100_relative_error_ratio",
                "effective_lambda_physics",
            }:
                row[key] = value
        overall_rows.append(row)

        interval_csv = Path(summary["forecast_interval_metrics_path"])
        frame = pd.read_csv(interval_csv)
        frame.insert(0, "dataset", dataset_label)
        interval_rows.append(frame)

    output_root.mkdir(parents=True, exist_ok=True)
    overall_df = pd.DataFrame(overall_rows)
    safe_to_csv(overall_df, output_root / "benchmark_summary_all_datasets.csv", index=False)
    if interval_rows:
        combined_intervals = pd.concat(interval_rows, ignore_index=True)
        safe_to_csv(
            combined_intervals,
            output_root / "benchmark_interval_summary_all_datasets.csv",
            index=False,
        )

    with open(output_root / "benchmark_summary_all_datasets.json", "w", encoding="utf-8") as file:
        json.dump(results, file, indent=2, ensure_ascii=False)

    print("\n" + "=" * 88)
    print("All three datasets completed.")
    print(overall_df.to_string(index=False))
    print(f"Combined summaries saved to: {output_root.resolve()}")
    return results


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    if args.run_all_three:
        # Pass all training/physics settings from CLI while the suite function enforces
        # the dataset-specific training end and immediate 300-step forecast split.
        override_keys = [
            "u_key", "mesh_key", "input_len", "dt", "base_iterations", "learning_rate",
            "physics_iterations", "physics_learning_rate", "physics_update_every",
            "context_iterations", "context_learning_rate", "context_use_physics",
            "hidden_layers", "hidden_width", "data_batch_size", "physics_batch_size",
            "future_physics_fraction", "lambda_data", "lambda_physics",
            "adaptive_loss_weight", "auto_balance_physics", "physics_target_grad_ratio",
            "physics_balance_every", "lambda_physics_min", "lambda_physics_max",
            "physics_lambda_smoothing", "normalize_physics_residuals", "physics_fu_weight",
            "physics_fv_weight", "data_guard_tolerance", "data_guard_decay",
            "context_fraction", "gradient_clip_norm", "log_every", "predict_time_batch",
            "seed", "device", "dtype", "time_bound_mode", "snapshot_indices",
            "a", "c", "e0", "D", "mu1", "mu2", "denominator_epsilon",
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
