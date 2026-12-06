"""Check the supplied cardiac simulations, mesh and saved reconstructions."""

from pathlib import Path

import numpy as np
from scipy.io import loadmat, whosmat


ROOT = Path(__file__).resolve().parents[1]
SIMULATIONS = {
    "U_3d_health.mat": 1981,
    "U_3d_unhealthy_0328.mat": 1980,
    "U_3d_1981.mat": 1981,
}


def main():
    data = ROOT / "data"
    mesh = loadmat(data / "Ven.mat", simplify_cells=True)["Ven"]
    vertices, faces = mesh["vertices"], mesh["faces"]
    nodes = len(vertices)
    if vertices.shape != (1094, 3) or faces.shape != (2184, 3):
        raise ValueError("Unexpected mesh dimensions")
    if not np.isfinite(vertices).all() or faces.min() != 1 or faces.max() != nodes:
        raise ValueError("Invalid vertex coordinates or MATLAB face indices")
    laplacian = loadmat(data / "Mesh_Edge_Laplacian.mat")["L"]
    if laplacian.shape != (nodes, nodes) or not np.isfinite(laplacian.data).all():
        raise ValueError("Invalid mesh Laplacian")
    print(f"Mesh: {nodes} vertices, {len(faces)} faces")
    for name, frames in SIMULATIONS.items():
        values = loadmat(data / name)["U"]
        if values.shape != (nodes, frames) or not np.isfinite(values).all():
            raise ValueError(f"Invalid simulation: {name}")
        print(f"{name}: {nodes} nodes x {frames} frames")
    result_dir = ROOT / "results" / "reconstructions"
    methods = ["DMD", "LSTM", "VAR", "koopman", "transformer_GCN"]
    suffixes = ["health_0520", "unhealth_0520", "unhealth_0520_2"]
    for suffix in suffixes:
        for method in methods:
            name = f"recon_array_{method}_{suffix}"
            stored_name, shape, _ = whosmat(result_dir / f"{name}.mat")[0]
            if stored_name != name or shape[0] != nodes or shape[1] < 300:
                raise ValueError(f"Invalid reconstruction: {name}")
    print(f"Verified {len(methods) * len(suffixes)} method–scenario reconstruction files.")


if __name__ == "__main__":
    main()
