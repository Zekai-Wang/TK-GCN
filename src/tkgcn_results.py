"""Locate the per-time-step series used by the relative-error notebook."""

import warnings


def available_error_series(root, filenames, labels, colors):
    """Return plotted inputs in paper order, retaining each method's color."""
    run_dirs = {"ST-GCN": "stgcn", "GCN-WaveNet": "graph_wavenet"}
    paths, included_labels, included_colors = [], [], []
    for filename, label, color in zip(filenames, labels, colors, strict=True):
        path = root / "results" / "errors" / filename
        if not path.is_file() and label in run_dirs:
            path = root / "runs" / run_dirs[label] / filename
            if not path.is_file():
                warnings.warn(f"Omitting {label}: {filename} is unavailable.", stacklevel=2)
                continue
        if not path.is_file():
            raise FileNotFoundError(path)
        paths.append(path)
        included_labels.append(label)
        included_colors.append(color)
    return paths, included_labels, included_colors
