# TK-GCN

Code, simulated cardiac electrical activity and saved forecasts for *Transformer with Koopman-Enhanced Graph Convolutional Network for Spatiotemporal Systems: Applications to Cardiac Electrodynamics Forecasting*, by Zekai Wang and Bing Yao. TK-GCN first learns a spatial embedding with a Koopman-enhanced graph convolutional network. A Transformer then forecasts how that embedding evolves. [Paper on arXiv](https://arxiv.org/abs/2507.03855)

## Start with the data

From the repository root, these commands check the ventricular mesh, read all three simulation arrays and validate the dimensions and variable names of the 15 saved model reconstructions. The check requires Python, NumPy and SciPy and runs on CPU.

```bash
python -m pip install numpy scipy
python scripts/check_data.py
```

Each input MATLAB file contains an array named `U`. A row follows one mesh vertex through time. The graph has 1,094 vertices and 2,184 triangular faces. Each row below identifies the stage-one weights to use with that input.

| Simulation | Input under `data/` | Frames | Weights under `models/` | Saved result suffix |
| --- | --- | ---: | --- | --- |
| Healthy | `U_3d_health.mat` | 1,981 | `gcn_heart_0520_health.pth` | `health_0520` |
| Unhealthy, 0328 | `U_3d_unhealthy_0328.mat` | 1,980 | `gcn_heart_0520_unhealth.pth` | `unhealth_0520` |
| Unhealthy, 1981 | `U_3d_1981.mat` | 1,981 | `gcn_heart_0520_unhealth_2.pth` | `unhealth_0520_2` |

## Run the models

The CPU used in this research is Intel Core i7-14700 processor featuring 20 cores (8 Performance-cores and 12 Efficient-cores). The GPU used in this research is NVIDIA RTX A4000 GPU with 32 GB of dedicated memory. The workstation used also has 32 GB RAM and a 2TB solid-state drive (SSD); The model training is carried on PyTorch (version: 2.5.1+cu118) 


1. Open [stage one](notebooks/training/01_koopman_gcn.ipynb) to train the Koopman-enhanced GCN. The precomputed graph hierarchy is in `data/graph/`. The optional [mesh notebook](notebooks/training/mesh_to_graph.ipynb) rebuilds a hierarchy in its own run directory.
2. Open [stage two](notebooks/training/02_latent_transformer.ipynb) to train the Transformer on latent trajectories. Its default input and bundled encoder both use the unhealthy 0328 simulation. To change conditions, set `DATASET_FILE`; the notebook selects the matching bundled weights. To use a newly trained encoder instead, set `USE_RETRAINED_ENCODER = True` after running stage one with the same input. The three supplied checkpoints contain the first-stage model only.
3. To inspect the saved study outputs without retraining, open [relative forecast errors](notebooks/analysis/relative_error.ipynb) or run [the MATLAB snapshot figure](matlab/HSP_overtime.m). The MATLAB figure reads the healthy reference and predictions directly from the distributed files.

Start Jupyter in the repository root or a subdirectory. New experiment outputs go under `runs/`. The research notebooks retain their original cell outputs, experiment defaults and manual switches. Stage one retains the original example validation offset of 200. Its new forecast filenames record the input and offset. When changing a dataset or forecast origin in an ablation or baseline notebook, review the output labels before comparing runs.

## Experiments and files

| Location | Contents |
| --- | --- |
| [src](src/) | Graph encoder, decoder, Koopman operator, Transformer and utilities |
| [notebooks/training](notebooks/training/) | Graph construction and the two TK-GCN training stages |
| [notebooks/benchmarks](notebooks/benchmarks/) | DMD, VAR, LSTM, ST-GCN, Graph WaveNet, PINN, Chronos-2 and TimesFM experiments |
| [benchmarks](benchmarks/) | Command-line programs for the PINN and foundation-model comparisons. Use `--help` for single- and three-dataset options |
| [notebooks/ablations](notebooks/ablations/) | Single-stage training and component ablations. Files ending in `_with_analysis` preserve alternate experiment notebooks with additional analysis |
| [notebooks/archive](notebooks/archive/) | Distinct earlier notebook versions recovered from the supplied checkpoints |
| [data](data/) and [simulation](simulation/) | Three simulated signals, ventricular mesh, graph Laplacian, pooled graph, geometry sources, MATLAB simulator and both original videos |
| [models](models/) | Three trained graph-model checkpoints |
| [results/reconstructions](results/reconstructions/) | Saved predictions, reference arrays and the diseased simulation output |
| [results/errors](results/errors/) and [results/figures](results/figures/) | Per-time-step error series and the supplied standalone figure |
| [matlab](matlab/) | Reconstruction snapshots, surface mapping and comparison video scripts |

For the optional zero-shot benchmarks, the original notebook specifies `chronos-forecasting>=2.2,<3` and `timesfm[torch]==2.0.2`. Use a separate environment for those models and install their required PyTorch build. Weights are downloaded on first use. The PINN and foundation-model command-line programs both accept `--run_all_three`.

The [source file map](docs/source-map.tsv) lists every file in the original Dropbox folder, its destination and its original SHA-256 checksum. Exact duplicate source files share one destination. Distinct notebooks and both simulation variants are included.


## Attribution

The accompanying manuscript is available as [arXiv:2507.03855](https://arxiv.org/abs/2507.03855). The original GNU GPL attribution is included in [mesh_laplacian.m](simulation/mesh_laplacian.m). The Transformer implementation also retains its original source references.
