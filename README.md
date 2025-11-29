# isye-6740

This repository contains code and notebooks for latent-space inversion of beam/lattice designs using a Graph Autoencoder (GAE) + Gaussian Process regressor. It includes tools to compute latent embeddings, fit a Deep-Kernel-style GP, perform constrained inversion (decode-time penalties), and visualize results.

## Quick summary
- Notebooks: exploratory analyses and experiments (`main_Force.ipynb`, `main_GraphAE.ipynb`).
- Models: Graph autoencoder implementation and helper utilities in `model/`.
- CLI: end-to-end inversion runner in `scripts/run_inversion.py` (compute embeddings, fit GP, invert for targets, decode, save images/CSV).
- Visualization helpers in `model/visualize.py`.
- Data and checkpoints are under `data/` and `checkpoints/`.

## Setup
We recommend creating a conda environment from the provided `environment.yml`. From the repository root:

```bash
# create the env (name it `isye-6740` or choose your own)
conda env create -f environment.yml -n isye-6740
conda activate isye-6740

# If you need to install pip-only packages (listed under pip: in the yaml), run:
pip install -r <(python - <<'PY'
import yaml
print('\n'.join(yaml.safe_load(open('environment.yml'))['dependencies'][-1]['pip']))
PY)
```

Note: The `environment.yml` contains common packages (numpy, pandas, matplotlib, scikit-learn, scipy, pytorch, joblib, jupyter). If you have a different CUDA/tooling setup, adjust the `pytorch` entry accordingly.

## Key files and folders

- `main_Force.ipynb`, `main_GraphAE.ipynb` — exploratory notebooks used during development. They show how embeddings and simulated features are produced.
- `model/`:
  - `GNN.py` — Graph Autoencoder / encoder + decoder used to obtain latent vectors and decode them to geometry.
  - `utils.py` — helper functions (checkpoint loading, device detection). Modified to be lenient when loading checkpoints.
  - `deep_kernel_regressor.py` — the Deep Kernel-style regressor. Main features:
    - optional small PyTorch encoder (SmallEncoder) for a pragmatic DKL proxy;
    - uses scikit-learn `GaussianProcessRegressor` on concatenated [z, phys_features];
    - inversion helpers:
      - `find_embedding_for_target(...)` — optimize z to match a target GP mean;
      - `find_embedding_with_decode_penalty(...)` — constrained inversion that decodes z during optimization and applies a validity penalty when decoded geometry is invalid.
  - `visualize.py` — plotting helpers: `plot_structure`, `plot_force_comparison`, `save_results_csv`.

- `scripts/run_inversion.py` — CLI wrapper that runs the end-to-end flow:
  - computes embeddings from `model.GNN` and `data/dataset.npz`;
  - reads simulated features (`data/results_beam_force_2d++.csv`) and measured targets (`data/Infill Inverse Results.xlsx`);
  - fits the `DeepKernelRegressor` on matched samples;
  - inverts for given target forces and decodes z into geometry images (PNG);
  - saves a summary CSV (`inversion_results.csv`) and plots to `--outdir`.

- `test.py` — example script that demonstrates computing embeddings, fitting the GP, and a single inversion + decode (used during development).
- `data/` — dataset `.npz`, CSVs of simulated forces, measured excel files, and `STLs/`.
- `checkpoints/` — model checkpoint files used by the autoencoder.

## How to run the end-to-end CLI

From the repo root (after activating the conda env):

1) Dry run (fast): computes embeddings and fits the GP, but does not run inversion:

```bash
python3 scripts/run_inversion.py --dry-run
```

2) Full run (compute embeddings, fit GP, invert for targets, decode and save outputs):

```bash
python3 scripts/run_inversion.py --targets 200,300 --outdir runs/inversion_full
```

3) Use decode-time penalty (constrained inversion):

```bash
python3 scripts/run_inversion.py --targets 200 --outdir runs/inversion_penalized --penalize
```

Outputs (default `--outdir`) include:
- `pred_vs_meas.png` — measured vs predicted force plot for the GP fit
- `decoded_<target>.png` — visualization of decoded geometry for each target
- `inversion_results.csv` — CSV summary of targets, predicted mean/std, `z_opt`, and path to decoded image

## How inversion works (brief)

- The pipeline learns a GP mapping from concatenated [z, phys_features] -> measured force.
- To design for a target force, we optimize over latent vector z to minimize (GP_mean([z, phys]) - target)^2.
- The constrained inversion variant decodes z inside the optimization loop using the decoder and applies a penalty when the decoded geometry fails a validity check (default: connectivity from bottom to top nodes). This helps produce decodable, valid designs at optimization time.

## Tips and customization

- If you trained your own autoencoder, point `--checkpoint` to your file and ensure the `GraphAutoencoder` construction in `scripts/run_inversion.py` matches the decoder sizes used during training (e.g., `dec_node_dim`, `edge_hidden`).
- Adjust `invalid_penalty` and `prior_weight` in `find_embedding_with_decode_penalty` if you want stronger/softer constraints.
- The default validity checker is conservative; replace it by passing a `validity_fn` (see `deep_kernel_regressor.py`) for domain-specific checks (e.g., minimum beam thickness, self-intersection checks, or STL export validation).

## Next steps (suggested)

- Migrate from scikit-learn GPR to GPyTorch DKL for full end-to-end Bayesian DKL training (improves scalability and allows joint NN+GP training).
- Add more visualization modes (edge colors by stress, node color by displacement, overlay measured vs simulated geometry).
- Add unit tests for the inversion helpers (happy path + decode failure path) and CI to run them.

If you want, I can add a small `README` section with troubleshooting steps (common errors and fixes) or a `Makefile` entry to create the conda env and run the CLI. Which would you prefer next?
