# Data preparation and training

The [main results check](../analysis/reproduce.py) runs without any of the following dependencies. Use this guide to work with the models.

## 1. Check the model definitions

In a fresh Python environment, install NumPy and PyTorch, then run the CPU check from the repository root.

```bash
python -m pip install numpy torch
python src/check_models.py
```

The check uses synthetic inputs. It verifies that processing a 301-sample sequence preserves the outputs from the first 121 samples for the SNN, LSTM, TCN, TCN32 and 12-center SNN. It also compares the SNN spike sequences.

## 2. Prepare a training environment

The archived training runs used Linux, Python 3.13, PyTorch 2.11.0 and CUDA 13.0. The GPU path uses CuPy kernels and CUDA graphs. For a compatible NVIDIA system, use a separate environment.

```bash
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt
```

Use a new output directory for each study or change of inputs. The scripts resume existing runs and load local checkpoints. Only use checkpoints you created or trust.

## 3. Assemble the main cohort

Obtain the [eVTOL battery cycling data from Bills et al.](https://doi.org/10.1184/R1/14226830.v2). Extract the per-cell waveform CSV files and place them under `raw/evtol/`, for example `raw/evtol/VAH01.csv`.

```bash
python src/prepare_evtol.py --raw raw/evtol --cell VAH01
python src/prepare_evtol.py --raw raw/evtol
```

The loader uses `time_s`, `Ecell_V`, `I_mA` and cell temperature in degrees Celsius. If the temperature column is ambiguous, pass its exact name with `--temperature`. Each file is processed separately. The loader checks waveform and target hashes before writing each cell.

The [mission index](../protocol/mission_index.csv) fixes the 6,430 retained records. Each row contains a zero-based discharge segment index, a derived quasi-OCV anchor, a reference capacity interpolated between complete capacity tests and the resulting SoH. The loader uses these archived label inputs and integrates current on a one-second grid. Recreating the original quasi-OCV calibration and capacity test audit is outside this loader.

Each `data/VAHxx_fixed1.npz` contains:

| Array | Contents |
|---|---|
| `x` | Concatenated voltage (V), current (A, negative on discharge), temperature (°C) and elapsed time (s) |
| `y` | Offline SoC reference in percent |
| `offsets` | Start indices followed by the final exclusive end |
| `record` | Mission identifier within the processed cell |
| `soh`, `capacity` | Health reference (%) and corresponding capacity (mAh) per mission |

Only the four columns of `x` enter the neural networks. The anchor and reference capacity are used to construct targets. Normalization uses the training partition for current and fixed bounds for the other inputs.

## 4. Train, evaluate and fit readouts

The [manifest](../protocol/experiment_manifest.json) fixes each training job. The primary split uses 14 fitting cells, three validation cells and five held-out cells. Each cell serves as a test cell once across the five cross-validation folds. The five seeds are 42, 123, 7, 2024 and 88.

```bash
python src/train.py --out runs/quick --smoke --engine torch
python src/train.py --out runs/main
python src/evaluate.py --run runs/main
python src/health.py --run runs/main
python src/baselines.py --run runs/main
python src/coulomb.py --run runs/main
python src/separate_soh.py --run runs/main
```

The quick run uses two epochs and requires CUDA. The full main training command covers 150 jobs. The final command trains five independent SoH networks on the primary split. The health script compares sensor-only, hidden-only and hybrid readouts. For each endpoint, it selects a hybrid readout if its mean validation gain reaches 0.02 percentage points and the worst cell and seed regression stays at or below 0.20 percentage points. The test measurements are evaluated after selection.

## 5. Replicate the study on NASA cells

Obtain B0005, B0006, B0007 and B0018 from the [NASA Ames battery data repository](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/) (Saha and Goebel, 2007). Place the four MAT files directly in `raw/nasa/`. Run these commands in a new Linux shell.

```bash
python external/nasa/rebuild.py --raw raw/nasa --out external/nasa
export BATTERY_DATASET=nasa
python src/train.py --out runs/nasa --phase cv
python src/evaluate.py --run runs/nasa
python src/health.py --run runs/nasa --phase cv
unset BATTERY_DATASET
```

NASA training uses 80 jobs across four held-out cells. Each fold fits two cells, validates on one and tests on one. A causal sample-and-hold step maps the original measurements to the one-second grid. The network is trained again on NASA data.

The [KIT measurements](https://doi.org/10.35097/1947) informed the earlier voltage encoder selection. They are not an independent test cohort. This release starts with the selected settings and includes the 12-center control.
