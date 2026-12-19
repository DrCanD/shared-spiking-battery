# Shared Spiking Battery Estimation

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25414236.svg)](https://doi.org/10.5281/zenodo.25414236)

**Can a network trained to estimate battery charge also estimate battery health without running a second temporal network?**

This repository accompanies *FPGA Validation and Measured Cost of a Shared Spiking Network for Battery Charge and Health Estimation* by [İsmail Can Dikmen](https://orcid.org/0000-0002-7747-7777), Istinye University.

The spiking neural network (SNN) estimates state of charge (SoC) once per second. After training, we freeze its weights. At 120 and 300 seconds, a linear readout estimates state of health (SoH) from sensor statistics, either alone or together with the spike rates accumulated so far. The same sensor measurements support both tasks.

[Training and data preparation](docs/training.md) · [Results and measurement definitions](docs/results.md) · [Citation](CITATION.cff) · [MIT license](LICENSE)

## Check the results in one command

From the repository root, run the following with Python 3.10 or later. The calculation uses only the standard library and the CSV files in this release.

```bash
python analysis/reproduce.py
```

The script calculates mean cell errors, compares filter initializations, reads hardware latency distributions and constructs paired confidence intervals for power and energy. It checks the number of cells, seeds, updates and measurement blocks. You can run it offline without a GPU or an FPGA.

## What the measurements show

| SoC estimator | Five held-out cells | 22-cell cross-validation |
|---|---:|---:|
| Shared SNN | 1.692 | 1.936 |
| TCN32 | 1.809 | 1.918 |
| Gradient boosting with elapsed time | 1.973 | 2.515 |

Values are mean cell RMSE in percentage points. Each cell has equal weight. Neural network results average five training seeds. The primary test contains 1,477 missions. Cross-validation covers 6,430 missions, including the primary test cells.

The value of spike rates depends on the observation time. At 120 s, adding spike rates reduced the cross-validation SoH error from 1.773 to 1.434 percentage points. At 300 s on the primary test, sensor statistics alone gave 0.547 and the hybrid readout gave 0.571. The release includes randomly initialized and separately trained network controls.

### Hardware cost on the Kria KV260

| Shared design at 100 MHz | Median latency per update | LUT | FF | DSP | BRAM36 |
|---|---:|---:|---:|---:|---:|
| SNN | 10.83 µs | 15,949 | 16,858 | 45 | 45 |
| TCN32 | 14.50 µs | 10,247 | 5,657 | 57 | 12 |

Each latency distribution covers 1,444,237 updates. The SNN used fewer DSPs and more logic and memory. Adding both health readouts to the SoC-only SNN increased the measured module input power by **4.65 mW** at 1 Hz (paired 95% interval 3.84 to 5.46 mW). This difference applies to the two measured builds. A second session showed that changing the readout configuration alone could produce a difference of similar size.

## Explore the implementation

| Task | Start here |
|---|---|
| Inspect the voltage encoder and the shared model | [Encoder](assets/encoder.py) · [Model construction](src/models.py) |
| Check model outputs on synthetic inputs | [CPU check](src/check_models.py) |
| Rebuild inputs from the public measurements | [eVTOL](src/prepare_evtol.py) · [NASA](external/nasa/rebuild.py) |
| Inspect cell splits, training seeds and hyperparameters | [Experiment manifest](protocol/experiment_manifest.json) |
| Train the SoC networks and fit the health readouts | [Training](src/train.py) · [Health readouts](src/health.py) · [Separate SoH network](src/separate_soh.py) |
| Examine the extended Kalman filters | [Capacity update](ekf/adapt.cpp) · [Initial state](ekf/initial.cpp) |
| Recalculate comparisons | [Analysis](analysis/reproduce.py) · [Result tables](results/) |

## Scope and citation

This release contains research software, derived reference labels and measurement summaries. The original sensor recordings remain with the dataset providers. Trained weights, FPGA design files, bitstreams and raw power traces are outside the release. The linked [results guide](docs/results.md) explains which quantities can be recomputed from the archived summaries.

Dikmen, İ. C. (2026). *Shared Spiking Battery Estimation: Models and FPGA Measurement Analysis* (v1.0.0). Zenodo. [https://doi.org/10.5281/zenodo.25414236](https://doi.org/10.5281/zenodo.25414236)

Please also cite the original datasets listed in the [training guide](docs/training.md). The [MIT license](LICENSE) applies to this repository's original material. The source datasets retain their own terms.
