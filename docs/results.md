# Reading the results

Run `python analysis/reproduce.py` at the repository root. All files below are in [results](../results/).

## Cell-level comparisons

The unit of comparison is a held-out cell. For each seed, compute one RMSE per cell and take their arithmetic mean. Average those seed means and report their sample standard deviation. A cell with more updates has the same weight as one with fewer updates. The script excludes `ensemble` rows. Sensor-only ridge estimates are deterministic and appear once.

| File | Interpretation |
|---|---|
| `soc.csv` | SoC errors by phase, cell, seed and network. The `snn12` control uses 12 voltage centers. |
| `static.csv` | Time prior and gradient boosting. VIT denotes voltage, current and temperature. VITt adds elapsed time. |
| `soh.csv` | Endpoint errors at 120 and 300 seconds. The hidden features of the SNN are mean spike rates. |
| `soh_specialist.csv` | Separate SoH network trained on the primary partition. |
| `nasa_soc.csv`, `nasa_soh.csv` | Four held-out NASA cells with training repeated inside each fold. |
| `coulomb.csv` | Coulomb counting with calibration on the training cells. |
| `ekf.csv` | Per-cell extended Kalman filter errors. The SNN rows are the neural reference. |
| `initial_soc.csv` | Filter initialization diagnostic for the same missions. |

Errors are in percentage points. In the neural results, `n` counts updates for SoC and missions for SoH. Error is prediction minus reference. `p95ae` is the 95th percentile of absolute error and `above5` is the percentage of absolute errors above five points.

## Filter comparisons

`rc` is the number of polarization branches. `Fixed` uses the training-cell mean initial capacity, `Last` uses the last complete capacity test and `Truth` uses the offline reference capacity. `LabLastTune` combines the last complete test with a cell-specific OCV curve and tuned noise parameters. In the initialization test, `reference` supplies the offline initial SoC after the first voltage update. Both uses of offline reference information are diagnostic.

Two distinct calculations give similar 2RC errors after capacity updates at 300 s.

| Readout | Cross-validation, software, 22 cells | Primary test, FPGA outputs, five cells |
|---|---:|---:|
| Hybrid | FleetHybrid · 3.2330 | BoardB · 3.2334 |
| Sensor only | FleetSensor · 3.2319 | BoardD · 3.2323 |

The EKF itself ran in software. The two [C++ kernels](../ekf/) are independent implementations of the capacity and initialization tests. Compile them separately because both export `predict`. The inputs are consecutive voltage, current and temperature triples, a 1,001-point OCV grid, fitted circuit parameters and noise variances. State of charge is a fraction inside the kernels. The archived CSVs support the reported comparisons without fitting the circuit parameters again. The original per-fold calibration pipeline is outside this release.

## FPGA measurements

| ID | System | 120 s | 300 s | Session |
|---|---|---|---|---|
| A | SoC-only SNN | — | — | October |
| B | Shared SNN | Sensor | Hybrid | Both |
| C | Shared TCN32 | Sensor | Hybrid | October |
| D | Shared SNN | Sensor | Sensor | December |
| E | Shared SNN | Hybrid | Hybrid | December |

A sensor readout uses 18 summary statistics. A hybrid readout adds mean neural activity. See `resources.csv` for routed resource counts and worst negative slack in ns. Each latency CDF describes FPGA cycles converted to microseconds at 100 MHz. The median is the first point with cumulative probability at least 0.5. Host scheduling delays are excluded.

`power_blocks.csv` stores one row per design and cycle. The INA260_U14 rail covers the system-on-module input, including processing system, programmable logic and DRAM. The carrier is excluded. The native workload runs at 1 Hz. Accelerated replay processes prefixes of 301 samples.

- `native`, `idle`, `pre`, `post`, `resid`, `drift` and `replay_power` are in mW. The idle estimate uses linear interpolation between bracketing idle periods.
- `temp0` to `temp2` are temperatures in °C.
- `gross` and `net` are accelerated replay energies in mJ per prefix before and after idle correction.

Pair designs within the same session, cycle and replay case. Compute five differences and use the mean plus or minus 2.776445 times the sample standard deviation divided by the square root of five. Negative estimates and intervals crossing zero are retained. These intervals describe variation across cycles on one board. They exclude variation across devices, independent builds and sessions. The native power and accelerated energy comparisons answer different questions.
