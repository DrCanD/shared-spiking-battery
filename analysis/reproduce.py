"""Recompute the paper's principal comparisons from cell and block summaries."""
from collections import defaultdict
from csv import DictReader
from math import isclose, sqrt
from pathlib import Path
from statistics import mean, stdev

RESULTS = Path(__file__).resolve().parents[1] / "results"
SEEDS = {"42", "123", "7", "2024", "88"}
T4 = 2.7764451051977987  # two-sided 95% Student interval, 4 degrees of freedom


def read(name):
    with (RESULTS / (name + ".csv")).open(encoding="utf-8", newline="") as file:
        return list(DictReader(file))


def check(value, expected, tolerance=0.00005):
    if not isclose(value, expected, abs_tol=tolerance):
        raise ValueError(f"Expected {expected}, obtained {value}")


def accuracy(table, phase, expected=None, **filters):
    """Give every held-out cell equal weight. Exclude ensemble predictions."""
    rows = defaultdict(dict)
    for row in read(table):
        if row.get("phase", "primary") != phase:
            continue
        if any(row[k] != str(v) for k, v in filters.items()):
            continue
        seed = row.get("seed", "single")
        if seed == "ensemble":
            continue
        if row["cell"] in rows[seed]:
            raise ValueError(f"Duplicate cell for {table}, {filters}, {seed}")
        rows[seed][row["cell"]] = float(row["rmse"])
    n = 4 if table.startswith("nasa_") else (5 if phase == "primary" else 22)
    seeds = SEEDS if table in ("soc", "soh", "soh_specialist", "nasa_soc", "nasa_soh") else {"single"}
    if filters.get("head") == "sensor_only":
        seeds = {"42"}  # deterministic regression, stored once
    if set(rows) != seeds or len({frozenset(c) for c in rows.values()}) != 1:
        raise ValueError(f"Incomplete panel for {table}, {filters}")
    if any(len(c) != n for c in rows.values()):
        raise ValueError(f"Expected {n} distinct cells in each panel")
    scores = [mean(c.values()) for c in rows.values()]
    m = mean(scores)
    if expected is not None:
        check(m, expected)
    sd = f"  SD {stdev(scores):.4f}" if len(scores) > 1 else ""
    print(f"{table:15} {phase:7} {' '.join(map(str, filters.values())):39} {m:7.4f}{sd}")


def power():
    blocks = read("power_blocks")
    index = {(r["session"], r["design"], int(r["cycle"])): r for r in blocks}
    if len(index) != 30 or len(blocks) != 30:
        raise ValueError("Expected 30 unique blocks")
    print("\nPaired build differences [95% CI], n = 5 within each session")
    for session, pair, reference in [("Oct", "BA", 4.6533), ("Oct", "BC", 22.5101),
                                     ("Dec", "BD", 0.9482), ("Dec", "EB", 4.3193),
                                     ("Dec", "ED", 5.2675)]:
        a, b = pair
        pairs = [(index[session, a, i], index[session, b, i]) for i in range(5)]
        if any(x["case"] != y["case"] for x, y in pairs):
            raise ValueError("Unmatched replay inputs")
        for key, unit in [("native", "mW"), ("gross", "mJ/prefix"), ("net", "mJ/prefix")]:
            delta = [float(x[key]) - float(y[key]) for x, y in pairs]
            m, h = mean(delta), T4 * stdev(delta) / sqrt(5)
            if key == "native":
                check(m, reference)
            print(f"{session} {a}-{b} {key:6} {m:8.4f} [{m-h:8.4f}, {m+h:8.4f}] {unit}")


def hardware():
    print("\nFPGA latency in microseconds at 100 MHz")
    for name, expected in [("B_snn_shared", 10.83), ("C_tcn32_shared", 14.50)]:
        prev, count, median = -1, 0, None
        for row in read(name + "_latency_cdf"):
            t, n = float(row["latency_us"]), float(row["cdf"]) * 1444237
            check(n, round(n), 1e-5)
            if t <= prev or round(n) <= count:
                raise ValueError("Invalid latency CDF")
            prev, count = t, round(n)
            if median is None and count * 2 >= 1444237:
                median = t
        check(count, 1444237)
        check(median, expected)
        print(f"{name:18} median {median:.2f}  maximum {prev:.2f}")
    res = {r["design"]: r for r in read("resources")}
    print("B-A resource increments")
    for field in ("lut", "ff", "dsp", "bram36"):
        print(field, float(res["B"][field]) - float(res["A"][field]))


def main():
    print("Mean cell RMSE in percentage points. SD is across training seeds.")
    for phase, target in [("primary", 1.6924), ("cv", 1.9356)]:
        accuracy("soc", phase, target, family="snn")
        accuracy("coulomb", phase, family="coulomb_train_calibrated")
        for family in ("snn12", "lstm_feat", "tcn_feat", "tcn32_feat"):
            accuracy("soc", phase, family=family)
        for family in ("time_prior", "gbm_VIT", "gbm_VITt"):
            accuracy("static", phase, family=family)
        for ep in (120, 300):
            accuracy("soh", phase, endpoint=ep, head="sensor_only")
            for backbone in ("snn", "random_snn", "tcn32_feat"):
                accuracy("soh", phase, endpoint=ep, backbone=backbone, head="sensor_plus_hidden")
    for ep in (120, 300):
        accuracy("soh_specialist", "primary", endpoint=ep)
    accuracy("nasa_soc", "cv", 2.3677, family="snn")
    accuracy("nasa_soh", "cv", 5.9066, endpoint=300, head="sensor_only")
    for backbone in ("snn", "random_snn", "tcn32_feat"):
        accuracy("nasa_soh", "cv", endpoint=300, backbone=backbone, head="sensor_plus_hidden")
    for rc in (1, 2):
        for method in ("Fixed", "Last", "Truth", "LabLastTune", "FleetHybrid", "FleetSensor"):
            accuracy("ekf", "cv", rc=rc, method=method)
        for method in ("BoardB", "BoardD"):
            accuracy("ekf", "primary", rc=rc, method=method)
    for start, expected in [("voltage", 3.0612), ("reference", 1.8809)]:
        accuracy("initial_soc", "cv", expected, rc=2, capacity="last", ocv="lab", start=start)
    hardware()
    power()


if __name__ == "__main__":
    main()
