"""Join the study's derived label index with public eVTOL waveforms."""
import argparse
import csv
import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def missions(t, current):
    sign = np.where(current < -0.05, -1, np.where(current > 0.05, 1, 0))
    cuts = np.r_[0, np.where(np.diff(sign) != 0)[0] + 1, len(current)]
    segments = [(a, b) for a, b in zip(cuts[:-1], cuts[1:])
                if b-a >= 3 and sign[a] == -1 and abs(current[a:b]).max() > 6
                and t[b-1] - t[a] < 2500]
    return sorted(segments, key=lambda s: t[s[0]])


def digest(a):
    return hashlib.sha256(a.astype("<f4").tobytes()).hexdigest()


def label(x, row):
    """Recover the offline reference from the same float32 current as in training."""
    i = x[:, 1].astype(np.float64)
    q = np.r_[0., np.cumsum((-i[:-1] - i[1:]) / 2 / 3600)] * 1000
    k = int(row["anchor_index"])
    soc = float(row["anchor_soc_pct"]) + 100 * (q[k] - q) / float(row["capacity_mAh"])
    y = np.clip(soc, 0, 100).astype(np.float32)
    if digest(x[:, :3]) != row["input_sha256"] or digest(y) != row["soc_sha256"]:
        raise ValueError(f"Source or label mismatch for {row['cell']} record {row['record']}")
    return y


def convert(raw, cell, rows, temperature):
    path = raw / (cell + ".csv")
    columns = pd.read_csv(path, nrows=0).columns
    if not temperature:
        candidates = [c for c in columns if c.lower().startswith(("temp", "tcell", "t_"))]
        if len(candidates) != 1:
            raise ValueError(f"Specify --temperature with the cell temperature column from {list(columns)}")
        temperature = candidates[0]
    names = ["time_s", "Ecell_V", "I_mA", temperature]
    df = pd.read_csv(path, usecols=names)
    t, v, i, temp = (df[name].to_numpy(dtype=np.float64) for name in names)
    i = i / 1000
    segments = missions(t, i)
    xs, ys, offsets = [], [], [0]
    for row in rows:
        a, b = segments[int(row["raw_mission"])]
        time = t[a:b] - t[a]
        grid = np.arange(0, time[-1] + 1, 1.0)
        if len(grid) != int(row["samples"]):
            raise ValueError(f"Mission length mismatch at {cell}, record {row['record']}")
        signals = [np.interp(grid, time, z[a:b]) for z in (v, i, temp)]
        # Preserve the float32 normalized-time round trip of the original loader.
        elapsed = (grid / grid[-1]).astype(np.float32).astype(np.float64) * grid[-1]
        x = np.column_stack([*signals, elapsed]).astype(np.float32)
        xs.append(x)
        ys.append(label(x, row))
        offsets.append(offsets[-1] + len(grid))
    out = ROOT / "data"
    out.mkdir(exist_ok=True)
    np.savez_compressed(out / f"{cell}_fixed1.npz", x=np.concatenate(xs), y=np.concatenate(ys),
                        offsets=np.array(offsets, dtype=np.int32),
                        record=np.array([int(r["record"]) for r in rows], dtype=np.int32),
                        soh=[float(r["soh_pct"]) for r in rows],
                        capacity=[float(r["capacity_mAh"]) for r in rows])
    print(f"{cell}: {len(rows)} missions verified")


def index():
    groups = defaultdict(list)
    with (ROOT / "protocol/mission_index.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            groups[row["cell"]].append(row)
    return groups


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", required=True, type=Path)
    parser.add_argument("--temperature", help="Column name in degrees Celsius")
    parser.add_argument("--cell", help="Process one cell for a quick check")
    args = parser.parse_args()
    groups = index()
    for cid in ([args.cell] if args.cell else groups):
        convert(args.raw, cid, groups[cid], args.temperature)
