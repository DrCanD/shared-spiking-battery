import numpy as np
from dataclasses import dataclass, field

@dataclass
class FinalC2Config:
    profiles: dict = field(default_factory=lambda : {'P1_good': dict(v_sd=0.001, v_off=0.002, i_sd=0.01, i_off=0.01, i_gain=0.002, t_sd=0.2, t_off=0.5, v_lsb=0.0005, i_lsb=0.01, t_lsb=0.1), 'P2_typical': dict(v_sd=0.002, v_off=0.005, i_sd=0.05, i_off=0.05, i_gain=0.005, t_sd=0.5, t_off=1.0, v_lsb=0.0005, i_lsb=0.01, t_lsb=0.1), 'P3_poor': dict(v_sd=0.005, v_off=0.01, i_sd=0.1, i_off=0.1, i_gain=0.01, t_sd=1.0, t_off=2.0, v_lsb=0.001, i_lsb=0.02, t_lsb=0.1), 'P4_stress': dict(v_sd=0.01, v_off=0.02, i_sd=0.2, i_off=0.2, i_gain=0.02, t_sd=2.0, t_off=3.0, v_lsb=0.001, i_lsb=0.05, t_lsb=0.5)})

def apply_profile(cells, names, prof, draw):
    """physical-unit sensor errors: per-cell offsets / gain (constant over the cell's life), white noise, quantisation. aux untouched."""
    out = dict(cells)
    offs = {}
    for (k, n) in enumerate(sorted(names)):
        rng = np.random.default_rng(10007 * draw + 101 * k + 7)
        (vo, io_, ig, to) = (rng.uniform(-1, 1) * prof['v_off'], rng.uniform(-1, 1) * prof['i_off'], rng.uniform(-1, 1) * prof['i_gain'], rng.uniform(-1, 1) * prof['t_off'])
        offs[n] = dict(v_off=vo, i_off=io_, i_gain=ig, t_off=to)
        nx = []
        for x in cells[n][0]:
            x2 = np.array(x, dtype=np.float64, copy=True)
            L = len(x2)
            x2[:, 0] = x2[:, 0] + vo + prof['v_sd'] * rng.standard_normal(L)
            x2[:, 1] = x2[:, 1] * (1 + ig) + io_ + prof['i_sd'] * rng.standard_normal(L)
            x2[:, 2] = x2[:, 2] + to + prof['t_sd'] * rng.standard_normal(L)
            for (j, key) in ((0, 'v_lsb'), (1, 'i_lsb'), (2, 't_lsb')):
                if prof[key] > 0:
                    x2[:, j] = np.round(x2[:, j] / prof[key]) * prof[key]
            nx.append(x2.astype(np.float32))
        out[n] = (nx, cells[n][1])
    return (out, offs)
