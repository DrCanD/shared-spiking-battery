import os, json, math, time, copy, random, hashlib
from dataclasses import dataclass, field
from pathlib import Path
from datetime import datetime
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

@dataclass
class Config:
    data_dir: Path = PROJECT / 'processed' / 'cells'
    feat_idx: tuple = (0, 1, 2, 3)
    soc_scale: float = 100.0
    task: str = 'soc'
    transient_load_thr: float = 0.35
    charge_betas: tuple = (1.0, 0.99, 0.9)
    target_scale: float = 100.0
    target_unit: str = '%'
    max_seq_len: int = 512
    max_cycles_per_cell: int = 300
    delta_thresholds: tuple = (0.01, 0.03, 0.08, 0.2)
    pop_centers: int = 12
    pop_width: float = 0.06
    hidden: int = 128
    n_layers: int = 1
    beta: float = 0.95
    beta_lo: float = 0.8
    beta_hi: float = 0.99
    readout_betas: tuple = (0.7, 0.9, 0.99)
    ro_hidden: int = 96
    use_coulomb: bool = True
    use_deriv: bool = True
    neuron_type: str = 'hazard'
    neuro_tau_mode: str = 'static'
    input_lp_alpha: float = 0.0
    aug_noise: bool = True
    aug_v_norm: float = 0.002
    aug_i_norm: float = 0.01
    aug_impulse_p: float = 0.01
    aug_impulse_amp: float = 0.2
    deriv_horizons: tuple = (1, 4, 16)
    deriv_gain: float = 4.0
    rf_kernel: int = 3
    rf_dilations: tuple = (1, 2, 4)
    rf_fast_beta: float = 0.4
    ps_anchor_steps: int = 4
    ocv_hidden: int = 32
    ocv_gate_thr: float = 0.35
    ocv_gate_k: float = 8.0
    patience: int = 25
    lr_horizon: int = 120
    deterministic: bool = True
    arch_tag: str = 'final_noiseaug_v1'
    n_epochs: int = 140
    lr: float = 0.001
    batch_size: int = 256
    weight_decay: float = 1e-05
    dropout: float = 0.1
    grad_clip: float = 1.0
    cosine_lr: bool = True
    seeds: tuple = (42, 123, 7, 2024, 88)
    lambda_sweep: tuple = (0.0, 0.01, 0.03, 0.1, 0.3, 1.0)
    accuracy_check_only: bool = True
    snn_modes: tuple = ('neuro_lin_ff',)
    skip_modes: tuple = ()
    baselines: tuple = ()
    rath_beta_lo: float = 0.5
    rath_beta_hi: float = 0.997
    rath_beta_slow: float = 0.99
    run_cross_cell: bool = False
    n_folds: int = 5
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    smoke_synthetic: bool = False

def set_seed(s, deterministic=True):
    import os
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)
    if deterministic:
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            pass

class SpikeEncoder(nn.Module):
    """Parameter-free binary encoder, two complementary spike sources:
      (1) signed step-forward DELTA at multiple thresholds (change/transients,
          fully event-driven, sparse in cruise).
      (2) Gaussian POPULATION code for ABSOLUTE level: K units per channel with
          receptive-field centers spread over [0,1]; a unit fires when the value
          is within ~sigma of its center. Only ~1-2 units/channel active at once
          -> sparse, yet gives the network the absolute level at EVERY timestep
          (this is what fixes the absolute-SoC blindness of pure delta coding)."""

    def __init__(self, delta_thresholds, pop_centers, pop_width):
        super().__init__()
        self.register_buffer('theta', torch.tensor(delta_thresholds).float())
        self.register_buffer('centers', torch.linspace(0, 1, pop_centers).float())
        self.pop_width = float(pop_width)

    @property
    def expansion(self):
        return self.theta.numel() * 2 + self.centers.numel()

    def forward(self, x, mask=None):
        (B, T, C) = x.shape
        (Kd, Kp) = (self.theta.numel(), self.centers.numel())
        ref = x[:, 0, :].unsqueeze(-1).expand(B, C, Kd).clone()
        th = self.theta.view(1, 1, Kd)
        cen = self.centers.view(1, 1, Kp)
        two_s2 = 2.0 * self.pop_width ** 2
        out = []
        for t in range(T):
            xt = x[:, t, :].unsqueeze(-1)
            up = (xt - ref >= th).float()
            dn = (ref - xt >= th).float()
            ref = ref + th * up - th * dn
            act = torch.exp(-(xt - cen) ** 2 / two_s2)
            pop = (act >= 0.5).float()
            out.append(torch.cat([up.reshape(B, C * Kd), dn.reshape(B, C * Kd), pop.reshape(B, C * Kp)], -1))
        spikes = torch.stack(out, 1)
        if mask is not None:
            spikes = spikes * mask.unsqueeze(-1)
        return spikes

class _FastSigmoid(torch.autograd.Function):
    scale = 25.0

    @staticmethod
    def forward(ctx, mem, thr):
        if not torch.is_tensor(thr):
            thr = mem.new_tensor(thr)
        ctx.save_for_backward(mem, thr)
        return (mem >= thr).float()

    @staticmethod
    def backward(ctx, g):
        (mem, thr) = ctx.saved_tensors
        return (g / (_FastSigmoid.scale * (mem - thr).abs() + 1.0) ** 2, None)

class _STBernoulli(torch.autograd.Function):

    @staticmethod
    def forward(ctx, p):
        return torch.bernoulli(p)

    @staticmethod
    def backward(ctx, g):
        return g

def spike_stochastic(prob, training=True):
    if training:
        spk = _STBernoulli.apply(prob)
        return spk - prob.detach() + prob
    return (prob > 0.5).float()

def _logit(p):
    p = min(max(p, 1e-06), 1 - 1e-06)
    return math.log(p / (1 - p))

class ATauTHLIF(nn.Module):
    """Only the membrane time constant varies with input; hazard is static.
    Deterministic spike at inference (prob>0.5): no RNG on FPGA."""

    def __init__(self, size, beta=0.95, threshold=1.0, tau_mode='diagonal', beta_lo=0.8, beta_hi=0.99, recurrent=False):
        super().__init__()
        assert tau_mode in ('static', 'static_het', 'diagonal', 'full')
        assert beta_lo <= beta <= beta_hi
        (self.size, self.beta, self.threshold) = (size, beta, threshold)
        (self.tau_mode, self.beta_lo, self.beta_hi) = (tau_mode, beta_lo, beta_hi)
        self.recurrent = recurrent
        if recurrent:
            self.w_rec = nn.Linear(size, size, bias=False)
            nn.init.orthogonal_(self.w_rec.weight)
            self.rec_gate = nn.Parameter(torch.zeros(1))
        b0 = _logit((beta - beta_lo) / (beta_hi - beta_lo))
        if tau_mode == 'static_het':
            self.tau_b = nn.Parameter(torch.full((size,), b0))
        elif tau_mode == 'diagonal':
            self.tau_a = nn.Parameter(torch.zeros(size))
            self.tau_b = nn.Parameter(torch.full((size,), b0))
        elif tau_mode == 'full':
            self.w_tau = nn.Linear(size, size)
            nn.init.zeros_(self.w_tau.weight)
            nn.init.constant_(self.w_tau.bias, b0)
        self.log_lambda_0 = nn.Parameter(torch.full((size,), -2.0))
        self.log_kappa = nn.Parameter(torch.full((size,), 0.5))
        self.eta = nn.Parameter(torch.full((size,), 0.5))
        self.phi_0 = nn.Parameter(torch.full((size,), 1.5))
        self._freeze_tau = False

    def beta_dyn(self, x_t):
        if self.tau_mode == 'static' or self._freeze_tau:
            return self.beta
        if self.tau_mode == 'static_het':
            return self.beta_lo + (self.beta_hi - self.beta_lo) * torch.sigmoid(self.tau_b)
        if self.tau_mode == 'diagonal':
            tf = torch.sigmoid(self.tau_a * x_t + self.tau_b)
        else:
            tf = torch.sigmoid(self.w_tau(x_t))
        return self.beta_lo + (self.beta_hi - self.beta_lo) * tf

    def forward(self, x, drive=None):
        (B, T, _) = x.shape
        mem = torch.zeros(B, self.size, device=x.device)
        spk_prev = torch.zeros(B, self.size, device=x.device) if self.recurrent else None
        lam0 = self.log_lambda_0.exp()
        kap = self.log_kappa.exp()
        spikes = []
        for t in range(T):
            xt = x[:, t, :]
            if self.recurrent:
                xt = xt + self.rec_gate * self.w_rec(spk_prev)
            mem = self.beta_dyn(xt) * mem + xt
            lam_q = lam0 * torch.exp((-kap * (self.phi_0 - self.eta * mem)).clamp(-10, 10))
            prob = (1.0 - torch.exp(-lam_q)).clamp(0, 1)
            spk = spike_stochastic(prob, self.training)
            mem = mem - spk * self.threshold
            if self.recurrent:
                spk_prev = spk
            spikes.append(spk)
        return torch.stack(spikes, 1)

    def matmul_macs_per_step(self):
        return self.size * self.size if self.tau_mode == 'full' else 0

class RATHLIF(nn.Module):
    """RA-TH-LIF — Regime-Adaptive Tunneling-Hazard LIF.

    Profile-matched neuron for the takeoff/landing asymmetry seen in the data.

    Data structure (measured): takeoff = short, sharp V-dip with FAST recovery
    (~8-step), at high SoC; landing = ~3x longer, deeper, one-way V-collapse with
    NO recovery, at low SoC. A single fixed tau cannot serve both. This neuron:

      * Two-timescale membrane: a FAST spiking compartment (transients) plus a
        SLOW leaky-average compartment (drift + the long landing collapse) that
        biases the hazard.
      * ASYMMETRIC input-dependent tau on the fast compartment: separate params
        for RISING vs FALLING drive, so takeoff-recovery and landing-collapse get
        different effective time constants. tau responds to the transient/regime
        signal (not absolute level) — which is the lever the failed 'diagonal'
        neuron lacked.
      * tau_drive = 'regime' : tau set by the RAW transient signal (|I|, |dV/dt|),
                               shared per-timestep, per-neuron affine.
                  = 'learned': tau set by a learned projection of the post-synaptic
                               input (per-neuron, like 'diagonal' but asymmetric).
      * Static tunneling hazard (same as TH-LIF); deterministic spike at inference.
    """

    def __init__(self, size, threshold=1.0, tau_drive='regime', beta_lo=0.5, beta_hi=0.997, beta_slow=0.99, beta_init=0.95):
        super().__init__()
        assert tau_drive in ('regime', 'learned')
        (self.size, self.threshold, self.tau_drive) = (size, threshold, tau_drive)
        (self.beta_lo, self.beta_hi, self.beta_slow) = (beta_lo, beta_hi, beta_slow)
        self.beta_init = beta_init
        b0 = _logit((beta_init - beta_lo) / (beta_hi - beta_lo))
        self.a_up = nn.Parameter(torch.zeros(size))
        self.b_up = nn.Parameter(torch.full((size,), b0))
        self.a_dn = nn.Parameter(torch.zeros(size))
        self.b_dn = nn.Parameter(torch.full((size,), b0))
        self.w_slow = nn.Parameter(torch.full((size,), 0.5))
        self.log_lambda_0 = nn.Parameter(torch.full((size,), -2.0))
        self.log_kappa = nn.Parameter(torch.full((size,), 0.5))
        self.eta = nn.Parameter(torch.full((size,), 0.5))
        self.phi_0 = nn.Parameter(torch.full((size,), 1.5))
        self._freeze_tau = False

    def _beta_fast(self, sig, rising):
        if self._freeze_tau:
            return self.beta_init
        a = torch.where(rising, self.a_up.unsqueeze(0), self.a_dn.unsqueeze(0))
        b = torch.where(rising, self.b_up.unsqueeze(0), self.b_dn.unsqueeze(0))
        tf = torch.sigmoid(a * sig + b)
        return self.beta_lo + (self.beta_hi - self.beta_lo) * tf

    def forward(self, x, drive=None):
        (B, T, H) = x.shape
        mem_f = torch.zeros(B, H, device=x.device)
        mem_s = torch.zeros(B, H, device=x.device)
        lam0 = self.log_lambda_0.exp()
        kap = self.log_kappa.exp()
        if self.tau_drive == 'regime':
            assert drive is not None, 'regime mode needs the raw drive signal'
            prev = drive[:, 0].unsqueeze(-1)
        else:
            prev = x[:, 0, :]
        spikes = []
        for t in range(T):
            xt = x[:, t, :]
            sig = drive[:, t].unsqueeze(-1) if self.tau_drive == 'regime' else xt
            rising = sig >= prev
            bf = self._beta_fast(sig, rising)
            mem_f = bf * mem_f + xt
            mem_s = self.beta_slow * mem_s + (1 - self.beta_slow) * xt
            u = mem_f + self.w_slow * mem_s
            lam_q = lam0 * torch.exp((-kap * (self.phi_0 - self.eta * u)).clamp(-10, 10))
            prob = (1.0 - torch.exp(-lam_q)).clamp(0, 1)
            spk = spike_stochastic(prob, self.training)
            mem_f = mem_f - spk * self.threshold
            prev = sig
            spikes.append(spk)
        return torch.stack(spikes, 1)

    def matmul_macs_per_step(self):
        return 0

class CausalConvFront(nn.Module):
    """Depthwise-separable causal DILATED temporal-conv synapse: [B,T,Din]->[B,T,Dout].
    Used as a PARALLEL additive path alongside the main per-step Linear synapse (its
    output is zero-initialized, so it starts at 0 and the integral always flows through
    the Linear path). Gives the LIF a LOCAL temporal receptive field (the property TCN
    has and a per-step LIF lacks), so sharp takeoff/landing transients are seen as a
    window rather than one isolated step.
    Causal (left-padded + chomp) -> no future leak across the valid/pad boundary; the
    first dilated stage already includes the current step so per-step level is kept."""

    def __init__(self, din, dout, kernel=3, dilations=(1, 2, 4)):
        super().__init__()
        self.dw = nn.ModuleList()
        self.chomp = []
        for dil in dilations:
            pad = (kernel - 1) * dil
            self.dw.append(nn.Conv1d(din, din, kernel, padding=pad, dilation=dil, groups=din))
            self.chomp.append(pad)
        self.pw = nn.Conv1d(din, dout, 1)
        self.act = nn.ReLU()

    def forward(self, s):
        h = s.transpose(1, 2)
        for (conv, c) in zip(self.dw, self.chomp):
            r = conv(h)
            r = r[..., :-c] if c > 0 else r
            h = self.act(r)
        return self.pw(h).transpose(1, 2)

    @property
    def matmul_macs_per_step(self):
        dw = sum((m.in_channels * m.kernel_size[0] for m in self.dw))
        return dw + self.pw.in_channels * self.pw.out_channels

class SNNRegressor(nn.Module):
    """encode -> [conv|Linear synapse -> spiking neuron] x L -> multi-timescale readout.
    `mode` selects the neuron:
      static/diagonal/full -> ATauTHLIF(tau_mode=mode)
      rath_regime/rath_learned -> RATHLIF(tau_drive=regime|learned)
    For the two-timescale 'regime' neuron a raw transient drive signal
    (|I|, |dV/dt|) is computed from the input and fed to every neuron layer."""

    def __init__(self, cfg, n_channels, mode, coulomb=False, rf=False, ps=False, anc=False, ocv=False):
        super().__init__()
        self.mode = mode
        self.coulomb = coulomb
        self.rf = rf
        self.charge_betas = list(cfg.charge_betas)
        self.cou_scale = cfg.max_seq_len * 0.4
        self.deriv_horizons = list(cfg.deriv_horizons)
        self.deriv_gain = float(cfg.deriv_gain)
        self.enc = SpikeEncoder(cfg.delta_thresholds, cfg.pop_centers, cfg.pop_width)
        n_extra = (len(self.charge_betas) if coulomb else 0) + (2 * len(self.deriv_horizons) if rf else 0)
        in_dim = (n_channels + n_extra) * self.enc.expansion
        self.syn = nn.ModuleList()
        self.neu = nn.ModuleList()
        d = in_dim
        for li in range(cfg.n_layers):
            self.syn.append(nn.Linear(d, cfg.hidden))
            if mode in ('static', 'diagonal', 'full'):
                self.neu.append(ATauTHLIF(cfg.hidden, beta=cfg.beta, tau_mode=mode, beta_lo=cfg.beta_lo, beta_hi=cfg.beta_hi))
            else:
                drive = 'regime' if mode == 'rath_regime' else 'learned'
                self.neu.append(RATHLIF(cfg.hidden, tau_drive=drive, beta_lo=cfg.rath_beta_lo, beta_hi=cfg.rath_beta_hi, beta_slow=cfg.rath_beta_slow))
            d = cfg.hidden
        self.conv_path = None
        if rf:
            self.conv_path = CausalConvFront(in_dim, cfg.hidden, kernel=cfg.rf_kernel, dilations=cfg.rf_dilations)
            self.conv_gate = nn.Parameter(torch.zeros(1))
        self.needs_drive = mode == 'rath_regime'
        self.drop = nn.Dropout(cfg.dropout)
        self.ro_betas = [cfg.rf_fast_beta] + list(cfg.readout_betas) if rf else list(cfg.readout_betas)
        self.phys_skip = ps and coulomb
        self.ps_anchor_steps = int(cfg.ps_anchor_steps)
        phys_dim = len(self.charge_betas) + 1 if self.phys_skip else 0
        self.ro_proj = nn.Linear(cfg.hidden * len(self.ro_betas) + phys_dim, cfg.hidden)
        self.ro_out = nn.Linear(cfg.hidden, 1)
        self.anchor = None
        if self.phys_skip and anc:
            self.anchor = nn.Sequential(nn.Linear(1, 16), nn.ReLU(), nn.Linear(16, 1))
            self.anchor_gate = nn.Parameter(torch.zeros(1))
        self.ocv = None
        if ocv:
            self.ocv = nn.Sequential(nn.Linear(1, cfg.ocv_hidden), nn.Tanh(), nn.Linear(cfg.ocv_hidden, cfg.ocv_hidden), nn.Tanh(), nn.Linear(cfg.ocv_hidden, 1))
            self.ocv_gate = nn.Parameter(torch.zeros(1))
            self.ocv_thr = float(cfg.ocv_gate_thr)
            self.ocv_k_raw = nn.Parameter(torch.tensor(float(cfg.ocv_gate_k)))
        self.ro_out = nn.Linear(cfg.hidden, 1)

    def _coulomb_channel(self, x, mask):
        load = 1.0 - x[..., 1]
        if mask is not None:
            load = load * mask
        feats = []
        for b in self.charge_betas:
            if b >= 1.0:
                feats.append((torch.cumsum(load, dim=1) / self.cou_scale).clamp(0, 1))
            else:
                out = torch.empty_like(load)
                acc = torch.zeros(load.size(0), device=load.device)
                for t in range(load.size(1)):
                    acc = b * acc + load[:, t]
                    out[:, t] = (1.0 - b) * acc
                feats.append(out.clamp(0, 1))
        return torch.stack(feats, dim=-1)

    def _deriv_channels(self, x, mask):
        V = x[..., 0]
        load = 1.0 - x[..., 1]
        feats = []
        for h in self.deriv_horizons:
            for sig in (V, load):
                d = torch.zeros_like(sig)
                if sig.size(1) > h:
                    d[:, h:] = sig[:, h:] - sig[:, :-h]
                feats.append(0.5 + 0.5 * torch.tanh(self.deriv_gain * d))
        out = torch.stack(feats, dim=-1)
        if mask is not None:
            out = out * mask.unsqueeze(-1)
        return out

    @staticmethod
    def _drive_signal(x, mask):
        load = 1.0 - x[..., 1]
        dl = torch.zeros_like(load)
        dl[:, 1:] = (load[:, 1:] - load[:, :-1]).abs()
        drive = (0.6 * load + 0.4 * (dl * 6.0)).clamp(0, 1)
        if mask is not None:
            drive = drive * mask
        return drive

    def forward(self, x, mask=None, return_spikes=False):
        drive = self._drive_signal(x, mask) if self.needs_drive else None
        cou_cont = self._coulomb_channel(x, mask) if self.coulomb else None
        V_orig = x[..., 0:1]
        I_orig = x[..., 1:2]
        extra = []
        if self.coulomb:
            extra.append(cou_cont)
        if self.rf:
            extra.append(self._deriv_channels(x, mask))
        if extra:
            x = torch.cat([x] + extra, dim=-1)
        phys_seq = torch.cat([cou_cont, V_orig], dim=-1) if self.phys_skip else None
        anchor_off = None
        if self.anchor is not None:
            vseq = V_orig.squeeze(-1)
            mm = mask if mask is not None else torch.ones_like(vseq)
            km = torch.zeros_like(mm)
            km[:, :self.ps_anchor_steps] = mm[:, :self.ps_anchor_steps]
            v_init = (vseq * km).sum(1, keepdim=True) / km.sum(1, keepdim=True).clamp(min=1.0)
            anchor_off = self.anchor_gate * self.anchor(v_init)
        s = self.enc(x, mask)
        ocv_corr = None
        if self.ocv is not None:
            load = 1.0 - I_orig.squeeze(-1)
            k = F.softplus(self.ocv_k_raw)
            g = torch.sigmoid(k * (self.ocv_thr - load))
            ocv_corr = self.ocv_gate * g * self.ocv(V_orig).squeeze(-1)
        all_layer_spikes = []
        for (li, (syn, neu)) in enumerate(zip(self.syn, self.neu)):
            cur = syn(s)
            if self.conv_path is not None and li == 0:
                cur = cur + self.conv_gate * self.conv_path(s)
            cur = self.drop(cur)
            s = neu(cur, drive)
            all_layer_spikes.append(s)
        (B, T, H) = s.shape
        states = [torch.zeros(B, H, device=x.device) for _ in self.ro_betas]
        outs = []
        for t in range(T):
            st = s[:, t, :]
            feats = []
            for (i, b) in enumerate(self.ro_betas):
                states[i] = b * states[i] + st
                feats.append(states[i])
            if phys_seq is not None:
                feats.append(phys_seq[:, t, :])
            h = self.drop(F.relu(self.ro_proj(torch.cat(feats, -1))))
            logit = self.ro_out(h)
            if anchor_off is not None:
                logit = logit + anchor_off
            if ocv_corr is not None:
                logit = logit + ocv_corr[:, t:t + 1]
            outs.append(torch.sigmoid(logit).squeeze(-1))
        y = torch.stack(outs, 1)
        spk_cat = torch.stack(all_layer_spikes, 0)
        return (y, spk_cat)

class PlainLIF(nn.Module):
    """Standard hard-threshold LIF — ABLATION baseline vs the tunneling-hazard neuron.
    Static leak, fixed threshold, fast-sigmoid surrogate, soft reset, deterministic (heaviside)
    at both train and inference. Same accumulate-on-spike / neuromorphic profile as ATauTHLIF but
    WITHOUT the learnable stochastic hazard (no per-neuron lambda_0/kappa/eta/phi_0)."""

    def __init__(self, size, beta=0.95, threshold=1.0, recurrent=False):
        super().__init__()
        (self.size, self.beta, self.threshold, self.recurrent) = (size, beta, threshold, recurrent)
        if recurrent:
            self.w_rec = nn.Linear(size, size, bias=False)
            nn.init.orthogonal_(self.w_rec.weight)
            self.rec_gate = nn.Parameter(torch.zeros(1))

    def forward(self, x, drive=None):
        (B, T, _) = x.shape
        mem = torch.zeros(B, self.size, device=x.device)
        sp = torch.zeros(B, self.size, device=x.device) if self.recurrent else None
        out = []
        for t in range(T):
            xt = x[:, t, :]
            if self.recurrent:
                xt = xt + self.rec_gate * self.w_rec(sp)
            mem = self.beta * mem + xt
            spk = _FastSigmoid.apply(mem, self.threshold)
            mem = mem - spk * self.threshold
            if self.recurrent:
                sp = spk
            out.append(spk)
        return torch.stack(out, 1)

class NeuroSNN(nn.Module):
    """FULLY spike-driven, accumulate-only SoC regressor (neuromorphic-deployable).

      encoder -> input synapse -> [recurrent LIF backbone] x L -> multi-timescale
      leaky readout -> {linear | spiking-hidden} output -> sigmoid.

    Every LEARNED operation is a synapse applied to BINARY spikes (accumulate-on-spike)
    or a leaky integrator. There is NO dense continuous MAC on continuous activations:
      * input/recurrent/readout synapses act on binary spikes;
      * the multi-timescale leaky readout integrators are non-spiking neurons;
      * a linear map on leaky features is exact-equivalent to synapses-on-spikes-then-
        integrate  (Linear(EMA(s)) = EMA(Linear(s))), so it needs no MAC unit either.
    -> dense_macs_per_step() == 0; energy scales with the spike rate. Maps directly to
    Loihi / SpiNNaker / a digital spiking FPGA core, unlike the LSTM/TCN baselines or the
    continuous ReLU-MLP readout of SNNRegressor.

    ro_mode='linear'  : leaky feats -> Linear -> 1
    ro_mode='spiking' : leaky feats -> synapse -> LIF -> leaky -> Linear -> 1
                        (nonlinearity supplied by the spike threshold, not a dense ReLU)
    recurrent=True    : ReZero-gated lateral spiking connections (learned temporal mixing,
                        the accumulate-on-spike analogue of an LSTM/GRU recurrence)."""
    _coulomb_channel = SNNRegressor._coulomb_channel
    _deriv_channels = SNNRegressor._deriv_channels

    def __init__(self, cfg, n_channels, ro_mode='linear', recurrent=False):
        super().__init__()
        self.coulomb = bool(getattr(cfg, 'use_coulomb', True))
        self.use_deriv = bool(getattr(cfg, 'use_deriv', True))
        self.neuron_type = str(getattr(cfg, 'neuron_type', 'hazard'))
        self.input_lp_alpha = float(getattr(cfg, 'input_lp_alpha', 0.0))
        self.aug_noise = bool(getattr(cfg, 'aug_noise', False))
        self.aug_v_norm = float(getattr(cfg, 'aug_v_norm', 0.002))
        self.aug_i_norm = float(getattr(cfg, 'aug_i_norm', 0.01))
        self.aug_impulse_p = float(getattr(cfg, 'aug_impulse_p', 0.01))
        self.aug_impulse_amp = float(getattr(cfg, 'aug_impulse_amp', 0.2))
        self.rf = self.use_deriv
        self.ro_mode = ro_mode
        self.recurrent = recurrent
        self.charge_betas = list(cfg.charge_betas)
        self.cou_scale = cfg.max_seq_len * 0.4
        self.deriv_horizons = list(cfg.deriv_horizons)
        self.deriv_gain = float(cfg.deriv_gain)
        self.enc = SpikeEncoder(cfg.delta_thresholds, cfg.pop_centers, cfg.pop_width)
        n_extra = (len(self.charge_betas) if self.coulomb else 0) + (2 * len(self.deriv_horizons) if self.use_deriv else 0)
        in_dim = (n_channels + n_extra) * self.enc.expansion

        def _mk_neuron():
            if self.neuron_type == 'plainlif':
                return PlainLIF(cfg.hidden, beta=cfg.beta, recurrent=recurrent)
            return ATauTHLIF(cfg.hidden, beta=cfg.beta, tau_mode=getattr(cfg, 'neuro_tau_mode', 'static'), beta_lo=cfg.beta_lo, beta_hi=cfg.beta_hi, recurrent=recurrent)
        self.syn = nn.ModuleList()
        self.neu = nn.ModuleList()
        d = in_dim
        for _ in range(cfg.n_layers):
            self.syn.append(nn.Linear(d, cfg.hidden))
            self.neu.append(_mk_neuron())
            d = cfg.hidden
        self.drop = nn.Dropout(cfg.dropout)
        self.ro_betas = list(cfg.readout_betas)
        feat = cfg.hidden * len(self.ro_betas)
        if ro_mode == 'spiking':
            self.ro_hidden = int(cfg.ro_hidden)
            self.ro_syn = nn.Linear(feat, self.ro_hidden)
            self.ro_neu = ATauTHLIF(self.ro_hidden, beta=cfg.beta, tau_mode='static', beta_lo=cfg.beta_lo, beta_hi=cfg.beta_hi, recurrent=False)
            self.ro_out_betas = list(cfg.readout_betas)
            self.ro_out = nn.Linear(self.ro_hidden * len(self.ro_out_betas), 1)
        else:
            self.ro_out = nn.Linear(feat, 1)

    def _leaky(self, s, betas):
        """multi-timescale leaky integration of a spike sequence -> [B,T, C*len(betas)]."""
        (B, T, C) = s.shape
        st = [torch.zeros(B, C, device=s.device) for _ in betas]
        outs = []
        for t in range(T):
            sp = s[:, t, :]
            f = []
            for (i, b) in enumerate(betas):
                st[i] = b * st[i] + sp
                f.append(st[i])
            outs.append(torch.cat(f, -1))
        return torch.stack(outs, 1)

    def _augment(self, x):
        xn = x.clone()
        xn[..., 0] = (x[..., 0] + self.aug_v_norm * torch.randn_like(x[..., 0])).clamp(0, 1)
        xn[..., 1] = (x[..., 1] + self.aug_i_norm * torch.randn_like(x[..., 1])).clamp(0, 1)
        hit = (torch.rand_like(x[..., 0]) < self.aug_impulse_p).float()
        imp = self.aug_impulse_amp * (2 * torch.rand_like(x[..., 0]) - 1)
        xn[..., 0] = (xn[..., 0] + hit * imp).clamp(0, 1)
        xn[..., 1] = (xn[..., 1] + hit * imp).clamp(0, 1)
        return xn

    def _lowpass(self, x):
        a = self.input_lp_alpha
        out = []
        st = x[:, 0, :]
        for t in range(x.size(1)):
            st = a * st + (1 - a) * x[:, t, :]
            out.append(st)
        return torch.stack(out, 1)

    def forward(self, x, mask=None, return_spikes=False):
        if self.training and self.aug_noise:
            x = self._augment(x)
        if self.input_lp_alpha > 0.0:
            x = self._lowpass(x)
        extra = []
        if self.coulomb:
            extra.append(self._coulomb_channel(x, mask))
        if self.use_deriv:
            extra.append(self._deriv_channels(x, mask))
        s = self.enc(torch.cat([x] + extra, dim=-1), mask)
        body = []
        for (syn, neu) in zip(self.syn, self.neu):
            s = neu(self.drop(syn(s)))
            body.append(s)
        feats = self._leaky(s, self.ro_betas)
        if self.ro_mode == 'spiking':
            z = self.ro_neu(self.ro_syn(feats))
            zf = self._leaky(z, self.ro_out_betas)
            y = torch.sigmoid(self.ro_out(zf)).squeeze(-1)
            body.append(z if z.shape[-1] == body[0].shape[-1] else None)
        else:
            y = torch.sigmoid(self.ro_out(feats)).squeeze(-1)
        spk_cat = torch.stack([b for b in body if b is not None and b.shape[-1] == body[0].shape[-1]], 0)
        return (y, spk_cat)

    def dense_macs_per_step(self):
        return 0

class LSTMRegressor(nn.Module):
    """Plain LSTM SoC baseline (Chemali et al.)."""

    def __init__(self, cfg, n_channels):
        super().__init__()
        self.lstm = nn.LSTM(n_channels, cfg.hidden, num_layers=cfg.n_layers, batch_first=True)
        self.head = nn.Linear(cfg.hidden, 1)

    def forward(self, x, mask=None, **k):
        (h, _) = self.lstm(x)
        return (torch.sigmoid(self.head(h)).squeeze(-1), None)

class TCNRegressor(nn.Module):
    """Small causal TCN."""

    def __init__(self, cfg, n_channels, kernel=3, levels=4):
        super().__init__()
        layers = []
        d = n_channels
        for l in range(levels):
            dil = 2 ** l
            pad = (kernel - 1) * dil
            layers += [nn.Conv1d(d, cfg.hidden, kernel, padding=pad, dilation=dil), _Chomp(pad), nn.ReLU()]
            d = cfg.hidden
        self.net = nn.Sequential(*layers)
        self.head = nn.Linear(cfg.hidden, 1)

    def forward(self, x, mask=None, **k):
        h = self.net(x.transpose(1, 2)).transpose(1, 2)
        return (torch.sigmoid(self.head(h)).squeeze(-1), None)

class _Chomp(nn.Module):

    def __init__(self, c):
        super().__init__()
        self.c = c

    def forward(self, x):
        return x[:, :, :-self.c] if self.c > 0 else x

class PhysSoCRegressor(nn.Module):
    """PhysSoC — physics-structured spiking complementary filter for SoC (Option B).

    Embeds the actual physics of SoC estimation instead of leaving a generic LIF to
    discover it:
      * COULOMB pathway — an accumulator membrane in SoC-space, initialized at the
        load-compensated OCV anchor and DECREASED by the discharge magnitude each
        step: a_t = a_{t-1} - g * load_t  (load = 1 - I_norm). Coulomb counting; an
        ENSEMBLE of H units with different gains g_i + a light readout makes the
        combination robust to any single g being slightly off.
      * LOAD-COMPENSATED OCV anchor — the failure of the earlier version was that
        OCV(V) is biased under load (V sags ~I*R, so OCV(V) under-reads SoC) and the
        eVTOL discharge has almost no rest, so corrections dragged the estimate down.
        Fix (standard ECM observer): recover the rest-voltage before mapping to SoC,
        o_t = OCV( V_t + R_hat * load_t ).  R_hat is a learned internal resistance;
        V + R_hat*load adds the IR sag back, so the anchor is unbiased under load and
        corrections pull toward the TRUE SoC everywhere (no rest needed).
      * INNOVATION-DRIVEN SPARSE CORRECTION — each unit fires when its Coulomb
        estimate has drifted from the (now unbiased) anchor beyond a learned
        threshold; the spike nudges the accumulator toward the anchor. This is the
        observer's correction term, event-driven -> sparse spikes. The correction is
        also what stabilizes the integrator (feedback fixes offset/gain drift), so
        the same fix cures BOTH the under-load bias and the seed instability.
      * SoC is read from the accumulator membrane (membrane-potential decoder).

    This is a spiking ECM/Kalman-style observer: Coulomb predict + voltage-model
    correct. ECM observers routinely reach <2% SoC; the spiking form keeps the
    correction event-driven. No adaptive-tau (that was shown to be a non-lever here).
    """

    def __init__(self, cfg, n_channels):
        super().__init__()
        H = cfg.hidden
        self.H = H
        self.log_g = nn.Parameter(torch.full((H,), math.log(0.005)) + 0.1 * torch.randn(H))
        self.log_R = nn.Parameter(torch.tensor(-0.5))
        self.ocv = nn.Sequential(nn.Linear(1, 16), nn.Tanh(), nn.Linear(16, H))
        self.log_step = nn.Parameter(torch.full((H,), math.log(0.3)))
        self.log_thr = nn.Parameter(torch.full((H,), math.log(0.05)))
        self.readout = nn.Linear(H, 1)
        nn.init.constant_(self.readout.weight, 1.0 / H)
        nn.init.constant_(self.readout.bias, 0.0)

    def _anchor(self, v_t, load_t, R):
        vc = v_t + R * load_t
        return torch.sigmoid(self.ocv(vc))

    def forward(self, x, mask=None, return_spikes=False):
        (B, T, C) = x.shape
        V = x[..., 0]
        I = x[..., 1]
        load = 1.0 - I
        M = mask if mask is not None else torch.ones_like(load)
        g = self.log_g.exp()
        step = self.log_step.exp()
        R = nn.functional.softplus(self.log_R)
        thr = self.log_thr.exp()
        a = self._anchor(V[:, 0:1], load[:, 0:1], R)
        (outs, spikes) = ([], [])
        for t in range(T):
            m = M[:, t].unsqueeze(-1)
            a = a - g * load[:, t].unsqueeze(-1) * m
            o = self._anchor(V[:, t:t + 1], load[:, t:t + 1], R)
            r = o - a
            prob = torch.sigmoid(4.0 * (r.abs() - thr)).clamp(0, 1)
            spk = spike_stochastic(prob, self.training) * m
            a = a + spk * r * step
            outs.append(self.readout(a).squeeze(-1))
            spikes.append(spk)
        y = torch.stack(outs, 1)
        spk_cat = torch.stack(spikes, 1).unsqueeze(0)
        return (y, spk_cat)

    def matmul_macs_per_step(self):
        return 0

def build_model(name, cfg, n_channels):
    if name.startswith('neuro'):
        return NeuroSNN(cfg, n_channels, ro_mode='spiking' if 'spk' in name else 'linear', recurrent='rec' in name)
    cou = '_cou' in name
    rf = '_rf' in name
    ps = '_ps' in name
    anc = '_anc' in name
    ocv = '_ocv' in name
    base = name.replace('_cou', '').replace('_rf', '').replace('_ps', '').replace('_anc', '').replace('_ocv', '')
    if base in SNN_MODES:
        return SNNRegressor(cfg, n_channels, mode=base, coulomb=cou, rf=rf, ps=ps, anc=anc, ocv=ocv)
    if base == 'phys':
        return PhysSoCRegressor(cfg, n_channels)
    if base == 'lstm':
        return LSTMRegressor(cfg, n_channels)
    if base == 'tcn':
        return TCNRegressor(cfg, n_channels)
    raise ValueError(name)

def masked_mse(pred, target, mask):
    e = (pred - target) ** 2 * mask
    return e.sum() / mask.sum().clamp(min=1)
