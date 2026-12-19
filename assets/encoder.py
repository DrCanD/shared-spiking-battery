class SpikeEncoderVFine(nn.Module):
    """the SNN encoder with a finer population code on input channel 0 (the cell voltage): n_v centres instead of K, width
    scaled by (K - 1) / (n_v - 1), so the same number of units fires per value. Delta lines and the other channels are those
    of the base encoder. Output order = the base order with channel 0 first in the population block:
    [up (C*Kd), down (C*Kd), population of channel 0 (n_v), population of channels 1 .. C-1 ((C-1)*K)].
    With n_v = K the output equals the base encoder output exactly (self-test)."""

    def __init__(self, base, n_v):
        super().__init__()
        self.register_buffer('theta', base.theta.detach().clone())
        self.register_buffer('centers', base.centers.detach().clone())
        K = int(base.centers.numel())
        self.n_v = int(n_v)
        self.pop_width = float(base.pop_width)
        self.register_buffer('centers_v', torch.linspace(0, 1, self.n_v).float())
        self.pop_width_v = self.pop_width * (K - 1) / (self.n_v - 1)

    def n_out(self, C):
        return C * 2 * int(self.theta.numel()) + self.n_v + (C - 1) * int(self.centers.numel())

    def forward(self, x, mask=None):
        (B, T, C) = x.shape
        (Kd, Kp) = (self.theta.numel(), self.centers.numel())
        ref = x[:, 0, :].unsqueeze(-1).expand(B, C, Kd).clone()
        th = self.theta.view(1, 1, Kd)
        cen = self.centers.view(1, 1, Kp)
        cv = self.centers_v.view(1, 1, self.n_v)
        two_s2 = 2.0 * self.pop_width ** 2
        two_v2 = 2.0 * self.pop_width_v ** 2
        out = []
        for t in range(T):
            xt = x[:, t, :].unsqueeze(-1)
            up = (xt - ref >= th).float()
            dn = (ref - xt >= th).float()
            ref = ref + th * up - th * dn
            pv = (torch.exp(-(xt[:, :1] - cv) ** 2 / two_v2) >= 0.5).float()
            po = (torch.exp(-(xt[:, 1:] - cen) ** 2 / two_s2) >= 0.5).float()
            out.append(torch.cat([up.reshape(B, C * Kd), dn.reshape(B, C * Kd), pv.reshape(B, self.n_v), po.reshape(B, (C - 1) * Kp)], -1))
        spikes = torch.stack(out, 1)
        if mask is not None:
            spikes = spikes * mask.unsqueeze(-1)
        return spikes
_MAKE_CFG_PRE_ENC = make_cfg

def make_cfg(family, p):
    (c, bname) = _MAKE_CFG_PRE_ENC(family, p)
    nv = int(p.get('enc_v_centers', 0) or 0)
    if nv:
        if family != 'snn':
            raise ValueError('enc_v_centers is a setting of the SNN encoder')
        if nv < 2:
            raise ValueError(f'enc_v_centers {nv}: needs at least 2')
        c.enc_v_centers = nv
    if 'arch' in p:
        c.arch = str(p['arch'])
    return (c, bname)
_BUILD_PRE_ENC = _fa_build

def _enc_build(name, cfg_, n_channels):
    m = _BUILD_PRE_ENC(name, cfg_, n_channels)
    nv = int(getattr(cfg_, 'enc_v_centers', 0) or 0)
    if not nv:
        return m
    if not (hasattr(m, 'enc') and type(m.enc).__name__ == 'SpikeEncoder' and (len(m.syn) == 1)):
        raise RuntimeError(f'enc_v_centers: expected the SNN with one SpikeEncoder and one input synapse, got {type(m).__name__}')
    exp_ = int(m.enc.expansion)
    C_all = int(m.syn[0].in_features) // exp_
    assert C_all * exp_ == int(m.syn[0].in_features), 'input synapse width is not channels x lines per channel'
    enc = SpikeEncoderVFine(m.enc, nv)
    H = int(m.syn[0].out_features)
    m.enc = enc
    m.syn[0] = nn.Linear(enc.n_out(C_all), H)
    return m
build_model = _enc_build
