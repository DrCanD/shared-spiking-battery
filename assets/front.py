class FrontWrap(nn.Module):
    _augment = NeuroSNN._augment
    _lowpass = NeuroSNN._lowpass

    def __init__(self, inner, cfg):
        super().__init__()
        self.inner = inner
        self.aug_noise = bool(getattr(cfg, 'aug_noise', False))
        self.aug_v_norm = float(cfg.aug_v_norm)
        self.aug_i_norm = float(cfg.aug_i_norm)
        self.aug_impulse_p = float(cfg.aug_impulse_p)
        self.aug_impulse_amp = float(cfg.aug_impulse_amp)
        self.input_lp_alpha = float(getattr(cfg, 'input_lp_alpha', 0.0))

    def forward(self, x, mask=None, **k):
        if self.training and self.aug_noise:
            x = self._augment(x)
        if self.input_lp_alpha > 0.0:
            x = self._lowpass(x)
        return self.inner(x, mask)

class FeatWrap(FrontWrap):
    _coulomb_channel = NeuroSNN._coulomb_channel
    _deriv_channels = NeuroSNN._deriv_channels

    def __init__(self, inner, cfg):
        super().__init__(inner, cfg)
        self.charge_betas = list(cfg.charge_betas)
        self.cou_scale = cfg.max_seq_len * 0.4
        self.deriv_horizons = list(cfg.deriv_horizons)
        self.deriv_gain = float(cfg.deriv_gain)

    @staticmethod
    def n_extra(cfg):
        return len(cfg.charge_betas) + 2 * len(cfg.deriv_horizons)

    def forward(self, x, mask=None, **k):
        if self.training and self.aug_noise:
            x = self._augment(x)
        if self.input_lp_alpha > 0.0:
            x = self._lowpass(x)
        x = torch.cat([x, self._coulomb_channel(x, mask), self._deriv_channels(x, mask)], dim=-1)
        return self.inner(x, mask)

def _fa_build(name, cfg_, n_channels):
    if name.endswith('_front'):
        return FrontWrap(_fa_build(name[:-len('_front')], cfg_, n_channels), cfg_)
    if name.endswith('_feat'):
        return FeatWrap(_fa_build(name[:-len('_feat')], cfg_, n_channels + FeatWrap.n_extra(cfg_)), cfg_)
    if name == 'neuro_lin_ff' and getattr(cfg_, 'neuron_type', '') == 'plainlif':
        return NeuroSNN(cfg_, n_channels, ro_mode='linear', recurrent=False)
    return _BUILD_ORIG_FA(name, cfg_, n_channels)

def _set_front(c, aug, lp):
    if aug <= 0.0:
        c.aug_noise = False
    else:
        c.aug_noise = True
        c.aug_v_norm *= aug
        c.aug_i_norm *= aug
        c.aug_impulse_amp *= aug
    c.input_lp_alpha = float(lp)
    return c

def make_cfg(family, p):
    """family: 'snn' (NS2 core, architecture fixed) or '<lstm|tcn|tcn32>_feat'; p: searched values."""
    aug = float(p['aug']) if float(p['aug']) >= 0.05 else 0.0
    if family in ('snn', 'snn_alif'):
        c = _method_cfg('neuro_lin_ff', 'nslif' if family == 'snn' else 'alif')
        bname = 'neuro_lin_ff'
        c.dropout = float(p['dropout'])
        c.beta = float(p['beta'])
        c.readout_betas = (float(p['ro1']), float(p['ro2']), float(p['ro3']))
        c.delta_thresholds = tuple((float(v) * float(p['dscale']) for v in _DEF.delta_thresholds))
        c.pop_width = float(p['pop_width'])
    else:
        kind = family[:-len('_feat')]
        if kind == 'tcn32':
            c = make_locked_cfg()
            c.hidden = 32
            bname = 'tcn_feat'
        else:
            c = make_locked_cfg()
            bname = kind + '_feat'
    (c.lr, c.weight_decay, c.batch_size) = (float(p['lr']), float(p['wd']), int(p['batch']))
    c.charge_betas = (1.0, float(p['cb2']), float(p['cb3']))
    c.deriv_gain = float(p['dgain'])
    c = _set_front(c, aug, float(p['lp']))
    c.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    assert c.hidden == (32 if family == 'tcn32_feat' else _DEF.hidden) and len(c.delta_thresholds) == len(_DEF.delta_thresholds) and (c.pop_centers == _DEF.pop_centers) and (len(c.charge_betas) == len(_DEF.charge_betas)), 'architecture must stay fixed'
    return (c, bname)
