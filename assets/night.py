def make_locked_cfg():
    c = Config()
    c.hidden = 128
    c.pop_centers = 12
    c.n_layers = 1
    c.max_seq_len = 512
    c.max_cycles_per_cell = 300
    c.task = 'soc'
    c.target_scale = c.soc_scale
    c.lambda_sweep = (0.0,)
    c.smoke_synthetic = False
    if night.smoke:
        (c.n_epochs, c.patience) = (2, 0)
        (c.max_seq_len, c.max_cycles_per_cell, c.hidden, c.batch_size) = (64, 20, 24, 8)
    return c

class NightSNN(NeuroSNN):

    def __init__(self, cfg_, n_channels, ro_mode='linear', recurrent=False):
        super().__init__(cfg_, n_channels, ro_mode=ro_mode, recurrent=recurrent)
        kind = getattr(cfg_, 'neuron_type', 'hazard')
        if kind in _NIGHT_BACKBONES:
            self.neu = nn.ModuleList([_NIGHT_BACKBONES[kind](cfg_.hidden, beta=cfg_.beta) for _ in range(cfg_.n_layers)])

def _night_build(name, cfg_, n_channels):
    if name.startswith('neuro') and getattr(cfg_, 'neuron_type', 'hazard') in _NIGHT_BACKBONES:
        return NightSNN(cfg_, n_channels, ro_mode='spiking' if 'spk' in name else 'linear', recurrent='rec' in name)
    return _NIGHT_PREV_BUILD(name, cfg_, n_channels)

def _method_cfg(bname, ntype):
    c = make_locked_cfg()
    if ntype:
        c.neuron_type = ntype
    if bname in ('lstm', 'tcn'):
        w = grid_winner(bname)
        if w is None:
            return None
        (c.lr, c.weight_decay) = (w['lr'], w['wd'])
    return c
