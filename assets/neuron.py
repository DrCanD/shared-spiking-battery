class _NSLIF_N(nn.Module):

    def __init__(self, size, beta=0.95, threshold=1.0, recurrent=False, order=2, umax=8.0):
        super().__init__()
        assert not recurrent
        (self.size, self.thr, self.order, self.umax) = (size, threshold, order, umax)
        lb = math.log(beta / (1 - beta))
        self.raw_a = nn.Parameter(torch.full((order, size), lb))
        self.g = nn.Parameter(torch.full((order - 1, size), 0.5413))
        self.k = nn.Parameter(torch.full((order, size), 0.5413))

    def forward(self, x, drive=None):
        (B, T, _) = x.shape
        a = _sig_(self.raw_a)
        g = _sp_(self.g)
        k = _sp_(self.k)
        u = [x.new_zeros(B, self.size) for _ in range(self.order)]
        s = x.new_zeros(B, self.size)
        out = []
        for t in range(T):
            fb = s
            u[0] = (a[0] * u[0] + x[:, t] - k[0] * self.thr * fb).clamp(-self.umax, self.umax)
            for j in range(1, self.order):
                u[j] = (a[j] * u[j] + g[j - 1] * u[j - 1] - k[j] * self.thr * fb).clamp(-self.umax, self.umax)
            s = FS_(u[-1] - self.thr, 0.0)
            out.append(s)
        return torch.stack(out, 1)
