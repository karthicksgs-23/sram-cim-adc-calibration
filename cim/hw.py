"""Behavioural model of a charge-domain SRAM CIM macro with binary-weighted split
MAC-cell charge sharing (BSMC-CS) and a ping-pong pair of SAR ADCs per column group.

Units
- Inputs X are integer codes 0..15; the cell sees x = X/15.
- Weight codes Wc are unsigned 0..15 (offset binary: signed w = Wc - 8), stored bit-sliced.
- The ideal common-node voltage, normalised to the full-scale of the array, is
  V = sum_i X_i * Wc_i / (225 * N), so V lies in [0, 1].
- ADC codes are integers 0..2^B-1; FS is the fraction of the array full-scale that maps
  to the ADC full-scale (the ADC reference is set per layer).

See README.md for the modelling assumptions A1-A7.
"""
from dataclasses import dataclass, replace

import torch

N_BITS_W = 4
BIT_WEIGHTS = torch.tensor([1.0, 2.0, 4.0, 8.0])
NOMINAL_RHO = BIT_WEIGHTS / 15.0


@dataclass(frozen=True)
class HWConfig:
    n_rows: int = 64           # N: rows accumulated per conversion
    n_groups: int = 512        # physical column groups (4 bit columns each)
    adc_bits: int = 8
    sigma_cell: float = 0.01   # unit-capacitor mismatch, relative (1 sigma)
    line_par: float = 0.005    # fixed parasitic per split node, relative to N unit caps
    sigma_ratio: float = 0.0   # extra random error per split fraction, relative
    sum_par: float = 0.05      # common-node parasitic, relative to the total split capacitance
    sigma_ci: float = 1.0      # charge-injection offset per column group, LSB
    sigma_ktc: float = 0.2     # kT/C sampling noise, LSB rms
    sigma_gain: float = 0.02   # gain error per ADC, relative
    sigma_offset: float = 2.0  # offset per ADC, LSB
    sigma_dac: float = 0.005   # SAR unit-capacitor mismatch, relative
    sigma_cmp: float = 0.3     # comparator noise, LSB rms
    # Offsets and noise above are fixed in volts. They are given in LSB of an ADC whose
    # range is fs_ref of the array full scale; at another range fs they scale by fs_ref/fs.
    fs_ref: float = 0.1

    def noise_scale(self, fs):
        return self.fs_ref / fs

    def ideal(self):
        """The same macro with every non-ideality removed."""
        return replace(self, sigma_cell=0.0, line_par=0.0, sigma_ratio=0.0, sum_par=0.0,
                       sigma_ci=0.0, sigma_ktc=0.0, sigma_gain=0.0, sigma_offset=0.0,
                       sigma_dac=0.0, sigma_cmp=0.0)


def split_sizes(n_rows):
    if n_rows % 8:
        raise ValueError("n_rows must be a multiple of 8 for a 4-bit binary split")
    return [n_rows // 8, n_rows // 4, n_rows // 2, n_rows]


def weight_bits(wc):
    """(..., ) integer codes -> (4, ...) float bit planes, LSB first."""
    wc = wc.long()
    return torch.stack([((wc >> b) & 1).float() for b in range(N_BITS_W)])


def split_ratios(cap, cfg, rand=None):
    """Effective binary weights rho (G, 4) from cell capacitances cap (G, 4, N)."""
    n = cfg.n_rows
    c_eff = torch.stack([cap[:, b, :k].sum(-1) for b, k in enumerate(split_sizes(n))], dim=1)
    if rand is not None:
        c_eff = c_eff * (1 + rand)
    c_eff = c_eff + cfg.line_par * n
    total = c_eff.sum(1, keepdim=True) * (1 + cfg.sum_par)
    return c_eff / total


class Chip:
    """One Monte Carlo instance of the macro. All static errors are drawn once here."""

    def __init__(self, cfg: HWConfig, seed: int = 0):
        self.cfg = cfg
        gen = torch.Generator().manual_seed(seed)
        self._noise_gen = torch.Generator().manual_seed(seed + 10_000_019)
        g, n, b = cfg.n_groups, cfg.n_rows, cfg.adc_bits

        def randn(*shape):
            return torch.randn(*shape, generator=gen)

        self.cap = 1 + cfg.sigma_cell * randn(g, N_BITS_W, n)
        self.colsum = self.cap.sum(-1)                       # (G, 4)
        rho = split_ratios(self.cap, cfg, cfg.sigma_ratio * randn(g, N_BITS_W))
        # The designer sets the ADC reference for the nominal (extracted) gain of the
        # split network, so systematic common gain is removed but ratio errors are not.
        nominal = split_ratios(torch.ones(1, N_BITS_W, n), cfg).sum()
        self.rho = rho / nominal                             # (G, 4), ideal 2^b/15
        self.ci = cfg.sigma_ci * randn(g)                    # (G,)
        self.gain = 1 + cfg.sigma_gain * randn(g, 2)         # (G, 2)
        self.offset = cfg.sigma_offset * randn(g, 2)         # (G, 2)
        units = 2.0 ** torch.arange(b, dtype=torch.float32)  # SAR CDAC, LSB first
        self.dac = units + cfg.sigma_dac * units.sqrt() * randn(g, 2, b)  # (G, 2, B)

    # ---- analog part -------------------------------------------------------
    def analog(self, x_codes, wc, groups):
        """Common-node voltage V (P, len(groups)) for inputs x_codes (P, N) and
        weight codes wc (N, len(groups)) stored in physical groups `groups`."""
        x = x_codes.float() / 15.0
        bits = weight_bits(wc)                               # (4, N, Gs)
        cap = self.cap[groups]                               # (Gs, 4, N)
        v = 0.0
        for b in range(N_BITS_W):
            u_b = x @ (cap[:, b, :].T * bits[b]) / self.colsum[groups, b]
            v = v + self.rho[groups, b] * u_b
        return v

    # ---- conversion --------------------------------------------------------
    def adc(self, v, groups, adc_idx, fs):
        """Convert V (P, Gs) with ADC adc_idx (P,) of each group; returns codes (P, Gs)."""
        cfg = self.cfg
        full = 2 ** cfg.adc_bits
        a = adc_idx.long()[:, None]
        gsel = torch.as_tensor(groups)[None, :]
        k_n = cfg.noise_scale(fs)
        lsb = v / fs * full * self.gain[gsel, a] + k_n * (self.offset[gsel, a] + self.ci[gsel])
        if cfg.sigma_ktc:
            lsb = lsb + k_n * cfg.sigma_ktc * torch.randn(lsb.shape, generator=self._noise_gen)
        dac = self.dac[gsel, a]                              # (P, Gs, B)
        # SAR search; the +0.5 makes an ideal converter round to nearest.
        target = lsb + 0.5
        acc = torch.zeros_like(lsb)
        code = torch.zeros_like(lsb)
        for k in reversed(range(cfg.adc_bits)):
            trial = acc + dac[..., k]
            cmp = target
            if cfg.sigma_cmp:
                cmp = cmp + k_n * cfg.sigma_cmp * torch.randn(lsb.shape, generator=self._noise_gen)
            keep = (cmp >= trial).float()
            acc = acc + keep * dac[..., k]
            code = code + keep * 2 ** k
        return code

    def convert(self, x_codes, wc, groups, adc_idx, fs):
        return self.adc(self.analog(x_codes, wc, groups), groups, adc_idx, fs)

    def subset(self, groups):
        """A view of some column groups as a chip of their own (shares the noise source)."""
        groups = torch.as_tensor(groups)
        sub = Chip.__new__(Chip)
        sub.cfg = replace(self.cfg, n_groups=len(groups))
        sub._noise_gen = self._noise_gen
        for name in ("cap", "colsum", "rho", "ci", "gain", "offset", "dac"):
            setattr(sub, name, getattr(self, name)[groups])
        return sub

    # ---- fast path for network inference -------------------------------------
    def analog_matrix(self, wc, groups):
        """A (N, Gs) such that analog(x, wc, groups) == (x/15) @ A. Weights are
        stationary, so a layer's analog behaviour is one fixed matrix per chip."""
        bits = weight_bits(wc)                               # (4, N, Gs)
        cap = self.cap[groups]                               # (Gs, 4, N)
        a = 0.0
        for b in range(N_BITS_W):
            a = a + (self.rho[groups, b] / self.colsum[groups, b]) * cap[:, b, :].T * bits[b]
        return a

    def adc_one(self, v, groups, a, fs, gen):
        """Like adc() but every row uses the same ADC a of each group (v: (P, Gs)).
        Noise comes from `gen`, so network runs are reproducible per chip."""
        cfg = self.cfg
        k_n = cfg.noise_scale(fs)
        lsb = v / fs * 2 ** cfg.adc_bits * self.gain[groups, a] \
            + k_n * (self.offset[groups, a] + self.ci[groups])
        if cfg.sigma_ktc:
            lsb = lsb + k_n * cfg.sigma_ktc * torch.randn(lsb.shape, generator=gen)
        dac = self.dac[groups, a]
        target = lsb + 0.5
        acc = torch.zeros_like(lsb)
        code = torch.zeros_like(lsb)
        for k in reversed(range(cfg.adc_bits)):
            trial = acc + dac[:, k]
            cmp = target
            if cfg.sigma_cmp:
                cmp = cmp + k_n * cfg.sigma_cmp * torch.randn(lsb.shape, generator=gen)
            keep = cmp >= trial
            acc = torch.where(keep, trial, acc)
            code = code + keep * float(2 ** k)
        return code


def ideal_mac(x_codes, wc):
    """Exact unsigned MAC sum_i X_i * Wc_i, shape (P, Gs)."""
    return x_codes.float() @ wc.float()
