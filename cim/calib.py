"""Estimation and correction of split-ratio and interleaved-ADC errors.

Measurement model for column group g converted by ADC a (codes y, nominal features u_b):
    y = h_ga * sum_b rho_gb * u_gb + o_ga + e,   with sum_b rho_gb = 1 (fixes the scale)
where u_gb = sum_i (X_i/15) * w_ib / N is what an ideal bit column would produce,
h_ga = g_ga * 2^B / FS is the ADC gain, and e collects unit-capacitor mismatch, noise and
ADC nonlinearity. Both ADCs of a group see the same split ratios rho_g, so the 2x4 matrix
P_ab = h_a * rho_b is rank one; the joint estimator uses that structure.

Methods
- none      : nominal values (no calibration)
- adc_only  : per-ADC scalar gain and offset, nominal ratios (scale-and-bias calibration)
- separate  : per-ADC unconstrained 4-gain fit, ratios averaged afterwards
- joint     : rank-one fit with ratios shared by both ADCs

The estimated ratios are only useful together with weight remapping (choose_codes).
Offset-binary storage makes code 7 (0111) and code 8 (1000) depend on different bit
fractions, so ratio errors give small negative weights a large error. Reconstructing with
the estimated code-8 value alone does not fix that and measured worse than adc_only, so
estimated ratios are always used with remapping, never in reconstruction alone.
"""
from dataclasses import dataclass

import torch

from .hw import NOMINAL_RHO, weight_bits

CODES = torch.arange(16)
CODE_BITS = weight_bits(CODES).T          # (16, 4)


@dataclass
class Correction:
    gain: torch.Tensor    # (G, 2)  relative ADC gain (ideal 1)
    offset: torch.Tensor  # (G, 2)  LSB
    rho: torch.Tensor     # (G, 4)  normalised split ratios (ideal 2^b/15)

    @staticmethod
    def nominal(n_groups):
        return Correction(torch.ones(n_groups, 2), torch.zeros(n_groups, 2),
                          NOMINAL_RHO.repeat(n_groups, 1))

    def code_values(self):
        """Effective value of every weight code in every group, (G, 16); ideal = code."""
        return 15.0 * self.rho @ CODE_BITS.T


# mean of V for fully dense random patterns: E[X]/15 * E[Wc]/15 = (8/15) * (7.5/15)
_DENSE_MEAN_V = (8 / 15) * (7.5 / 15)


def calibration_patterns(cfg, n_vec, seed, fs=1.0):
    """Random calibration weights per group and inputs with random density, so that the
    four bit-column sums vary independently. The density is scaled so that the patterns
    span the ADC range set by fs instead of saturating it."""
    gen = torch.Generator().manual_seed(seed)
    wc = torch.randint(0, 16, (cfg.n_rows, cfg.n_groups), generator=gen)
    max_density = min(1.0, 0.9 * fs / _DENSE_MEAN_V)
    density = torch.rand(n_vec, 1, generator=gen) * max_density
    active = torch.rand(n_vec, cfg.n_rows, generator=gen) < density
    x = torch.randint(1, 16, (n_vec, cfg.n_rows), generator=gen) * active
    adc_idx = torch.arange(n_vec) % 2
    return x, wc, adc_idx


def nominal_features(x, wc, n_rows):
    """u (n, G, 4): bit-column sums of an ideal array."""
    bits = weight_bits(wc)                                    # (4, N, G)
    xf = x.float() / 15.0
    return torch.stack([xf @ bits[b] for b in range(4)], dim=-1) / n_rows


def measure(chip, n_vec, fs, seed=1):
    """Run the calibration patterns on a chip. Returns (u, y, adc_idx, valid), where
    valid marks readings that are not clipped at the lowest or highest code."""
    cfg = chip.cfg
    x, wc, adc_idx = calibration_patterns(cfg, n_vec, seed, fs)
    groups = torch.arange(cfg.n_groups)
    y = chip.convert(x, wc, groups, adc_idx, fs)
    valid = ((y > 0) & (y < 2 ** cfg.adc_bits - 1)).float()
    return nominal_features(x, wc, cfg.n_rows), y, adc_idx, valid


def _lstsq(a, b):
    """Batched least squares a (G, n, k) @ sol = b (G, n) -> sol (G, k)."""
    return torch.linalg.lstsq(a.double(), b.double().unsqueeze(-1)).solution.squeeze(-1).float()


def _split(u, y, adc_idx, valid):
    """Per-ADC views: features (G, n_a, 4), codes (G, n_a) and the validity mask (G, n_a).
    Clipped readings are removed by zeroing their rows, which drops them from every
    least-squares fit below (the constant column is multiplied by the mask as well)."""
    out = []
    for a in (0, 1):
        m = adc_idx == a
        va = valid[m].T
        out.append((u[m].transpose(0, 1) * va[..., None], y[m].T * va, va))
    return out


def fit_adc_only(u, y, adc_idx, valid, fs, adc_bits):
    scale = 2 ** adc_bits / fs
    g_n = u.shape[1]
    gain, offset = torch.ones(g_n, 2), torch.zeros(g_n, 2)
    for a, (ua, ya, va) in enumerate(_split(u, y, adc_idx, valid)):
        s = ua @ NOMINAL_RHO
        sol = _lstsq(torch.stack([s, va], -1), ya)
        gain[:, a], offset[:, a] = sol[:, 0] / scale, sol[:, 1]
    return Correction(gain, offset, NOMINAL_RHO.repeat(g_n, 1))


def fit_separate(u, y, adc_idx, valid, fs, adc_bits):
    scale = 2 ** adc_bits / fs
    g_n = u.shape[1]
    gain, offset, rhos = torch.ones(g_n, 2), torch.zeros(g_n, 2), []
    for a, (ua, ya, va) in enumerate(_split(u, y, adc_idx, valid)):
        sol = _lstsq(torch.cat([ua, va[..., None]], -1), ya)
        p = sol[:, :4]
        h = p.sum(1)
        gain[:, a], offset[:, a] = h / scale, sol[:, 4]
        rhos.append(p / h[:, None])
    return Correction(gain, offset, (rhos[0] + rhos[1]) / 2)


def fit_joint(u, y, adc_idx, valid, fs, adc_bits, iters=15):
    """Alternating least squares for the rank-one model with shared ratios."""
    scale = 2 ** adc_bits / fs
    init = fit_separate(u, y, adc_idx, valid, fs, adc_bits)
    rho = init.rho.clone()
    h = init.gain * scale
    off = init.offset.clone()
    parts = _split(u, y, adc_idx, valid)
    for _ in range(iters):
        # ratios given ADC gains and offsets: stack both ADCs' samples
        a_mat = torch.cat([h[:, a, None, None] * ua for a, (ua, _, _) in enumerate(parts)], 1)
        b_vec = torch.cat([ya - off[:, a, None] * va for a, (_, ya, va) in enumerate(parts)], 1)
        rho = _lstsq(a_mat, b_vec)
        s = rho.sum(1, keepdim=True)
        rho = rho / s
        h = h * s
        # ADC gain and offset given ratios
        for a, (ua, ya, va) in enumerate(parts):
            z = ua @ rho.unsqueeze(-1)
            sol = _lstsq(torch.cat([z, va[..., None]], -1), ya)
            h[:, a], off[:, a] = sol[:, 0], sol[:, 1]
    return Correction(h / scale, off, rho)


FITS = {"adc_only": fit_adc_only, "separate": fit_separate, "joint": fit_joint}


def calibrate(chip, method, n_vec, fs, seed=1):
    if method == "none":
        return Correction.nominal(chip.cfg.n_groups)
    u, y, adc_idx, valid = measure(chip, n_vec, fs, seed)
    return FITS[method](u, y, adc_idx, valid, fs, chip.cfg.adc_bits)


# ---- correction applied to a conversion -------------------------------------
def reconstruct(codes, x_codes, groups, adc_idx, corr: Correction, fs, cfg, zero_code=8):
    """Digital reconstruction of the MAC sum_i X_i * w_i from ADC codes.
    The ADC gain and offset are removed; for offset binary (zero_code=8) the estimated
    value of code 8 (the stored zero) times sum X is then subtracted. With zero_code=None
    the unsigned MAC is returned (differential storage, one half at a time)."""
    a = adc_idx.long()[:, None]
    g = torch.as_tensor(groups)[None, :]
    v = (codes - corr.offset[g, a]) / (corr.gain[g, a] * 2 ** cfg.adc_bits / fs)
    unsigned = v * 225.0 * cfg.n_rows
    if zero_code is None:
        return unsigned
    zero = corr.code_values()[groups, zero_code]                     # (Gs,)
    return unsigned - x_codes.float().sum(1, keepdim=True) * zero[None, :]


def choose_codes(target, rho):
    """Weight codes for signed targets (any shape S, in code units) given split ratios
    rho with shape S + (4,). Picks the code whose effective signed value is nearest.
    With nominal rho this is round-to-nearest with clipping to [-8, 7]."""
    vals = 15.0 * rho @ CODE_BITS.T                          # S + (16,)
    signed = vals - vals[..., 8:9]
    return (signed - target.unsqueeze(-1)).abs().argmin(-1)


def nominal_codes(target):
    return torch.clamp(torch.round(target), -8, 7).long() + 8


# ---- weight encodings ---------------------------------------------------------
# "ob"  : offset binary, one column group per logical column, w = code - 8.
# "diff": differential, a positive and a negative column group per logical column,
#         w = code_pos - code_neg with at most one of them non-zero (magnitudes 0..8).
ENCODINGS = {"ob": 1, "diff": 2}


def layout(encoding, n_cols, base=0):
    """Physical groups and signs of each part: [(groups, sign, zero_code), ...]."""
    g = torch.arange(n_cols) + base
    if encoding == "ob":
        return [(g, 1.0, 8)]
    return [(g, 1.0, None), (g + n_cols, -1.0, None)]


def encode(encoding, target, rho=None):
    """Stored codes for float targets (N, C). rho: per-part (C, 4) estimated ratios for
    remapping, or None for plain rounding. Returns one (N, C) code tensor per part."""
    n = target.shape[0]
    if encoding == "ob":
        if rho is None:
            return [nominal_codes(target)]
        return [choose_codes(target, rho[0][None].expand(n, -1, -1))]
    if rho is None:
        r = torch.clamp(torch.round(target), -8, 7).long()
        return [r.clamp(min=0), (-r).clamp(min=0)]
    vp = 15.0 * rho[0] @ CODE_BITS.T                           # (C, 16)
    vn = 15.0 * rho[1] @ CODE_BITS.T
    # candidates: +vp[c] for c = 0..7 (code_neg = 0), -vn[c] for c = 1..8 (code_pos = 0)
    cand = torch.cat([vp[:, :8], -vn[:, 1:9]], dim=1)         # (C, 16)
    k = (cand[None] - target.unsqueeze(-1)).abs().argmin(-1)  # (N, C)
    pos = torch.where(k < 8, k, torch.zeros_like(k))
    neg = torch.where(k >= 8, k - 7, torch.zeros_like(k))
    return [pos, neg]
