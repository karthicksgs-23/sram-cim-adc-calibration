"""Run a trained W4A4 network on a simulated chip.

Mapping (weight-stationary, assumption A3): a layer with K = Cin*k*k inputs is split into
ceil(K/N) row chunks of N rows; every (chunk, output channel) pair is one logical column,
stored in one column group (offset binary) or two (differential). Partial sums of the
chunks are converted separately and added digitally after reconstruction, as is usual
in CIM macros. Output positions alternate between the two ADCs of each group (ping-pong).
Each layer has its own ADC range (FS, set at design time from the nominal model) and is
calibrated on its own groups.
"""
import math
from dataclasses import replace

import torch
import torch.nn.functional as F

from .calib import Correction, calibrate, encode, layout
from .hw import Chip
from .qnn import qconvs


def _layer_targets(m, n_rows):
    """Float targets (N, n_chunks*Cout), column index = chunk*Cout + out_channel."""
    t, _ = m.w_target()
    cout = t.shape[0]
    t = t.detach().reshape(cout, -1)                       # (Cout, K)
    k = t.shape[1]
    n_chunks = math.ceil(k / n_rows)
    t = F.pad(t, (0, n_chunks * n_rows - k))               # zero weights in unused rows
    t = t.reshape(cout, n_chunks, n_rows).permute(2, 1, 0)  # (N, chunks, Cout)
    return t.reshape(n_rows, n_chunks * cout), n_chunks


def _unfold_codes(m, xc, n_rows, n_chunks):
    """Input codes (P, chunks, N) and the output spatial size."""
    b, _, h, w = xc.shape
    cols = F.unfold(xc, m.kernel_size, padding=m.padding, stride=m.stride)  # (B, K, L)
    k, l = cols.shape[1], cols.shape[2]
    cols = F.pad(cols, (0, 0, 0, n_chunks * n_rows - k))
    x = cols.permute(0, 2, 1).reshape(b * l, n_chunks, n_rows)
    ho = (h + 2 * m.padding[0] - m.kernel_size[0]) // m.stride[0] + 1
    wo = (w + 2 * m.padding[1] - m.kernel_size[1]) // m.stride[1] + 1
    return x, b, ho, wo


def _fold(out, b, ho, wo, n_chunks, cout):
    """(P, chunks*Cout) partial results -> (B, Cout, Ho, Wo), summed over chunks."""
    out = out.reshape(-1, n_chunks, cout).sum(1)
    return out.reshape(b, ho * wo, cout).permute(0, 2, 1).reshape(b, cout, ho, wo)


def design_fs(model, x_cal, cfg, encoding, quantile=0.999):
    """Per-layer ADC range from the nominal (ideal) common-node voltage on x_cal."""
    fs = {}
    layers = qconvs(model)
    for i, m in enumerate(layers):
        t, n_chunks = _layer_targets(m, cfg.n_rows)
        codes = encode(encoding, t)

        def prof(mod, xc, i=i, codes=codes, n_chunks=n_chunks, t=t):
            x, b, ho, wo = _unfold_codes(mod, xc, cfg.n_rows, n_chunks)
            vs = []
            cout = t.shape[1] // n_chunks
            for wc in codes:
                wcc = wc.reshape(cfg.n_rows, n_chunks, cout).float()
                v = torch.einsum("pcn,ncg->pcg", x, wcc) / (225 * cfg.n_rows)
                vs.append(v.flatten())
            v = torch.cat(vs)
            pick = torch.randperm(len(v), generator=torch.Generator().manual_seed(0))[:2_000_000]
            fs[i] = float(torch.quantile(v[pick], quantile))
            ideal = codes[0].float() - (8.0 if encoding == "ob" else codes[1].float())
            y = torch.einsum("pcn,ncg->pcg", x, ideal.reshape(cfg.n_rows, n_chunks, cout))
            return _fold(y.reshape(len(x), -1), b, ho, wo, n_chunks, cout)
        m.sim = prof
    model.eval()
    with torch.no_grad():
        model(x_cal)
    for m in layers:
        m.sim = None
    return [fs[i] for i in range(len(layers))]


def true_correction(chip, fs):
    """Correction built from the chip's true parameters (an upper bound for calibration)."""
    rho = chip.rho / chip.rho.sum(1, keepdim=True)
    gain = chip.gain * chip.rho.sum(1, keepdim=True)
    offset = chip.cfg.noise_scale(fs) * (chip.offset + chip.ci[:, None])
    return Correction(gain, offset, rho)


class ChipRunner:
    """Attach one simulated chip (with a correction method) to a model's CIM layers."""

    def __init__(self, model, cfg, encoding, method, seed, fs, n_cal=512, remap_to="float"):
        """remap_to: "float" aims remapped codes at the unrounded weight; "level" aims them
        at the rounded 4-bit level the network was fine-tuned with (QAT)."""
        self.model, self.cfg, self.encoding = model, cfg, encoding
        layers = qconvs(model)
        n_parts = len(layout(encoding, 1))
        self.plan = []
        base = 0
        for m in layers:
            t, n_chunks = _layer_targets(m, cfg.n_rows)
            n_cols = t.shape[1]
            self.plan.append((m, t, n_chunks, base, n_cols))
            base += n_cols * n_parts
        self.chip = Chip(replace(cfg, n_groups=base), seed=seed)
        self.gen = torch.Generator().manual_seed(seed + 77)
        base_m, _, remap = method.partition("+")
        self.layers = []
        for li, (m, t, n_chunks, gbase, n_cols) in enumerate(self.plan):
            parts = layout(encoding, n_cols, base=gbase)
            sub = self.chip.subset(torch.cat([g for g, _, _ in parts]))
            if base_m == "oracle":
                corr = true_correction(sub, fs[li])
            else:
                corr = calibrate(sub, base_m, n_cal, fs[li], seed=seed + 1 + li)
            local = layout(encoding, n_cols)
            rho = [corr.rho[g] for g, _, _ in local] if remap else None
            aim = t if remap_to == "float" else torch.clamp(torch.round(t), -8, 7)
            codes = encode(encoding, aim, rho) if rho is not None else encode(encoding, t)
            entries = []
            for (g, sign, zc), wc in zip(local, codes):
                a_mat = sub.analog_matrix(wc, g)                     # (N, n_cols)
                zero = corr.code_values()[g, zc] if zc is not None else None
                entries.append((g, sign, a_mat, corr.gain[g], corr.offset[g], zero))
            self.layers.append((sub, entries, fs[li], n_chunks, t.shape[1] // n_chunks))
        for li, m in enumerate(layers):
            m.sim = self._make_sim(li)

    def _make_sim(self, li):
        sub, entries, fs, n_chunks, cout = self.layers[li]
        cfg = self.cfg
        lsb_to_mac = 225.0 * cfg.n_rows / (2 ** cfg.adc_bits / fs)

        def sim(mod, xc):
            x, b, ho, wo = _unfold_codes(mod, xc, cfg.n_rows, n_chunks)
            p = len(x)
            xs = x.sum(-1)                                            # (P, chunks)
            xs = xs.repeat_interleave(cout, dim=1)                    # (P, chunks*Cout)
            out = torch.zeros(p, n_chunks * cout)
            for g, sign, a_mat, gain, off, zero in entries:
                v = torch.einsum("pcn,ncg->pcg", x / 15.0,
                                 a_mat.reshape(cfg.n_rows, n_chunks, cout)).reshape(p, -1)
                for a in (0, 1):
                    rows = slice(a, None, 2)
                    code = sub.adc_one(v[rows], g, a, fs, self.gen)
                    mac = (code - off[:, a]) / gain[:, a] * lsb_to_mac
                    if zero is not None:
                        mac = mac - xs[rows] * zero
                    out[rows] += sign * mac
            return _fold(out, b, ho, wo, n_chunks, cout)
        return sim

    def detach(self):
        for m in qconvs(self.model):
            m.sim = None


def accuracy(model, x, y, bs=250):
    model.eval()
    correct = 0
    with torch.no_grad():
        for k in range(0, len(x), bs):
            correct += (model(x[k:k + bs]).argmax(1) == y[k:k + bs]).sum().item()
    return correct / len(x)
