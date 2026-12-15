"""MAC-level Monte Carlo: offset-binary vs differential weight storage, per correction method.

Both encodings get the same workload and the same 4-bit signed weight levels. Each one
gets its own ADC range (99.9th percentile of its own common-node voltage), so errors are
compared as signal-to-error ratio (SER, dB) and also in LSB of the offset-binary ADC.
Writes results/enc_methods.csv and results/enc_severity.csv.
Run: python experiments/encoding.py [--chips 30]
"""
import argparse
import os
import sys
import time
from dataclasses import replace

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))

from cim.calib import calibrate, encode, layout, reconstruct  # noqa: E402
from cim.hw import Chip, HWConfig  # noqa: E402
from mac_level import oracle, summarise, workload, write  # noqa: E402

N_COLS = 128
BASE = HWConfig(n_groups=N_COLS)
METHODS = ["none", "adc_only", "joint+remap", "oracle+remap"]


def chip_cfg(cfg, enc):
    return replace(cfg, n_groups=N_COLS * (2 if enc == "diff" else 1))


def pick_fs(cfg, enc, x, t):
    vs = [(x.float() @ wc.float()) / (225 * cfg.n_rows) for wc in encode(enc, t)]
    return float(torch.quantile(torch.cat([v.flatten() for v in vs]), 0.999))


def run_chip(cfg, enc, seed, fs_cache, n_cal=512, p=2048, methods=METHODS):
    ccfg = chip_cfg(cfg, enc)
    chip = Chip(ccfg, seed=seed)
    x, t = workload(replace(cfg, n_groups=N_COLS), p, seed=seed + 7)
    adc = torch.arange(p) % 2
    if enc not in fs_cache:
        fs_cache[enc] = pick_fs(cfg, enc, x, t)
    fs = fs_cache[enc]
    want = x.float() @ t
    sig = want.pow(2).mean().sqrt()
    parts = layout(enc, N_COLS)
    out = {}
    nom = encode(enc, t)
    q = nom[0].float() - (nom[1].float() if enc == "diff" else 8.0)
    out["digital_4b"] = ((x.float() @ q) - want).pow(2).mean().sqrt()
    cache = {}
    for m in methods:
        base, _, remap = m.partition("+")
        if base == "oracle":
            corr = oracle(chip, fs)
        else:
            if base not in cache:
                cache[base] = calibrate(chip, base, n_cal, fs, seed=seed + 1)
            corr = cache[base]
        rho = [corr.rho[g] for g, _, _ in parts] if remap else None
        got = 0.0
        for (g, sign, zc), wc in zip(parts, encode(enc, t, rho)):
            codes = chip.convert(x, wc, g, adc, fs)
            got = got + sign * reconstruct(codes, x, g, adc, corr, fs, ccfg, zc)
        out[m] = (got - want).pow(2).mean().sqrt()
    return {k: float(v) for k, v in out.items()}, float(sig)


def ser_db(err, sig):
    return 20 * torch.log10(torch.tensor(sig / err)).item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chips", type=int, default=30)
    args = ap.parse_args()
    torch.set_num_threads(4)
    t0 = time.time()
    keys = ["digital_4b"] + METHODS
    fs_cache = {}
    rows = []
    res = {}
    for enc in ("ob", "diff"):
        rr = [run_chip(BASE, enc, s, fs_cache) for s in range(args.chips)]
        res[enc] = (summarise([r for r, _ in rr], keys), sum(s for _, s in rr) / len(rr))
    ob_lsb = fs_cache["ob"] * 225 * BASE.n_rows / 2 ** BASE.adc_bits
    print(f"FS: ob {fs_cache['ob']:.4f}, diff {fs_cache['diff']:.4f} of array full scale")
    for enc in ("ob", "diff"):
        summ, sig = res[enc]
        for k in keys:
            m, sd = summ[k]
            rows.append([enc, k, f"{m / ob_lsb:.4f}", f"{sd / ob_lsb:.4f}", f"{ser_db(m, sig):.2f}"])
            print(f"  {enc:4s} {k:14s} {m / ob_lsb:7.3f} +- {sd / ob_lsb:.3f} OB-LSB   "
                  f"SER {ser_db(m, sig):6.2f} dB")
    write(os.path.join(ROOT, "results", "enc_methods.csv"),
          ["encoding", "method", "rms_ob_lsb_mean", "rms_ob_lsb_std", "ser_db"], rows)

    sev = []
    meth = ["none", "adc_only", "joint+remap"]
    for line_par in (0.0, 0.005, 0.02):
        for sigma_gain in (0.01, 0.02, 0.05):
            cfg = replace(BASE, line_par=line_par, sigma_gain=sigma_gain)
            for enc in ("ob", "diff"):
                fsc = dict(fs_cache)
                rr = [run_chip(cfg, enc, s, fsc, methods=meth) for s in range(min(args.chips, 15))]
                sm = summarise([r for r, _ in rr], meth)
                sig = sum(s for _, s in rr) / len(rr)
                sev.append([line_par, sigma_gain, enc] + [f"{ser_db(sm[k][0], sig):.2f}" for k in meth])
                print(f"  line_par={line_par:.3f} sigma_gain={sigma_gain:.2f} {enc:4s} SER dB: "
                      + "  ".join(f"{k} {ser_db(sm[k][0], sig):.2f}" for k in meth))
    write(os.path.join(ROOT, "results", "enc_severity.csv"),
          ["line_par", "sigma_gain", "encoding", "none_db", "adc_only_db", "joint_remap_db"], sev)
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
