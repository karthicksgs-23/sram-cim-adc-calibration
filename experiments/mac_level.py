"""MAC-level Monte Carlo: error of the signed MAC after each correction method.

Writes results/mac_methods.csv, results/mac_budget.csv and results/mac_severity.csv.
Run: python experiments/mac_level.py [--chips 30]
"""
import argparse
import csv
import os
import sys
import time
from dataclasses import replace

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from cim.calib import calibrate, choose_codes, nominal_codes, reconstruct  # noqa: E402
from cim.hw import Chip, HWConfig  # noqa: E402

BASE = HWConfig(n_groups=128)
METHODS = ["none", "adc_only", "separate+remap", "joint+remap", "oracle+remap"]


def workload(cfg, p, seed):
    """NN-like test vectors: sparse non-negative activations, bell-shaped weights."""
    gen = torch.Generator().manual_seed(seed)
    x = torch.clamp(torch.round(torch.randn(p, cfg.n_rows, generator=gen).abs() * 4), 0, 15)
    x = x * (torch.rand(p, cfg.n_rows, generator=gen) < 0.5)
    t = torch.clamp(torch.randn(cfg.n_rows, cfg.n_groups, generator=gen) * 2.5, -8, 7.49)
    return x.long(), t


def pick_fs(cfg, x, wc):
    v = (x.float() @ wc.float()) / (225 * cfg.n_rows)
    return float(torch.quantile(v.flatten(), 0.999))


def oracle(chip, fs):
    from cim.calib import Correction
    rho = chip.rho / chip.rho.sum(1, keepdim=True)
    h = chip.gain * chip.rho.sum(1, keepdim=True)
    return Correction(h, chip.cfg.noise_scale(fs) * (chip.offset + chip.ci[:, None]), rho)


def run_chip(cfg, seed, fs_cache, n_cal=512, p=2048, methods=METHODS):
    chip = Chip(cfg, seed=seed)
    groups = torch.arange(cfg.n_groups)
    x, t = workload(cfg, p, seed=seed + 7)
    adc = torch.arange(p) % 2
    wc_nom = nominal_codes(t)
    if "fs" not in fs_cache:
        fs_cache["fs"] = pick_fs(cfg, x, wc_nom)
    fs = fs_cache["fs"]
    want = x.float() @ t                                 # intended (unquantised) MAC
    lsb = fs * 225 * cfg.n_rows / 2 ** cfg.adc_bits      # one ADC LSB in MAC units
    out = {"digital_4b": ((x.float() @ (wc_nom.float() - 8)) - want).pow(2).mean().sqrt() / lsb}
    cache = {}
    for m in methods:
        base, _, remap = m.partition("+")
        if base == "oracle":
            corr = oracle(chip, fs)
        else:
            if base not in cache:
                cache[base] = calibrate(chip, base, n_cal, fs, seed=seed + 1)
            corr = cache[base]
        wc = choose_codes(t, corr.rho[None, :, :].expand(cfg.n_rows, -1, -1)) if remap else wc_nom
        codes = chip.convert(x, wc, groups, adc, fs)
        got = reconstruct(codes, x, groups, adc, corr, fs, cfg)
        out[m] = (got - want).pow(2).mean().sqrt() / lsb
    return {k: float(v) for k, v in out.items()}


def summarise(rows, keys):
    res = {}
    for k in keys:
        vals = torch.tensor([r[k] for r in rows])
        res[k] = (vals.mean().item(), vals.std().item())
    return res


def write(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chips", type=int, default=30)
    args = ap.parse_args()
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    t0 = time.time()

    # 1. methods at the default operating point
    fs_cache = {}
    rows = [run_chip(BASE, s, fs_cache) for s in range(args.chips)]
    keys = ["digital_4b"] + METHODS
    summ = summarise(rows, keys)
    print(f"FS = {fs_cache['fs']:.4f} of array full scale; RMS error in ADC LSB, "
          f"mean +- std over {args.chips} chips")
    for k in keys:
        print(f"  {k:14s} {summ[k][0]:7.3f} +- {summ[k][1]:.3f}")
    write(os.path.join(ROOT, "results", "mac_methods.csv"), ["method", "rms_lsb_mean", "rms_lsb_std"],
          [[k, f"{summ[k][0]:.4f}", f"{summ[k][1]:.4f}"] for k in keys])

    # 2. calibration budget: estimation error of ratios and ADC gain ratio
    budget = []
    for n_cal in (32, 64, 128, 256, 512, 1024):
        for method in ("separate", "joint"):
            e_rho, e_g = [], []
            for s in range(min(args.chips, 20)):
                chip = Chip(BASE, seed=s)
                corr = calibrate(chip, method, n_cal, fs_cache["fs"], seed=s + 1)
                true_rho = chip.rho / chip.rho.sum(1, keepdim=True)
                e_rho.append(((corr.rho - true_rho) / true_rho).pow(2).mean().sqrt())
                gr_t = chip.gain[:, 1] / chip.gain[:, 0]
                gr_e = corr.gain[:, 1] / corr.gain[:, 0]
                e_g.append((gr_e - gr_t).pow(2).mean().sqrt())
            budget.append([n_cal, method, f"{100 * torch.stack(e_rho).mean():.3f}",
                           f"{100 * torch.stack(e_g).mean():.3f}"])
            print(f"  n_cal={n_cal:5d} {method:9s} ratio err {budget[-1][2]}%  "
                  f"ADC gain-ratio err {budget[-1][3]}%")
    write(os.path.join(ROOT, "results", "mac_budget.csv"),
          ["n_cal", "method", "ratio_rel_err_pct", "adc_gain_ratio_err_pct"], budget)

    # 3. severity sweep
    sev = []
    for line_par in (0.0, 0.005, 0.01, 0.02):
        for sigma_gain in (0.01, 0.02, 0.05):
            cfg = replace(BASE, line_par=line_par, sigma_gain=sigma_gain)
            fsc = dict(fs_cache)
            rr = [run_chip(cfg, s, fsc, methods=["none", "adc_only", "joint+remap"])
                  for s in range(min(args.chips, 15))]
            sm = summarise(rr, ["none", "adc_only", "joint+remap"])
            sev.append([line_par, sigma_gain] + [f"{sm[k][0]:.4f}" for k in sm])
            print(f"  line_par={line_par:.3f} sigma_gain={sigma_gain:.2f}: "
                  + "  ".join(f"{k} {sm[k][0]:.2f}" for k in sm))
    write(os.path.join(ROOT, "results", "mac_severity.csv"),
          ["line_par", "sigma_gain", "none", "adc_only", "joint_remap"], sev)
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
