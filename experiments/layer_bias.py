"""Per-layer output error of the MNIST network on one chip, for each correction.

Shows how the offset-binary code-7/code-8 error turns into a bias that grows with depth.
Writes results/layer_bias.csv. Run: python experiments/layer_bias.py [--seed 1002]
"""
import argparse
import csv
import os
import sys
from dataclasses import replace

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from cim.data import load  # noqa: E402
from cim.hw import HWConfig  # noqa: E402
from cim.nn_sim import ChipRunner, accuracy, design_fs  # noqa: E402
from cim.qnn import MnistCNN, qconvs  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1002)
    ap.add_argument("--line-par", type=float, default=0.02)
    args = ap.parse_args()
    torch.set_num_threads(4)
    xtr, _, xte, yte = load("mnist")
    model = MnistCNN()
    model.load_state_dict(torch.load(os.path.join(ROOT, "results", "models", "mnist.pt")))
    model.eval()
    cfg = replace(HWConfig(), line_par=args.line_par)
    fs = design_fs(model, xtr[:200], cfg, "ob")
    layers = qconvs(model)
    inputs = {}
    hooks = [m.register_forward_pre_hook(lambda mod, i, k=k: inputs.__setitem__(k, i[0]))
             for k, m in enumerate(layers)]
    with torch.no_grad():
        model(xte[:50])
    for h in hooks:
        h.remove()
    rows = []
    for meth in ("adc_only", "joint", "joint+remap", "oracle", "oracle+remap"):
        runner = ChipRunner(model, cfg, "ob", meth, args.seed, fs)
        with torch.no_grad():
            for k, m in enumerate(layers):
                xc, _ = m.x_codes(inputs[k])
                t, _ = m.w_target()
                ref = F.conv2d(xc, torch.round(t), None, m.stride, m.padding)
                err = m.sim(m, xc) - ref
                rows.append([meth, k + 2, f"{err.mean():.3f}", f"{err.pow(2).mean().sqrt():.3f}",
                             f"{ref.pow(2).mean().sqrt():.3f}"])
        acc = accuracy(model, xte[:1000], yte[:1000])
        runner.detach()
        rows.append([meth, "accuracy", f"{acc:.4f}", "", ""])
        print(meth, rows[-4:], flush=True)
    with open(os.path.join(ROOT, "results", "layer_bias.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["method", "conv_layer", "mean_err", "rms_err", "ref_rms"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
