"""Network accuracy on simulated chips: encodings x correction methods x chips.

Run: python experiments/nn_accuracy.py mnist|cifar [--chips 10] [--images 1000]
       [--line-par 0.005] [--sigma-gain 0.02] [--tag default]
Appends one row per (encoding, method, chip) to results/nn_<task>_<tag>.csv; rows already
present are skipped, so an interrupted run can be resumed.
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

from cim.data import load  # noqa: E402
from cim.hw import HWConfig  # noqa: E402
from cim.nn_sim import ChipRunner, accuracy, design_fs  # noqa: E402
from cim.qnn import MnistCNN, ResNet20  # noqa: E402

METHODS = ["none", "adc_only", "joint+remap"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["mnist", "cifar"])
    ap.add_argument("--chips", type=int, default=10)
    ap.add_argument("--images", type=int, default=1000)
    ap.add_argument("--line-par", type=float, default=0.005)
    ap.add_argument("--sigma-gain", type=float, default=0.02)
    ap.add_argument("--tag", default="default")
    ap.add_argument("--encodings", default="ob,diff")
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--remap-to", choices=["float", "level"], default="float")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    xtr, _, xte, yte = load(args.task)
    model = MnistCNN() if args.task == "mnist" else ResNet20()
    model.load_state_dict(torch.load(os.path.join(ROOT, "results", "models", f"{args.task}.pt")))
    model.eval()
    xs, ys = xte[:args.images], yte[:args.images]
    cfg = replace(HWConfig(), line_par=args.line_par, sigma_gain=args.sigma_gain)

    path = os.path.join(ROOT, "results", f"nn_{args.task}_{args.tag}.csv")
    done = set()
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            done = {(r["encoding"], r["method"], r["chip"]) for r in csv.DictReader(f)}
    else:
        with open(path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(["encoding", "method", "chip", "accuracy", "line_par",
                                    "sigma_gain", "images"])

    def put(row):
        with open(path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(row)

    if ("digital", "digital", "-") not in done:
        acc = accuracy(model, xs, ys)
        put(["digital", "digital", "-", f"{acc:.4f}", args.line_par, args.sigma_gain, args.images])
        print(f"digital W4A4 {100 * acc:.2f}%", flush=True)
    for enc in args.encodings.split(","):
        fs = design_fs(model, xtr[:200], cfg, enc)
        for chip in range(args.chips):
            for meth in args.methods.split(","):
                if (enc, meth, str(chip)) in done:
                    continue
                t0 = time.time()
                runner = ChipRunner(model, cfg, enc, meth, seed=1000 + chip, fs=fs,
                                    remap_to=args.remap_to)
                acc = accuracy(model, xs, ys)
                runner.detach()
                put([enc, meth, chip, f"{acc:.4f}", args.line_par, args.sigma_gain, args.images])
                print(f"{enc:4s} {meth:12s} chip {chip:2d}: {100 * acc:.2f}% "
                      f"({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
