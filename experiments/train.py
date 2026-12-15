"""Train the W4A4 networks used in the accuracy experiments (CPU).

Phase 1 trains in float, phase 2 fine-tunes with 4-bit weights and activations (QAT).
Run: python experiments/train.py mnist|cifar [--float-epochs E1] [--qat-epochs E2]
Writes results/models/<task>.pt and appends to results/train_log.txt.
"""
import argparse
import math
import os
import sys
import time

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from cim.data import load  # noqa: E402
from cim.qnn import MnistCNN, ResNet20, set_quant  # noqa: E402

DEFAULTS = {"mnist": (3, 3, 128, 0.05), "cifar": (30, 15, 128, 0.1)}


def augment(x, task, gen):
    if task != "cifar":
        return x
    b = x.shape[0]
    flip = torch.rand(b, generator=gen) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    xp = F.pad(x, (4, 4, 4, 4))
    i, j = torch.randint(0, 9, (2,), generator=gen).tolist()  # one crop offset per batch
    return xp[:, :, i:i + 32, j:j + 32]


def evaluate(model, x, y, bs=500):
    model.eval()
    correct = 0
    with torch.no_grad():
        for k in range(0, len(x), bs):
            correct += (model(x[k:k + bs]).argmax(1) == y[k:k + bs]).sum().item()
    return correct / len(x)


def ckpt_path(task):
    return os.path.join(ROOT, "results", "models", f"{task}_ckpt.pt")


def run_phase(model, task, xtr, ytr, xte, yte, epochs, bs, lr, quant, log, state=None):
    """Train one phase. Saves a checkpoint after every epoch and resumes from `state`."""
    set_quant(model, quant)
    params = [p for n, p in model.named_parameters() if not n.endswith("alpha")]
    alphas = [p for n, p in model.named_parameters() if n.endswith("alpha")]
    opt = torch.optim.SGD([{"params": params, "weight_decay": 5e-4},
                           {"params": alphas, "weight_decay": 1e-4}],
                          lr=lr, momentum=0.9, nesterov=True)
    steps = epochs * math.ceil(len(xtr) / bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps,
                                                pct_start=0.15 if not quant else 0.05)
    gen = torch.Generator().manual_seed(0)
    start, acc = 0, 0.0
    if state is not None and state["quant"] == quant:
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        gen.set_state(state["gen"])
        start, acc = state["epoch"], state["acc"]
    for ep in range(start, epochs):
        model.train()
        t0 = time.time()
        perm = torch.randperm(len(xtr), generator=gen)
        tot = 0.0
        for k in range(0, len(xtr), bs):
            idx = perm[k:k + bs]
            xb = augment(xtr[idx], task, gen)
            loss = F.cross_entropy(model(xb), ytr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(idx)
        acc = evaluate(model, xte, yte)
        log(f"{task} {'qat' if quant else 'float'} epoch {ep + 1}/{epochs} "
            f"loss {tot / len(xtr):.4f} test {100 * acc:.2f}% ({time.time() - t0:.0f} s)")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "gen": gen.get_state(), "epoch": ep + 1,
                    "acc": acc, "quant": quant}, ckpt_path(task))
    return acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["mnist", "cifar"])
    ap.add_argument("--float-epochs", type=int)
    ap.add_argument("--qat-epochs", type=int)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    e1, e2, bs, lr = DEFAULTS[args.task]
    e1 = e1 if args.float_epochs is None else args.float_epochs
    e2 = e2 if args.qat_epochs is None else args.qat_epochs

    os.makedirs(os.path.join(ROOT, "results", "models"), exist_ok=True)
    logf = os.path.join(ROOT, "results", "train_log.txt")

    def log(msg):
        print(msg, flush=True)
        with open(logf, "a", encoding="utf-8") as f:
            f.write(msg + "\n")

    xtr, ytr, xte, yte = load(args.task)
    model = MnistCNN() if args.task == "mnist" else ResNet20()
    state = None
    if os.path.exists(ckpt_path(args.task)):
        state = torch.load(ckpt_path(args.task), weights_only=False)
        model.load_state_dict(state["model"])
        log(f"{args.task} resuming {'qat' if state['quant'] else 'float'} "
            f"after epoch {state['epoch']}")
    if state is None or not state["quant"]:
        acc_f = run_phase(model, args.task, xtr, ytr, xte, yte, e1, bs, lr, False, log, state)
        state = None
    else:
        acc_f = float("nan")
    # Start each clip at the 99.9th percentile of the float activations it will see.
    from cim.qnn import qconvs
    hooks, seen = [], {}
    skip_init = state is not None
    def grab(i):
        def hook(mod, inp):
            seen[i] = torch.quantile(F.relu(inp[0]).flatten()[:200_000], 0.999).item()
        return hook

    for i, m in enumerate(qconvs(model)):
        hooks.append(m.register_forward_pre_hook(grab(i)))
    model.eval()
    with torch.no_grad():
        model(xtr[:256])
    for h in hooks:
        h.remove()
    if not skip_init:
        for i, m in enumerate(qconvs(model)):
            m.alpha.data.fill_(max(seen[i], 0.1))
    acc_q = run_phase(model, args.task, xtr, ytr, xte, yte, e2, bs, lr / 10, True, log, state)
    torch.save(model.state_dict(), os.path.join(ROOT, "results", "models", f"{args.task}.pt"))
    log(f"{args.task} done: float {100 * acc_f:.2f}%  W4A4 {100 * acc_q:.2f}%")


if __name__ == "__main__":
    main()
