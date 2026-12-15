"""MNIST and CIFAR-10 as normalised float tensors in memory (downloaded once to data/)."""
import os

import numpy as np
import torch

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def load(task):
    from torchvision import datasets
    if task == "mnist":
        tr = datasets.MNIST(DATA, train=True, download=True)
        te = datasets.MNIST(DATA, train=False, download=True)
        f = lambda d: ((d.data.float() / 255 - 0.1307) / 0.3081).unsqueeze(1)
        return f(tr), tr.targets.clone(), f(te), te.targets.clone()
    tr = datasets.CIFAR10(DATA, train=True, download=True)
    te = datasets.CIFAR10(DATA, train=False, download=True)
    mean = torch.tensor([0.4914, 0.4822, 0.4465])[None, :, None, None]
    std = torch.tensor([0.2470, 0.2435, 0.2616])[None, :, None, None]
    f = lambda d: (torch.from_numpy(np.ascontiguousarray(d.data)).permute(0, 3, 1, 2).float()
                   / 255 - mean) / std
    return (f(tr), torch.tensor(tr.targets), f(te), torch.tensor(te.targets))
