"""
Train TinyViT on MNIST or Fashion-MNIST.

    python train.py --dataset mnist --epochs 15
    python train.py --dataset fashion --epochs 30 --dim 64

Saves the best checkpoint (by test accuracy) to --out (default: checkpoints/tiny_vit_<dataset>.pt).
"""

import argparse
import os
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from model import TinyViT

DATASETS = {"mnist": datasets.MNIST, "fashion": datasets.FashionMNIST}


def get_loaders(name: str, root: str, batch_size: int, workers: int):
    # Pixels are kept in [0, 1] (no mean/std normalization) so the hardware/export
    # side only ever has to deal with raw_pixel / 255.
    train_tf = transforms.Compose([
        transforms.RandomAffine(degrees=10, translate=(0.1, 0.1)),
        transforms.ToTensor(),
    ])
    test_tf = transforms.ToTensor()
    ds = DATASETS[name]
    train = ds(root, train=True, download=True, transform=train_tf)
    test = ds(root, train=False, download=True, transform=test_tf)
    return (DataLoader(train, batch_size, shuffle=True, num_workers=workers, pin_memory=True),
            DataLoader(test, 512, shuffle=False, num_workers=workers, pin_memory=True))


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        correct += (model(x).argmax(1) == y).sum().item()
        total += y.numel()
    return correct / total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=DATASETS, default="mnist")
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--dim", type=int, default=64,
                    help="model / head dim; 16 or 64 make 1/sqrt(d_k) a power of two")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = args.out or f"checkpoints/tiny_vit_{args.dataset}.pt"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)

    train_loader, test_loader = get_loaders(args.dataset, args.data_root, args.batch_size,
                                            args.workers)
    model = TinyViT(dim=args.dim).to(device)
    print(f"device={device} params={sum(p.numel() for p in model.parameters()):,}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, epochs=args.epochs,
                                                steps_per_epoch=len(train_loader))
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)

    best = 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, running = time.time(), 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            loss = loss_fn(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            running += loss.item() * y.numel()
        acc = evaluate(model, test_loader, device)
        print(f"epoch {epoch:3d}  loss {running / len(train_loader.dataset):.4f}  "
              f"test_acc {acc:.4f}  ({time.time() - t0:.1f}s)")
        if acc > best:
            best = acc
            torch.save({"model": model.state_dict(), "dim": args.dim,
                        "dataset": args.dataset, "test_acc": acc}, out)
    print(f"best test_acc {best:.4f} -> {out}")


if __name__ == "__main__":
    main()
