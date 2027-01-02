"""Train one configuration and keep the best epoch on validation."""

import argparse

import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from data import ROOT, SEED, load_images, split_indices
from model import SmallCNN

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH, LR = 128, 1e-3


def prepare(images, idx, mean, std):
    return (images[idx].to(DEVICE).float() / 255 - mean) / std


def augment(x):
    """Random flips and 90-degree turns, chosen separately for each image."""
    for change in (
        lambda t: t.flip(3),
        lambda t: t.flip(2),
        lambda t: t.transpose(2, 3),
    ):
        chosen = torch.rand(len(x), device=x.device) < 0.5
        x[chosen] = change(x[chosen])
    return x


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--epochs", type=int, default=25)
    args = parser.parse_args()

    torch.manual_seed(SEED)
    images, labels, _ = load_images()
    train, val, _ = [torch.from_numpy(i) for i in split_indices(labels.numpy())]
    sample = images[train].float() / 255
    mean = sample.mean(dim=(0, 2, 3), keepdim=True).to(DEVICE)
    std = sample.std(dim=(0, 2, 3), keepdim=True).to(DEVICE)
    del sample

    model = SmallCNN(dropout=args.dropout).to(DEVICE)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    for folder in ("models", "figures"):
        (ROOT / folder).mkdir(exist_ok=True)
    history, best = {"train": [], "validation": []}, 0.0

    for epoch in range(1, args.epochs + 1):
        model.train()  # dropout on
        correct = 0
        for idx in train[torch.randperm(len(train))].split(BATCH):
            x, y = prepare(images, idx, mean, std), labels[idx].to(DEVICE)
            if args.augment:  # only when training
                x = augment(x)
            output = model(x)
            loss = loss_fn(output, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            correct += (output.argmax(1) == y).sum().item()

        model.eval()  # dropout off
        with torch.no_grad():
            val_correct = sum(
                (model(prepare(images, i, mean, std)).argmax(1).cpu() == labels[i])
                .sum()
                .item()
                for i in val.split(512)
            )
        history["train"].append(correct / len(train))
        history["validation"].append(val_correct / len(val))
        print(
            f"epoch {epoch:>2}  train {history['train'][-1]:.3f}  "
            f"validation {history['validation'][-1]:.3f}"
        )

        if history["validation"][-1] > best:
            best, best_epoch = history["validation"][-1], epoch
            torch.save(
                {
                    "state": model.state_dict(),
                    "mean": mean.cpu(),
                    "std": std.cpu(),
                    "dropout": args.dropout,
                },
                ROOT / "models" / f"{args.name}.pt",
            )

    print(f"RESULT {args.name}: validation {best:.3f} at epoch {best_epoch}")
    plt.plot(history["train"], label="train")
    plt.plot(history["validation"], label="validation")
    plt.title(args.name)
    plt.xlabel("epoch")
    plt.ylabel("accuracy")
    plt.legend()
    plt.savefig(ROOT / "figures" / f"{args.name}.png", dpi=120)


if __name__ == "__main__":
    main()
