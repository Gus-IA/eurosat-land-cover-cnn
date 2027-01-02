"""Train the network and keep the best epoch on validation."""

import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from data import ROOT, SEED, load_images, split_indices
from model import SmallCNN

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS, BATCH, LR = 15, 128, 1e-3


def prepare(images, idx, mean, std):
    """Take a batch, move it to the GPU and normalize it."""
    return (images[idx].to(DEVICE).float() / 255 - mean) / std


def main():
    torch.manual_seed(SEED)
    images, labels, _ = load_images()
    train, val, _ = [torch.from_numpy(i) for i in split_indices(labels.numpy())]

    sample = images[train].float() / 255  # statistics from train only
    mean = sample.mean(dim=(0, 2, 3), keepdim=True).to(DEVICE)
    std = sample.std(dim=(0, 2, 3), keepdim=True).to(DEVICE)
    del sample

    model = SmallCNN().to(DEVICE)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    (ROOT / "models").mkdir(exist_ok=True)
    history, best = {"train": [], "validation": []}, 0.0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        correct = 0
        for idx in train[torch.randperm(len(train))].split(BATCH):
            x, y = prepare(images, idx, mean, std), labels[idx].to(DEVICE)
            output = model(x)  # 1. predict
            loss = loss_fn(output, y)  # 2. measure the error
            optimizer.zero_grad()
            loss.backward()  # 3. how much each weight contributed
            optimizer.step()  # 4. adjust the weights
            correct += (output.argmax(1) == y).sum().item()

        model.eval()
        with torch.no_grad():
            val_correct = sum(
                (model(prepare(images, idx, mean, std)).argmax(1).cpu() == labels[idx])
                .sum()
                .item()
                for idx in val.split(512)
            )
        history["train"].append(correct / len(train))
        history["validation"].append(val_correct / len(val))
        print(
            f"epoch {epoch:>2}  train {history['train'][-1]:.3f}  "
            f"validation {history['validation'][-1]:.3f}"
        )

        if history["validation"][-1] > best:
            best = history["validation"][-1]
            torch.save(
                {"state": model.state_dict(), "mean": mean.cpu(), "std": std.cpu()},
                ROOT / "models" / "small_cnn.pt",
            )

    print(f"Best validation accuracy: {best:.3f}")
    plt.plot(range(1, EPOCHS + 1), history["train"], label="train")
    plt.plot(range(1, EPOCHS + 1), history["validation"], label="validation")
    plt.xlabel("epoch")
    plt.ylabel("accuracy")
    plt.legend()
    plt.savefig(ROOT / "figures" / "training.png", dpi=120)


if __name__ == "__main__":
    main()
