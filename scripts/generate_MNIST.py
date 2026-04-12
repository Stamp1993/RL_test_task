from pathlib import Path

import numpy as np
import torch
from torchvision import datasets


OUTPUT_DIR = Path("/app/task/data")


def to_numpy(dataset):
    x = dataset.data.numpy().astype(np.uint8)
    y = dataset.targets.numpy().astype(np.int64)
    return x, y


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    train_dataset = datasets.MNIST(
        root="/app/.cache",
        train=True,
        download=True,
    )
    test_dataset = datasets.MNIST(
        root="/app/.cache",
        train=False,
        download=True,
    )

    train_x, train_y = to_numpy(train_dataset)
    test_x, test_y = to_numpy(test_dataset)

    np.save(OUTPUT_DIR / "train_x.npy", train_x)
    np.save(OUTPUT_DIR / "train_y.npy", train_y)
    np.save(OUTPUT_DIR / "test_x.npy", test_x)
    np.save(OUTPUT_DIR / "test_y.npy", test_y)

    print("Saved:")
    print(OUTPUT_DIR / "train_x.npy", train_x.shape, train_x.dtype)
    print(OUTPUT_DIR / "train_y.npy", train_y.shape, train_y.dtype)
    print(OUTPUT_DIR / "test_x.npy", test_x.shape, test_x.dtype)
    print(OUTPUT_DIR / "test_y.npy", test_y.shape, test_y.dtype)


if __name__ == "__main__":
    main()