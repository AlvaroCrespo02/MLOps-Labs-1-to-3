import random

import numpy as np
import torch
from torch.utils.data import DataLoader, random_split
from torchvision import transforms
from torchvision.datasets import OxfordIIITPet

DATA_ROOT = "data"  # relative to the project root, gitignored
IMAGE_SIZE = 224


def set_seed(seed: int) -> None:
    """Fix the seeds of Python, NumPy and PyTorch so runs are reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_transform() -> transforms.Compose:
    """Resize and scale to [0, 1]. Normalization is inside the model, not here."""
    return transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
        ]
    )


def load_datasets(seed: int, val_fraction: float = 0.2):
    """Return (train_set, val_set, test_set, class_names).

    The official trainval partition is split 80/20 with a fixed seed.
    The official test partition is returned untouched and must only be used once, at the end.
    """
    transform = get_transform()

    trainval_set = OxfordIIITPet(
        root=DATA_ROOT, split="trainval", download=True, transform=transform
    )
    test_set = OxfordIIITPet(
        root=DATA_ROOT, split="test", download=True, transform=transform
    )

    n_total = len(trainval_set)
    n_val = int(val_fraction * n_total)
    n_train = n_total - n_val

    generator = torch.Generator().manual_seed(seed)
    train_set, val_set = random_split(
        trainval_set, [n_train, n_val], generator=generator
    )

    return train_set, val_set, test_set, trainval_set.classes


def make_loaders(train_set, val_set, batch_size: int):
    """Shuffle only the training loader. Keep num_workers=0 to avoid multiprocessing issues."""
    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        val_set, batch_size=batch_size, shuffle=False, num_workers=0
    )
    return train_loader, val_loader
