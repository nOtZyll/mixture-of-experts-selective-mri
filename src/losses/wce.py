"""§9.1 Weighted cross-entropy (Pers. 2.33). Bobot kelas dari train set fold itu."""
import numpy as np
import torch
import torch.nn.functional as F


def class_weights(y_train) -> torch.Tensor:
    y = np.asarray(y_train.cpu() if torch.is_tensor(y_train) else y_train)
    n_c = np.bincount(y, minlength=2)
    return torch.tensor(len(y) / (2 * n_c), dtype=torch.float32)


def weighted_ce(logits, y, weight, reduction="mean"):
    return F.cross_entropy(logits.float(), y, weight=weight, reduction=reduction)
