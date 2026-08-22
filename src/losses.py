import torch

def rmse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(torch.mean((pred - target) ** 2))

def mse_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    # plain, unweighted MSE - the ablation against weighted_mse_loss below, now
    # that log1p already compresses the extreme-rain tail before this loss ever
    # sees it (see src/data/dataset.py); two external references get good results
    # without extra value-weighting on top of log1p, so this tests whether ours
    # is now redundant.
    return ((pred - target) ** 2).mean()

def weighted_mse_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    # Precipitation is heavily zero-inflated (84.6% of pixels near-zero, see
    # notebooks/00_notes.md) - plain MSE lets the model hedge toward underpredicting
    # rare heavy-rain pixels, since they're outvoted by the abundance of easy zero
    # pixels. Weighting by (1 + target_mm) makes a pixel with true value 50mm count
    # ~51x more than a dry pixel, forcing the model to prioritize getting extremes
    # right. `target` here is log1p(mm) (see src/data/dataset.py), so the weight is
    # computed on `expm1(target)` - the exact inverse - to recover the true mm value;
    # weighting on `target` directly would give ~1+log1p(50)=4.9x instead of ~51x,
    # far weaker than intended (see notebooks/00_project_history_strategy.md Round 14).
    weight = 1.0 + torch.expm1(target)
    return (weight * (pred - target) ** 2).mean()

if __name__ == "__main__":
    # PyTorch convention : NCHW (Number/batch_size, channels, height, width)
    pred = torch.zeros(1, 1, 3, 3)
    target = torch.tensor([[[[0.0, 1.0, 2.0], [0.0, 0.0, 3.0], [0.0, 0.0, 0.0]]]])
    print("pred (all zero):", pred.flatten().tolist())
    print("target:", target.flatten().tolist())
    print("rmse:", rmse(pred, target).item())