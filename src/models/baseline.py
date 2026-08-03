import torch
import torch.nn as nn

# The choice of this naive baseline is based on the exploratory analyse made.
# The precipitation targets are extremely zero-inflated, median value is 0 and 84.6% of
# the pixels are below 0.05
class ZeroBaseline(nn.Module):
    def __init__(self, target_size: int):
        super().__init__()
        self.target_size = target_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.shape[0]
        return torch.zeros(batch_size, 1, self.target_size, self.target_size, dtype=x.dtype, device=x.device)

if __name__ == "__main__":
    from src.config import load_config
    from src.data.io import load_annotations
    from src.data.dataset import PrecipitationDataset

    cfg = load_config()
    csv_path = f"{cfg['paths']['train_dir']}/{cfg['paths']['train_csv']}"
    df = load_annotations(csv_path)
    ds = PrecipitationDataset(df, cfg["paths"]["train_dir"], cfg)

    x, y = ds[0]
    x_batch = x.unsqueeze(0)  # add batch dim -> (1, 48, 41, 41)

    model = ZeroBaseline(target_size=cfg["target"]["image_size"])
    pred = model(x_batch)

    print("input batch shape:", x_batch.shape)
    print("prediction shape:", pred.shape, pred.dtype)
    print("prediction all zero:", bool((pred == 0).all()))