import torch
import torch.nn as nn
import torch.nn.functional as F

class DoubleConv(nn.Module):
    """(Convolution => BatchNorm => ReLU) * 2"""
    # Modern DoubleConv variant (adds BatchNorm, not present in the original 2015 paper)
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            # bias=False because redundant, BatchNorm2d already has biases
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            # BatchNorm2d module scales values to have roughly zero mean and unit variance
            # to help training stability and speed
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)

class UNet(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, base_filters: int, depth: int):
        super().__init__()

        # nn.ModuleList holds multiple nn.Module
        # for this case, it creates depth encoders modules and
        # depth pools modules
        self.encoders = nn.ModuleList()
        self.pools = nn.ModuleList()
        channels = in_channels
        filters = base_filters
        # encoder
        for _ in range(depth):
            self.encoders.append(DoubleConv(channels, filters))
            self.pools.append(nn.MaxPool2d(2))
            channels = filters
            filters *= 2

        # bottleneck
        self.bottleneck = DoubleConv(channels, filters)

        # decoder
        self.upsamples = nn.ModuleList()
        self.decoders = nn.ModuleList()
        for _ in range(depth):
            self.upsamples.append(nn.ConvTranspose2d(filters, filters // 2, kernel_size=2, stride=2))
            # Input is `filters`, not filters // 2 — concatenating with the skip connection
            # in forward() doubles the channel count before this DoubleConv runs
            self.decoders.append(DoubleConv(filters, filters // 2))
            filters //= 2

        self.final_conv = nn.Conv2d(filters, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for encoder, pool in zip(self.encoders, self.pools):
            x = encoder(x)
            skips.append(x)
            x = pool(x)

        x = self.bottleneck(x)

        for upsample, decoder, skip in zip(self.upsamples, self.decoders, reversed(skips)):
            x = upsample(x)
            # 41x41 doesn't halve/double evenly at every step so resize to match the
            # skip connection's exact size before concatenating (avoids a shape-mismatch crash)
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = torch.cat([x, skip], dim=1)
            x = decoder(x)

        return self.final_conv(x)

if __name__ == "__main__":
    from src.config import load_config
    from src.data.io import load_annotations
    from src.data.dataset import PrecipitationDataset

    cfg = load_config()
    csv_path = f"{cfg['paths']['train_dir']}/{cfg['paths']['train_csv']}"
    df = load_annotations(csv_path)
    ds = PrecipitationDataset(df, cfg["paths"]["train_dir"], cfg)

    x, y = ds[0]
    x_batch = x.unsqueeze(0)

    model = UNet(
        in_channels=cfg["model"]["in_channels"],
        out_channels=cfg["model"]["out_channels"],
        base_filters=cfg["model"]["base_filters"],
        depth=cfg["model"]["depth"],
    )
    pred = model(x_batch)

    print("input batch shape:", x_batch.shape)
    print("prediction shape:", pred.shape, pred.dtype)
    print("number of trainable parameters:", sum(p.numel() for p in model.parameters()))
