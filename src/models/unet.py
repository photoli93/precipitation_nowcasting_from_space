import torch
import torch.nn as nn
import torch.nn.functional as F

def make_norm(norm: str, num_channels: int, num_groups: int = 8) -> nn.Module:
    """Builds the normalization layer used inside DoubleConv.

    "batch": BatchNorm2d normalizes each channel with statistics of the whole batch and
    keeps running averages for inference. Fine for centralized training, but in federated
    learning each client's batch statistics reflect its own data distribution, so the
    averaged running stats match no client (Hsieh et al. 2020, "The Non-IID Data Quagmire").
    "group": GroupNorm normalizes groups of channels within each sample, so it never depends
    on the batch or the client, and behaves the same in train() and eval() (Wu & He 2018).
    """
    if norm == "batch":
        return nn.BatchNorm2d(num_channels)
    if norm == "group":
        if num_channels % num_groups != 0:
            raise ValueError(f"GroupNorm needs num_channels ({num_channels}) divisible by num_groups ({num_groups})")
        return nn.GroupNorm(num_groups, num_channels)
    raise ValueError(f"unknown norm: {norm} (expected 'batch' or 'group')")

class DoubleConv(nn.Module):
    """(Convolution => Norm => ReLU) * 2, optionally followed by dropout."""
    # Modern DoubleConv variant (adds normalization, not present in the original 2015 paper)
    def __init__(
        self, in_channels: int, out_channels: int, dropout_rate: float = 0.0, norm: str = "batch", norm_groups: int = 8
    ):
        super().__init__()
        layers = [
            # bias=False because redundant, both BatchNorm2d and GroupNorm already have biases
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            # the norm layer scales values to have roughly zero mean and unit variance
            # to help training stability and speed
            make_norm(norm, out_channels, norm_groups),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            make_norm(norm, out_channels, norm_groups),
            nn.ReLU(inplace=True),
        ]
        if dropout_rate > 0:
            # Dropout2d zeros whole channels rather than individual pixels - plain
            # elementwise dropout barely regularizes conv features, since neighboring
            # pixels in a feature map are highly correlated and can "cover" for each other
            layers.append(nn.Dropout2d(dropout_rate))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)

class UNet(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        base_filters: int,
        depth: int,
        dropout_rate: float = 0.0,
        norm: str = "batch",
        norm_groups: int = 8,
    ):
        super().__init__()

        # nn.ModuleList holds multiple nn.Module
        # for this case, it creates depth encoders modules and
        # depth pools modules
        self.encoders = nn.ModuleList()
        self.pools = nn.ModuleList()
        channels = in_channels
        filters = base_filters
        # encoder: no dropout here - these layers extract low-level features directly
        # from the raw input, where dropout tends to destabilize rather than regularize
        for _ in range(depth):
            self.encoders.append(DoubleConv(channels, filters, norm=norm, norm_groups=norm_groups))
            self.pools.append(nn.MaxPool2d(2))
            channels = filters
            filters *= 2

        # bottleneck: dropout here targets the most abstract, redundant representations,
        # exactly where "don't rely on any single pathway" regularization helps most
        self.bottleneck = DoubleConv(channels, filters, dropout_rate=dropout_rate, norm=norm, norm_groups=norm_groups)

        # decoder
        self.upsamples = nn.ModuleList()
        self.decoders = nn.ModuleList()
        for level in range(depth):
            self.upsamples.append(nn.ConvTranspose2d(filters, filters // 2, kernel_size=2, stride=2))
            # dropout in the first depth-1 decoder stages (closer to the bottleneck) so
            # MC-Dropout's stochasticity propagates to something closer to output
            # resolution - not just the tiny bottleneck feature map - giving a spatially
            # meaningful uncertainty map. The last stage (level == depth - 1, right before
            # final_conv) stays dropout-free to avoid corrupting fine-grained pixel output.
            stage_dropout = dropout_rate if level < depth - 1 else 0.0
            # Input is `filters`, not filters // 2 — concatenating with the skip connection
            # in forward() doubles the channel count before this DoubleConv runs
            self.decoders.append(
                DoubleConv(filters, filters // 2, dropout_rate=stage_dropout, norm=norm, norm_groups=norm_groups)
            )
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