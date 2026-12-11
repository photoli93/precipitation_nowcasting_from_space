import torch
import torch.nn as nn

from src.models.unet import UNet

class ConvLSTMCell(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int, kernel_size: int = 3):
        super().__init__()
        self.hidden_channels = hidden_channels
        padding = kernel_size // 2
        # one conv computes all 4 gates (input, forget, output, candidate) at once
        self.conv = nn.Conv2d(in_channels + hidden_channels, 4 * hidden_channels, kernel_size, padding=padding)

    def forward(
        self, x: torch.Tensor, h: torch.Tensor, c: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        gates = self.conv(torch.cat([x, h], dim=1))
        input_gate, forget_gate, output_gate, candidate = gates.chunk(4, dim=1)
        input_gate = torch.sigmoid(input_gate)
        forget_gate = torch.sigmoid(forget_gate)
        output_gate = torch.sigmoid(output_gate)
        candidate = torch.tanh(candidate)

        c_next = forget_gate * c + input_gate * candidate
        h_next = output_gate * torch.tanh(c_next)
        return h_next, c_next

    def init_hidden(
        self, batch_size: int, height: int, width: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        shape = (batch_size, self.hidden_channels, height, width)
        return torch.zeros(shape, device=device), torch.zeros(shape, device=device)

class ConvLSTMEncoder(nn.Module):
    """Runs a ConvLSTM cell across the frame sequence and returns only the final
    hidden state - a single feature map that has "seen" all timesteps in order,
    replacing the old approach of just stacking frames as extra channels."""

    def __init__(self, in_channels: int, hidden_channels: int, kernel_size: int = 3):
        super().__init__()
        self.cell = ConvLSTMCell(in_channels, hidden_channels, kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, num_frames, bands_per_frame, H, W)
        batch, num_frames, _, height, width = x.shape
        h, c = self.cell.init_hidden(batch, height, width, x.device)
        for t in range(num_frames):
            h, c = self.cell(x[:, t], h, c)
        return h  # (batch, hidden_channels, H, W)

class ConvLSTMUNet(nn.Module):
    def __init__(
        self,
        num_frames: int,
        bands_per_frame: int,
        hidden_channels: int,
        out_channels: int,
        base_filters: int,
        depth: int,
        dropout_rate: float = 0.0,
        norm: str = "batch",
        norm_groups: int = 8,
    ):
        super().__init__()
        self.num_frames = num_frames
        self.bands_per_frame = bands_per_frame
        # dropout stays out of the ConvLSTM stage deliberately - naive dropout applied
        # independently at each unrolled timestep corrupts the recurrent hidden state's
        # memory; fixing that ("variational" RNN dropout, same mask across timesteps) is
        # a separate technique, out of scope here. The UNet stage is unaffected by this.
        self.temporal_encoder = ConvLSTMEncoder(bands_per_frame, hidden_channels)
        self.unet = UNet(
            in_channels=hidden_channels,
            out_channels=out_channels,
            base_filters=base_filters,
            depth=depth,
            dropout_rate=dropout_rate,
            norm=norm,
            norm_groups=norm_groups,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x arrives as (batch, num_frames * bands_per_frame, H, W) - the same shape the
        # dataset always produced, since frames were concatenated in [frame][band] order;
        # unflatten it back into a proper (batch, num_frames, bands_per_frame, H, W) sequence.
        batch, _, height, width = x.shape
        x = x.view(batch, self.num_frames, self.bands_per_frame, height, width)
        features = self.temporal_encoder(x)
        return self.unet(features)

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

    model = ConvLSTMUNet(
        num_frames=cfg["data"]["num_input_frames"],
        bands_per_frame=cfg["model"]["in_channels"] // cfg["data"]["num_input_frames"],
        hidden_channels=cfg["model"]["hidden_channels"],
        out_channels=cfg["model"]["out_channels"],
        base_filters=cfg["model"]["base_filters"],
        depth=cfg["model"]["depth"],
    )
    pred = model(x_batch)

    print("input batch shape:", x_batch.shape)
    print("prediction shape:", pred.shape, pred.dtype)
    print("number of trainable parameters:", sum(p.numel() for p in model.parameters()))