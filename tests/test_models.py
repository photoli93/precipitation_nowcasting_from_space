import pytest
import torch
import torch.nn as nn

from src.models.convlstm import ConvLSTMUNet
from src.models.unet import UNet
from src.train import norm_from_state_dict

# Same shapes as configs/config.yaml: 3 frames x 16 bands, 41x41 target grid
NUM_FRAMES, BANDS, SIZE = 3, 16, 41

def build_model(norm: str, dropout_rate: float = 0.2) -> ConvLSTMUNet:
    return ConvLSTMUNet(
        num_frames=NUM_FRAMES,
        bands_per_frame=BANDS,
        hidden_channels=32,
        out_channels=1,
        base_filters=32,
        depth=3,
        dropout_rate=dropout_rate,
        norm=norm,
    )

# Test 1: GroupNorm fully replaces BatchNorm (2 norms per DoubleConv x 7 DoubleConvs)
def test_groupnorm_replaces_batchnorm():
    model = build_model("group")
    assert not any(isinstance(m, nn.BatchNorm2d) for m in model.modules())
    assert sum(isinstance(m, nn.GroupNorm) for m in model.modules()) == 14

# Test 2: the default stays BatchNorm, so existing checkpoints still load
def test_default_norm_is_batchnorm():
    model = ConvLSTMUNet(NUM_FRAMES, BANDS, hidden_channels=32, out_channels=1, base_filters=32, depth=3)
    assert sum(isinstance(m, nn.BatchNorm2d) for m in model.modules()) == 14

# Test 3: output shape is unchanged
def test_groupnorm_output_shape():
    model = build_model("group")
    x = torch.randn(2, NUM_FRAMES * BANDS, SIZE, SIZE)
    assert model(x).shape == (2, 1, SIZE, SIZE)

# Test 4: the property we need for federated learning - with GroupNorm, a sample's
# prediction doesn't depend on the other samples in its batch, even in train mode
def test_groupnorm_is_independent_of_the_batch():
    torch.manual_seed(0)
    model = build_model("group", dropout_rate=0.0)
    model.train()
    x = torch.randn(4, NUM_FRAMES * BANDS, SIZE, SIZE)
    with torch.no_grad():
        in_batch = model(x)[:1]
        alone = model(x[:1])
    assert torch.allclose(in_batch, alone, atol=1e-5)

# Test 5: BatchNorm in train mode does depend on the batch (why we replace it)
def test_batchnorm_depends_on_the_batch():
    torch.manual_seed(0)
    model = build_model("batch", dropout_rate=0.0)
    model.train()
    x = torch.randn(4, NUM_FRAMES * BANDS, SIZE, SIZE)
    with torch.no_grad():
        in_batch = model(x)[:1]
        alone = model(x[:2])[:1]
    assert not torch.allclose(in_batch, alone, atol=1e-5)

# Test 6: invalid settings fail early with a clear error
def test_invalid_norm_settings_raise():
    with pytest.raises(ValueError):
        UNet(in_channels=32, out_channels=1, base_filters=30, depth=3, norm="group")
    with pytest.raises(ValueError):
        UNet(in_channels=32, out_channels=1, base_filters=32, depth=3, norm="layer")

# Test 7: evaluation scripts can tell a BatchNorm checkpoint from a GroupNorm one
def test_norm_is_detected_from_checkpoint():
    assert norm_from_state_dict(UNet(48, 1, 32, 3, norm="batch").state_dict()) == "batch"
    assert norm_from_state_dict(UNet(48, 1, 32, 3, norm="group").state_dict()) == "group"