import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from src.config import load_config
from src.data.dataset import PrecipitationDataset
from src.data.io import exclude_known_bad_rows, load_annotations
from src.data.split import split_by_location
from src.train import build_model

# deployment candidate: the raw-mm-space loss fix (Rounds 17-19), not the original
# checkpoint - see MODEL_CARD.md for why
RUN_NAME = "convlstm_unet_raw_mm_weight"

def export():
    cfg = load_config()
    device = torch.device("cpu")  # export on CPU - ONNX Runtime's default provider is CPU anyway

    model = build_model(cfg).to(device)
    checkpoint_path = Path(cfg["paths"]["models_dir"]) / f"{RUN_NAME}_best.pt"
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()

    in_channels = cfg["model"]["in_channels"]
    image_size = cfg["target"]["image_size"]
    dummy_input = torch.randn(1, in_channels, image_size, image_size, device=device)

    onnx_path = Path(cfg["paths"]["models_dir"]) / f"{RUN_NAME}.onnx"
    torch.onnx.export(
        model,
        dummy_input,
        str(onnx_path),
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
        opset_version=18,  # 17 doesn't support the Resize op UNet's F.interpolate needs
    )
    print(f"exported to {onnx_path}")
    return onnx_path

def verify(onnx_path: Path, num_samples: int = 10):
    """Runs real val samples through both the PyTorch model and the exported ONNX
    model, compares outputs directly - an export can "succeed" with no error and
    still be silently wrong (e.g. if the traced graph baked in the wrong branch of
    a shape-dependent conditional), so this check is not optional."""
    cfg = load_config()
    device = torch.device("cpu")

    model = build_model(cfg).to(device)
    checkpoint_path = Path(cfg["paths"]["models_dir"]) / f"{RUN_NAME}_best.pt"
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()

    csv_path = f"{cfg['paths']['train_dir']}/{cfg['paths']['train_csv']}"
    df = exclude_known_bad_rows(load_annotations(csv_path))
    _, val_df = split_by_location(df, cfg["split"]["val_locations"])
    val_ds = PrecipitationDataset(val_df, cfg["paths"]["train_dir"], cfg)

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    max_abs_diff = 0.0
    with torch.no_grad():
        for i in range(num_samples):
            x, _ = val_ds[i]
            x_batch = x.unsqueeze(0)

            torch_out = model(x_batch).numpy()
            onnx_out = session.run(None, {"input": x_batch.numpy()})[0]

            diff = np.abs(torch_out - onnx_out).max()
            max_abs_diff = max(max_abs_diff, diff)

    print(f"verified {num_samples} samples - max abs diff (PyTorch vs ONNX): {max_abs_diff:.8f}")
    if max_abs_diff > 1e-3:
        print("WARNING: difference larger than expected floating-point tolerance - investigate before trusting the export")
    else:
        print("PASS: ONNX export matches PyTorch output within tolerance")

def benchmark(onnx_path: Path, num_runs: int = 100):
    """Baseline latency on the current machine (CPU) - a "before Jetson" number to
    compare against once real hardware benchmarking happens in the next phase."""
    cfg = load_config()
    in_channels = cfg["model"]["in_channels"]
    image_size = cfg["target"]["image_size"]
    dummy_input = np.random.randn(1, in_channels, image_size, image_size).astype(np.float32)

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    # warmup - first calls pay one-time initialization cost, exclude from the timed average
    for _ in range(5):
        session.run(None, {"input": dummy_input})

    latencies_ms = []
    for _ in range(num_runs):
        start = time.perf_counter()
        session.run(None, {"input": dummy_input})
        latencies_ms.append((time.perf_counter() - start) * 1000)

    latencies_ms = np.array(latencies_ms)
    print(
        f"ONNX Runtime (CPU) latency over {num_runs} runs: "
        f"mean={latencies_ms.mean():.2f}ms  p50={np.percentile(latencies_ms, 50):.2f}ms  "
        f"p95={np.percentile(latencies_ms, 95):.2f}ms  p99={np.percentile(latencies_ms, 99):.2f}ms"
    )

if __name__ == "__main__":
    onnx_path = export()
    verify(onnx_path)
    benchmark(onnx_path)