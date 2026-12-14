# Jetson setup for a Flower SuperNode

Goal: run one Flower SuperNode (the Meteosat client) on an NVIDIA Jetson, connected to a SuperLink running on a Mac, for a real (non-simulated) federated round.

Status: remote access, hardware audit and software installation done. PyTorch runs on the Jetson GPU, the library versions match the Mac, and the Flower ClientApp loads. Next: copy the Meteosat data and package the code as a Flower App (Dec 15).

## 1. Remote access (headless)

The Jetson runs headless: it only needs power and network. All work is done from the Mac over SSH.

- SSH server: `openssh-server` with systemd socket activation (`ssh.socket` listens on port 22 and starts `sshd` on demand, the Ubuntu 24.04 default).
- Key-based login from the Mac (`ssh-copy-id`), with a `jetson` alias in `~/.ssh/config`.
- Network: built-in Wi-Fi, connection made available to all users so it comes up before any login. IP: 192.168.0.83 (to be reserved on the router).
- Verified: after a clean shutdown, the board was powered on with no screen, keyboard, mouse or USB storage attached, and `ssh jetson` connected.
- Fallbacks: `ollie.local` over mDNS, or USB device mode at `192.168.55.1`.
- The board boots into `multi-user.target` (no desktop) to leave more shared memory for training. `sudo systemctl set-default graphical.target` restores the desktop.
- Long-running processes (the SuperNode) run inside `tmux`, so they survive an SSH disconnect.
- Always shut down with `sudo shutdown now` and wait for the LEDs to turn off before cutting power.
- System packages are deliberately not upgraded (`apt upgrade` / `autoremove`) until the federated round works, to avoid touching NVIDIA driver and CUDA packages.
- The Ubuntu release upgrade offered at login (26.04) must not be applied: the Ubuntu version is tied to the JetPack release and its NVIDIA drivers.

## 2. Hardware and software audit (Dec 13)

| Item | Value | Command |
|---|---|---|
| Board | NVIDIA Jetson Orin Nano Developer Kit (GPU compute capability 8.7) | `cat /proc/device-tree/model` |
| L4T release | R39.2 | `cat /etc/nv_tegra_release` |
| JetPack | 7.2.x line (`nvidia-jetpack` 7.2.2 available, metapackage not installed) | `apt-cache show nvidia-jetpack` |
| OS / kernel / architecture | Ubuntu 24.04.4 LTS, Linux 6.8 tegra, aarch64 | SSH banner, `uname -m` |
| System Python | 3.12.3 | `python3 --version` |
| CUDA | 13.2 runtime in `/usr/local/cuda-13.2`; `nvcc` not installed | `ls -d /usr/local/cuda*` |
| NVIDIA packages installed | `cuda-runtime-13-2` 13.2.2 only; no cuDNN, no TensorRT | `dpkg -l` |
| Memory / swap | 7.3 GiB shared CPU/GPU. Available: 4.5 GiB with a desktop session, 6.5 GiB headless, 6.7 GiB with `multi-user.target`. No swap initially (8 GiB added, see section 4) | `free -h; swapon --show` |
| Free disk | 81 GB free on a 116 GB root partition (SD card) | `df -h /` |
| Power mode | 15W (ID 0, current); 7W also available | `sudo nvpmodel -q`, `nvpmodel -p --verbose` |
| Docker | 29.1.3 | `docker --version` |

Flower requirement (checked on the Mac): `flwr 1.30.0` requires Python `>=3.10,<4.0`. The Mac runs Python 3.10.20 (project conda environment) and the Jetson Python 3.12.3. Both run the same `flwr==1.30.0`, and SuperLink and SuperNode only exchange serialized messages over gRPC, so the Python versions do not need to match.

## 3. ARM64 requirements

- **Architecture**: aarch64 with an integrated Ampere GPU sharing system memory.
- **PyTorch**: a CUDA 13 build for aarch64 and Python 3.12. JetPack 7 aligns Jetson with the standard ARM server (SBSA) CUDA stack, so the official `cu130` aarch64 wheel from download.pytorch.org works on the Orin GPU (see section 5).
- **CUDA compiler**: not needed; PyTorch wheels ship their own CUDA kernels and only need the driver and runtime libraries.
- **cuDNN**: not installed system-wide. The PyTorch CUDA wheels bring their own cuDNN and CUDA libraries as pip dependencies, so nothing is added to the system.
- **Flower**: `flwr==1.30.0` **without** the `[simulation]` extra. Ray is only needed to simulate many clients on one machine; a real SuperNode is a single process.
- **Other dependencies**: the ClientApp only needs `numpy`, `pandas`, `rasterio`, `PyYAML`, `matplotlib` and `tqdm` besides PyTorch and Flower. They are pinned to the Mac versions in `requirements-jetson.txt`; all of them have prebuilt cp312 aarch64 wheels on PyPI, so nothing is compiled on the Jetson.
- **Memory**: CPU and GPU share 7.3 GiB. Running headless and booting into `multi-user.target` (no desktop) raises available memory from 4.5 GiB to 6.7 GiB, and an 8 GiB swap file protects against out-of-memory kills during peaks. Swap is a safety net, not extra speed: if the round relies on it, the batch size has to go down.
- **Data**: only the Meteosat training partition is copied to the Jetson: about 9.5 GB in total, out of 81 GB free. That is the Meteosat images (9.4 GB, an upper bound since the folder also holds the validation locations), the rain targets of the 12,953 Meteosat training rows (91 MB, out of 318 MB for all satellites), the annotation CSV (9 MB) and `norm_stats.json`. GOES and Himawari data never leave the Mac.

## 4. Installation (Dec 14)

Run from the Mac with `ssh jetson`, inside `tmux`.

1. Swap: an 8 GiB `/swapfile`, enabled at boot through `/etc/fstab`.
2. Python environment: `sudo apt install -y python3-venv git`, then `python3 -m venv ~/fl-env` (system Python 3.12.3). Activate it with `source ~/fl-env/bin/activate` in every new session.
3. PyTorch: `pip install torch==2.12.1 --index-url https://download.pytorch.org/whl/cu130`, the same version as on the Mac.
4. Project: `git clone` of the repository, branch `federated`, then `pip install -r requirements-jetson.txt`.

Installed versions (`pip freeze`), identical to the Mac except for the CUDA tag of PyTorch:

| Package | Version |
|---|---|
| flwr | 1.30.0 |
| torch | 2.12.1+cu130 (Mac: 2.12.1) |
| numpy | 2.2.6 |
| pandas | 2.3.3 |
| rasterio | 1.4.4 |
| PyYAML | 6.0.3 |
| matplotlib | 3.10.9 |
| tqdm | 4.69.1 |

## 5. Validation (Dec 14)

| Check | Result |
|---|---|
| `torch.cuda.is_available()` | `True`, device "Orin", CUDA 13.0 |
| Matrix product, GPU against CPU | equal within tolerance |
| Conv2d + GroupNorm + ReLU + sigmoid/tanh gates, forward and backward on GPU | runs; max GPU/CPU difference 4.2e-7 |
| `from src.federated.client_app import app` | loads |
| Project model (ConvLSTM-UNet, GroupNorm), one Adam step on synthetic data with the real input shape, batch 16 | 1,990,785 parameters; first step 0.75 s (CUDA initialisation), then 0.080 s per step; peak GPU memory 0.25 GB |
| After a reboot | swap active (8 GiB), `torch.cuda.is_available()` still `True` |

**Compute capability warning.** PyTorch warns that this wheel was not compiled for compute capability 8.7 (Orin): its sm_80 build officially covers 8.x except 8.7. Every operation the model needs was nevertheless checked on the GPU (results equal to the CPU within 4.2e-7), so the wheel is kept. If an operation ever fails with `no kernel image is available`, the fix is a PyTorch build compiled for Jetson, or the NVIDIA container fallback.

**What this means for the real round.** Memory is not a constraint for the model itself: 0.25 GB of GPU memory at batch 16. Pure compute for one local epoch over the 12,953 Meteosat samples is about 810 steps × 0.08 s ≈ 65 s. Reading the satellite images from the SD card will likely dominate; it is measured with the real data on Dec 15.

## 6. Fallback plan

1. If an operation fails on the GPU with this wheel: install a PyTorch build compiled for Jetson, or run the SuperNode inside an NVIDIA PyTorch container with the data directory mounted as a volume.
2. If training runs out of memory: reduce the batch size; as a last resort train on the Jetson CPU with a reduced config, documented as a limitation.
3. If the Jetson cannot join at all by Dec 18: run the Dec 19 round with three SuperNodes on the Mac (deployment mode, not simulation) and keep the Jetson as future work.

## 7. Routine for each session

- Mac: `cd` to the project, `conda activate precipitation_nowcasting_from_space`, `git checkout federated && git pull`.
- Jetson: `ssh jetson`, `tmux new -A -s fl`, `source ~/fl-env/bin/activate`, `cd ~/precipitation_nowcasting_from_space && git pull`.
- Never on the Jetson: `apt upgrade`, `apt autoremove`, `do-release-upgrade`, or `pip install torch` without the `cu130` index URL (it would replace the CUDA build).
- End: `sudo shutdown now`, wait for the LEDs to turn off, then unplug.