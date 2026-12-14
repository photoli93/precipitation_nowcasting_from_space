# Jetson setup for a Flower SuperNode

Goal: run one Flower SuperNode (the Meteosat client) on an NVIDIA Jetson, connected to a SuperLink running on a Mac, for a real (non-simulated) federated round.

Status: remote access and hardware audit done (Dec 13). Installation planned for Dec 14.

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
| Board | NVIDIA Jetson Orin Nano Developer Kit | `cat /proc/device-tree/model` |
| L4T release | R39.2 | `cat /etc/nv_tegra_release` |
| JetPack | 7.2.x line (`nvidia-jetpack` 7.2.2 available, metapackage not installed) | `apt-cache show nvidia-jetpack` |
| OS / kernel / architecture | Ubuntu 24.04.4 LTS, Linux 6.8 tegra, aarch64 | SSH banner, `uname -m` |
| System Python | 3.12.3 | `python3 --version` |
| CUDA | 13.2 runtime in `/usr/local/cuda-13.2`; `nvcc` not installed | `ls -d /usr/local/cuda*` |
| NVIDIA packages installed | `cuda-runtime-13-2` 13.2.2 only; no cuDNN, no TensorRT | `dpkg -l` |
| PyTorch | not installed | `python3 -c "import torch"` |
| Memory / swap | 7.3 GiB shared CPU/GPU, no swap. Available: 4.5 GiB with a desktop session, 6.5 GiB headless, 6.7 GiB with `multi-user.target` | `free -h; swapon --show` |
| Free disk | 81 GB free on a 116 GB root partition (SD card) | `df -h /` |
| Power mode | 15W (ID 0, current); 7W also available | `sudo nvpmodel -q`, `nvpmodel -p --verbose` |
| Docker | 29.1.3 | `docker --version` |

Flower requirement (checked on the Mac): `flwr 1.30.0` requires Python `>=3.10,<4.0`. The Mac runs Python 3.10.20 (project conda environment) and the Jetson Python 3.12.3. Both run the same `flwr==1.30.0`, and SuperLink and SuperNode only exchange serialized messages over gRPC, so the Python versions do not need to match.

## 3. ARM64 requirements

- **Architecture**: aarch64 with an integrated Ampere GPU sharing system memory.
- **PyTorch**: must be a CUDA 13 build for aarch64 and Python 3.12 (cp312). JetPack 7 aligns Jetson with the standard ARM server (SBSA) CUDA stack, so the official aarch64 CUDA wheels are the first option to test; the fallback is an NVIDIA PyTorch container run with Docker. Success criterion: `torch.cuda.is_available()` returns `True` and a tensor operation runs on the GPU.
- **CUDA compiler**: not needed; PyTorch wheels ship their own CUDA kernels and only need the driver and runtime libraries.
- **cuDNN**: not installed system-wide. The PyTorch CUDA wheels bring their own cuDNN and CUDA libraries as pip dependencies, so nothing is added to the system.
- **Flower**: install `flwr==1.30.0` **without** the `[simulation]` extra. Ray is only needed to simulate many clients on one machine; a real SuperNode is a single process.
- **Other dependencies**: the ClientApp only needs `numpy`, `pandas`, `rasterio`, `PyYAML`, `matplotlib` and `tqdm` besides PyTorch and Flower. They are pinned to the Mac versions in `requirements-jetson.txt`.
- **Memory**: CPU and GPU share 7.3 GiB. Running headless and booting into `multi-user.target` (no desktop) raises available memory from 4.5 GiB to 6.7 GiB. A swap file is created before training, and the round uses a reduced config (smaller batch, fewer samples and epochs).
- **Data**: only the Meteosat training partition is copied to the Jetson: about 9.5 GB in total, out of 81 GB free. That is the Meteosat images (9.4 GB, an upper bound since the folder also holds the validation locations), the rain targets of the 12,953 Meteosat training rows (91 MB, out of 318 MB for all satellites), the annotation CSV (9 MB) and `norm_stats.json`. GOES and Himawari data never leave the Mac.

## 4. Minimal configuration

- Isolated Python 3.12 virtual environment (`python3 -m venv ~/fl-env`).
- Packages: PyTorch (CUDA 13, aarch64), then `requirements-jetson.txt` (`flwr==1.30.0` and the ClientApp dependencies). No training scripts, plotting tools or notebooks.
- The project code is cloned from GitHub (branch `federated`); the SuperNode receives the ClientApp through `flwr run`.
- Network: the Jetson must reach the SuperLink's Fleet API port on the Mac (tested on Dec 17).

## 5. Verdict

Plan A, adapted to JetPack 7: native installation with the system Python 3.12, a CUDA 13 PyTorch build and Flower 1.30.0. The main risk is PyTorch GPU support on the Orin Nano under JetPack 7, which is tested first. Docker is already installed, so the container fallback needs no extra setup.

## 6. Fallback plan

1. If no native CUDA PyTorch build works: run the SuperNode inside an NVIDIA PyTorch container, with the data directory mounted as a volume.
2. If GPU training fails or runs out of memory: add swap, reduce the batch size, and as a last resort train on the Jetson CPU with a reduced config, documented as a limitation.
3. If the Jetson cannot join at all by Dec 18: run the Dec 19 round with three SuperNodes on the Mac (deployment mode, not simulation) and keep the Jetson as future work.

## 7. Installation log

Planned for Dec 14: swap file, Python 3.12 venv, PyTorch install and GPU check, `requirements-jetson.txt`, ClientApp import check, and one forward pass of the GroupNorm model on the Jetson GPU with the batch time.