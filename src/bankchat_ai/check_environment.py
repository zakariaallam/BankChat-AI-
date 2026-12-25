import shutil
import sys

import torch

from bankchat_ai.config import ROOT


def main():
    gib = 1024 ** 3
    disk = shutil.disk_usage(ROOT)
    print(f"Python {sys.version.split()[0]} | PyTorch {torch.__version__} | CUDA {torch.version.cuda}")
    print(f"Disk free: {disk.free / gib:.1f}/{disk.total / gib:.1f} GiB")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable. GPU training cannot start.")
    for index in range(torch.cuda.device_count()):
        free, total = torch.cuda.mem_get_info(index)
        print(f"GPU {index}: {torch.cuda.get_device_name(index)} | VRAM free: {free / gib:.1f}/{total / gib:.1f} GiB")
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise SystemExit("Native BF16 unavailable on the current GPU.")


if __name__ == "__main__":
    main()
