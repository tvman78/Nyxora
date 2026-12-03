"""Detect compute devices (CUDA / Apple MPS / CPU) without hard-depending on torch."""
from __future__ import annotations

import os
import platform
from dataclasses import asdict, dataclass, field
from functools import lru_cache


@dataclass
class Device:
    kind: str  # "cuda" | "mps" | "cpu"
    name: str
    memory_mb: int | None = None


@dataclass
class HardwareInfo:
    os: str
    cpu: str
    cpu_threads: int
    torch_available: bool
    devices: list[Device] = field(default_factory=list)

    @property
    def best(self) -> Device:
        for kind in ("cuda", "mps"):
            for d in self.devices:
                if d.kind == kind:
                    return d
        return self.devices[0]

    def chunk_seconds(self) -> float:
        """Separation chunk length that fits the available accelerator memory."""
        d = self.best
        if d.kind == "cuda" and d.memory_mb:
            if d.memory_mb <= 4096:
                return 8.0
            if d.memory_mb <= 8192:
                return 15.0
            return 30.0
        return 10.0

    def to_dict(self) -> dict:
        data = asdict(self)
        data["best"] = asdict(self.best)
        data["chunk_seconds"] = self.chunk_seconds()
        return data


def _nvidia_smi() -> list[Device]:
    import shutil
    import subprocess

    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    try:
        out = subprocess.run(
            [exe, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    devices = []
    for line in out.strip().splitlines():
        name, _, mem = line.partition(",")
        try:
            devices.append(Device("cuda", name.strip(), int(float(mem))))
        except ValueError:
            continue
    return devices


@lru_cache(maxsize=1)
def detect() -> HardwareInfo:
    devices: list[Device] = []
    torch_ok = False
    try:
        import torch  # type: ignore

        torch_ok = True
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                p = torch.cuda.get_device_properties(i)
                devices.append(Device("cuda", p.name, p.total_memory // (1024 * 1024)))
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            devices.append(Device("mps", "Apple GPU"))
    except Exception:
        pass
    if not torch_ok:
        # GPU exists but torch is not installed yet: report it so the UI can suggest the GPU pack.
        devices.extend(_nvidia_smi())
    devices.append(Device("cpu", platform.processor() or platform.machine()))
    return HardwareInfo(
        os=f"{platform.system()} {platform.release()}",
        cpu=platform.processor() or platform.machine(),
        cpu_threads=os.cpu_count() or 1,
        torch_available=torch_ok,
        devices=devices,
    )


def torch_device() -> str:
    """Device string usable by torch, falling back to cpu when torch has no accelerator."""
    info = detect()
    if not info.torch_available:
        return "cpu"
    return info.best.kind
