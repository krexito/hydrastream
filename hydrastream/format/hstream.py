"""Binary `.hstream` cartridge container (`HSTR` magic header, FP16 exact or 2-bit packed group quantization)."""
from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

MAGIC = b"HSTR"
VERSION = 1


def _pack_2bit_group(w: torch.Tensor, group_size: int = 64) -> tuple[bytes, bytes, bytes, list[int]]:
    """Quantize a 2D weight tensor to 2-bit unsigned codes `{0,1,2,3}` with per-group FP16 scale & zero."""
    shape = list(w.shape)
    flat = w.detach().float().cpu().reshape(-1)
    pad = (-flat.numel()) % group_size
    if pad:
        flat = torch.cat([flat, torch.zeros(pad, dtype=torch.float32)])
    g = flat.view(-1, group_size)
    mins = g.min(dim=-1, keepdim=True).values
    maxs = g.max(dim=-1, keepdim=True).values
    scales = ((maxs - mins) / 3.0).clamp_min(1e-8)
    q = torch.round((g - mins) / scales).clamp(0, 3).to(torch.uint8).reshape(-1).numpy()
    # Pack 4 x 2-bit values per byte
    q_pad = (-len(q)) % 4
    if q_pad:
        q = np.concatenate([q, np.zeros(q_pad, dtype=np.uint8)])
    q4 = q.reshape(-1, 4)
    packed = (q4[:, 0] | (q4[:, 1] << 2) | (q4[:, 2] << 4) | (q4[:, 3] << 6)).astype(np.uint8)
    return packed.tobytes(), scales.squeeze(-1).half().numpy().tobytes(), mins.squeeze(-1).half().numpy().tobytes(), shape


def _unpack_2bit_group(packed_b: bytes, scales_b: bytes, mins_b: bytes, shape: list[int], group_size: int = 64) -> torch.Tensor:
    packed = np.frombuffer(packed_b, dtype=np.uint8)
    q = np.stack([packed & 3, (packed >> 2) & 3, (packed >> 4) & 3, (packed >> 6) & 3], axis=-1).reshape(-1)
    scales = np.frombuffer(scales_b, dtype=np.float16).astype(np.float32)
    mins = np.frombuffer(mins_b, dtype=np.float16).astype(np.float32)
    n_groups = len(scales)
    q = q[: n_groups * group_size].reshape(n_groups, group_size).astype(np.float32)
    w = (q * scales[:, None] + mins[:, None]).reshape(-1)
    numel = int(np.prod(shape))
    return torch.from_numpy(w[:numel].copy()).view(*shape)


def save_hstream(
    module: nn.Module,
    path: str | Path,
    *,
    quant_2bit: bool = False,
    group_size: int = 64,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Serialize any `HydraStream` cartridge to a compact binary `.hstream` file."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {"version": VERSION, "quant_2bit": bool(quant_2bit), "group_size": int(group_size), "metadata": metadata or {}, "tensors": []}
    blobs: list[bytes] = []

    for name, tensor in module.state_dict().items():
        if quant_2bit and tensor.ndim == 2 and tensor.numel() >= group_size * 4:
            pb, sb, mb, shape = _pack_2bit_group(tensor, group_size=group_size)
            manifest["tensors"].append({"name": name, "mode": "q2", "shape": shape, "sizes": [len(pb), len(sb), len(mb)]})
            blobs.extend([pb, sb, mb])
        else:
            raw = tensor.detach().cpu().half().numpy().tobytes()
            manifest["tensors"].append({"name": name, "mode": "fp16", "shape": list(tensor.shape), "sizes": [len(raw)]})
            blobs.append(raw)

    header_bytes = json.dumps(manifest, separators=(",", ":")).encode("utf-8")
    with p.open("wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<II", VERSION, len(header_bytes)))
        f.write(header_bytes)
        for b in blobs:
            f.write(b)
    return p


def load_hstream_state_dict(path: str | Path, *, map_location: str | torch.device = "cpu") -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Load state_dict and metadata from a binary `.hstream` file."""
    p = Path(path)
    data = p.read_bytes()
    assert data[:4] == MAGIC, f"Invalid .hstream magic in {p}"
    ver, hlen = struct.unpack("<II", data[4:12])
    assert ver == VERSION, f"Unsupported .hstream version {ver}"
    manifest = json.loads(data[12 : 12 + hlen].decode("utf-8"))
    pos = 12 + hlen
    gs = int(manifest.get("group_size", 64))
    sd: dict[str, torch.Tensor] = {}

    for entry in manifest["tensors"]:
        name = entry["name"]
        shape = entry["shape"]
        sizes = entry["sizes"]
        if entry["mode"] == "q2":
            pb = data[pos : pos + sizes[0]]; pos += sizes[0]
            sb = data[pos : pos + sizes[1]]; pos += sizes[1]
            mb = data[pos : pos + sizes[2]]; pos += sizes[2]
            t = _unpack_2bit_group(pb, sb, mb, shape, group_size=gs)
        else:
            raw = data[pos : pos + sizes[0]]; pos += sizes[0]
            arr = np.frombuffer(raw, dtype=np.float16).reshape(shape).copy()
            t = torch.from_numpy(arr).float()
        sd[name] = t.to(map_location)

    return sd, manifest.get("metadata", {})
