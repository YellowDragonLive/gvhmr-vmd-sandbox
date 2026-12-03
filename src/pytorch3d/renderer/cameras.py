"""纯占位 pytorch3d.renderer.cameras 桩。"""
from __future__ import annotations

import torch


def look_at_rotation(*args, **kwargs) -> torch.Tensor:
    return torch.eye(3).unsqueeze(0)
