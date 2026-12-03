"""纯占位 pytorch3d.renderer 桩（仅满足 GVHMR demo.py 顶层 import，推理期不调用渲染）。"""
from __future__ import annotations

from .cameras import look_at_rotation


class _Stub:
    def __init__(self, *args, **kwargs):
        pass


PerspectiveCameras = _Stub
TexturesVertex = _Stub
PointLights = _Stub
Materials = _Stub
RasterizationSettings = _Stub
MeshRenderer = _Stub
MeshRasterizer = _Stub
SoftPhongShader = _Stub

__all__ = [
    "PerspectiveCameras",
    "TexturesVertex",
    "PointLights",
    "Materials",
    "RasterizationSettings",
    "MeshRenderer",
    "MeshRasterizer",
    "SoftPhongShader",
    "look_at_rotation",
]
