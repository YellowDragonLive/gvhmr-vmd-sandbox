"""纯 PyTorch 稠密精确回退版 pytorch3d.ops.knn。"""
from __future__ import annotations

from collections import namedtuple
import torch

_KNN = namedtuple("KNN", "dists idx knn")


def knn_points(
    p1: torch.Tensor,
    p2: torch.Tensor,
    lengths1: torch.Tensor | None = None,
    lengths2: torch.Tensor | None = None,
    norm: int = 2,
    K: int = 1,
    version: int = -1,
    return_nn: bool = False,
    return_sorted: bool = True,
):
    """稠密 torch.cdist + topk 实现，与 pytorch3d.ops.knn_points 签名兼容。"""
    dists_all = torch.cdist(p1, p2, p=float(norm))
    if norm == 2:
        dists_all = dists_all.pow(2)
    dists, idx = torch.topk(dists_all, k=min(K, p2.shape[1]), dim=-1, largest=False, sorted=return_sorted)
    knn_pts = None
    if return_nn:
        b, n1, k = idx.shape
        d = p2.shape[-1]
        gather_idx = idx.reshape(b, n1 * k, 1).expand(-1, -1, d)
        knn_pts = torch.gather(p2, 1, gather_idx).reshape(b, n1, k, d)
    return _KNN(dists=dists, idx=idx, knn=knn_pts)
