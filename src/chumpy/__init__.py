"""免编译轻量 chumpy 兼容桩：专用于反序列化 SMPL *.pkl 中的 Ch 数组对象为 np.ndarray。"""
from __future__ import annotations

import numpy as np


class Ch:
    """兼容 pickle 反序列化旧版 chumpy.ch.Ch 对象。"""

    def __init__(self, x=None, *args, **kwargs) -> None:
        self.x = np.asarray(x) if x is not None else np.array([])

    @property
    def r(self) -> np.ndarray:
        return np.asarray(getattr(self, "x", []))

    def __array__(self, dtype=None):
        return np.asarray(self.r, dtype=dtype)

    def __setstate__(self, state):
        if isinstance(state, dict):
            self.__dict__.update(state)
        else:
            self.x = np.asarray(state)


def array(x, *args, **kwargs):
    return np.asarray(x)


ch = type("ch", (), {"Ch": Ch})
reordering = type("reordering", (), {"Select": Ch, "Concatenate": Ch})
ch_ops = type("ch_ops", (), {"add": Ch, "subtract": Ch, "multiply": Ch})
