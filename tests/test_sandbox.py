"""GVHMR-VMD 独立沙盒单元测试：验证 pytorch3d 算子精度、T-Pose->A-Pose 重定向、转身不拧腰、防滑锁死与 GVHMR 导入。"""
from __future__ import annotations

import math
import struct
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

SANDBOX_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SANDBOX_ROOT / "src"))
sys.path.insert(1, str(SANDBOX_ROOT / "vendor" / "GVHMR"))

from pytorch3d.transforms import (  # noqa: E402
    axis_angle_to_matrix,
    euler_angles_to_matrix,
    matrix_to_axis_angle,
    matrix_to_quaternion,
    matrix_to_rotation_6d,
    quaternion_to_axis_angle,
    quaternion_to_matrix,
    rotation_6d_to_matrix,
)
from smpl_to_vmd import (  # noqa: E402
    STD_TDA_UPPER_ARM_RAD,
    generate_mock_smpl_dance,
    retarget_smpl_to_vmd,
    verify_vmd_6section_eof_bytes,
)


def _read_first_bone_quats(vmd_path: Path) -> dict[str, tuple[float, float, float, float]]:
    data = vmd_path.read_bytes()
    cnt = struct.unpack_from("<I", data, 50)[0]
    out: dict[str, tuple[float, float, float, float]] = {}
    pos = 54
    for _ in range(cnt):
        raw_name = data[pos : pos + 15].split(b"\x00", 1)[0].decode("shift_jis", errors="replace")
        f_idx, px, py, pz, qx, qy, qz, qw = struct.unpack_from("<I7f", data, pos + 15)
        if f_idx == 0:
            out[raw_name] = (qx, qy, qz, qw)
        pos += 111
    return out


def test_pytorch3d_transforms_match_scipy_and_no_nan():
    rng = np.random.default_rng(42)
    aa = rng.uniform(-1.5, 1.5, size=(32, 3)).astype(np.float32)
    t_aa = torch.from_numpy(aa)
    mats = axis_angle_to_matrix(t_aa)
    scipy_mats = Rotation.from_rotvec(aa).as_matrix()
    assert np.max(np.abs(mats.numpy() - scipy_mats)) < 1e-5

    q = matrix_to_quaternion(mats)
    mats2 = quaternion_to_matrix(q)
    assert np.max(np.abs(mats2.numpy() - scipy_mats)) < 1e-5

    d6 = matrix_to_rotation_6d(mats)
    mats3 = rotation_6d_to_matrix(d6)
    assert np.max(np.abs(mats3.numpy() - scipy_mats)) < 1e-5

    aa_back = matrix_to_axis_angle(mats)
    mats4 = axis_angle_to_matrix(aa_back)
    assert np.max(np.abs(mats4.numpy() - scipy_mats)) < 1e-5

    eul = torch.tensor([[0.2, -0.4, 0.7]], dtype=torch.float32)
    r_eul = euler_angles_to_matrix(eul, "XYZ").numpy()[0]
    r_sc = Rotation.from_euler("XYZ", [0.2, -0.4, 0.7]).as_matrix()
    assert np.max(np.abs(r_eul - r_sc)) < 1e-5

    # 校验 w=-1 奇异点不出 NaN
    q_neg = torch.tensor([[-1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    aa_neg = quaternion_to_axis_angle(q_neg)
    assert torch.isfinite(aa_neg).all()
    assert float(aa_neg.abs().max()) < 1e-6


def test_retarget_mock_dance_eof_and_contract13(tmp_path: Path):
    g_ori, b_pose, transl = generate_mock_smpl_dance(120, fps=30.0)
    out_vmd = tmp_path / "mock_dance.vmd"
    info = retarget_smpl_to_vmd(g_ori, b_pose, transl, out_vmd, fps=30.0)
    assert info["eof_ok"] is True
    assert info["frames"] == 120
    assert info["max_pelvis_foot_detach_pmx"] < 2.5
    eof_ok, stats = verify_vmd_6section_eof_bytes(out_vmd.read_bytes())
    assert eof_ok is True
    assert stats["bone"] == 32 * 120


def test_tpose_to_apose_arm_and_180_turn_no_waist_break(tmp_path: Path):
    """验证 T-Pose 精确抬臂 +35.44°（方向正确不翻倍）且转身 180° 上半身与双足 IK 同步转身不拧腰。"""
    g_ori = np.zeros((3, 3), dtype=np.float64)
    b_pose = np.zeros((3, 63), dtype=np.float64)
    transl = np.zeros((3, 3), dtype=np.float64)
    out_tpose = tmp_path / "tpose.vmd"
    retarget_smpl_to_vmd(g_ori, b_pose, transl, out_tpose, fps=30.0, smooth_alpha=1.0)
    quats = _read_first_bone_quats(out_tpose)

    # 左腕在 Three.js mirror=true 空间中应为 Rz(-35.44°) -> 对应 VMD q = (qx, -qy, -qz, qw) => qz = +sin(35.44°/2)
    l_arm = quats["左腕"]
    r_arm = quats["右腕"]
    expected_sin = math.sin(STD_TDA_UPPER_ARM_RAD / 2.0)
    assert abs(l_arm[2] - expected_sin) < 1e-3, f"左腕抬臂角符号/幅度异常: {l_arm}"
    assert abs(r_arm[2] + expected_sin) < 1e-3, f"右腕抬臂角符号/幅度异常: {r_arm}"

    # 绕 Y 轴转身 180°：下半身、上半身、左/右足ＩＫ 都必须同步旋转 180°（|qy| ≈ 1.0），彻底防断腰
    g_turn = np.tile(np.array([[0.0, math.pi, 0.0]]), (3, 1))
    out_turn = tmp_path / "turn180.vmd"
    retarget_smpl_to_vmd(g_turn, b_pose, transl, out_turn, fps=30.0, smooth_alpha=1.0)
    q_turn = _read_first_bone_quats(out_turn)
    for bname in ("下半身", "上半身", "左足ＩＫ", "右足ＩＫ"):
        assert abs(abs(q_turn[bname][1]) - 1.0) < 1e-2, f"{bname} 转身 180° 未同步旋转: {q_turn[bname]}"


def test_gvhmr_runtime_imports_smoke():
    """冒烟测试：确认沙盒环境能完整导入 GVHMR 静态机位推理所需模块。"""
    from hmr4d.configs import register_store_gvhmr
    from hmr4d.model.gvhmr.gvhmr_pl_demo import DemoPL
    from hmr4d.utils.preproc import Extractor, Tracker, VitPoseExtractor

    assert callable(register_store_gvhmr)
    assert DemoPL is not None
    assert Tracker is not None and Extractor is not None and VitPoseExtractor is not None
