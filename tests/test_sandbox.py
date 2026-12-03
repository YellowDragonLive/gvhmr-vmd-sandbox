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
sys.path.insert(0, str(SANDBOX_ROOT))
sys.path.insert(1, str(SANDBOX_ROOT / "src"))
sys.path.insert(2, str(SANDBOX_ROOT / "vendor" / "GVHMR"))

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
    DEFAULT_SMPL_J_TEMPLATE,
    STD_TDA_UPPER_ARM_RAD,
    generate_mock_smpl_dance,
    gv_ay_to_ayfz,
    retarget_smpl_to_vmd,
    solve_and_write_matched_camera_vmd,
    verify_vmd_6section_eof_bytes,
)


def _read_first_bone_samples(vmd_path: Path) -> dict[str, tuple[float, float, float, float, float, float, float]]:
    data = vmd_path.read_bytes()
    cnt = struct.unpack_from("<I", data, 50)[0]
    out: dict[str, tuple[float, float, float, float, float, float, float]] = {}
    pos = 54
    for _ in range(cnt):
        raw_name = data[pos : pos + 15].split(b"\x00", 1)[0].decode("shift_jis", errors="replace")
        f_idx, px, py, pz, qx, qy, qz, qw = struct.unpack_from("<I7f", data, pos + 15)
        if f_idx == 0:
            out[raw_name] = (px, py, pz, qx, qy, qz, qw)
        pos += 111
    return out


def _read_first_bone_quats(vmd_path: Path) -> dict[str, tuple[float, float, float, float]]:
    return {k: v[3:7] for k, v in _read_first_bone_samples(vmd_path).items()}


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


def test_gv_ay_to_ayfz_camera_facing_alignment(tmp_path: Path):
    """验证 GV0(ay) 下正对 -Z 相机站立（global_orient=[0,π,0]）经对齐后在 MMD 中正对镜头且双脚不交叉。"""
    g_ori_gv = np.tile(np.array([[0.0, math.pi, 0.0]]), (10, 1))
    b_pose = np.zeros((10, 63), dtype=np.float64)
    transl_gv = np.zeros((10, 3), dtype=np.float64)
    g_ori_fz, transl_fz = gv_ay_to_ayfz(g_ori_gv, transl_gv)

    out_vmd = tmp_path / "gv_aligned.vmd"
    retarget_smpl_to_vmd(g_ori_fz, b_pose, transl_fz, out_vmd, fps=30.0, smooth_alpha=1.0)
    samples = _read_first_bone_samples(out_vmd)

    for bname in ("下半身", "上半身", "左足ＩＫ", "右足ＩＫ"):
        qw = samples[bname][6]
        assert abs(qw) > 0.99, f"{bname} 应正对镜头(|qw|>0.99)，实测: {samples[bname]}"
    for ik_name in ("左足ＩＫ", "右足ＩＫ"):
        px = samples[ik_name][0]
        assert abs(px) < 0.5, f"{ik_name} 静止横偏应接近 0 防双脚交叉，实测 px={px}"


def test_matched_camera_vmd_eof_and_pose_inversion(tmp_path: Path):
    """验证 incam+global 同源相机反解（含负 Y 真实 SMPL-X 骨盆原点）：6 段 EOF、FOV=47° 且垂直高度不飞天。"""
    L = 10
    # 模拟真实 SMPLX_NEUTRAL.npz 负 Y 骨盆原点（y ≈ -0.3514m）
    j_tmpl_smplx = DEFAULT_SMPL_J_TEMPLATE - np.array([[0.0, 1.2914, 0.0]], dtype=np.float64)
    g_ori_fz = np.zeros((L, 3), dtype=np.float64)
    b_pose = np.zeros((L, 63), dtype=np.float64)
    transl_fz = np.zeros((L, 3), dtype=np.float64)

    out_vmd = tmp_path / "body.vmd"
    info = retarget_smpl_to_vmd(
        g_ori_fz,
        b_pose,
        transl_fz,
        out_vmd,
        fps=30.0,
        j_template=j_tmpl_smplx,
        smooth_alpha=1.0,
        return_pose_context=True,
    )
    ctx = info["_pose_ctx"]

    # 构造微仰拍 +6° 相机（距舞者 2.6m，720x1280，fy=1468.6 => 垂直 FOV=47°）
    pitch = math.radians(6.0)
    R_tilt_x = Rotation.from_euler("X", -pitch).as_matrix()
    R_pelvis_c = R_tilt_x @ np.diag([1.0, -1.0, -1.0])
    g_ori_c = np.tile(Rotation.from_matrix(R_pelvis_c).as_rotvec(), (L, 1))
    P_pelvis_c = np.array([0.0, 0.1, 2.6], dtype=np.float64)
    transl_c = np.tile(P_pelvis_c - j_tmpl_smplx[0], (L, 1))

    K = np.zeros((L, 3, 3), dtype=np.float64)
    K[:, 0, 0] = 1468.6
    K[:, 1, 1] = 1468.6
    K[:, 0, 2] = 360.0
    K[:, 1, 2] = 640.0
    K[:, 2, 2] = 1.0

    out_cam = tmp_path / "matched_cam.vmd"
    cam_info = solve_and_write_matched_camera_vmd(
        g_ori_c,
        transl_c,
        K,
        (720, 1280),
        ctx["pelvis_pos_rh"],
        ctx["R_pelvis_ay"],
        ctx["scale"],
        out_cam,
        j_pelvis=j_tmpl_smplx[0],
        smooth_sigma=0.0,
    )
    assert cam_info["eof_ok"] is True
    assert cam_info["camera_frames"] == L
    assert cam_info["estimated_fov_deg"] == 47

    raw = out_cam.read_bytes()
    eof_ok, stats = verify_vmd_6section_eof_bytes(raw)
    assert eof_ok is True and stats["camera"] == L and stats["bone"] == 0

    off = 50 + 4 + 4 + 4
    f_idx, dist, px, py, pz, rx, ry, rz = struct.unpack_from("<I7f", raw, off)
    fov, persp = struct.unpack_from("<IB", raw, off + 56)
    assert f_idx == 0 and dist < 0.0 and fov == 47 and persp == 0
    assert 10.0 < py < 16.0, f"相机垂直注视高度异常（疑似 SMPLX 原点未对齐）: py={py}"

    M = Rotation.from_euler("ZXY", [-rz, -rx, -ry]).as_matrix()
    fwd_raw = M[:, 2]
    fwd_rh = np.array([-fwd_raw[0], fwd_raw[1], fwd_raw[2]], dtype=np.float64)
    target_rh = np.array([-px, py, pz], dtype=np.float64)
    cam_pos_rh = target_rh - abs(dist) * fwd_rh

    expected_fwd = np.array([0.0, math.sin(pitch), math.cos(pitch)], dtype=np.float64)
    assert np.max(np.abs(fwd_rh - expected_fwd)) < 1e-3, f"视线角还原偏差: {fwd_rh} vs {expected_fwd}"
    assert abs(np.linalg.norm(ctx["pelvis_pos_rh"][0] - cam_pos_rh) - np.linalg.norm(P_pelvis_c) * ctx["scale"]) < 1e-2


def test_static_conf_foot_lock_and_cli_mock_cam(tmp_path: Path):
    """验证原生 static_conf 足底融合锁死与 mocap_cli.py --mock --out-cam-vmd 闭环。"""
    import subprocess
    from mocap_cli import find_ffmpeg

    g_ori, b_pose, transl = generate_mock_smpl_dance(30, fps=30.0)
    conf = np.ones((30, 6), dtype=np.float64) * 0.9
    out_vmd = tmp_path / "conf_lock.vmd"
    info = retarget_smpl_to_vmd(g_ori, b_pose, transl, out_vmd, fps=30.0, static_conf=conf)
    assert info["eof_ok"] is True and info["avg_foot_slip_m_per_frame"] < 0.01

    vid = tmp_path / "tiny.mp4"
    subprocess.run(
        [
            find_ffmpeg(), "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "color=c=0x223344:s=160x240:r=30:d=1.2",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(vid),
        ],
        check=True,
    )
    cli_vmd = tmp_path / "cli_out.vmd"
    cli_cam = tmp_path / "cli_cam.vmd"
    r = subprocess.run(
        [
            sys.executable,
            str(SANDBOX_ROOT / "mocap_cli.py"),
            "--video", str(vid),
            "--out-vmd", str(cli_vmd),
            "--out-cam-vmd", str(cli_cam),
            "--mock",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert cli_vmd.is_file() and cli_cam.is_file()
    ok_b, _ = verify_vmd_6section_eof_bytes(cli_vmd.read_bytes())
    ok_c, st_c = verify_vmd_6section_eof_bytes(cli_cam.read_bytes())
    assert ok_b is True and ok_c is True and st_c["camera"] >= 30


def test_gvhmr_runtime_imports_smoke():
    """冒烟测试：确认沙盒环境能完整导入 GVHMR 静态机位推理所需模块。"""
    from hmr4d.configs import register_store_gvhmr
    from hmr4d.model.gvhmr.gvhmr_pl_demo import DemoPL
    from hmr4d.utils.preproc import Extractor, Tracker, VitPoseExtractor

    assert callable(register_store_gvhmr)
    assert DemoPL is not None
    assert Tracker is not None and Extractor is not None and VitPoseExtractor is not None
