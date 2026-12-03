"""GVHMR-VMD 独立沙盒统一 CLI（适配 Windows + RTX 3060 Ti 8GB）。

用法：
  python mocap_cli.py --video <in.mp4> --out-vmd <out.vmd> [--out-wav <out.wav>]
                      [--static-cam] [--max-sec 60] [--mock] [--progress-json <status.json>]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

SANDBOX_ROOT = Path(__file__).resolve().parent
SRC_DIR = SANDBOX_ROOT / "src"
GVHMR_DIR = SANDBOX_ROOT / "vendor" / "GVHMR"
CKPT_DIR = SANDBOX_ROOT / "checkpoints"

for p in (str(SRC_DIR), str(GVHMR_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from smpl_to_vmd import (  # noqa: E402
    build_mock_camera_vmd,
    generate_mock_smpl_dance,
    gv_ay_to_ayfz,
    load_smplx_j_template_24,
    retarget_smpl_to_vmd,
    solve_and_write_matched_camera_vmd,
)


def find_ffmpeg() -> str:
    env = os.environ.get("VMD_FFMPEG")
    if env and Path(env).is_file():
        return env
    found = shutil.which("ffmpeg")
    if found:
        return found
    for pat in (
        r"C:\Users\*\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_*\ffmpeg-*\bin\ffmpeg.exe",
        r"C:\ffmpeg\bin\ffmpeg.exe",
    ):
        hits = sorted(glob.glob(pat))
        if hits:
            return hits[-1]
    return "ffmpeg"


def _write_progress(progress_path: Path | None, stage: str, percent: int, message: str) -> None:
    if not progress_path:
        return
    try:
        progress_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = progress_path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps({"stage": stage, "percent": percent, "message": message, "ts": time.time()}, ensure_ascii=False),
            encoding="utf-8",
        )
        tmp.replace(progress_path)
    except OSError:
        pass


def _probe_video_duration(video_path: Path) -> float:
    ff = find_ffmpeg()
    ffprobe = str(Path(ff).with_name("ffprobe.exe")) if ff.lower().endswith("ffmpeg.exe") else "ffprobe"
    r = subprocess.run(
        [
            ffprobe, "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", str(video_path),
        ],
        capture_output=True,
        text=True,
    )
    if r.returncode == 0 and r.stdout.strip():
        try:
            return max(0.5, float(r.stdout.strip()))
        except ValueError:
            pass
    return 10.0


def _preprocess_video_and_audio(
    video_path: Path,
    norm_mp4: Path,
    out_wav: Path | None,
    max_sec: float,
) -> tuple[float, bool]:
    """用 FFmpeg 抽离 44.1kHz 音轨并将视频归一为 30fps / 长边 <= 1280p（8GB 显存友好）。"""
    ff = find_ffmpeg()
    src_dur = _probe_video_duration(video_path)
    use_dur = min(src_dur, max(1.0, float(max_sec)))

    # 1. 归一化视频（30fps，最长边 <= 1280，偶数宽高）
    vf = "scale='if(gte(iw,ih),min(1280,iw),-2)':'if(gte(iw,ih),-2,min(1280,ih))',fps=30"
    subprocess.run(
        [
            ff, "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(video_path),
            "-t", f"{use_dur:.4f}",
            "-vf", vf,
            "-c:v", "libx264", "-preset", "fast", "-crf", "18",
            "-pix_fmt", "yuv420p", "-an",
            str(norm_mp4),
        ],
        check=True,
    )

    # 2. 提取音轨（若原视频无音轨则生成同长静音 WAV 防下游报错）
    has_audio = False
    if out_wav is not None:
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        r_aud = subprocess.run(
            [
                ff, "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(video_path),
                "-t", f"{use_dur:.4f}",
                "-vn", "-acodec", "pcm_s16le", "-ar", "44100", "-ac", "2",
                str(out_wav),
            ],
            capture_output=True,
        )
        if r_aud.returncode == 0 and out_wav.is_file() and out_wav.stat().st_size > 44:
            has_audio = True
        else:
            subprocess.run(
                [
                    ff, "-y", "-hide_banner", "-loglevel", "error",
                    "-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo",
                    "-t", f"{use_dur:.4f}",
                    "-acodec", "pcm_s16le", str(out_wav),
                ],
                check=True,
            )
    return use_dur, has_audio


def _run_gvhmr_inference(
    norm_mp4: Path,
    work_dir: Path,
    *,
    static_cam: bool = True,
    progress_path: Path | None = None,
) -> tuple[dict, float, tuple[int, int]]:
    """在 RTX 3060 Ti 8GB 下分阶段执行 GVHMR 静态机位推理，严格按阶段释放显存。"""
    import gc
    import torch

    # PyTorch 2.6+ 兼容：GVHMR/HMR2/ViTPose 官方权重含非 tensor 配置对象，受信任本地权重允许加载
    _orig_torch_load = torch.load

    def _compat_torch_load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return _orig_torch_load(*args, **kwargs)

    torch.load = _compat_torch_load  # type: ignore[assignment]

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    orig_cwd = os.getcwd()
    os.chdir(str(GVHMR_DIR))
    try:
        from hydra import compose, initialize_config_module
        import hydra
        from hmr4d.configs import register_store_gvhmr
        from hmr4d.model.gvhmr.gvhmr_pl_demo import DemoPL
        from hmr4d.utils.geo.hmr_cam import estimate_K, get_bbx_xys_from_xyxy
        from hmr4d.utils.net_utils import detach_to_cpu
        from hmr4d.utils.preproc import Extractor, Tracker, VitPoseExtractor
        from hmr4d.utils.video_io_utils import get_video_lwh

        length, width, height = get_video_lwh(norm_mp4)
        with initialize_config_module(version_base="1.3", config_module="hmr4d.configs"):
            register_store_gvhmr()
            cfg = compose(
                config_name="demo",
                overrides=[
                    f"video_name={norm_mp4.stem}",
                    f"static_cam={str(static_cam).lower()}",
                    "verbose=false",
                    "use_dpvo=false",
                    f"output_root={work_dir.as_posix()}",
                ],
            )

        _write_progress(progress_path, "gvhmr_pose", 28, "YOLO 单人追踪中…")
        tracker = Tracker()
        bbx_xyxy = tracker.get_one_track(str(norm_mp4)).float()
        bbx_xys = get_bbx_xys_from_xyxy(bbx_xyxy, base_enlarge=1.2).float()
        del tracker
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        _write_progress(progress_path, "gvhmr_pose", 45, "ViTPose 2D 骨骼关键点提取中…")
        vitpose = VitPoseExtractor()
        kp2d = vitpose.extract(str(norm_mp4), bbx_xys)
        del vitpose
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        _write_progress(progress_path, "gvhmr_pose", 65, "HMR2 视觉特征提取中…")
        extractor = Extractor()
        f_imgseq = extractor.extract_video_features(str(norm_mp4), bbx_xys)
        del extractor
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        _write_progress(progress_path, "gvhmr_pose", 80, "GVHMR 抗滑步 3D 姿态恢复中…")
        K_fullimg = estimate_K(width, height).repeat(length, 1, 1)
        data = {
            "length": torch.tensor(length),
            "bbx_xys": bbx_xys,
            "kp2d": kp2d,
            "K_fullimg": K_fullimg,
            # GVHMR cam_angvel 为 6D 旋转表示，静态相机单位阵为 [1,0,0,0,1,0] 而非全零
            "cam_angvel": torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=torch.float32).repeat(length, 1),
            "f_imgseq": f_imgseq,
        }

        model: DemoPL = hydra.utils.instantiate(cfg.model, _recursive_=False)
        model.load_pretrained_model(cfg.ckpt_path)
        model = model.eval().cuda()
        with torch.no_grad():
            pred = model.predict(data, static_cam=static_cam)
        pred = detach_to_cpu(pred)
        del model
        gc.collect()
        peak_vram_mb = (
            float(torch.cuda.max_memory_allocated() / (1024 * 1024))
            if torch.cuda.is_available()
            else 0.0
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return pred, peak_vram_mb, (int(width), int(height))
    finally:
        os.chdir(orig_cwd)
        torch.load = _orig_torch_load


def main() -> int:
    ap = argparse.ArgumentParser(description="GVHMR 视频动捕转 MMD 32 标准骨 .vmd")
    ap.add_argument("--video", required=True, help="输入舞蹈视频路径")
    ap.add_argument("--out-vmd", required=True, help="输出 .vmd 路径")
    ap.add_argument("--out-cam-vmd", default="", help="可选：输出同源反解原片相机 .vmd 路径")
    ap.add_argument("--out-wav", default="", help="可选：输出提取的原声 .wav 路径")
    ap.add_argument(
        "--static-cam",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="静态机位跳过 DPVO（支持 --no-static-cam 关闭）",
    )
    ap.add_argument("--max-sec", type=float, default=60.0, help="最大处理时长（秒）")
    ap.add_argument("--mock", action="store_true", help="离线 Mock 律动模式（无需权重与 GPU）")
    ap.add_argument("--progress-json", default="", help="可选：进度状态 JSON 文件路径")
    ap.add_argument("--result-json", default="", help="可选：结构化结果 JSON 输出文件路径")
    args = ap.parse_args()

    t0 = time.time()
    video_path = Path(args.video).resolve()
    if not video_path.is_file():
        print(json.dumps({"ok": False, "error": f"视频文件不存在: {video_path}"}, ensure_ascii=False))
        return 2

    out_vmd = Path(args.out_vmd).resolve()
    out_cam_vmd = Path(args.out_cam_vmd).resolve() if args.out_cam_vmd else None
    out_wav = Path(args.out_wav).resolve() if args.out_wav else None
    prog = Path(args.progress_json).resolve() if args.progress_json else None

    with tempfile.TemporaryDirectory(prefix="gvhmr_vmd_") as tmp_s:
        tmp_dir = Path(tmp_s)
        norm_mp4 = tmp_dir / "input_30fps.mp4"

        _write_progress(prog, "extract_audio", 12, "FFmpeg 抽离音轨与 30fps 视频归一…")
        use_dur, has_audio = _preprocess_video_and_audio(video_path, norm_mp4, out_wav, args.max_sec)
        peak_vram_mb = 0.0
        engine_name = "mock"
        static_conf = None
        incam_tuple = None
        j_tmpl = None

        if args.mock:
            _write_progress(prog, "gvhmr_pose", 60, "Mock 模式生成 3D 骨架律动…")
            n_frames = max(30, int(round(use_dur * 30.0)))
            g_ori, b_pose, transl = generate_mock_smpl_dance(n_frames, fps=30.0)
        else:
            engine_name = "gvhmr_static" if args.static_cam else "gvhmr_dynamic"
            gvhmr_inputs = GVHMR_DIR / "inputs" / "checkpoints"
            if not gvhmr_inputs.exists():
                gvhmr_inputs.parent.mkdir(parents=True, exist_ok=True)
                subprocess.run(
                    ["cmd", "/c", "mklink", "/J", str(gvhmr_inputs), str(CKPT_DIR)],
                    check=False,
                    capture_output=True,
                )
            pred, peak_vram_mb, img_wh = _run_gvhmr_inference(
                norm_mp4, tmp_dir / "gvhmr_work", static_cam=bool(args.static_cam), progress_path=prog
            )
            sp = pred["smpl_params_global"]
            g_ori = sp["global_orient"].detach().float().cpu().numpy()
            b_pose = sp["body_pose"].detach().float().cpu().numpy()
            transl = sp["transl"].detach().float().cpu().numpy()

            # 加载真实 SMPLX_NEUTRAL.npz 骨架（含预测 betas 体型），彻底消除 Pelvis 原点 -0.351m vs +0.94m 差值
            smplx_npz = CKPT_DIR / "body_models" / "smplx" / "SMPLX_NEUTRAL.npz"
            if smplx_npz.is_file():
                betas_np = sp["betas"].detach().float().cpu().numpy() if "betas" in sp else None
                j_tmpl = load_smplx_j_template_24(smplx_npz, betas=betas_np)

            j0 = j_tmpl[0] if j_tmpl is not None else None
            # GVHMR pred["smpl_params_global"] 输出在 GV0(ay) 系（相机位于 -Z 看向 +Z），
            # 经绕 +Y 左乘 180° 转入 retarget_smpl_to_vmd 约定的正面 +Z（ayfz）基准系
            g_ori, transl = gv_ay_to_ayfz(g_ori, transl, j_pelvis=j0)

            sp_incam = pred.get("smpl_params_incam")
            K_fullimg = pred.get("K_fullimg")
            if sp_incam is not None and K_fullimg is not None:
                incam_tuple = (
                    sp_incam["global_orient"].detach().float().cpu().numpy(),
                    sp_incam["transl"].detach().float().cpu().numpy(),
                    K_fullimg.detach().float().cpu().numpy(),
                    img_wh,
                )
            net_out = pred.get("net_outputs") or {}
            logits = net_out.get("static_conf_logits")
            if logits is not None:
                import numpy as np

                lg = np.nan_to_num(logits[0].detach().float().cpu().numpy().astype(np.float64), nan=0.0)
                static_conf = 1.0 / (1.0 + np.exp(-np.clip(lg, -20.0, 20.0)))

        _write_progress(prog, "retarget_vmd", 92, "SMPL → MMD 32 骨重定向与同源原片相机反解…")
        retarget_info = retarget_smpl_to_vmd(
            g_ori,
            b_pose,
            transl,
            out_vmd,
            fps=30.0,
            j_template=j_tmpl,
            static_conf=static_conf,
            return_pose_context=bool(out_cam_vmd),
            model_name=f"VX01_{video_path.stem[:12]}",
        )
        pose_ctx = retarget_info.pop("_pose_ctx", None)

        cam_frames_cnt = 0
        estimated_fov = 45
        if out_cam_vmd is not None and pose_ctx is not None:
            if incam_tuple is not None:
                g_c, t_c, K_arr, wh = incam_tuple
                cam_info = solve_and_write_matched_camera_vmd(
                    g_c,
                    t_c,
                    K_arr,
                    wh,
                    pose_ctx["pelvis_pos_rh"],
                    pose_ctx["R_pelvis_ay"],
                    pose_ctx["scale"],
                    out_cam_vmd,
                    j_pelvis=(j_tmpl[0] if j_tmpl is not None else None),
                )
            else:
                cam_info = build_mock_camera_vmd(pose_ctx["pelvis_pos_rh"], out_cam_vmd, fov_deg=45)
            cam_frames_cnt = int(cam_info.get("camera_frames", 0))
            estimated_fov = int(cam_info.get("estimated_fov_deg", 45))

    elapsed = round(time.time() - t0, 2)
    result = {
        "ok": True,
        "engine": engine_name,
        "video": str(video_path),
        "out_vmd": str(out_vmd),
        "out_cam_vmd": str(out_cam_vmd) if out_cam_vmd else "",
        "camera_frames": cam_frames_cnt,
        "estimated_fov_deg": estimated_fov,
        "out_wav": str(out_wav) if out_wav else "",
        "has_audio": has_audio,
        "elapsed_sec": elapsed,
        "peak_vram_mb": round(peak_vram_mb, 1),
        **retarget_info,
    }
    _write_progress(prog, "done", 100, f"动捕完成（{retarget_info['frames']} 帧，耗时 {elapsed}s）")
    payload_str = json.dumps(result, ensure_ascii=False)
    if args.result_json:
        rpath = Path(args.result_json).resolve()
        rpath.parent.mkdir(parents=True, exist_ok=True)
        rpath.write_text(payload_str, encoding="utf-8")
    print(payload_str)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
