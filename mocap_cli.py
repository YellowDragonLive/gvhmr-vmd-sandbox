"""GVHMR-VMD 独立沙盒核心执行入口（100% 向下兼容 vmd_studio_repo mocap_service.py，v0.2.0）。

用法：
  python mocap_cli.py --video <in.mp4> --out-vmd <out.vmd> [--out-cam-vmd <cam.vmd>]
                      [--out-wav <out.wav>] [--start-sec 0] [--duration 0] [--max-sec 60]
                      [--target center|largest|left|right] [--static-cam|--no-static-cam]
                      [--fp16|--no-fp16] [--sheet <out.png>] [--mock]
                      [--progress-json <status.json>] [--result-json <res.json>]
"""
from __future__ import annotations

import argparse
import gc
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

SANDBOX_ROOT = Path(__file__).resolve().parent
SRC_DIR = SANDBOX_ROOT / "src"
GVHMR_DIR = SANDBOX_ROOT / "vendor" / "GVHMR"
CKPT_DIR = SANDBOX_ROOT / "checkpoints"

for p in (str(SRC_DIR), str(GVHMR_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from gvhmr_pipeline import (  # noqa: E402
    NoHumanDetectedError,
    stream_hmr2_features,
    stream_vitpose_2d,
    track_main_dancer,
)
from mocap_sheet import generate_mocap_review_sheet  # noqa: E402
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
    *,
    start_sec: float = 0.0,
    duration_sec: float = 0.0,
) -> tuple[float, bool]:
    """用 FFmpeg 精确截取区间、抽离 44.1kHz 立体声音轨并将视频归一为 30fps / 长边 <= 1280p。"""
    ff = find_ffmpeg()
    src_dur = _probe_video_duration(video_path)
    if float(start_sec) < 0.0:
        raise ValueError(f"--start-sec 不能为负数: {start_sec}")
    if float(start_sec) >= src_dur:
        raise ValueError(f"--start-sec ({start_sec:.2f}s) 超出视频总时长 ({src_dur:.2f}s)")
    start_clamped = float(start_sec)
    avail = max(0.5, src_dur - start_clamped)
    req_dur = float(duration_sec) if duration_sec > 0.0 else float(max_sec)
    use_dur = min(avail, max(1.0, min(req_dur, float(max_sec))))

    ss_args = ["-ss", f"{start_clamped:.4f}"] if start_clamped > 1e-3 else []
    vf = "scale='if(gte(iw,ih),min(1280,iw),-2)':'if(gte(iw,ih),-2,min(1280,ih))',fps=30"
    subprocess.run(
        [
            ff, "-y", "-hide_banner", "-loglevel", "error",
            *ss_args,
            "-i", str(video_path),
            "-t", f"{use_dur:.4f}",
            "-vf", vf,
            "-c:v", "libx264", "-preset", "fast", "-crf", "18",
            "-pix_fmt", "yuv420p", "-an",
            str(norm_mp4),
        ],
        check=True,
    )

    has_audio = False
    if out_wav is not None:
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        r_aud = subprocess.run(
            [
                ff, "-y", "-hide_banner", "-loglevel", "error",
                *ss_args,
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
    target_mode: str = "center",
    use_fp16: bool = True,
    progress_path: Path | None = None,
) -> tuple[dict[str, Any], float, tuple[int, int], dict[str, Any]]:
    """在 RTX 3060 Ti 8GB 下执行流式分块 GVHMR 推理，显存恒定 < 4GB 并支持 C 位追踪与硬切检测。"""
    import torch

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

        _write_progress(progress_path, "gvhmr_pose", 24, f"YOLO C 位主舞者追踪中（{target_mode}）…")
        yolo_ckpt = CKPT_DIR / "yolo" / "yolov8x.pt"
        track_res = track_main_dancer(norm_mp4, yolo_ckpt, target_mode=target_mode)
        bbx_xyxy = torch.from_numpy(track_res.bbx_xyxy).float()
        real_len = int(bbx_xyxy.shape[0])
        bbx_xys = get_bbx_xys_from_xyxy(bbx_xyxy, base_enlarge=1.2).float()

        _write_progress(progress_path, "gvhmr_pose", 42, "ViTPose 8GB 流式 2D 骨骼提取中…")
        kp2d = stream_vitpose_2d(norm_mp4, bbx_xys, chunk_frames=96, batch_size=12, use_fp16=use_fp16)

        _write_progress(progress_path, "gvhmr_pose", 64, "HMR2 8GB 流式视觉特征提取中…")
        f_imgseq = stream_hmr2_features(norm_mp4, bbx_xys, chunk_frames=96, batch_size=12, use_fp16=use_fp16)

        _write_progress(progress_path, "gvhmr_pose", 80, "GVHMR 抗滑步 3D 姿态恢复中…")
        eff_len = min(real_len, int(kp2d.shape[0]), int(f_imgseq.shape[0]))
        bbx_xys = bbx_xys[:eff_len]
        kp2d = kp2d[:eff_len]
        f_imgseq = f_imgseq[:eff_len]
        K_fullimg = estimate_K(width, height).repeat(eff_len, 1, 1)

        data = {
            "length": torch.tensor(eff_len),
            "bbx_xys": bbx_xys,
            "kp2d": kp2d,
            "K_fullimg": K_fullimg,
            "cam_angvel": torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=torch.float32).repeat(eff_len, 1),
            "f_imgseq": f_imgseq,
        }

        model: DemoPL | None = None
        try:
            model = hydra.utils.instantiate(cfg.model, _recursive_=False)
            model.load_pretrained_model(cfg.ckpt_path)
            model = model.eval().cuda()
            with torch.no_grad():
                pred = model.predict(data, static_cam=static_cam)
            pred = detach_to_cpu(pred)
        finally:
            if model is not None:
                del model
            gc.collect()
            peak_vram_mb = (
                float(torch.cuda.max_memory_allocated() / (1024 * 1024))
                if torch.cuda.is_available()
                else 0.0
            )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        aux = {
            "bbx_xyxy": track_res.bbx_xyxy[:eff_len],
            "kp2d": kp2d.detach().cpu().numpy(),
            "track_coverage": track_res.track_coverage,
            "stitched_segments": track_res.stitched_segments,
            "used_conf": track_res.used_conf,
            "scene_cut_frames": [c for c in track_res.scene_cut_frames if 0 < c < eff_len],
            "target_mode": track_res.target_mode,
        }
        return pred, peak_vram_mb, (int(width), int(height)), aux
    finally:
        os.chdir(orig_cwd)
        torch.load = _orig_torch_load


def run_mocap_pipeline(
    video_path: Path | str,
    out_vmd: Path | str,
    *,
    out_cam_vmd: Path | str | None = None,
    out_wav: Path | str | None = None,
    sheet_png: Path | str | None = None,
    static_cam: bool = True,
    start_sec: float = 0.0,
    duration_sec: float = 0.0,
    max_sec: float = 60.0,
    target_mode: str = "center",
    use_fp16: bool = True,
    mock: bool = False,
    progress_json: Path | str | None = None,
) -> dict[str, Any]:
    """统一 Python SDK / CLI 动捕主管道，返回完整结构化报告字典。"""
    t0 = time.time()
    vpath = Path(video_path).resolve()
    if not vpath.is_file():
        raise FileNotFoundError(f"视频文件不存在: {vpath}")

    vmd_p = Path(out_vmd).resolve()
    cam_p = Path(out_cam_vmd).resolve() if out_cam_vmd else None
    wav_p = Path(out_wav).resolve() if out_wav else None
    sheet_p = Path(sheet_png).resolve() if sheet_png else None
    prog = Path(progress_json).resolve() if progress_json else None

    with tempfile.TemporaryDirectory(prefix="gvhmr_vmd_") as tmp_s:
        tmp_dir = Path(tmp_s)
        norm_mp4 = tmp_dir / "input_30fps.mp4"

        _write_progress(prog, "extract_audio", 12, "FFmpeg 抽离音轨与 30fps 视频归一…")
        use_dur, has_audio = _preprocess_video_and_audio(
            vpath, norm_mp4, wav_p, max_sec, start_sec=start_sec, duration_sec=duration_sec
        )
        peak_vram_mb = 0.0
        engine_name = "mock"
        static_conf = None
        incam_tuple = None
        j_tmpl = None
        aux: dict[str, Any] = {
            "bbx_xyxy": None,
            "kp2d": None,
            "track_coverage": 1.0,
            "stitched_segments": 1,
            "used_conf": 0.0,
            "scene_cut_frames": [],
            "target_mode": target_mode,
        }

        if mock:
            _write_progress(prog, "gvhmr_pose", 60, "Mock 模式生成 3D 骨架律动…")
            n_frames = max(30, int(round(use_dur * 30.0)))
            g_ori, b_pose, transl = generate_mock_smpl_dance(n_frames, fps=30.0)
        else:
            engine_name = "gvhmr_static" if static_cam else "gvhmr_dynamic"
            gvhmr_inputs = GVHMR_DIR / "inputs" / "checkpoints"
            if not gvhmr_inputs.exists():
                gvhmr_inputs.parent.mkdir(parents=True, exist_ok=True)
                subprocess.run(
                    ["cmd", "/c", "mklink", "/J", str(gvhmr_inputs), str(CKPT_DIR)],
                    check=False,
                    capture_output=True,
                )
            pred, peak_vram_mb, img_wh, aux = _run_gvhmr_inference(
                norm_mp4,
                tmp_dir / "gvhmr_work",
                static_cam=bool(static_cam),
                target_mode=target_mode,
                use_fp16=use_fp16,
                progress_path=prog,
            )
            sp = pred["smpl_params_global"]
            g_ori = sp["global_orient"].detach().float().cpu().numpy()
            b_pose = sp["body_pose"].detach().float().cpu().numpy()
            transl = sp["transl"].detach().float().cpu().numpy()

            smplx_npz = CKPT_DIR / "body_models" / "smplx" / "SMPLX_NEUTRAL.npz"
            if smplx_npz.is_file():
                betas_np = sp["betas"].detach().float().cpu().numpy() if "betas" in sp else None
                j_tmpl = load_smplx_j_template_24(smplx_npz, betas=betas_np)

            j0 = j_tmpl[0] if j_tmpl is not None else None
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

        need_ctx = bool(cam_p is not None or sheet_p is not None)
        _write_progress(prog, "retarget_vmd", 90, "SMPL → MMD 32 骨重定向（Swing-Twist/踝角/分段锁死）…")
        retarget_info = retarget_smpl_to_vmd(
            g_ori,
            b_pose,
            transl,
            vmd_p,
            fps=30.0,
            j_template=j_tmpl,
            static_conf=static_conf,
            scene_cut_frames=aux["scene_cut_frames"],
            return_pose_context=need_ctx,
            model_name=f"VX01_{vpath.stem[:12]}",
        )
        pose_ctx = retarget_info.pop("_pose_ctx", None)

        cam_frames_cnt = 0
        estimated_fov = 45
        if cam_p is not None and pose_ctx is not None:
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
                    cam_p,
                    j_pelvis=(j_tmpl[0] if j_tmpl is not None else None),
                )
            else:
                cam_info = build_mock_camera_vmd(pose_ctx["pelvis_pos_rh"], cam_p, fov_deg=45)
            cam_frames_cnt = int(cam_info.get("camera_frames", 0))
            estimated_fov = int(cam_info.get("estimated_fov_deg", 45))

        sheet_out_str = ""
        if sheet_p is not None and pose_ctx is not None:
            _write_progress(prog, "retarget_vmd", 96, "生成多模态 2D/3D 动捕审查接触表 PNG…")
            sheet_metrics = {
                "engine": engine_name,
                "fps": 30.0,
                "duration_sec": retarget_info["duration_sec"],
                "peak_vram_mb": peak_vram_mb,
                "avg_foot_slip_m_per_frame": retarget_info["avg_foot_slip_m_per_frame"],
                "max_pelvis_foot_detach_pmx": retarget_info["max_pelvis_foot_detach_pmx"],
            }
            generate_mocap_review_sheet(
                sheet_p,
                num_frames=int(retarget_info["frames"]),
                video_path=norm_mp4,
                bbx_xyxy=aux["bbx_xyxy"],
                kp2d=aux["kp2d"],
                joints_rh=pose_ctx.get("J_rh"),
                foot_contacts=pose_ctx.get("foot_contacts"),
                scene_cut_frames=aux["scene_cut_frames"],
                metrics=sheet_metrics,
            )
            sheet_out_str = str(sheet_p)

    elapsed = round(time.time() - t0, 2)
    result = {
        "ok": True,
        "engine": engine_name,
        "video": str(vpath),
        "out_vmd": str(vmd_p),
        "out_cam_vmd": str(cam_p) if cam_p else "",
        "camera_frames": cam_frames_cnt,
        "estimated_fov_deg": estimated_fov,
        "out_wav": str(wav_p) if wav_p else "",
        "has_audio": has_audio,
        "contact_sheet": sheet_out_str,
        "elapsed_sec": elapsed,
        "peak_vram_mb": round(peak_vram_mb, 1),
        "track_coverage": aux["track_coverage"],
        "stitched_segments": aux["stitched_segments"],
        "scene_cut_frames": aux["scene_cut_frames"],
        "target_mode": aux["target_mode"],
        **retarget_info,
    }
    _write_progress(prog, "done", 100, f"动捕完成（{retarget_info['frames']} 帧，耗时 {elapsed}s）")
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description="GVHMR 视频动捕转 MMD 32 标准骨 .vmd (v0.2.0)")
    ap.add_argument("--video", required=True, help="输入舞蹈视频路径")
    ap.add_argument("--out-vmd", required=True, help="输出 .vmd 路径")
    ap.add_argument("--out-cam-vmd", default="", help="可选：输出同源反解原片相机 .vmd 路径")
    ap.add_argument("--out-wav", default="", help="可选：输出提取的原声 .wav 路径")
    ap.add_argument("--sheet", default="", help="可选：输出多模态 2D/3D 动捕视觉审查接触表 PNG 路径")
    ap.add_argument("--start-sec", type=float, default=0.0, help="可选：起始截取秒数（默认 0）")
    ap.add_argument("--duration", type=float, default=0.0, help="可选：截取时长秒数（0 表示按 max-sec 截断）")
    ap.add_argument("--max-sec", type=float, default=60.0, help="最大处理时长（秒）")
    ap.add_argument("--target", choices=("center", "largest", "left", "right"), default="center", help="主舞者选人策略")
    ap.add_argument(
        "--static-cam",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="静态机位跳过 DPVO（支持 --no-static-cam 关闭）",
    )
    ap.add_argument(
        "--fp16",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="ViTPose/HMR2 启用 FP16 流式推理提速省显存（默认开启）",
    )
    ap.add_argument("--mock", action="store_true", help="离线 Mock 律动模式（无需权重与 GPU）")
    ap.add_argument("--progress-json", default="", help="可选：进度状态 JSON 文件路径")
    ap.add_argument("--result-json", default="", help="可选：结构化结果 JSON 输出文件路径")
    args = ap.parse_args()

    try:
        result = run_mocap_pipeline(
            args.video,
            args.out_vmd,
            out_cam_vmd=args.out_cam_vmd or None,
            out_wav=args.out_wav or None,
            sheet_png=args.sheet or None,
            static_cam=bool(args.static_cam),
            start_sec=float(args.start_sec),
            duration_sec=float(args.duration),
            max_sec=float(args.max_sec),
            target_mode=str(args.target),
            use_fp16=bool(args.fp16),
            mock=bool(args.mock),
            progress_json=args.progress_json or None,
        )
    except NoHumanDetectedError as exc:
        err_obj = {"ok": False, "error_type": "NoHumanDetectedError", "error": str(exc), "fix_hint": exc.fix_hint}
        print(json.dumps(err_obj, ensure_ascii=False))
        return 3
    except FileNotFoundError as exc:
        err_obj = {"ok": False, "error_type": "FileNotFoundError", "error": str(exc), "fix_hint": "请检查 --video 输入路径是否存在"}
        print(json.dumps(err_obj, ensure_ascii=False))
        return 2
    except Exception as exc:  # noqa: BLE001
        err_obj = {"ok": False, "error_type": type(exc).__name__, "error": str(exc), "fix_hint": "请先运行 gvhmr-vmd status --json 检查权重与 GPU 显存状态"}
        print(json.dumps(err_obj, ensure_ascii=False))
        return 1

    payload_str = json.dumps(result, ensure_ascii=False)
    if args.result_json:
        rpath = Path(args.result_json).resolve()
        rpath.parent.mkdir(parents=True, exist_ok=True)
        rpath.write_text(payload_str, encoding="utf-8")
    print(payload_str)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
