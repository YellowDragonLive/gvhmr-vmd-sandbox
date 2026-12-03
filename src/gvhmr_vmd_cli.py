"""GVHMR-VMD Agent-Native 多子命令 CLI（对标 cadence-cut / cadence-post 交互契约）。

子命令：
  - status  : 检查 GPU 型号/显存、PyTorch/CUDA 与 5 大预训练权重就绪状态
  - extract : 视频端到端动捕转 MMD 32 骨 .vmd（默认自动生成 *_sheet.png 多模态审查图）
  - inspect : 秒级体检任意 .vmd 文件（6 段 EOF、骨骼覆盖率、契约 13、角速度跳变告警）
  - sheet   : 为已有 .vmd（可选附原视频）独立生成多模态审查接触表 PNG
"""
from __future__ import annotations

import argparse
import contextlib
import json
import sys
from pathlib import Path
from typing import Any

SANDBOX_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = SANDBOX_ROOT / "src"
for p in (str(SANDBOX_ROOT), str(SRC_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from gvhmr_pipeline import NoHumanDetectedError  # noqa: E402
from mocap_cli import CKPT_DIR, run_mocap_pipeline  # noqa: E402
from mocap_sheet import generate_mocap_review_sheet  # noqa: E402
from smpl_to_vmd import inspect_vmd_file  # noqa: E402

_REQUIRED_CKPTS: tuple[tuple[str, int], ...] = (
    ("gvhmr/gvhmr_siga24_release.ckpt", 100_000_000),
    ("yolo/yolov8x.pt", 100_000_000),
    ("vitpose/vitpose-h-multi-coco.pth", 2_000_000_000),
    ("hmr2/epoch=10-step=25000.ckpt", 2_000_000_000),
    ("body_models/smplx/SMPLX_NEUTRAL.npz", 80_000_000),
)


def _emit(payload: dict[str, Any], as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, ensure_ascii=False))
        return
    if not payload.get("ok"):
        print(f"[ERROR] {payload.get('error_type', 'Error')}: {payload.get('error')}")
        if payload.get("fix_hint"):
            print(f"  fix_hint: {payload['fix_hint']}")
        return
    for k, v in payload.items():
        if k == "ok":
            continue
        print(f"  {k}: {v}")


def _cmd_status(args: argparse.Namespace) -> int:
    import torch

    cuda_ok = bool(torch.cuda.is_available())
    gpu_name = torch.cuda.get_device_name(0) if cuda_ok else "CPU"
    vram_total_mb = 0.0
    vram_free_mb = 0.0
    if cuda_ok:
        free_b, total_b = torch.cuda.mem_get_info(0)
        vram_free_mb = round(free_b / (1024 * 1024), 1)
        vram_total_mb = round(total_b / (1024 * 1024), 1)

    missing: list[str] = []
    for rel, min_b in _REQUIRED_CKPTS:
        p = CKPT_DIR / rel
        if not p.is_file() or p.stat().st_size < min_b:
            missing.append(rel)

    payload = {
        "ok": True,
        "version": "0.2.0",
        "sandbox_root": str(SANDBOX_ROOT),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda_available": cuda_ok,
        "gpu_name": gpu_name,
        "vram_total_mb": vram_total_mb,
        "vram_free_mb": vram_free_mb,
        "checkpoints_ready": len(missing) == 0,
        "missing_checkpoints": missing,
    }
    _emit(payload, bool(args.json))
    return 0


def _cmd_extract(args: argparse.Namespace) -> int:
    out_vmd = Path(args.out).resolve()
    sheet_path: Path | None = None
    if args.sheet:
        sheet_path = Path(args.sheet_out).resolve() if args.sheet_out else out_vmd.with_name(f"{out_vmd.stem}_sheet.png")

    try:
        cm = contextlib.redirect_stdout(sys.stderr) if args.json else contextlib.nullcontext()
        with cm:
            res = run_mocap_pipeline(
                args.video,
                out_vmd,
                out_cam_vmd=args.cam_vmd or None,
                out_wav=args.wav or None,
                sheet_png=sheet_path,
                static_cam=bool(args.static_cam),
                start_sec=float(args.start),
                duration_sec=float(args.duration),
                max_sec=float(args.max_sec),
                target_mode=str(args.target),
                use_fp16=bool(args.fp16),
                mock=bool(args.mock),
                progress_json=args.progress_json or None,
            )
    except NoHumanDetectedError as exc:
        _emit({"ok": False, "error_type": "NoHumanDetectedError", "error": str(exc), "fix_hint": exc.fix_hint}, bool(args.json))
        return 3
    except FileNotFoundError as exc:
        _emit({"ok": False, "error_type": "FileNotFoundError", "error": str(exc), "fix_hint": "请检查输入视频路径是否正确"}, bool(args.json))
        return 2
    except Exception as exc:  # noqa: BLE001
        _emit({"ok": False, "error_type": type(exc).__name__, "error": str(exc), "fix_hint": "请运行 gvhmr-vmd status --json 检查权重与显存"}, bool(args.json))
        return 1

    _emit(res, bool(args.json))
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    try:
        res = inspect_vmd_file(args.vmd, fps=float(args.fps))
    except FileNotFoundError as exc:
        _emit({"ok": False, "error_type": "FileNotFoundError", "error": str(exc), "fix_hint": "请检查 .vmd 路径是否存在"}, bool(args.json))
        return 2
    except Exception as exc:  # noqa: BLE001
        _emit({"ok": False, "error_type": type(exc).__name__, "error": str(exc), "fix_hint": "文件可能不是合法的 VMD 0002 二进制文件"}, bool(args.json))
        return 1
    _emit(res, bool(args.json))
    return 0 if res.get("eof_ok") else 4


def _cmd_sheet(args: argparse.Namespace) -> int:
    try:
        info = inspect_vmd_file(args.vmd)
        out_png = Path(args.out).resolve()
        generate_mocap_review_sheet(
            out_png,
            num_frames=max(1, int(info["frames"])),
            video_path=args.video or None,
            metrics={
                "engine": f"inspect_{info['kind']}",
                "fps": 30.0,
                "duration_sec": info["duration_sec"],
                "peak_vram_mb": 0.0,
                "avg_foot_slip_m_per_frame": 0.0,
                "max_pelvis_foot_detach_pmx": info.get("max_pelvis_foot_detach_pmx") or 0.0,
            },
        )
        payload = {"ok": True, "vmd": str(Path(args.vmd).resolve()), "contact_sheet": str(out_png), "frames": info["frames"]}
    except Exception as exc:  # noqa: BLE001
        _emit({"ok": False, "error_type": type(exc).__name__, "error": str(exc), "fix_hint": "请检查输入 .vmd 或视频路径"}, bool(args.json))
        return 1
    _emit(payload, bool(args.json))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="gvhmr-vmd", description="GVHMR-VMD v0.2.0: Agent-Native 8GB 视频动捕转 MMD 32 骨引擎")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_st = sub.add_parser("status", help="检查 GPU/CUDA 与 5 大预训练权重状态")
    p_st.add_argument("--json", action="store_true", help="输出结构化 JSON")
    p_st.set_defaults(func=_cmd_status)

    p_ex = sub.add_parser("extract", help="从舞蹈视频提取 MMD 32 骨动作 VMD 与同源相机 VMD")
    p_ex.add_argument("video", help="输入舞蹈视频路径")
    p_ex.add_argument("-o", "--out", required=True, help="输出动作 .vmd 路径")
    p_ex.add_argument("--cam-vmd", default="", help="可选：输出同源原片相机 .vmd 路径")
    p_ex.add_argument("--wav", default="", help="可选：输出提取的原声 .wav 路径")
    p_ex.add_argument("--start", type=float, default=0.0, help="起始截取秒数（默认 0）")
    p_ex.add_argument("--duration", type=float, default=0.0, help="截取时长秒数（0 表示按 max-sec 截断）")
    p_ex.add_argument("--max-sec", type=float, default=60.0, help="最大处理时长秒数（默认 60）")
    p_ex.add_argument("--target", choices=("center", "largest", "left", "right"), default="center", help="主舞者选人策略")
    p_ex.add_argument("--static-cam", action=argparse.BooleanOptionalAction, default=True, help="静态机位跳过 DPVO")
    p_ex.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=True, help="启用 8GB 省显存 FP16 流式特征提取")
    p_ex.add_argument("--sheet", action=argparse.BooleanOptionalAction, default=True, help="是否自动生成多模态 2D/3D 视觉审查接触表 PNG")
    p_ex.add_argument("--sheet-out", default="", help="可选：自定义审查图 PNG 输出路径")
    p_ex.add_argument("--mock", action="store_true", help="离线 Mock 律动模式")
    p_ex.add_argument("--progress-json", default="", help="可选：进度 JSON 文件路径")
    p_ex.add_argument("--json", action="store_true", help="输出结构化 JSON")
    p_ex.set_defaults(func=_cmd_extract)

    p_in = sub.add_parser("inspect", help="体检任意 .vmd 文件（6 段 EOF、32 骨覆盖、契约 13、角速度跳变）")
    p_in.add_argument("vmd", help="输入 .vmd 文件路径")
    p_in.add_argument("--fps", type=float, default=30.0, help="帧率（默认 30）")
    p_in.add_argument("--json", action="store_true", help="输出结构化 JSON")
    p_in.set_defaults(func=_cmd_inspect)

    p_sh = sub.add_parser("sheet", help="独立生成动捕审查接触表 PNG")
    p_sh.add_argument("vmd", help="输入 .vmd 路径")
    p_sh.add_argument("-v", "--video", default="", help="可选：原视频路径")
    p_sh.add_argument("-o", "--out", required=True, help="输出审查图 PNG 路径")
    p_sh.add_argument("--json", action="store_true", help="输出结构化 JSON")
    p_sh.set_defaults(func=_cmd_sheet)

    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
