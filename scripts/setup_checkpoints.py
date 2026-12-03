"""GVHMR 静态机位 (-s) 必需权重下载与目录联接初始化脚本。

支持断点续传（HTTP Range）与 huggingface.co / hf-mirror.com 自动测速回退。
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

SANDBOX_ROOT = Path(__file__).resolve().parents[1]
CKPT_ROOT = SANDBOX_ROOT / "checkpoints"
GVHMR_INPUTS_CKPT = SANDBOX_ROOT / "vendor" / "GVHMR" / "inputs" / "checkpoints"

REQUIRED_FILES: list[tuple[str, str, str, int]] = [
    # (相对 checkpoints 路径, HF repo, HF 文件路径, 最小合法字节数)
    ("gvhmr/gvhmr_siga24_release.ckpt", "camenduru/GVHMR", "gvhmr/gvhmr_siga24_release.ckpt", 100_000_000),
    ("yolo/yolov8x.pt", "camenduru/GVHMR", "yolo/yolov8x.pt", 100_000_000),
    ("vitpose/vitpose-h-multi-coco.pth", "camenduru/GVHMR", "vitpose/vitpose-h-multi-coco.pth", 2_000_000_000),
    ("hmr2/epoch=10-step=25000.ckpt", "camenduru/GVHMR", "hmr2/epoch=10-step=25000.ckpt", 2_000_000_000),
    ("body_models/smplx/SMPLX_NEUTRAL.npz", "camenduru/SMPLer-X", "SMPLX_NEUTRAL.npz", 80_000_000),
    ("body_models/smpl/SMPL_NEUTRAL.pkl", "camenduru/SMPLer-X", "SMPL_NEUTRAL.pkl", 200_000_000),
]


def _pick_hf_base() -> list[str]:
    env_ep = os.environ.get("HF_ENDPOINT", "").strip().rstrip("/")
    bases = [env_ep] if env_ep else []
    for cand in ("https://huggingface.co", "https://hf-mirror.com"):
        if cand not in bases:
            bases.append(cand)
    return bases


class _Redirect308Handler(urllib.request.HTTPRedirectHandler):
    """兼容 Python 3.10 urllib 默认不自动跟随 HTTP 308 Permanent Redirect 的问题。"""

    def http_error_308(self, req, fp, code, msg, headers):
        return self.http_error_302(req, fp, code, msg, headers)


_OPENER = urllib.request.build_opener(_Redirect308Handler())


def _download_one(rel_path: str, repo: str, hf_path: str, min_bytes: int) -> bool:
    dst = CKPT_ROOT / rel_path
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and dst.stat().st_size >= min_bytes:
        print(f"[SKIP] {rel_path} ({dst.stat().st_size / 1e6:.1f} MB)", flush=True)
        return True

    part = dst.with_suffix(dst.suffix + ".part")
    bases = _pick_hf_base()

    for base in bases:
        url = f"{base}/{repo}/resolve/main/{hf_path}"
        existing = part.stat().st_size if part.is_file() else 0
        headers = {"User-Agent": "Mozilla/5.0"}
        if existing > 0:
            headers["Range"] = f"bytes={existing}-"
        print(f"[DOWN] {rel_path} <- {base} (resume={existing / 1e6:.1f} MB)", flush=True)
        req = urllib.request.Request(url, headers=headers)
        try:
            with _OPENER.open(req, timeout=30) as resp:
                status = getattr(resp, "status", 200)
                if status == 200 and existing > 0:
                    existing = 0
                    mode = "wb"
                elif status == 206:
                    mode = "ab"
                else:
                    mode = "wb"
                total = int(resp.headers.get("Content-Length") or 0) + existing
                done = existing
                t0 = time.time()
                last_log = t0
                with open(part, mode) as f:
                    while True:
                        chunk = resp.read(1024 * 1024)
                        if not chunk:
                            break
                        f.write(chunk)
                        done += len(chunk)
                        now = time.time()
                        if now - last_log >= 5.0:
                            mb_s = (done - existing) / max(now - t0, 0.1) / 1e6
                            pct = (done * 100.0 / total) if total > 0 else 0.0
                            print(
                                f"       {rel_path}: {done / 1e6:.1f}/{total / 1e6:.1f} MB ({pct:.1f}%) @ {mb_s:.2f} MB/s",
                                flush=True,
                            )
                            last_log = now
            if part.stat().st_size >= min_bytes:
                part.replace(dst)
                print(f"[ OK ] {rel_path} ({dst.stat().st_size / 1e6:.1f} MB)", flush=True)
                return True
            print(f"[WARN] 文件不完整 ({part.stat().st_size} < {min_bytes})，尝试下一镜像", flush=True)
        except Exception as exc:
            print(f"[WARN] {base} 下载失败 ({type(exc).__name__}: {exc})，切换下一源", flush=True)
    return False


def ensure_junction() -> None:
    GVHMR_INPUTS_CKPT.parent.mkdir(parents=True, exist_ok=True)
    if GVHMR_INPUTS_CKPT.exists():
        return
    subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(GVHMR_INPUTS_CKPT), str(CKPT_ROOT)],
        check=False,
        capture_output=True,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="下载 GVHMR 静态机位所需权重")
    ap.add_argument("--check-only", action="store_true", help="仅检查权重是否齐全")
    args = ap.parse_args()

    CKPT_ROOT.mkdir(parents=True, exist_ok=True)
    ensure_junction()

    if args.check_only:
        missing = []
        for rel, _, _, min_b in REQUIRED_FILES:
            p = CKPT_ROOT / rel
            if not p.is_file() or p.stat().st_size < min_b:
                missing.append(rel)
        if missing:
            print("MISSING:", ", ".join(missing))
            return 1
        print("ALL_CHECKPOINTS_READY")
        return 0

    ok_all = True
    for rel, repo, hf_path, min_b in REQUIRED_FILES:
        if not _download_one(rel, repo, hf_path, min_b):
            ok_all = False
    ensure_junction()
    return 0 if ok_all else 2


if __name__ == "__main__":
    raise SystemExit(main())
