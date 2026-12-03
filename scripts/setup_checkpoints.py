"""GVHMR 静态机位 (-s) 必需权重下载与目录联接初始化脚本。

支持断点续传（HTTP Range）与 huggingface.co / hf-mirror.com 自动测速回退。
"""
from __future__ import annotations

import argparse
import http.client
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
]


def _pick_hf_base() -> list[str]:
    env_ep = os.environ.get("HF_ENDPOINT", "").strip().rstrip("/")
    bases = [env_ep] if env_ep else []
    if "https://huggingface.co" not in bases:
        bases.append("https://huggingface.co")
    return bases


class _Redirect308Handler(urllib.request.HTTPRedirectHandler):
    """兼容 Python 3.10 urllib 默认不自动跟随 HTTP 308 Permanent Redirect 的问题。"""

    def http_error_308(self, req, fp, code, msg, headers):
        return self.http_error_302(req, fp, code, msg, headers)


_OPENER = urllib.request.build_opener(_Redirect308Handler())


def _download_one(rel_path: str, repo: str, hf_path: str, min_bytes: int, max_retries: int = 30) -> bool:
    dst = CKPT_ROOT / rel_path
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and dst.stat().st_size >= min_bytes:
        print(f"[SKIP] {rel_path} ({dst.stat().st_size / 1e6:.1f} MB)", flush=True)
        return True

    part = dst.with_suffix(dst.suffix + ".part")
    bases = _pick_hf_base()
    base = bases[0]
    url = f"{base}/{repo}/resolve/main/{hf_path}"
    zero_progress_streak = 0

    for attempt in range(1, max_retries + 1):
        existing = part.stat().st_size if part.is_file() else 0
        if existing >= min_bytes:
            part.replace(dst)
            print(f"[ OK ] {rel_path} ({dst.stat().st_size / 1e6:.1f} MB)", flush=True)
            return True

        headers = {"User-Agent": "Mozilla/5.0"}
        if existing > 0:
            headers["Range"] = f"bytes={existing}-"
        print(
            f"[DOWN] ({attempt}/{max_retries}) {rel_path} <- {base} (resume={existing / 1e6:.1f} MB)",
            flush=True,
        )
        req = urllib.request.Request(url, headers=headers)
        written_this_try = 0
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
                content_len = int(resp.headers.get("Content-Length") or 0)
                total = (content_len + existing) if content_len > 0 else 0
                done = existing
                t0 = time.time()
                last_log = t0
                with open(part, mode) as f:
                    while True:
                        chunk = resp.read(512 * 1024)
                        if not chunk:
                            break
                        f.write(chunk)
                        n = len(chunk)
                        done += n
                        written_this_try += n
                        now = time.time()
                        if now - last_log >= 10.0:
                            elapsed = max(now - t0, 0.1)
                            mb_s = written_this_try / elapsed / 1e6
                            pct = (done * 100.0 / total) if total > 0 else 0.0
                            print(
                                f"       {rel_path}: {done / 1e6:.1f}/{total / 1e6:.1f} MB ({pct:.1f}%) @ {mb_s:.2f} MB/s",
                                flush=True,
                            )
                            last_log = now
                            if elapsed >= 25.0 and mb_s < 0.08:
                                raise TimeoutError(f"slow link ({mb_s:.2f} MB/s < 0.08 MB/s)")
            cur_size = part.stat().st_size if part.is_file() else 0
            if cur_size >= min_bytes and (total == 0 or cur_size >= total):
                part.replace(dst)
                print(f"[ OK ] {rel_path} ({dst.stat().st_size / 1e6:.1f} MB)", flush=True)
                return True
            print(
                f"[WARN] {rel_path} 连接提前结束 ({cur_size / 1e6:.1f}/{total / 1e6:.1f} MB)，2s 后自动续传",
                flush=True,
            )
        except (
            urllib.error.URLError,
            TimeoutError,
            http.client.IncompleteRead,
            OSError,
        ) as exc:
            print(
                f"[WARN] {rel_path} 第 {attempt} 次中断 ({type(exc).__name__}: {exc})，2s 后自动续传",
                flush=True,
            )
        except Exception as exc:
            print(f"[ERR ] {rel_path} 未预期错误 ({type(exc).__name__}: {exc})", flush=True)
            return False

        if written_this_try == 0:
            zero_progress_streak += 1
            if zero_progress_streak >= 10:
                print(f"[FAIL] {rel_path} 连续 10 次无字节增量，停止重试", flush=True)
                return False
        else:
            zero_progress_streak = 0
        time.sleep(2.0)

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
    ap.add_argument("--only", type=str, default="", help="仅下载路径包含该关键字的权重文件")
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

    targets = [
        item for item in REQUIRED_FILES
        if not args.only or args.only.lower() in item[0].lower()
    ]
    if not targets:
        print(f"[ERR ] 未匹配到包含 '{args.only}' 的权重条目", flush=True)
        return 1

    ok_all = True
    for rel, repo, hf_path, min_b in targets:
        if not _download_one(rel, repo, hf_path, min_b):
            ok_all = False
    ensure_junction()
    return 0 if ok_all else 2


if __name__ == "__main__":
    raise SystemExit(main())
