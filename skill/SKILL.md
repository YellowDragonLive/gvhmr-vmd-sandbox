---
name: gvhmr-vmd
description: "Agent-Native 单目舞蹈视频 3D 动捕转 MMD 32 标准骨 VMD 武器库（适配 Windows + RTX 3060 Ti 8GB）：流式分块防 OOM、C 位主舞者跨切镜追踪、上臂 Swing-Twist 腕捩分解、受控脚踝俯仰、同源原片相机反解与多模态 2D/3D 审查接触表。不用于 3D 渲染出片、音频切片或视频后期特效；开发维护 gvhmr-vmd 仓库源码时不触发动捕生产。"
---

# gvhmr-vmd — Agent-Native 视频动捕薄入口

> **双平台统一入口**：`bin/gvhmr-vmd`（macOS/Linux） / `bin/gvhmr-vmd.cmd`（Windows，自动挂 `.venv`、CUDA 与 UTF-8，全命令支持 `--json`）。
> **唯一职责与禁区**：动捕采集厂——专攻「单目真人舞蹈视频 `.mp4` → MMD 32 骨 `.vmd` + 同源参考相机 + 接触表」；**绝不碰音乐节拍/选窗（交 `cadence-cut`）、积木运镜（交 `cadence-cam`）、3D 渲染（交 `vmd-studio`）与 2D 后期（交 `cadence-post`）**。

## 1. 意图路由表（先查表，严禁手搓临时推理脚本）

| 用户自然语言意图 | 直接调用的子命令（统一附加 `--json`） |
| :--- | :--- |
| 检查显卡、CUDA 显存余量与 5 大权重是否就绪 | `status --json` |
| 从整段或指定时间段舞蹈视频扒舞（默认生成审查图） | `extract "<video>" -o "<out.vmd>" --cam-vmd "<cam.vmd>" --wav "<out.wav>" [--start 8.4 --duration 15] [--target center\|largest\|left\|right] --json` |
| 离线零显存快速联调验证全链路 | `extract "<video>" -o "<out.vmd>" --cam-vmd "<cam.vmd>" --mock --json` |
| 体检已有 `.vmd`（6 段 EOF / 32 骨 / 契约 13 / 角速度跳变） | `inspect "<path.vmd>" --json` |
| 为已有 `.vmd` 独立补出 2D/3D 审查接触表 | `sheet "<path.vmd>" -v "<video>" -o "<sheet.png>" --json` |

## 2. Fatal Veto 一票否决红线（违者必须拦截）

| 严禁反模式（Fatal Veto） | 标准安全替代（内置契约已锁死） |
| :--- | :--- |
| 直接调用上游 `vitfeat_extractor.py` 的全片 `imgs.cuda()` | 一律走 `gvhmr_pipeline.py` 96 帧流式分块 + `batch=12` FP16 管线（8GB 稳控 `< 4GB`） |
| 省略 `gv_ay_to_ayfz` 180° 朝向对齐或用默认 Pelvis `y=0.94m` 替代真实 `SMPLX_NEUTRAL.npz` | 强制加载真实 `SMPLX_NEUTRAL.npz + betas` 并经 `det=+1` 绕 Y 转 180° 防背身与相机飞天 |
| 强行对含多人/硬切视频用脆弱 `id_sorted[0]` 裸跑 | 走 `track_main_dancer` C 位高斯加权 + 断轨拼接 + 跨硬切分段平滑隔离 |
| 把上臂全部扭转塞给 `左/右腕` 造成肩腋拧麻花 | 默认启用 `Swing-Twist` 正交分解写入 `左/右腕捩`，有/无腕捩模型均恒等兼容 |

## 3. 验收三权分立（交片前必过前两关，第三关交还人类）

1. **机器契约关**：核对 JSON 中 `ok == true`、`eof_ok == true`、`max_pelvis_foot_detach_pmx <= 4.5`、`avg_foot_slip_m_per_frame < 0.01`、`peak_vram_mb < 4500`；
2. **视觉自检关**：必须用图像读取工具打开 `contact_sheet` 指向的 `*_sheet.png`，亲眼确认上排 2D 框未跟错伴舞、下排 3D 骨架正面朝向正确（`3D FRONT`）且无浮空/穿地；
3. **人类审美关**：交付时汇报输出路径、关键体检指标与审查图结论，最终舞台观感交由用户拍板。

> 详细 8GB 显存调优、SMPL-X 坐标手性推导与排障手册，按需查阅 [reference/PITFALLS.md](reference/PITFALLS.md)。
