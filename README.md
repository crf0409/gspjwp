# gspjwp | 视频转 3D 高斯溅射重建

从单目视频自动重建 3D 场景的完整管道，集成 COLMAP 位姿估计与 3D Gaussian Splatting（3DGS）训练。

## 功能特性

- 视频帧提取与 COLMAP 稀疏重建
- 3D Gaussian Splatting 密集场景重建
- 新视角渲染与评估（PSNR / SSIM）
- 端到端一键运行脚本

## 快速开始

```bash
pip install -r requirements.txt

# 从视频提取帧
python extract_frames.py --video input.mp4 --output frames/

# COLMAP 位姿估计
python run_colmap.py --images frames/ --output colmap_output/

# 3DGS 训练
python run_3dgs.py --source colmap_output/ --output gaussian_output/

# 完整训练流程
python final_train.py --video input.mp4
```

## 目录结构

```
gspjwp/
├── gaussian-splatting/  # 3DGS 核心实现
├── colmap_output/       # COLMAP 重建结果
├── frames/              # 提取的视频帧
├── run_3dgs.py          # 3DGS 训练脚本
└── final_train.py       # 端到端入口
```
