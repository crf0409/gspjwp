#!/bin/bash
# Simple script to run 3DGS training on video frames
set -e

echo "=== 3DGS Video Training Script ==="
cd /home/siton02/md0/crf/gspjwp/gaussian-splatting

# Source conda environment
source activate crf_dino

# Create output directory
mkdir -p output/video_gs

# Training command (simplified - use current directory as scene)
python train.py \
    -s . \
    -m output/video_gs \
    --iteration 30000 \
    --lr 0.01 \
    --resolution 1 \
    --eval

echo "=== Training completed ==="
echo "Output directory: output/video_gs"
echo "PLY model should be in: output/video_gs/point_cloud/"
