#!/bin/bash
# Simple COLMAP script using native commands
set -e

echo "=== COLMAP Script ==="
echo "Working directory: $(pwd)"
echo "Frames directory: ./frames"
echo "Output directory: ./colmap_output"

# Create output directory
mkdir -p colmap_output

# Step 1: Feature extraction
echo "Step 1: Feature extraction"
colmap feature_extractor \
    --database_path colmap_output/database.db \
    --image_path ./frames \
    --ImageReader.single_camera 1 \
    --ImageReader.camera_model OPENCV \
    --SiftExtraction.max_num_features 8192 \
    --SiftExtraction.peak_threshold 0.01 \
    --SiftExtraction.first_octave 0 \
    --SiftExtraction.max_num_orientations 2 \
    --num_threads 16

# Step 2: Feature matching (sequential)
echo "Step 2: Feature matching"
colmap exhaustive_matcher \
    --database_path colmap_output/database.db \
    --SiftMatching.max_ratio 0.8 \
    --SiftMatching.max_distance 0.7 \
    --max_num_matches 32768 \
    --num_threads 16

# Step 3: Sparse reconstruction (incremental mapping)
echo "Step 3: Sparse reconstruction"
colmap mapper \
    --database_path colmap_output/database.db \
    --image_path ./frames \
    --output_path colmap_output/sparse \
    --Mapper.ba_local_max_num_iterations 50 \
    --Mapper.ba_global_max_num_iterations 20 \
    --Mapper.ba_global_max_refinement_iterations 2 \
    --Mapper.min_num_matches 15 \
    --Mapper.ba_refine_focal_length true \
    --Mapper.ba_refine_principal_point true \
    --Mapper.ba_refine_extra_params true \
    --Mapper.ba_refine_tangent_distortion true \
    --Mapper.ba_refine_radial_distortion true \
    --Mapper.ba_refine_perspective_distortion true \
    --num_threads 16

echo "COLMAP completed successfully!"
echo "Sparse model saved in: colmap_output/sparse/"