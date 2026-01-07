#!/bin/bash
# Download WiLoR pretrained models
# Run this after cloning the repo

set -e

echo "=== Downloading WiLoR Pretrained Models ==="

cd "$(dirname "$0")"
mkdir -p WiLoR/pretrained_models

# Download from HuggingFace (or wherever the models are hosted)
# Update these URLs to your actual model hosting location

echo "Downloading wilor_final.ckpt (~2.5GB)..."
# Option 1: From HuggingFace
# wget -O WiLoR/pretrained_models/wilor_final.ckpt "https://huggingface.co/YOUR_MODEL/resolve/main/wilor_final.ckpt"

# Option 2: From S3
# aws s3 cp s3://your-bucket/models/wilor_final.ckpt WiLoR/pretrained_models/

# Option 3: From Google Drive (using gdown)
# pip install gdown
# gdown --id YOUR_GOOGLE_DRIVE_FILE_ID -O WiLoR/pretrained_models/wilor_final.ckpt

echo "Downloading detector.pt (~50MB)..."
# wget -O WiLoR/pretrained_models/detector.pt "https://huggingface.co/YOUR_MODEL/resolve/main/detector.pt"

echo ""
echo "NOTE: Please update this script with your actual model download URLs"
echo "Or manually copy the model files to WiLoR/pretrained_models/"
echo ""
echo "Required files:"
echo "  - WiLoR/pretrained_models/wilor_final.ckpt (~2.5GB)"
echo "  - WiLoR/pretrained_models/detector.pt (~50MB)"
echo "  - WiLoR/pretrained_models/model_config.yaml (included)"
echo "  - WiLoR/pretrained_models/dataset_config.yaml (included)"
