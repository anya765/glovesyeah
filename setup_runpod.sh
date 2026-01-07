#!/bin/bash
# Setup script for RunPod GPU instances with S3 support
# Run this after deploying a RunPod pod with PyTorch template

set -e

echo "=== Setting up Glove Pipeline on RunPod ==="

# Navigate to workspace
cd /workspace

# Clone repo if not exists
if [ ! -d "glovesyeah" ]; then
    echo "Cloning repository..."
    # Replace with your actual repo URL
    git clone https://github.com/YOUR_USERNAME/glovesyeah.git
fi

cd glovesyeah

# Install Python dependencies
echo "Installing Python dependencies..."
pip install -q transformers opencv-python scipy pillow tqdm

# Install AWS CLI if not present
if ! command -v aws &> /dev/null; then
    echo "Installing AWS CLI..."
    pip install -q awscli
fi

# Create directories
mkdir -p /workspace/videos
mkdir -p /workspace/outputs

# Verify CUDA
echo ""
echo "=== Verifying CUDA ==="
python3 -c "
import torch
print(f'PyTorch version: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'CUDA version: {torch.version.cuda}')
    print(f'Device count: {torch.cuda.device_count()}')
    for i in range(torch.cuda.device_count()):
        print(f'Device {i}: {torch.cuda.get_device_name(i)}')
        print(f'  Memory: {torch.cuda.get_device_properties(i).total_memory / 1e9:.1f} GB')
"

echo ""
echo "=== Setup Complete ==="
echo ""
echo "IMPORTANT: Configure AWS credentials before processing:"
echo "  aws configure"
echo "  # Enter your AWS Access Key ID, Secret, and region"
echo ""
echo "Then run batch processing (example for GPU 0 of 5):"
echo "  python3 batch_process_s3.py --gpu-index 0 --total-gpus 5"
echo ""
echo "Or run a dry-run first to see video distribution:"
echo "  python3 batch_process_s3.py --gpu-index 0 --total-gpus 5 --dry-run"
