# Glovesyeah - Glove Hand Tracking Pipeline

Hand pose estimation pipeline for gloved hands using SAM3 + WiLoR.

## Quick Start on RunPod (5x RTX 6000 Ada)

### 1. Deploy GPU Pods
- Go to runpod.io → Deploy → GPU Pods
- Select: **RTX 6000 Ada (48GB)**
- Template: **RunPod PyTorch 2.x**
- Storage: **50GB**
- Deploy 5 pods

### 2. Setup (run on each pod)
```bash
cd /workspace
git clone https://github.com/YOUR_USERNAME/glovesyeah.git
cd glovesyeah
bash setup_runpod.sh
```

### 3. Configure AWS (for S3 videos)
```bash
aws configure
# Enter your AWS credentials
```

### 4. Process Videos

**Single video (third-person):**
```bash
python3 run_sam3_wilor_skinify.py --input video.mp4 --output output.mp4 --smooth 0.7
```

**Single video (first-person/egocentric):**
```bash
python3 run_sam3_wilor_skinify.py --input video.mp4 --output output.mp4 --smooth 0.7 --egocentric
```

**Batch process from S3 (distribute across 5 GPUs):**
```bash
# On Pod 0:
python3 batch_process_s3.py --gpu-index 0 --total-gpus 5

# On Pod 1:
python3 batch_process_s3.py --gpu-index 1 --total-gpus 5

# ... etc for each pod
```

### 5. Download Results & Stop Pods
```bash
# Download from pod
scp -P <port> root@<pod-ip>:/workspace/outputs/*.mp4 ./results/

# Stop pods in RunPod dashboard to stop billing
```

## Video Perspective Modes

- **Third-person (default)**: Use when camera shows subject from outside
- **Egocentric (--egocentric)**: Use for first-person/POV videos where left hand appears on right side

## Performance

| GPU | FPS | 1hr video processing |
|-----|-----|---------------------|
| RTX 6000 Ada | ~80-120 | ~45-60 min |
| 5x RTX 6000 Ada | ~400-600 | ~10-12 min |

## Cost Estimate (RunPod)
- RTX 6000 Ada: ~$0.80-1.20/hr
- 5 GPUs for 1 hour: ~$4-6 total
- Pay-per-second billing
