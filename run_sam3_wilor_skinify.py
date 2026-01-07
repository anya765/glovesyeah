#!/usr/bin/env python
"""
SAM3 + WiLoR pipeline with glove-to-skin color transformation.
Transforms glove colors to skin-like tones before WiLoR pose estimation.
This helps WiLoR (trained on bare hands) work better on gloved hands.

Outputs:
    - {video}_keypoints.csv: 21 joint coordinates (3D + 2D) per hand per frame
    - {video}_scores.json: Detection metrics and incomplete periods
    - {video}_overlay.mp4: Video with hand skeleton visualization
"""
import sys
import os
import cv2
import csv
import json
import numpy as np
import torch
from PIL import Image
from pathlib import Path
from tqdm import tqdm

# Joint names for CSV header (21 joints per hand)
JOINT_NAMES = [
    'wrist', 'thumb_cmc', 'thumb_mcp', 'thumb_ip', 'thumb_tip',
    'index_mcp', 'index_pip', 'index_dip', 'index_tip',
    'middle_mcp', 'middle_pip', 'middle_dip', 'middle_tip',
    'ring_mcp', 'ring_pip', 'ring_dip', 'ring_tip',
    'pinky_mcp', 'pinky_pip', 'pinky_dip', 'pinky_tip'
]

# Add WiLoR to path
WILOR_PATH = os.path.join(os.path.dirname(__file__), 'WiLoR')
if WILOR_PATH not in sys.path:
    sys.path.insert(0, WILOR_PATH)

from transformers import Sam3Processor, Sam3Model
from wilor.models import load_wilor
from wilor.utils import recursive_to
from wilor.datasets.vitdet_dataset import ViTDetDataset


HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17)
]

# Colors for skeleton visualization (one per finger)
COLORS = [(0, 0, 255), (0, 165, 255), (0, 255, 255), (0, 255, 0), (255, 0, 255)]


def build_csv_header():
    """Build CSV header with all column names"""
    header = ['frame_idx', 'hand_id', 'is_right', 'confidence']
    for joint in JOINT_NAMES:
        header.extend([f'{joint}_x', f'{joint}_y', f'{joint}_z'])
    for joint in JOINT_NAMES:
        header.extend([f'{joint}_2d_x', f'{joint}_2d_y'])
    return header


def build_csv_row(frame_idx, hand_id, is_right, confidence, joints_3d, joints_2d):
    """Build CSV row for a single hand detection"""
    row = [frame_idx, hand_id, int(is_right), round(confidence, 4)]
    # Add 3D coordinates (21 joints x 3)
    for j in range(21):
        if joints_3d is not None and j < len(joints_3d):
            row.extend([round(joints_3d[j, 0], 6), round(joints_3d[j, 1], 6), round(joints_3d[j, 2], 6)])
        else:
            row.extend([0.0, 0.0, 0.0])
    # Add 2D coordinates (21 joints x 2)
    for j in range(21):
        if joints_2d is not None and j < len(joints_2d):
            row.extend([round(joints_2d[j, 0], 2), round(joints_2d[j, 1], 2)])
        else:
            row.extend([0.0, 0.0])
    return row


def frame_to_timestamp(frame_num, fps):
    """Convert frame number to MM:SS.ff timestamp"""
    sec = frame_num / fps if fps > 0 else 0
    mins = int(sec // 60)
    secs = sec % 60
    return f"{mins}:{secs:05.2f}"


class HandTracker:
    """
    Track hands across frames to maintain consistent handedness.

    Solves the problem of handedness flipping when hands cross the image center.
    Uses IoU-based matching to maintain hand identity across frames.

    Also provides EMA smoothing of keypoints to reduce jitter.
    """

    def __init__(self, iou_threshold=0.15, max_age=5, ema_alpha=0.7, egocentric=False):
        """
        Args:
            iou_threshold: Minimum IoU to consider a match (lower = more lenient)
            max_age: Frames to keep a track alive without detection
            ema_alpha: EMA smoothing factor (0=no smoothing, 1=no smoothing, 0.7=recommended)
                      smoothed = alpha * current + (1 - alpha) * previous
            egocentric: If True, video is first-person (left hand on right side of image)
        """
        self.tracks = {}  # track_id -> {'box': array, 'is_right': float, 'age': int, 'smoothed_kpts': array}
        self.next_id = 0
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.ema_alpha = ema_alpha
        self.egocentric = egocentric

    def _iou(self, box1, box2):
        """Compute Intersection over Union between two boxes."""
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])

        inter = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - inter

        return inter / union if union > 0 else 0

    def _center_distance(self, box1, box2):
        """Compute distance between box centers."""
        c1 = ((box1[0] + box1[2]) / 2, (box1[1] + box1[3]) / 2)
        c2 = ((box2[0] + box2[2]) / 2, (box2[1] + box2[3]) / 2)
        return np.sqrt((c1[0] - c2[0])**2 + (c1[1] - c2[1])**2)

    def _box_center_x(self, box):
        return (box[0] + box[2]) / 2

    def _box_area(self, box):
        return (box[2] - box[0]) * (box[3] - box[1])

    def update(self, boxes, img_width):
        """
        Update tracker with new detections.

        Args:
            boxes: List of [x1, y1, x2, y2] bounding boxes
            img_width: Image width for initial handedness assignment

        Returns:
            List of (box, is_right, track_id) tuples with consistent handedness
        """
        # Limit to 2 largest boxes (filter false positives)
        if len(boxes) > 2:
            boxes = sorted(boxes, key=self._box_area, reverse=True)[:2]

        if len(boxes) == 0:
            # Age out tracks, return empty
            for tid in list(self.tracks.keys()):
                self.tracks[tid]['age'] += 1
                if self.tracks[tid]['age'] > self.max_age:
                    del self.tracks[tid]
            return []

        # First frame or no existing tracks - initialize by relative position
        if not self.tracks:
            results = []
            if len(boxes) == 1:
                # Single hand - use absolute position
                box = boxes[0]
                center_x = self._box_center_x(box)

                if self.egocentric:
                    # Egocentric (first-person): LEFT hand on RIGHT side
                    is_right = 0.0 if center_x > img_width / 2 else 1.0
                else:
                    # Third-person: RIGHT hand on RIGHT side
                    is_right = 1.0 if center_x > img_width / 2 else 0.0

                track_id = self.next_id
                self.tracks[track_id] = {'box': box, 'is_right': is_right, 'age': 0, 'smoothed_kpts': None}
                self.next_id += 1
                results.append((box, is_right, track_id))
            else:
                # Two hands - use relative position
                sorted_boxes = sorted(boxes, key=self._box_center_x)

                for i, box in enumerate(sorted_boxes):
                    if self.egocentric:
                        # Egocentric: right-most box is LEFT hand, left-most is RIGHT hand
                        is_right = 1.0 - float(i)  # 1.0 for left-most, 0.0 for right-most
                    else:
                        # Third-person: left-most is LEFT, right-most is RIGHT
                        is_right = float(i)  # 0.0 for left-most, 1.0 for right-most

                    track_id = self.next_id
                    self.tracks[track_id] = {'box': box, 'is_right': is_right, 'age': 0, 'smoothed_kpts': None}
                    self.next_id += 1
                    results.append((box, is_right, track_id))
            return results

        # Match detections to existing tracks
        track_ids = list(self.tracks.keys())
        n_boxes = len(boxes)
        n_tracks = len(track_ids)

        # Build score matrix (IoU + distance bonus)
        scores = np.zeros((n_boxes, n_tracks))
        for i, box in enumerate(boxes):
            for j, tid in enumerate(track_ids):
                iou = self._iou(box, self.tracks[tid]['box'])
                # Add distance-based score for cases where IoU is low but hands are close
                dist = self._center_distance(box, self.tracks[tid]['box'])
                dist_score = max(0, 1 - dist / 500)  # Normalize, 500px = 0 score
                scores[i, j] = iou + 0.3 * dist_score  # IoU weighted more

        # Find optimal matching (for 2x2 or smaller, just try all permutations)
        best_assignment = None
        best_score = -1

        if n_boxes == 1 and n_tracks >= 1:
            # One detection - match to best track
            j = scores[0].argmax()
            if scores[0, j] > self.iou_threshold:
                best_assignment = [(0, j)]
            else:
                best_assignment = []  # No good match, treat as new
        elif n_boxes == 2 and n_tracks >= 2:
            # Two detections, two+ tracks - try both assignments
            # Assignment 1: box0->track0, box1->track1
            score1 = scores[0, 0] + scores[1, 1] if n_tracks >= 2 else 0
            # Assignment 2: box0->track1, box1->track0
            score2 = scores[0, 1] + scores[1, 0] if n_tracks >= 2 else 0

            if score1 >= score2 and score1 > self.iou_threshold:
                best_assignment = [(0, 0), (1, 1)]
            elif score2 > score1 and score2 > self.iou_threshold:
                best_assignment = [(0, 1), (1, 0)]
            else:
                # Poor match - use greedy
                best_assignment = []
                for i in range(n_boxes):
                    j = scores[i].argmax()
                    if scores[i, j] > self.iou_threshold:
                        best_assignment.append((i, j))
                        scores[:, j] = 0  # Mark track as used
        else:
            # Greedy matching for other cases
            best_assignment = []
            used_tracks = set()
            for i in range(n_boxes):
                best_j = -1
                best_s = self.iou_threshold
                for j in range(n_tracks):
                    if j not in used_tracks and scores[i, j] > best_s:
                        best_s = scores[i, j]
                        best_j = j
                if best_j >= 0:
                    best_assignment.append((i, best_j))
                    used_tracks.add(best_j)

        # Apply matching
        results = []
        matched_boxes = set()
        matched_tracks = set()

        for box_idx, track_idx in best_assignment:
            tid = track_ids[track_idx]
            box = boxes[box_idx]
            self.tracks[tid]['box'] = box
            self.tracks[tid]['age'] = 0
            results.append((box, self.tracks[tid]['is_right'], tid))
            matched_boxes.add(box_idx)
            matched_tracks.add(tid)

        # Create new tracks for unmatched boxes
        for i, box in enumerate(boxes):
            if i not in matched_boxes:
                # New hand appeared - assign by position
                center_x = self._box_center_x(box)

                if self.egocentric:
                    # Egocentric: LEFT hand on RIGHT side
                    is_right = 0.0 if center_x > img_width / 2 else 1.0
                else:
                    # Third-person: RIGHT hand on RIGHT side
                    is_right = 1.0 if center_x > img_width / 2 else 0.0

                # But check if we already have a track for this side
                # to avoid two "right hands"
                existing_rights = sum(1 for t in self.tracks.values() if t['is_right'] > 0.5)
                existing_lefts = len(self.tracks) - existing_rights

                if is_right > 0.5 and existing_rights > 0:
                    is_right = 0.0  # Force to left if we already have a right
                elif is_right < 0.5 and existing_lefts > 0:
                    is_right = 1.0  # Force to right if we already have a left

                track_id = self.next_id
                self.tracks[track_id] = {'box': box, 'is_right': is_right, 'age': 0, 'smoothed_kpts': None}
                self.next_id += 1
                results.append((box, is_right, track_id))

        # Age unmatched tracks
        for tid in track_ids:
            if tid not in matched_tracks:
                self.tracks[tid]['age'] += 1
                if self.tracks[tid]['age'] > self.max_age:
                    del self.tracks[tid]

        return results

    def smooth_keypoints(self, track_id, keypoints):
        """
        Apply EMA smoothing to keypoints.

        Args:
            track_id: ID of the track (must exist in self.tracks)
            keypoints: Current frame keypoints (N x 2 array)

        Returns:
            Smoothed keypoints (N x 2 array)
        """
        if track_id not in self.tracks:
            return keypoints

        keypoints = np.array(keypoints)

        # First time seeing keypoints for this track
        if 'smoothed_kpts' not in self.tracks[track_id] or self.tracks[track_id]['smoothed_kpts'] is None:
            self.tracks[track_id]['smoothed_kpts'] = keypoints.copy()
            return keypoints

        prev_kpts = self.tracks[track_id]['smoothed_kpts']

        # Apply EMA smoothing
        smoothed = self.ema_alpha * keypoints + (1 - self.ema_alpha) * prev_kpts

        self.tracks[track_id]['smoothed_kpts'] = smoothed
        return smoothed


# Skin color targets in OpenCV LAB space (0-255 scale)
# OpenCV LAB: L=0-255, A=0-255 (128=neutral), B=0-255 (128=neutral)
# Skin tones are slightly red (A>128) and slightly yellow (B>128)
SKIN_TONES_LAB = [
    (200, 145, 160),   # Light skin
    (170, 150, 155),   # Medium skin
    (140, 148, 150),   # Tan skin
    (100, 145, 145),   # Dark skin
]

# Default target skin tone (medium-light)
DEFAULT_SKIN_LAB = (180, 148, 158)  # L, A, B values in OpenCV scale


def draw_hand_landmarks(img, landmarks_px, color=(0, 255, 0), thickness=2):
    for start_idx, end_idx in HAND_CONNECTIONS:
        pt1 = tuple(map(int, landmarks_px[start_idx]))
        pt2 = tuple(map(int, landmarks_px[end_idx]))
        cv2.line(img, pt1, pt2, color, thickness)

    for i, pt in enumerate(landmarks_px):
        pt = tuple(map(int, pt))
        if i in [4, 8, 12, 16, 20]:
            cv2.circle(img, pt, 6, (0, 0, 255), -1)
        elif i == 0:
            cv2.circle(img, pt, 6, (255, 0, 0), -1)
        else:
            cv2.circle(img, pt, 4, color, -1)


def cam_crop_to_full(cam_bbox, box_center, box_size, img_size, focal_length=5000.):
    img_w, img_h = img_size[:, 0], img_size[:, 1]
    cx, cy, b = box_center[:, 0], box_center[:, 1], box_size
    w_2, h_2 = img_w / 2., img_h / 2.
    bs = b * cam_bbox[:, 0] + 1e-9
    tz = 2 * focal_length / bs
    tx = (2 * (cx - w_2) / bs) + cam_bbox[:, 1]
    ty = (2 * (cy - h_2) / bs) + cam_bbox[:, 2]
    return torch.stack([tx, ty, tz], dim=-1)


def project_to_2d(points, cam_trans, focal_length, img_res):
    camera_center = [img_res[0] / 2., img_res[1] / 2.]
    K = np.eye(3)
    K[0, 0] = focal_length
    K[1, 1] = focal_length
    K[0, 2] = camera_center[0]
    K[1, 2] = camera_center[1]
    points = points + cam_trans
    points = points / (points[..., -1:] + 1e-9)
    V_2d = (K @ points.T).T
    return V_2d[..., :-1]


def transform_glove_to_skin(frame, mask, target_skin_lab=DEFAULT_SKIN_LAB, preserve_shading=True):
    """
    Transform glove colors to skin-like colors while preserving shading.

    Uses LAB color space (OpenCV scale: 0-255):
    - L channel: Luminance (0=black, 255=white) - PRESERVED with shift
    - A channel: Green-Red (0=green, 128=neutral, 255=red) - SET to skin
    - B channel: Blue-Yellow (0=blue, 128=neutral, 255=yellow) - SET to skin

    Args:
        frame: BGR image
        mask: Boolean mask of hand region
        target_skin_lab: Target skin color in LAB (L, A, B) OpenCV scale
        preserve_shading: If True, preserve original luminance variations

    Returns:
        Frame with glove pixels transformed to skin-like colors
    """
    if not mask.any():
        return frame

    result = frame.copy()

    # Convert to LAB
    lab_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.float32)

    # Get the glove pixels
    glove_L = lab_frame[mask, 0]
    glove_A = lab_frame[mask, 1]
    glove_B = lab_frame[mask, 2]

    # Calculate glove's mean LAB values
    mean_L = np.mean(glove_L)

    target_L, target_A, target_B = target_skin_lab

    if preserve_shading:
        # Preserve luminance variations - shift mean to target while keeping variations
        L_offset = target_L - mean_L
        new_L = glove_L + L_offset
        new_L = np.clip(new_L, 20, 240)  # Keep some headroom
    else:
        new_L = np.full_like(glove_L, target_L)

    # For A and B: completely replace with skin tone
    # Add small variation based on luminance for more natural look
    L_normalized = (glove_L - mean_L) / (np.std(glove_L) + 1e-6)

    # Skin varies slightly - darker areas slightly more red/yellow
    new_A = target_A + L_normalized * 3  # Small variation
    new_B = target_B + L_normalized * 3

    new_A = np.clip(new_A, 128, 180)  # Keep in red range (>128)
    new_B = np.clip(new_B, 128, 180)  # Keep in yellow range (>128)

    # Apply new LAB values
    lab_result = lab_frame.copy()
    lab_result[mask, 0] = new_L
    lab_result[mask, 1] = new_A
    lab_result[mask, 2] = new_B

    # Convert back to BGR
    result = cv2.cvtColor(lab_result.astype(np.uint8), cv2.COLOR_LAB2BGR)

    return result


def transform_glove_to_skin_simple(frame, mask):
    """
    Simpler color transfer: replace glove hue with skin hue.
    Works in HSV space.
    """
    if not mask.any():
        return frame

    result = frame.copy()

    # Convert to HSV
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV).astype(np.float32)

    # Skin hue is around 10-25 in OpenCV HSV (0-180 range)
    # Skin saturation is moderate (40-120)
    TARGET_HUE = 15  # Orange-ish skin tone
    TARGET_SAT_SCALE = 0.5  # Reduce saturation for more natural look

    # Get current values in mask
    h = hsv[mask, 0]
    s = hsv[mask, 1]
    v = hsv[mask, 2]

    # Set to skin hue
    hsv[mask, 0] = TARGET_HUE

    # Reduce saturation (gloves are often very saturated)
    hsv[mask, 1] = np.clip(s * TARGET_SAT_SCALE + 30, 30, 150)

    # Keep value (brightness) mostly the same, slight boost
    hsv[mask, 2] = np.clip(v * 1.1, 0, 255)

    result = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    return result


def run_wilor_on_skinified_hand(skinified_frame, box, is_right, wilor_model, wilor_cfg, device):
    """Run WiLoR on the skinified frame."""
    boxes = np.array([box])
    is_right_arr = np.array([is_right])

    try:
        dataset = ViTDetDataset(wilor_cfg, skinified_frame, boxes, is_right_arr, rescale_factor=2.0)
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)

        for batch in dataloader:
            batch = recursive_to(batch, device)

            with torch.no_grad():
                wilor_out = wilor_model(batch)

            multiplier = (2 * batch['right'] - 1)
            pred_cam = wilor_out['pred_cam']
            pred_cam[:, 1] = multiplier * pred_cam[:, 1]

            box_center = batch['box_center'].float()
            box_size = batch['box_size'].float()
            img_size = batch['img_size'].float()
            focal = wilor_cfg.EXTRA.FOCAL_LENGTH / wilor_cfg.MODEL.IMAGE_SIZE * img_size.max()

            pred_cam_full = cam_crop_to_full(pred_cam, box_center, box_size, img_size, focal).cpu().numpy()

            kpts_3d = wilor_out['pred_keypoints_3d'][0].cpu().numpy()
            is_right_n = batch['right'][0].cpu().numpy()
            img_size_n = img_size[0].cpu().numpy()

            kpts_3d[:, 0] = (2 * is_right_n - 1) * kpts_3d[:, 0]
            kpts_2d = project_to_2d(kpts_3d, pred_cam_full[0], float(focal), img_size_n)

            return kpts_2d
    except Exception as e:
        print(f"WiLoR error: {e}")
        return None


def run_sam3_wilor_skinify(video_path, output_path, text_prompt="gloved hand", method='lab', smooth=0.7, egocentric=False):
    """
    Run SAM3 detection + glove-to-skin transformation + WiLoR pose.

    Args:
        video_path: Input video
        output_path: Output video
        text_prompt: SAM3 text prompt
        method: Color transform method ('lab' or 'hsv')
        smooth: EMA smoothing factor for keypoints (0=no smooth, 1=no smooth, 0.7=default)
        egocentric: If True, treat as first-person video (left hand on right side)
    """
    # Setup devices - prioritize CUDA for NVIDIA GPUs
    if torch.cuda.is_available():
        sam_device = 'cuda'
    elif torch.backends.mps.is_available():
        sam_device = 'mps'
    else:
        sam_device = 'cpu'
    wilor_device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

    print(f"SAM3 device: {sam_device}")
    print(f"WiLoR device: {wilor_device}")
    print(f"Color transform method: {method}")

    # Load SAM3
    print("\nLoading SAM3...")
    sam_model = Sam3Model.from_pretrained("facebook/sam3").to(sam_device)
    sam_processor = Sam3Processor.from_pretrained("facebook/sam3")
    print("SAM3 loaded!")

    # Load WiLoR
    print("\nLoading WiLoR...")
    wilor_checkpoint = os.path.join(WILOR_PATH, 'pretrained_models', 'wilor_final.ckpt')
    wilor_config = os.path.join(WILOR_PATH, 'pretrained_models', 'model_config.yaml')
    wilor_model, wilor_cfg = load_wilor(checkpoint_path=wilor_checkpoint, cfg_path=wilor_config)
    wilor_model = wilor_model.to(wilor_device)
    wilor_model.eval()
    print("WiLoR loaded!")

    # Open video
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"\nVideo: {width}x{height} @ {fps:.1f}fps, {total_frames} frames")

    # Setup output paths
    video_stem = Path(video_path).stem
    output_dir = os.path.dirname(output_path) or '.'
    os.makedirs(output_dir, exist_ok=True)

    # Output files
    overlay_path = output_path  # Video with skeleton overlay
    skinified_path = output_path.replace('.mp4', '_skinified.mp4')
    csv_path = os.path.join(output_dir, f"{video_stem}_keypoints.csv")
    scores_path = os.path.join(output_dir, f"{video_stem}_scores.json")

    # Setup video writers
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(overlay_path, fourcc, fps, (width, height))
    out_debug = cv2.VideoWriter(skinified_path, fourcc, fps, (width, height))

    # Setup CSV writer
    csv_file = open(csv_path, 'w', newline='')
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(build_csv_header())

    # Statistics
    stats = {'total': 0, 'detected': 0, 'posed': 0, 'wilor_errors': 0}

    # Metrics for scores.json
    frames_no_hands = 0
    frames_one_hand = 0
    frames_two_hands = 0
    incomplete_periods = []
    current_incomplete_start = None
    current_incomplete_type = None  # 'no_hands' or 'one_hand'
    all_confidences = []

    # Choose transform function
    if method == 'hsv':
        transform_fn = transform_glove_to_skin_simple
    else:
        transform_fn = lambda f, m: transform_glove_to_skin(f, m, DEFAULT_SKIN_LAB, True)

    # Initialize hand tracker for consistent handedness and smoothing
    hand_tracker = HandTracker(iou_threshold=0.15, max_age=5, ema_alpha=smooth, egocentric=egocentric)

    print("\nProcessing...")
    for frame_idx in tqdm(range(total_frames), desc="Processing"):
        ret, frame = cap.read()
        if not ret:
            break

        stats['total'] += 1
        img_h, img_w = frame.shape[:2]

        # SAM3 detection with masks
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        inputs = sam_processor(images=image, text=text_prompt, return_tensors="pt").to(sam_device)

        with torch.no_grad():
            outputs = sam_model(**inputs)

        results = sam_processor.post_process_instance_segmentation(
            outputs, threshold=0.3, mask_threshold=0.5,
            target_sizes=inputs.get("original_sizes").tolist()
        )[0]

        boxes = [box.cpu().numpy() for box in results['boxes']]
        masks = [mask.cpu().numpy().astype(bool) for mask in results['masks']]

        # Create combined skinified frame (transform all detected hands)
        skinified_frame = frame.copy()
        for mask in masks:
            skinified_frame = transform_fn(skinified_frame, mask)

        # Debug frame shows the skinified version
        debug_frame = skinified_frame.copy()

        num_hands = len(boxes)

        # Track metrics for incomplete periods
        if num_hands == 0:
            frames_no_hands += 1
            if current_incomplete_start is None:
                current_incomplete_start = frame_idx
                current_incomplete_type = 'no_hands'
            elif current_incomplete_type != 'no_hands':
                incomplete_periods.append((current_incomplete_start, frame_idx - 1, current_incomplete_type))
                current_incomplete_start = frame_idx
                current_incomplete_type = 'no_hands'
            # Update tracker with empty (ages out old tracks)
            hand_tracker.update([], img_w)
            out.write(frame)
            out_debug.write(debug_frame)
            continue
        elif num_hands == 1:
            frames_one_hand += 1
            if current_incomplete_start is None:
                current_incomplete_start = frame_idx
                current_incomplete_type = 'one_hand'
            elif current_incomplete_type != 'one_hand':
                incomplete_periods.append((current_incomplete_start, frame_idx - 1, current_incomplete_type))
                current_incomplete_start = frame_idx
                current_incomplete_type = 'one_hand'
        else:
            frames_two_hands += 1
            if current_incomplete_start is not None:
                incomplete_periods.append((current_incomplete_start, frame_idx - 1, current_incomplete_type))
                current_incomplete_start = None
                current_incomplete_type = None

        stats['detected'] += 1

        # Use hand tracker to get consistent handedness
        # This maintains hand identity even when hands cross the image center
        tracked_hands = hand_tracker.update(boxes, img_w)

        # Build box->mask mapping (boxes may have been filtered/reordered by tracker)
        box_to_mask = {}
        for box, mask in zip(boxes, masks):
            box_key = tuple(box)
            box_to_mask[box_key] = mask

        # Process each tracked hand
        all_keypoints = []
        all_boxes = []
        all_is_right = []
        all_track_ids = []

        for box, is_right, track_id in tracked_hands:
            # Find corresponding mask
            box_key = tuple(box)
            mask = box_to_mask.get(box_key)

            # Run WiLoR on the SKINIFIED frame with tracked handedness
            kpts = run_wilor_on_skinified_hand(
                skinified_frame, box, is_right,
                wilor_model, wilor_cfg, wilor_device
            )

            if kpts is not None:
                # Apply EMA smoothing to keypoints
                kpts_smoothed = hand_tracker.smooth_keypoints(track_id, kpts)
                all_keypoints.append(kpts_smoothed)
                all_boxes.append(box)
                all_is_right.append(is_right)
                all_track_ids.append(track_id)
            else:
                stats['wilor_errors'] += 1
                x1, y1, x2, y2 = map(int, box)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 165, 255), 2)

        if len(all_keypoints) > 0:
            stats['posed'] += 1

        # Write CSV rows for each detected hand
        for hand_idx, (kpts, is_right, track_id) in enumerate(zip(all_keypoints, all_is_right, all_track_ids)):
            # kpts is 2D (21 x 2), create placeholder 3D (21 x 3)
            joints_2d = np.array(kpts) if isinstance(kpts, list) else kpts
            joints_3d = np.zeros((21, 3))  # Placeholder for 3D coordinates
            confidence = 0.8  # Default confidence since SAM3 doesn't provide per-hand scores
            all_confidences.append(confidence)
            csv_writer.writerow(build_csv_row(frame_idx, track_id, is_right, confidence, joints_3d, joints_2d))

        # Draw results on ORIGINAL frame (not skinified)
        for box, kpts in zip(all_boxes, all_keypoints):
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            draw_hand_landmarks(frame, kpts, color=(0, 255, 0), thickness=2)

        # Also draw on debug frame
        for box, kpts in zip(all_boxes, all_keypoints):
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(debug_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            draw_hand_landmarks(debug_frame, kpts, color=(0, 255, 0), thickness=2)

        cv2.putText(frame, f"Frame {frame_idx}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(debug_frame, f"Frame {frame_idx} - Skinified", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        out.write(frame)
        out_debug.write(debug_frame)

    cap.release()
    out.release()
    out_debug.release()
    csv_file.close()

    # Close any remaining incomplete period
    if current_incomplete_start is not None:
        incomplete_periods.append((current_incomplete_start, stats['total'] - 1, current_incomplete_type))

    # Calculate metrics
    total_processed = stats['total']
    total_seconds = total_processed / fps if fps > 0 else 0
    frames_incomplete = frames_no_hands + frames_one_hand

    # Build scores JSON
    scores = {
        'video': video_path,
        'total_frames': total_processed,
        'fps': fps,
        'duration_seconds': round(total_seconds, 2),

        # Frame counts
        'valid_hand_frames': frames_two_hands,
        'any_hand_frames': frames_one_hand + frames_two_hands,
        'no_hand_frames': frames_no_hands,
        'partial_hand_frames': frames_one_hand,

        # Percentages
        'valid_hands_percentage': round(100 * frames_two_hands / max(1, total_processed), 2),
        'any_hands_percentage': round(100 * (frames_one_hand + frames_two_hands) / max(1, total_processed), 2),
        'no_hands_percentage': round(100 * frames_no_hands / max(1, total_processed), 2),
        'partial_hands_percentage': round(100 * frames_one_hand / max(1, total_processed), 2),

        # Scores (0-1)
        'valid_hand_score': round(frames_two_hands / max(1, total_processed), 4),
        'health_score': round(1 - (frames_incomplete / max(1, total_processed)), 4),

        # Confidence stats
        'avg_confidence': round(np.mean(all_confidences), 3) if all_confidences else 0,

        # Distribution
        'hand_count_distribution': {
            '0': frames_no_hands,
            '1': frames_one_hand,
            '2': frames_two_hands
        },

        # Incomplete periods with timestamps
        'incomplete_periods': [
            {
                'start_frame': start_f,
                'end_frame': end_f,
                'start_time': frame_to_timestamp(start_f, fps),
                'end_time': frame_to_timestamp(end_f, fps),
                'duration_seconds': round((end_f - start_f + 1) / fps, 2) if fps > 0 else 0,
                'type': ptype
            }
            for start_f, end_f, ptype in incomplete_periods
        ],
        'num_incomplete_periods': len(incomplete_periods),

        # Processing stats
        'wilor_errors': stats['wilor_errors']
    }

    # Save scores JSON
    with open(scores_path, 'w') as f:
        json.dump(scores, f, indent=2)

    # Print summary
    print(f"\n{'='*60}")
    print(f"PROCESSING COMPLETE")
    print(f"{'='*60}")
    print(f"Detection rate: {stats['detected']}/{stats['total']} ({stats['detected']/stats['total']*100:.1f}%)")
    print(f"Pose estimation: {stats['posed']}/{stats['detected']} frames with detections")
    print(f"WiLoR errors: {stats['wilor_errors']}")
    print(f"\n--- Hand Detection Metrics ---")
    print(f"Total: {total_processed} frames ({total_seconds:.1f}s)")
    print(f"GOOD (2 hands):   {frames_two_hands:5d} frames - {100*frames_two_hands/max(1,total_processed):5.1f}%")
    print(f"INCOMPLETE:       {frames_incomplete:5d} frames - {100*frames_incomplete/max(1,total_processed):5.1f}%")
    print(f"  - No hands:     {frames_no_hands:5d} frames")
    print(f"  - One hand:     {frames_one_hand:5d} frames")

    if incomplete_periods:
        print(f"\n--- Incomplete Time Periods ---")
        for start_f, end_f, ptype in incomplete_periods[:10]:  # Show first 10
            start_t = frame_to_timestamp(start_f, fps)
            end_t = frame_to_timestamp(end_f, fps)
            duration = (end_f - start_f + 1) / fps if fps > 0 else 0
            label = "NO HANDS" if ptype == 'no_hands' else "ONE HAND"
            print(f"  {start_t} - {end_t}  ({duration:.2f}s)  [{label}]")
        if len(incomplete_periods) > 10:
            print(f"  ... and {len(incomplete_periods) - 10} more periods")

    print(f"\n--- Output Files ---")
    print(f"Overlay video: {overlay_path}")
    print(f"Skinified video: {skinified_path}")
    print(f"Keypoints CSV: {csv_path}")
    print(f"Scores JSON: {scores_path}")
    print(f"{'='*60}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', default='battery_5sec.mp4', help='Input video')
    parser.add_argument('--output', default='sam3_wilor_skinify_output.mp4', help='Output video')
    parser.add_argument('--prompt', default='gloved hand', help='SAM3 text prompt')
    parser.add_argument('--method', choices=['lab', 'hsv'], default='lab',
                        help='Color transform method (lab=preserve shading, hsv=simpler)')
    parser.add_argument('--smooth', type=float, default=0.7,
                        help='EMA smoothing factor for keypoints (0-1, higher=less smooth, 0.7=default, 1.0=no smoothing)')
    parser.add_argument('--egocentric', action='store_true',
                        help='Enable if video is first-person (left hand appears on right side of image)')
    args = parser.parse_args()

    run_sam3_wilor_skinify(args.input, args.output, args.prompt, args.method, args.smooth, args.egocentric)
