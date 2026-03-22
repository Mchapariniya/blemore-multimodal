"""
BlEmoRe Dataset for S4D finetuning.

Two loading modes (auto-detected):
────────────────────────────────────
1. FACE FRAME MODE  (recommended)
   Pass --face_frames_dir /path/to/face_frames to run_blemore_finetuning.py.
   Loads pre-extracted, MTCNN-aligned BMP frames saved by preprocess_blemore_faces.py.
   Frame structure: face_frames_dir/{video_filename}/frame_XXXXXX.bmp

2. RAW VIDEO MODE   (fallback / baseline)
   Pass --data_path /path/to/videos (no --face_frames_dir).
   Loads full frames from .mov files via decord.
   No face cropping — feeds full scene to model.

Why face frames matter:
   S4D was pretrained on VoxCeleb2 (talking-head videos) and AffectNet
   (cropped face images). Feeding full-scene frames mismatches the pretrained
   feature distribution. Face-cropped input matches the pretraining domain
   and removes irrelevant background signal.
"""

import os
import glob
import csv
import json
import numpy as np
import torch
from pathlib import Path
from torch.utils.data import Dataset

# ── Emotion vocabulary ────────────────────────────────────────────────────────
BLEMORE_EMOTIONS       = ['ang', 'disg', 'fea', 'hap', 'sad', 'neu']
BLEMORE_EMOTION_TO_IDX = {e: i for i, e in enumerate(BLEMORE_EMOTIONS)}
NUM_CLASSES            = len(BLEMORE_EMOTIONS)   # 6


# ── Metadata parsing ──────────────────────────────────────────────────────────

def parse_blemore_metadata(csv_path: str):
    """
    Parse train_metadata.csv into a list of sample dicts.

    Returns list of dicts, each containing:
        filename          : str  (no extension)
        video_id          : str
        emotion_1/2       : str
        emotion_1/2_salience : float
        mix               : int  (0=single, 1=blend)
        fold              : int  (0–4)
        soft_label        : np.ndarray (6,)  sums to 1.0
        blemore_label     : list[dict]  for metric computation
    """
    samples = []
    with open(csv_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            mix    = int(row['mix'])
            e1_sal = float(row.get('emotion_1_salience') or 0.0)
            e2_sal = float(row.get('emotion_2_salience') or 0.0)
            e1     = row['emotion_1'].strip()
            e2     = (row.get('emotion_2') or '').strip()

            soft_label = np.zeros(NUM_CLASSES, dtype=np.float32)

            if mix == 0:
                soft_label[BLEMORE_EMOTION_TO_IDX[e1]] = 1.0
                blemore_label = [{'emotion': e1, 'salience': 100.0}]
            else:
                soft_label[BLEMORE_EMOTION_TO_IDX[e1]] = e1_sal / 100.0
                soft_label[BLEMORE_EMOTION_TO_IDX[e2]] = e2_sal / 100.0
                total = soft_label.sum()
                if total > 0:
                    soft_label /= total
                blemore_label = [
                    {'emotion': e1, 'salience': e1_sal},
                    {'emotion': e2, 'salience': e2_sal},
                ]

            samples.append({
                'filename':           row['filename'].strip(),
                'video_id':           row['video_id'].strip(),
                'emotion_1':          e1,
                'emotion_2':          e2,
                'emotion_1_salience': e1_sal,
                'emotion_2_salience': e2_sal,
                'mix':                mix,
                'fold':               int(row['fold']),
                'soft_label':         soft_label,
                'blemore_label':      blemore_label,
            })
    return samples


def get_fold_splits(samples, val_fold: int):
    train = [s for s in samples if s['fold'] != val_fold]
    val   = [s for s in samples if s['fold'] == val_fold]
    return train, val


# ── Face-frame helpers ────────────────────────────────────────────────────────

def _find_face_frames(face_frames_dir: str, filename: str):
    """
    Return sorted list of BMP frame paths for a video.
    Returns empty list if the video directory doesn't exist.
    """
    video_dir = Path(face_frames_dir) / filename
    if not video_dir.exists():
        return []
    frames = sorted(video_dir.glob('frame_*.bmp'))
    return [str(f) for f in frames]


def _load_face_frames(face_frame_paths, frame_indices):
    """
    Load specific BMP frames by index.
    Returns np.ndarray (T, H, W, 3) uint8 RGB.
    """
    frames = []
    for i in frame_indices:
        i_clipped = min(i, len(face_frame_paths) - 1)
        img_bgr = __import__('cv2').imread(face_frame_paths[i_clipped])
        if img_bgr is None:
            # Fallback: black frame
            h = w = 160
            if frames:
                h, w = frames[-1].shape[:2]
            frames.append(np.zeros((h, w, 3), dtype=np.uint8))
        else:
            frames.append(__import__('cv2').cvtColor(img_bgr, __import__('cv2').COLOR_BGR2RGB))
    return np.stack(frames, axis=0)   # (T, H, W, 3)


# ── Raw video helpers ─────────────────────────────────────────────────────────

def _build_video_cache(data_path: str):
    """
    Walk data_path recursively (following symlinks) to map
    video basename → full resolved path.
    Uses os.walk(followlinks=True) so symlinked .mov files are found.
    """
    cache     = {}
    VIDEO_EXT = {'.mov', '.mp4', '.avi', '.MOV', '.MP4', '.AVI'}
    for root, dirs, files in os.walk(data_path, followlinks=True):
        for fname in files:
            if Path(fname).suffix in VIDEO_EXT:
                full_path = os.path.join(root, fname)
                basename  = os.path.splitext(fname)[0]
                if basename not in cache:   # first occurrence wins
                    cache[basename] = full_path
    return cache


def _find_video(cache, data_path, filename):
    if filename in cache:
        return cache[filename]
    for ext in ('.mov', '.mp4', '.avi'):
        p = os.path.join(data_path, filename + ext)
        if os.path.exists(p):
            return p
    return os.path.join(data_path, filename + '.mov')


def _load_raw_frames(video_path, frame_indices):
    """Load frames from video via decord. Returns (T, H, W, 3) uint8 RGB."""
    import decord
    decord.bridge.set_bridge('native')
    vr     = decord.VideoReader(video_path, num_threads=1)
    frames = vr.get_batch(frame_indices.tolist()).asnumpy()
    return frames


# ── Frame index sampling ──────────────────────────────────────────────────────

def _sample_frame_indices(total_frames, num_frames, sampling_rate,
                           is_train=True, segment_idx=0, num_segments=1):
    clip_len = num_frames * sampling_rate

    if is_train:
        start = np.random.randint(0, max(total_frames - clip_len, 1))
    else:
        if num_segments > 1:
            step  = max((total_frames - clip_len) / (num_segments - 1), 0)
            start = int(round(segment_idx * step))
        else:
            start = max((total_frames - clip_len) // 2, 0)

    indices = np.arange(start, start + clip_len, sampling_rate)
    indices = np.clip(indices, 0, total_frames - 1)

    if len(indices) < num_frames:
        pad     = np.full(num_frames - len(indices),
                          indices[-1] if len(indices) else 0)
        indices = np.concatenate([indices, pad])

    return indices[:num_frames].astype(int)


# ── Transforms ────────────────────────────────────────────────────────────────

def _build_train_transform(input_size):
    from torchvision import transforms
    return transforms.Compose([
        transforms.RandomResizedCrop(input_size, scale=(0.5, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


def _build_val_transform(input_size, short_side_size):
    from torchvision import transforms
    return transforms.Compose([
        transforms.Resize(short_side_size),
        transforms.CenterCrop(input_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


def _frames_to_tensor(frames_rgb, transform):
    """
    frames_rgb: np.ndarray (T, H, W, 3) uint8
    Returns: torch.Tensor (C, T, H, W) float32
    """
    from PIL import Image
    processed = [transform(Image.fromarray(frames_rgb[i]))
                 for i in range(len(frames_rgb))]
    video = torch.stack(processed, dim=0)   # (T, C, H, W)
    return video.permute(1, 0, 2, 3)        # (C, T, H, W)


# ── Datasets ──────────────────────────────────────────────────────────────────

class BlEmoReVideoDataset(Dataset):
    """
    Training dataset. Returns (video_tensor, soft_label).

    Automatically uses face-frame mode if face_frames_dir is provided
    AND the video has pre-extracted frames. Falls back to raw video otherwise.

    video_tensor : (C, T, H, W)  float32
    soft_label   : (NUM_CLASSES,) float32, sums to 1
    """

    def __init__(self, samples, data_path,
                 num_frames=16, sampling_rate=4,
                 input_size=160, short_side_size=160,
                 is_train=True,
                 face_frames_dir=None):
        self.samples         = samples
        self.data_path       = data_path
        self.num_frames      = num_frames
        self.sampling_rate   = sampling_rate
        self.input_size      = input_size
        self.short_side_size = short_side_size
        self.is_train        = is_train
        self.face_frames_dir = face_frames_dir

        self.transform = (
            _build_train_transform(input_size) if is_train
            else _build_val_transform(input_size, short_side_size)
        )

        self._video_cache = _build_video_cache(data_path) if data_path else {}

        # Pre-build face frame lists so we pay the glob cost only once
        if face_frames_dir:
            self._face_frames = {
                s['filename']: _find_face_frames(face_frames_dir, s['filename'])
                for s in samples
            }
            n_face = sum(1 for v in self._face_frames.values() if v)
            n_raw  = len(samples) - n_face
            print(f"  [Dataset] Face-frame mode: "
                  f"{n_face}/{len(samples)} videos have face frames, "
                  f"{n_raw} will fall back to raw video.")
        else:
            self._face_frames = {}
            print(f"  [Dataset] Raw-video mode (no --face_frames_dir). "
                  f"Consider running preprocess_blemore_faces.py first.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        fname  = sample['filename']

        try:
            face_paths = self._face_frames.get(fname, [])

            if face_paths:
                # ── Face-frame mode ──────────────────────────────────────────
                indices = _sample_frame_indices(
                    len(face_paths), self.num_frames, self.sampling_rate,
                    is_train=self.is_train,
                )
                frames = _load_face_frames(face_paths, indices)
            else:
                # ── Raw video fallback ───────────────────────────────────────
                video_path = _find_video(self._video_cache, self.data_path, fname)
                import decord
                decord.bridge.set_bridge('native')
                vr      = decord.VideoReader(video_path, num_threads=1)
                indices = _sample_frame_indices(
                    len(vr), self.num_frames, self.sampling_rate,
                    is_train=self.is_train,
                )
                frames = vr.get_batch(indices.tolist()).asnumpy()

            video = _frames_to_tensor(frames, self.transform)

        except Exception as e:
            print(f"[BlEmoReVideoDataset] Error loading {fname}: {e}")
            video = torch.zeros(3, self.num_frames,
                                self.input_size, self.input_size)

        soft_label = torch.from_numpy(sample['soft_label']).float()
        return video, soft_label


class BlEmoReTestDataset(Dataset):
    """
    Validation / test dataset with multi-clip TTA.

    Returns (video_tensor, soft_label, filename, segment_idx, crop_idx).
    Expands each sample into num_segment × num_crop clips.
    """

    def __init__(self, samples, data_path,
                 num_frames=16, sampling_rate=4,
                 input_size=160, short_side_size=160,
                 num_segment=2, num_crop=2,
                 face_frames_dir=None):
        self.samples         = samples
        self.data_path       = data_path
        self.num_frames      = num_frames
        self.sampling_rate   = sampling_rate
        self.input_size      = input_size
        self.short_side_size = short_side_size
        self.num_segment     = num_segment
        self.num_crop        = num_crop
        self.face_frames_dir = face_frames_dir

        self.transform    = _build_val_transform(input_size, short_side_size)
        self._video_cache = _build_video_cache(data_path) if data_path else {}

        if face_frames_dir:
            self._face_frames = {
                s['filename']: _find_face_frames(face_frames_dir, s['filename'])
                for s in samples
            }
        else:
            self._face_frames = {}

        # Expand: sample × segment × crop
        self.clip_list = [
            (i, seg, crop)
            for i in range(len(samples))
            for seg  in range(num_segment)
            for crop in range(num_crop)
        ]

    def __len__(self):
        return len(self.clip_list)

    def __getitem__(self, idx):
        sample_idx, seg, crop = self.clip_list[idx]
        sample = self.samples[sample_idx]
        fname  = sample['filename']

        try:
            face_paths = self._face_frames.get(fname, [])

            if face_paths:
                indices = _sample_frame_indices(
                    len(face_paths), self.num_frames, self.sampling_rate,
                    is_train=False,
                    segment_idx=seg, num_segments=self.num_segment,
                )
                frames = _load_face_frames(face_paths, indices)
            else:
                video_path = _find_video(self._video_cache, self.data_path, fname)
                import decord
                decord.bridge.set_bridge('native')
                vr      = decord.VideoReader(video_path, num_threads=1)
                indices = _sample_frame_indices(
                    len(vr), self.num_frames, self.sampling_rate,
                    is_train=False,
                    segment_idx=seg, num_segments=self.num_segment,
                )
                frames = vr.get_batch(indices.tolist()).asnumpy()

            video = _frames_to_tensor(frames, self.transform)

        except Exception as e:
            print(f"[BlEmoReTestDataset] Error loading {fname}: {e}")
            video = torch.zeros(3, self.num_frames,
                                self.input_size, self.input_size)

        soft_label = torch.from_numpy(sample['soft_label']).float()
        return video, soft_label, fname, seg, crop