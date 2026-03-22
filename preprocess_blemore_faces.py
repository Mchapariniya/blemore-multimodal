#!/usr/bin/env python3
"""
Preprocess BlEmoRe training videos: face detection, alignment, and save frames as BMP.

Mirrors S4D/preprocess_affectnet.py exactly — same MTCNN detector, same
align_face() logic, same 20% margin, same BMP output format.

Output structure:
    face_frames_dir/
        {video_filename}/
            frame_000000.bmp
            frame_000001.bmp
            ...

Then pass --face_frames_dir to run_blemore_finetuning.py instead of --data_path.

Usage:
    python preprocess_blemore_faces.py \
        --video_dir  /path/to/blemore/videos \
        --output_dir /path/to/blemore/face_frames \
        --target_size 160 \
        --fps 25 \
        --num_workers 4

The script skips videos that are already fully processed (all frames present),
so it is safe to re-run if interrupted.
"""

import os
import cv2
import numpy as np
import argparse
import glob
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm


# ── Face detection setup ──────────────────────────────────────────────────────
# We abstract over two different MTCNN APIs:
#
#   facenet-pytorch  →  detector.detect(img_rgb) returns (boxes, probs, landmarks)
#                       boxes:     (N,4) float  [x1,y1,x2,y2]
#                       probs:     (N,)  float  confidence
#                       landmarks: (N,5,2) float  [left_eye, right_eye, nose, ...]
#
#   plain mtcnn      →  detector.detect_faces(img_rgb) returns list of dicts
#                       {'box':[x,y,w,h], 'confidence':float, 'keypoints':{...}}
#
# We wrap both into a unified detect() function that always returns the same
# structure, so the rest of the code doesn't care which backend is active.

_DETECTOR_BACKEND = None   # set to 'facenet' or 'mtcnn' after first build


def _build_detector():
    """
    Build MTCNN detector.
    Tries facenet-pytorch first (pure PyTorch, no OpenCV conflict),
    then plain mtcnn as fallback.
    Sets module-level _DETECTOR_BACKEND so detect_and_crop_face knows which
    API to call.
    """
    global _DETECTOR_BACKEND
    import torch
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # 1. facenet-pytorch — pure PyTorch, no OpenCV/TF conflict
    #    install: pip install facenet-pytorch
    try:
        from facenet_pytorch import MTCNN
        det = MTCNN(
            keep_all       = False,   # return only highest-confidence face
            select_largest = True,    # when keep_all=False, pick largest box
            device         = device,
            min_face_size  = 20,
            thresholds     = [0.6, 0.7, 0.7],
        )
        _DETECTOR_BACKEND = 'facenet'
        print(f"  MTCNN backend: facenet-pytorch  (device={device})")
        return det
    except ImportError:
        pass

    # 2. plain mtcnn — TensorFlow-based
    #    install: pip install mtcnn
    try:
        from mtcnn import MTCNN
        det = MTCNN()
        _DETECTOR_BACKEND = 'mtcnn'
        print(f"  MTCNN backend: mtcnn  (TensorFlow)")
        return det
    except ImportError:
        pass

    raise ImportError(
        "No working MTCNN package found.\n\n"
        "  mtcnn-onnxruntime (in your requirements.txt) is broken due to an\n"
        "  OpenCV submodule conflict in the s4d env.\n\n"
        "  Fix — install facenet-pytorch instead (pure PyTorch, no conflict):\n"
        "    pip install facenet-pytorch\n\n"
        "  Then re-run this script."
    )


# ── Face processing ───────────────────────────────────────────────────────────

def align_face(img_bgr, left_eye, right_eye):
    """
    Rotate image so eyes are horizontal. Identical logic to preprocess_affectnet.py.
    left_eye, right_eye: (x, y) pixel coords relative to the cropped face image.
    """
    dY    = right_eye[1] - left_eye[1]
    dX    = right_eye[0] - left_eye[0]
    angle = np.degrees(np.arctan2(dY, dX))

    eye_center = (
        int((left_eye[0] + right_eye[0]) / 2),
        int((left_eye[1] + right_eye[1]) / 2),
    )
    M = cv2.getRotationMatrix2D(eye_center, angle, 1.0)
    return cv2.warpAffine(img_bgr, M, (img_bgr.shape[1], img_bgr.shape[0]))


def _detect_unified(img_rgb, detector):
    """
    Unified detection interface. Returns:
        box        : (x, y, w, h) ints  or None
        confidence : float
        left_eye   : (x, y) ints  or None
        right_eye  : (x, y) ints  or None
    """
    if _DETECTOR_BACKEND == 'facenet':
        # facenet-pytorch returns boxes as [x1,y1,x2,y2]
        from PIL import Image as PILImage
        pil_img = PILImage.fromarray(img_rgb)
        boxes, probs, landmarks = detector.detect(pil_img, landmarks=True)

        if boxes is None or len(boxes) == 0:
            return None, 0.0, None, None

        # keep_all=False still returns arrays — take index 0
        x1, y1, x2, y2 = [int(v) for v in boxes[0]]
        conf = float(probs[0])
        box  = (x1, y1, x2 - x1, y2 - y1)   # convert to x,y,w,h

        left_eye  = right_eye = None
        if landmarks is not None:
            # landmarks[0] shape (5,2): left_eye, right_eye, nose, mouth_left, mouth_right
            le = landmarks[0][0]
            re = landmarks[0][1]
            left_eye  = (int(le[0]), int(le[1]))
            right_eye = (int(re[0]), int(re[1]))

        return box, conf, left_eye, right_eye

    else:
        # plain mtcnn API
        faces = detector.detect_faces(img_rgb)
        if not faces:
            return None, 0.0, None, None

        face = max(faces, key=lambda f: f['confidence'])
        box  = face['box']          # [x, y, w, h]
        conf = face['confidence']
        kp   = face.get('keypoints', {})
        le   = kp.get('left_eye')
        re   = kp.get('right_eye')
        return tuple(box), conf, le, re


def detect_and_crop_face(img_bgr, detector, target_size=160):
    """
    Run MTCNN on a single BGR frame.
    Returns:
        face_img   : np.ndarray (target_size, target_size, 3) BGR, or None
        confidence : float
    """
    img_rgb              = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    box, conf, le, re    = _detect_unified(img_rgb, detector)

    if box is None:
        return None, 0.0

    x, y, w, h = box

    # 20% margin — same as preprocess_affectnet.py
    margin  = int(0.2 * max(w, h))
    x       = max(0, x - margin)
    y       = max(0, y - margin)
    H_img, W_img = img_bgr.shape[:2]
    x2      = min(x + w + 2 * margin, W_img)
    y2      = min(y + h + 2 * margin, H_img)

    face_img = img_bgr[y:y2, x:x2].copy()
    if face_img.size == 0:
        return None, 0.0

    # Eye alignment
    if le is not None and re is not None:
        # Shift keypoints into the cropped coordinate system
        le_crop = (le[0] - x, le[1] - y)
        re_crop = (re[0] - x, re[1] - y)
        face_img = align_face(face_img, le_crop, re_crop)

    face_img = cv2.resize(face_img, (target_size, target_size))
    return face_img, conf


# ── Per-video processing ──────────────────────────────────────────────────────

def process_video(video_path, output_dir, target_size=160,
                  fps_target=None, min_confidence=0.90):
    """
    Extract frames from one video, run face detection on each frame,
    save as BMP to output_dir/{video_stem}/frame_XXXXXX.bmp.

    Args:
        video_path     : path to .mov / .mp4 / .avi
        output_dir     : root output directory
        target_size    : face crop size in pixels (160 for S4D vit_base_patch16_160)
        fps_target     : sample every N-th frame to hit this FPS; None = all frames
        min_confidence : skip frames where MTCNN confidence < this threshold

    Returns:
        dict with stats: n_frames, n_detected, n_skipped, n_saved
    """
    detector   = _build_detector()   # raises ImportError if not installed — intentional
    video_stem = Path(video_path).stem
    out_dir    = Path(output_dir) / video_stem
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {'video': video_stem, 'error': 'could not open', 'n_saved': 0}

    src_fps    = cap.get(cv2.CAP_PROP_FPS) or 25.0
    stride     = max(1, round(src_fps / fps_target)) if fps_target else 1

    n_frames   = 0
    n_detected = 0
    n_skipped  = 0
    n_saved    = 0
    frame_idx  = 0

    while True:
        ret, frame_bgr = cap.read()
        if not ret:
            break

        n_frames += 1

        # Temporal striding — keep every `stride`-th frame
        if (frame_idx % stride) != 0:
            frame_idx += 1
            continue

        frame_idx += 1

        # Check if already saved (allows safe re-run)
        out_path = out_dir / f"frame_{n_saved:06d}.bmp"
        # (We count n_saved based on what we've written, not what's on disk,
        #  so existing-file skip is handled at the video level below.)

        face_img, conf = detect_and_crop_face(frame_bgr, detector, target_size)

        if face_img is None or conf < min_confidence:
            n_skipped += 1
            continue

        cv2.imwrite(str(out_path), face_img)
        n_detected += 1
        n_saved    += 1

    cap.release()

    # Write a small manifest so the dataset loader knows frame count
    manifest = {
        'video':       video_stem,
        'n_frames':    n_frames,
        'n_detected':  n_detected,
        'n_skipped':   n_skipped,
        'n_saved':     n_saved,
        'target_size': target_size,
        'stride':      stride,
    }
    with open(out_dir / 'manifest.json', 'w') as f:
        json.dump(manifest, f, indent=2)

    return manifest


def video_already_processed(output_dir, video_path):
    """
    Returns True if manifest.json exists and n_saved > 0,
    meaning the video was already fully processed.
    """
    stem    = Path(video_path).stem
    manifest_path = Path(output_dir) / stem / 'manifest.json'
    if not manifest_path.exists():
        return False
    try:
        with open(manifest_path) as f:
            m = json.load(f)
        return m.get('n_saved', 0) > 0
    except Exception:
        return False


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='Extract and align face crops from BlEmoRe videos'
    )
    parser.add_argument('--video_dir',   type=str, required=True,
                        help='Directory containing BlEmoRe .mov files '
                             '(or subdirectories part_XX/)')
    parser.add_argument('--output_dir',  type=str, required=True,
                        help='Where to save face frame BMPs')
    parser.add_argument('--target_size', type=int, default=160,
                        help='Face crop size in pixels (default 160, matches S4D)')
    parser.add_argument('--fps',         type=float, default=None,
                        help='Target FPS to extract (default: all frames). '
                             'e.g. --fps 25 keeps 1 frame per 25/src_fps frames')
    parser.add_argument('--min_conf',    type=float, default=0.90,
                        help='Minimum MTCNN confidence to keep a frame (default 0.90)')
    parser.add_argument('--num_workers', type=int, default=1,
                        help='Parallel worker threads (each gets its own MTCNN). '
                             'WARNING: MTCNN uses GPU; keep low if GPU memory is tight. '
                             'Recommended: 1-2 on GPU, up to 4 on CPU-only.')
    parser.add_argument('--skip_existing', action='store_true', default=True,
                        help='Skip videos that already have a manifest.json (default True)')
    parser.add_argument('--no_skip_existing', action='store_false',
                        dest='skip_existing',
                        help='Reprocess all videos even if manifest.json exists')
    args = parser.parse_args()

    # ── Collect videos ────────────────────────────────────────────────────────
    video_dir = Path(args.video_dir)
    all_videos = []
    VIDEO_EXTS = {'.mov', '.mp4', '.avi', '.MOV', '.MP4', '.AVI'}

    # os.walk with followlinks=True correctly resolves symlinks,
    # unlike Path.rglob() which silently skips symlinked files/dirs
    for root, dirs, files in os.walk(str(video_dir), followlinks=True):
        for fname in sorted(files):
            if Path(fname).suffix in VIDEO_EXTS:
                all_videos.append(Path(root) / fname)

    # Deduplicate in case symlinks point to same real file
    seen_real = set()
    unique_videos = []
    for v in all_videos:
        try:
            real = os.path.realpath(str(v))
        except Exception:
            real = str(v)
        if real not in seen_real:
            seen_real.add(real)
            unique_videos.append(v)
    all_videos = unique_videos

    if not all_videos:
        print(f"ERROR: No videos found in {video_dir}")
        print(f"  Searched recursively with followlinks=True for: {VIDEO_EXTS}")
        print(f"  Check your --video_dir path is correct.")
        return

    print(f"Found {len(all_videos)} videos in {video_dir} (symlinks followed)")
    print(f"Output dir : {args.output_dir}")
    print(f"Target size: {args.target_size}×{args.target_size} px")
    print(f"FPS target : {args.fps or 'all frames'}")
    print(f"Min MTCNN confidence: {args.min_conf}")
    print(f"Workers    : {args.num_workers}")

    # ── Test detector ONCE at startup — fail fast with clear message ──────────
    print("\nTesting MTCNN detector...")
    try:
        test_det = _build_detector()
        del test_det
        print("  ✓ MTCNN detector loaded successfully")
    except ImportError as e:
        print(f"\n{'='*60}")
        print(f"MTCNN IMPORT FAILED:")
        print(str(e))
        print(f"{'='*60}")
        print("\nTo find what is actually installed in your env, run:")
        print("  pip list | grep -i mtcnn")
        print("  pip list | grep -i facenet")
        print("  python -c \"import mtcnn; print(mtcnn.__file__)\"")
        return

    # ── Skip already-processed videos ────────────────────────────────────────
    if args.skip_existing:
        todo = [v for v in all_videos
                if not video_already_processed(args.output_dir, v)]
        skipped = len(all_videos) - len(todo)
        if skipped:
            print(f"Skipping {skipped} already-processed videos.")
    else:
        todo = all_videos

    print(f"Processing {len(todo)} videos...\n")

    if not todo:
        print("All videos already processed. Done.")
        return

    # ── Process ───────────────────────────────────────────────────────────────
    results  = []
    n_failed = 0

    if args.num_workers <= 1:
        for vpath in tqdm(todo, desc='Extracting faces'):
            try:
                result = process_video(
                    str(vpath), args.output_dir,
                    target_size=args.target_size,
                    fps_target=args.fps,
                    min_confidence=args.min_conf,
                )
                results.append(result)
                if result.get('n_saved', 0) == 0:
                    print(f"  WARNING: 0 faces saved for {vpath.name}")
                    n_failed += 1
            except ImportError:
                # Detector not installed — already printed above, stop now
                raise
            except Exception as e:
                print(f"  ERROR: {vpath.name}: {e}")
                n_failed += 1
    else:
        # Multi-threaded
        with ThreadPoolExecutor(max_workers=args.num_workers) as pool:
            futures = {
                pool.submit(
                    process_video,
                    str(vpath), args.output_dir,
                    args.target_size, args.fps, args.min_conf
                ): vpath
                for vpath in todo
            }
            for fut in tqdm(as_completed(futures), total=len(todo),
                            desc='Extracting faces'):
                vpath = futures[fut]
                try:
                    result = fut.result()
                    results.append(result)
                    if result.get('n_saved', 0) == 0:
                        print(f"  WARNING: 0 faces saved for {vpath.name}")
                        n_failed += 1
                except Exception as e:
                    print(f"  ERROR: {vpath.name}: {e}")
                    n_failed += 1

    # ── Summary ───────────────────────────────────────────────────────────────
    total_saved   = sum(r.get('n_saved', 0)   for r in results)
    total_skipped = sum(r.get('n_skipped', 0) for r in results)

    print(f"\n{'='*50}")
    print(f"Done!")
    print(f"  Videos processed : {len(results)}")
    print(f"  Frames saved     : {total_saved:,}")
    print(f"  Frames skipped   : {total_skipped:,}  (no face / low confidence)")
    print(f"  Videos with 0    : {n_failed}")
    print(f"  Output           : {args.output_dir}")

    if n_failed > 0:
        print(f"\n  WARNING: {n_failed} videos had 0 detected faces.")
        print(f"  These will fall back to full-frame loading during training.")
        print(f"  Check --min_conf (current={args.min_conf}) or inspect those videos.")

    # Save overall summary — create output dir first
    output_dir_path = Path(args.output_dir)
    output_dir_path.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir_path / 'preprocessing_summary.json'
    with open(summary_path, 'w') as f:
        json.dump({
            'total_videos':   len(all_videos),
            'processed':      len(results),
            'total_saved':    total_saved,
            'total_skipped':  total_skipped,
            'videos_failed':  n_failed,
            'target_size':    args.target_size,
            'min_conf':       args.min_conf,
        }, f, indent=2)
    print(f"\n  Summary saved to {summary_path}")


if __name__ == '__main__':
    main()