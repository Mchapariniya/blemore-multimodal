"""
step1_extract_audio.py
======================
Extract 16kHz mono .wav from every BlEmoRe .mov training file.

Why 16kHz mono:
    facebook/wav2vec2-large-robust was pretrained on 16kHz mono audio.
    Any other sample rate or stereo input produces garbage features.

Usage:
    python step1_extract_audio.py \
        --video_dir  /path/to/BlEmoRe/train_videos \
        --output_dir /path/to/BlEmoRe/audio_wav \
        --num_workers 8 \
        --resume

Output:
    audio_wav/
        A18_ang_int1_ver1.wav
        A18_ang_int2_ver1.wav
        ...  (2456 .wav files matching train_metadata.csv filenames)
"""

import os
import subprocess
import argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

VIDEO_EXTENSIONS = {'.mov', '.mp4', '.avi', '.MOV', '.MP4', '.AVI'}


def find_videos(video_dir: str) -> dict:
    """Walk video_dir following symlinks. Returns {stem: full_path}."""
    found = {}
    for root, _, files in os.walk(video_dir, followlinks=True):
        for f in files:
            if Path(f).suffix in VIDEO_EXTENSIONS:
                stem = Path(f).stem
                if stem not in found:
                    found[stem] = os.path.join(root, f)
    return found


def extract_single(mov_path: str, wav_path: str):
    """ffmpeg: .mov → 16kHz mono 16-bit PCM .wav."""
    cmd = [
        "ffmpeg", "-y",
        "-i",  mov_path,
        "-vn",                    # no video
        "-acodec", "pcm_s16le",   # 16-bit PCM — standard lossless
        "-ar", "16000",           # 16kHz — Wav2Vec2 requirement
        "-ac", "1",               # mono
        "-loglevel", "error",
        wav_path,
    ]
    stem = Path(mov_path).stem
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if r.returncode != 0:
            return (stem, False, r.stderr.strip()[:300])
        if not os.path.exists(wav_path) or os.path.getsize(wav_path) < 500:
            return (stem, False, "output file missing or empty")
        return (stem, True, "")
    except subprocess.TimeoutExpired:
        return (stem, False, "ffmpeg timeout")
    except Exception as e:
        return (stem, False, str(e))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video_dir",   required=True, help="Folder containing .mov files")
    ap.add_argument("--output_dir",  required=True, help="Where to write .wav files")
    ap.add_argument("--num_workers", type=int, default=8, help="Parallel ffmpeg jobs")
    ap.add_argument("--resume",      action="store_true",
                    help="Skip files whose .wav already exists and is non-empty")
    args = ap.parse_args()

    # Verify ffmpeg
    try:
        subprocess.run(["ffmpeg", "-version"], capture_output=True, check=True)
    except (FileNotFoundError, subprocess.CalledProcessError):
        raise RuntimeError(
            "ffmpeg not found. Install with:\n"
            "  conda install -c conda-forge ffmpeg\n"
            "  OR: apt install ffmpeg"
        )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Scanning {args.video_dir} for videos (following symlinks)...")
    videos = find_videos(args.video_dir)
    print(f"Found {len(videos)} video files")

    tasks, skipped = [], 0
    for stem, mov_path in sorted(videos.items()):
        wav_path = str(out_dir / f"{stem}.wav")
        if args.resume and os.path.exists(wav_path) and os.path.getsize(wav_path) > 500:
            skipped += 1
        else:
            tasks.append((mov_path, wav_path))

    print(f"To extract: {len(tasks)}  |  Already done (skipped): {skipped}")
    if not tasks:
        print("Nothing to do."); return

    ok_count, failed = 0, []
    with ThreadPoolExecutor(max_workers=args.num_workers) as ex:
        futures = {ex.submit(extract_single, m, w): (m, w) for m, w in tasks}
        with tqdm(total=len(tasks), desc="Extracting audio") as bar:
            for fut in as_completed(futures):
                stem, ok, err = fut.result()
                if ok:
                    ok_count += 1
                else:
                    failed.append((stem, err))
                bar.update(1)

    print(f"\n✓ Success : {ok_count}/{len(tasks)}")
    if failed:
        print(f"✗ Failed  : {len(failed)}")
        for stem, err in failed:
            print(f"  {stem}: {err}")

    total = len(list(out_dir.glob("*.wav")))
    print(f"\nTotal .wav files now in {out_dir}: {total}")
    print("Next step: python step2_extract_wav2vec2_features.py ...")


if __name__ == "__main__":
    main()