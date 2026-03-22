#!/usr/bin/env python3
"""
Prepare BlEmoRe training data by gathering all .mov videos from part_XX folders
into a single unified directory.

Your data structure:
    BlEmoRe/
    ├── part_00/
    │   ├── A102_ang_int1_ver1.mov
    │   ├── A102_ang_int2_ver1.mov
    │   └── ...
    ├── part_01/
    ├── part_02/
    ├── part_03/
    ├── part_04/
    ├── train_metadata.csv
    └── ...

After running:
    BlEmoRe/
    ├── train_videos/          ← NEW: all .mov files accessible here (symlinks)
    │   ├── A102_ang_int1_ver1.mov -> ../part_00/A102_ang_int1_ver1.mov
    │   └── ...
    └── ...

Usage:
    python prepare_blemore_data.py --blemore_root /path/to/BlEmoRe
    
    # Or use copy instead of symlinks:
    python prepare_blemore_data.py --blemore_root /path/to/BlEmoRe --copy
"""

import os
import sys
import glob
import shutil
import argparse
import csv
from pathlib import Path


def find_all_videos(blemore_root):
    """Find all .mov files in part_XX folders."""
    videos = []
    for part_dir in sorted(glob.glob(os.path.join(blemore_root, 'part_*'))):
        if os.path.isdir(part_dir):
            part_videos = glob.glob(os.path.join(part_dir, '*.mov'))
            part_videos += glob.glob(os.path.join(part_dir, '*.mp4'))
            print(f"  {os.path.basename(part_dir)}: {len(part_videos)} videos")
            videos.extend(part_videos)
    return videos


def verify_against_metadata(videos, metadata_path):
    """Check that all videos in metadata exist in the collected videos."""
    # Get filenames without extension from videos
    video_basenames = set()
    for v in videos:
        basename = os.path.splitext(os.path.basename(v))[0]
        video_basenames.add(basename)
    
    # Read metadata
    metadata_filenames = set()
    with open(metadata_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            metadata_filenames.add(row['filename'])
    
    # Check coverage
    found = metadata_filenames & video_basenames
    missing = metadata_filenames - video_basenames
    extra = video_basenames - metadata_filenames
    
    print(f"\n  Metadata entries:    {len(metadata_filenames)}")
    print(f"  Videos found:        {len(video_basenames)}")
    print(f"  Matched:             {len(found)}")
    print(f"  Missing from videos: {len(missing)}")
    print(f"  Extra (no metadata): {len(extra)}")
    
    if missing:
        print(f"\n  First 10 missing:")
        for m in sorted(missing)[:10]:
            print(f"    {m}")
    
    return found, missing, extra


def create_unified_dir(videos, output_dir, use_copy=False):
    """Create unified directory with symlinks or copies."""
    os.makedirs(output_dir, exist_ok=True)
    
    created = 0
    skipped = 0
    
    for video_path in videos:
        basename = os.path.basename(video_path)
        dest = os.path.join(output_dir, basename)
        
        if os.path.exists(dest):
            skipped += 1
            continue
        
        if use_copy:
            shutil.copy2(video_path, dest)
        else:
            # Create relative symlink
            rel_path = os.path.relpath(video_path, output_dir)
            os.symlink(rel_path, dest)
        
        created += 1
    
    return created, skipped


def main():
    parser = argparse.ArgumentParser(description='Prepare BlEmoRe training data')
    parser.add_argument('--blemore_root', type=str, required=True,
                        help='Path to BlEmoRe root directory (containing part_XX folders)')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='Output directory for unified videos (default: <blemore_root>/train_videos)')
    parser.add_argument('--copy', action='store_true',
                        help='Copy files instead of creating symlinks')
    args = parser.parse_args()
    
    blemore_root = os.path.abspath(args.blemore_root)
    output_dir = args.output_dir or os.path.join(blemore_root, 'train_videos')
    metadata_path = os.path.join(blemore_root, 'train_metadata.csv')
    
    print(f"BlEmoRe root: {blemore_root}")
    print(f"Output dir:   {output_dir}")
    print(f"Mode:         {'copy' if args.copy else 'symlink'}")
    
    # Step 1: Find all videos
    print(f"\n{'='*50}")
    print("Step 1: Finding all videos in part_XX folders")
    print(f"{'='*50}")
    videos = find_all_videos(blemore_root)
    print(f"\nTotal videos found: {len(videos)}")
    
    # Step 2: Verify against metadata
    if os.path.exists(metadata_path):
        print(f"\n{'='*50}")
        print("Step 2: Verifying against train_metadata.csv")
        print(f"{'='*50}")
        found, missing, extra = verify_against_metadata(videos, metadata_path)
    else:
        print(f"\nWarning: {metadata_path} not found, skipping verification")
    
    # Step 3: Create unified directory
    print(f"\n{'='*50}")
    print(f"Step 3: Creating unified directory at {output_dir}")
    print(f"{'='*50}")
    created, skipped = create_unified_dir(videos, output_dir, use_copy=args.copy)
    print(f"  Created: {created}")
    print(f"  Skipped (already exist): {skipped}")
    
    # Final summary
    total = len(glob.glob(os.path.join(output_dir, '*.mov'))) + \
            len(glob.glob(os.path.join(output_dir, '*.mp4')))
    print(f"\n{'='*50}")
    print(f"Done! {total} videos in {output_dir}")
    print(f"{'='*50}")
    print(f"\nYou can now use this path for --data_path in run_blemore_finetuning.py:")
    print(f"  --data_path {output_dir}")


if __name__ == '__main__':
    main()