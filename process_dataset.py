"""
Massive Batch Video Processor (6-Hour Budget Edition)
=====================================================
Processes raw `.mp4` video files to extract enhanced graph features.
Limits processing to ~300 videos to fit within a 6-hour compute budget.
Automatically performs an 80/20 train/validation split.

Features extracted:
- YOLOv8 Pose (Bounding Boxes & Keypoints)
- ByteTrack (ID persistency)
- Classical CV: SIFT Stabilization
- Classical CV: Pyramidal LK Optical Flow
"""

import os
import glob
import random
import time
import argparse
import traceback
from vision.pipeline import VisionPipeline

def main():
    parser = argparse.ArgumentParser(description="Batch Process Raw Videos for Trishul")
    parser.add_argument("--max-videos", type=int, default=300, 
                        help="Maximum number of videos to process (default 300)")
    args = parser.parse_args()

    RAW_DIR = r"d:\CV project\Trishul\data\raw_videos"
    OUT_TRAIN_DIR = r"d:\CV project\Trishul\data\xd_violence\train"
    OUT_VAL_DIR = r"d:\CV project\Trishul\data\xd_violence\val"
    
    # 6-Hour restriction / user-defined limit
    MAX_VIDEOS = args.max_videos
    TRAIN_RATIO = 0.8
    FRAMES_TO_SKIP = 3  # Increased skip for faster 'Closer Sprint' extraction

    os.makedirs(OUT_TRAIN_DIR, exist_ok=True)
    os.makedirs(OUT_VAL_DIR, exist_ok=True)

    print(f"Scanning for raw videos in {RAW_DIR}...")
    all_videos = glob.glob(os.path.join(RAW_DIR, "**", "*.mp4"), recursive=True)
    
    if not all_videos:
        print("❌ Error: No .mp4 videos found in the raw_videos directory.")
        return

    print(f"Found {len(all_videos)} raw videos.")
    
    # Randomly sample to fit the 6-hour budget
    if len(all_videos) > MAX_VIDEOS:
        print(f"⚠️ Truncating to {MAX_VIDEOS} randomly selected videos to fit the 6-hour compute limit.")
        random.seed(42) # Fixed seed for reproducibility
        selected_videos = random.sample(all_videos, MAX_VIDEOS)
    else:
        selected_videos = all_videos

    # Perform 80/20 Split
    num_train = int(len(selected_videos) * TRAIN_RATIO)
    train_videos = selected_videos[:num_train]
    val_videos = selected_videos[num_train:]

    print(f"Dataset Split:")
    print(f"  Train: {len(train_videos)} videos")
    print(f"  Val:   {len(val_videos)} videos\n")

    # Initialize the heavy vision pipeline
    print("Initializing YOLOv8-Pose and ByteTrack Pipeline...")
    pipeline = VisionPipeline(model_size='yolov8n-pose.pt')

    overall_start_time = time.time()
    successful = 0
    failed = 0

    # Process Training Set
    for i, video_path in enumerate(train_videos):
        print(f"\n[TRAIN {i+1}/{len(train_videos)}] Starting: {os.path.basename(video_path)}")
        base_name = os.path.splitext(os.path.basename(video_path))[0]
        out_json = os.path.join(OUT_TRAIN_DIR, f"{base_name}_tracking.json")
        
        # Skip if already perfectly processed to save time on resumes
        if os.path.exists(out_json):
            print(f"  ⏭️ Already exists, skipping: {out_json}")
            successful += 1
            continue

        try:
            pipeline.process_video(video_path, out_json, frames_to_skip=FRAMES_TO_SKIP)
            successful += 1
        except Exception as e:
            print(f"  ❌ FAILED processing video: {e}")
            traceback.print_exc()
            failed += 1

    # Process Validation Set
    for i, video_path in enumerate(val_videos):
        print(f"\n[VAL {i+1}/{len(val_videos)}] Starting: {os.path.basename(video_path)}")
        base_name = os.path.splitext(os.path.basename(video_path))[0]
        out_json = os.path.join(OUT_VAL_DIR, f"{base_name}_tracking.json")
        
        if os.path.exists(out_json):
            print(f"  ⏭️ Already exists, skipping: {out_json}")
            successful += 1
            continue

        try:
            pipeline.process_video(video_path, out_json, frames_to_skip=FRAMES_TO_SKIP)
            successful += 1
        except Exception as e:
            print(f"  ❌ FAILED processing video: {e}")
            traceback.print_exc()
            failed += 1

    overall_time = (time.time() - overall_start_time) / 60
    print("\n==================================================")
    print(f"🎉 BATCH PROCESSING COMPLETE in {overall_time:.2f} minutes")
    print(f"  Successfully processed : {successful}")
    print(f"  Failed / Corrupted     : {failed}")
    print("==================================================")
    print("You can now run `python train_enhanced.py` to train on this massive dataset!")


if __name__ == "__main__":
    main()
