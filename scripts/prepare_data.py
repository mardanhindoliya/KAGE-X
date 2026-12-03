import sys
import os
import random
import shutil

# Add root directory to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from tqdm import tqdm
from vision.pipeline import VisionPipeline

def get_label_from_filename(filename):
    """
    Parses XD-Violence folder/file format:
    label_A -> Normal (0)
    label_B... -> Violent (1)
    """
    if "_label_A" in filename:
        return 0.0
    elif any(f"_label_{L}" in filename for L in ['B', 'C', 'D', 'E', 'F', 'G']):
        return 1.0
    return None

def process_and_balance_dataset(raw_dir, output_root, total_videos=200, test_size=50, frames_to_skip=15):
    """
    Batch processes videos and creates a balanced mix for train and test splits.
    """
    pipeline = VisionPipeline()
    extensions = ('.mp4', '.avi', '.mov', '.mkv')
    
    # 1. Collect all videos
    normal_vids = []
    violent_vids = []
    
    for root, _, files in os.walk(raw_dir):
        for file in files:
            if file.lower().endswith(extensions):
                full_path = os.path.join(root, file)
                label = get_label_from_filename(file)
                if label == 0.0:
                    normal_vids.append(full_path)
                elif label == 1.0:
                    violent_vids.append(full_path)
                    
    print(f"Found {len(normal_vids)} Normal videos and {len(violent_vids)} Violent videos.")
    
    # 2. Select balance
    half_total = total_videos // 2
    random.shuffle(normal_vids)
    random.shuffle(violent_vids)
    
    selected_normal = normal_vids[:half_total]
    selected_violent = violent_vids[:half_total]
    selected_vids = selected_normal + selected_violent
    
    random.shuffle(selected_vids)
    
    # 3. Determine splits
    test_vids = selected_vids[:test_size]
    train_vids = selected_vids[test_size:]
    
    print(f"--- Preparing Dataset ---")
    print(f"Total: {len(selected_vids)} (Test: {len(test_vids)}, Train: {len(train_vids)})")
    
    # 4. Helper to process
    def process_split(vids, split_name):
        split_dir = os.path.join(output_root, split_name)
        os.makedirs(split_dir, exist_ok=True)
        
        for video_path in tqdm(vids, desc=f"Processing {split_name.capitalize()}"):
            video_name = os.path.splitext(os.path.basename(video_path))[0]
            output_json_path = os.path.join(split_dir, f"{video_name}_tracking.json")
            
            if os.path.exists(output_json_path):
                continue
                
            try:
                pipeline.process_video(video_path, output_json_path, frames_to_skip=frames_to_skip)
            except Exception as e:
                print(f"Error processing {video_path}: {e}")
                
    process_split(train_vids, 'train')
    process_split(test_vids, 'val')

if __name__ == "__main__":
    RAW_DIR = "data/raw_videos"
    PROCESSED_ROOT = "data/xd_violence"
    
    TOTAL_VIDEOS = 200 # 100 Normal, 100 Violent
    TEST_SET_SIZE = 50 # 50 split for test, 150 for training
    
    process_and_balance_dataset(RAW_DIR, PROCESSED_ROOT, total_videos=TOTAL_VIDEOS, test_size=TEST_SET_SIZE, frames_to_skip=15)
    
    print("\n--- Processing Finished! ---")
    print(f"Ready for training in {PROCESSED_ROOT}")
