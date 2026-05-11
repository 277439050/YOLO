import os
import cv2
import numpy as np
from pathlib import Path

DATASET_DIR = r"c:\Users\Lenovo\Desktop\leather\test"
TARGET_COUNT = 150

def augment(img):
    """执行 HSV 颜色增强和几何增强"""
    h, w = img.shape[:2]
    
    # 1. HSV 增强
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 0] += np.random.uniform(-0.015, 0.015) * 180
    hsv[:, :, 1] *= np.random.uniform(0.3, 1.7)
    hsv[:, :, 2] *= np.random.uniform(0.6, 1.4)
    hsv = np.clip(hsv, [0, 0, 0], [180, 255, 255]).astype(np.uint8)
    img = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    
    # 2. 几何增强 (缩放+平移+翻转)
    scale = np.random.uniform(0.5, 1.5)
    tx = np.random.uniform(-0.1, 0.1) * w
    ty = np.random.uniform(-0.1, 0.1) * h
    
    M = cv2.getRotationMatrix2D((w // 2, h // 2), 0, scale)
    M[0, 2] += tx
    M[1, 2] += ty
    
    img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    
    if np.random.random() < 0.5:
        img = cv2.flip(img, 1)
        
    return img

def process_folder(folder_path):
    folder = Path(folder_path)
    prefix = folder.name.split('_')[0]
    
    try:
        start_num = int(prefix) * 1000 + 1
    except ValueError:
        print(f"Warning: Folder '{folder.name}' invalid prefix. Skipping.")
        return

    # 获取并排序现有 PNG 文件
    existing_files = sorted([f for f in folder.iterdir() if f.suffix.lower() == '.png'])
    existing_count = len(existing_files)
    
    # 1. 标准化重命名 (0001.png ...)
    for i, old_path in enumerate(existing_files):
        new_name = f"{start_num + i:04d}.png"
        new_path = folder / new_name
        if old_path.name != new_name:
            old_path.rename(new_path)
            
    # 重新加载已标准化的文件列表以确保顺序正确
    final_files = sorted([f for f in folder.iterdir() if f.suffix.lower() == '.png'])
    current_count = len(final_files)
    
    needed = TARGET_COUNT - current_count
    if needed <= 0:
        print(f"  Enough images ({current_count}). Skipping.")
        return
    
    print(f"  Existing: {current_count}, Generating: {needed}")
    
    # 2. 加载所有图片到内存
    images = []
    for i in range(current_count):
        img_path = folder / f"{start_num + i:04d}.png"
        img = cv2.imread(str(img_path))
        if img is not None:
            images.append(img)
            
    if not images:
        print("  Error: No valid images loaded.")
        return

    # 3. 生成增强图片
    for i in range(needed):
        src = images[i % len(images)]
        try:
            aug_img = augment(src)
            new_idx = current_count + i
            new_name = f"{start_num + new_idx:04d}.png"
            cv2.imwrite(str(folder / new_name), aug_img)
            print(f"  Created: {new_name}")
        except Exception as e:
            print(f"  Error: {e}")

if __name__ == "__main__":
    if not os.path.exists(DATASET_DIR):
        print(f"Error: Directory {DATASET_DIR} does not exist!")
    else:
        for folder in sorted(Path(DATASET_DIR).iterdir()):
            if folder.is_dir():
                print(f"Processing: {folder.name}")
                process_folder(folder)
        print("Done!")