import os
import shutil

def move_jpg_files(src_folder, dest_folder):
    # 确保目标文件夹存在，如果不存在则创建
    os.makedirs(dest_folder, exist_ok=True)
    
    # 遍历源文件夹中的所有文件
    for filename in os.listdir(src_folder):
        # 检查文件扩展名是否为 .jpg
        if filename.lower().endswith('.jpg'):
            src_path = os.path.join(src_folder, filename)
            dest_path = os.path.join(dest_folder, filename)
            
            # 移动文件到目标文件夹
            shutil.move(src_path, dest_path)
            print(f"文件 {filename} 已移动到 {dest_folder}")

# 使用示例
src_folder = "/home/zsy/ultralytics_yolov8/datasets-noclass/cropped_images"  # 源文件夹路径
dest_folder = "/home/zsy/ultralytics_yolov8/datasets-noclass/cropped_images/images"  # 目标文件夹路径

move_jpg_files(src_folder, dest_folder)

