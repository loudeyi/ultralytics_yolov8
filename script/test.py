import os

def rename_dataset_files(image_folder, file_prefix="00000000"):
    # 获取所有 .jpg 文件
    jpg_files = sorted([f for f in os.listdir(image_folder) if f.endswith('.jpg')])

    # 逐个重命名
    for idx, jpg in enumerate(jpg_files):
        new_name = f"{int(file_prefix):08d}{idx+1:04d}"  # 确保统一编号格式

        # 原文件路径
        old_jpg_path = os.path.join(image_folder, jpg)
        # 新文件路径
        new_jpg_path = os.path.join(image_folder, f"{new_name}.jpg")

        # 重命名
        os.rename(old_jpg_path, new_jpg_path)
        print(f"重命名 {jpg} -> {new_name}.jpg")

if __name__ == "__main__":
    image_folder = "/home/zsy/output_images1"
    rename_dataset_files(image_folder)

