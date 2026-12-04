import json
import os
from tqdm import tqdm


def convert_label(json_dir, save_dir, classes):
    json_paths = os.listdir(json_dir)
    classes = classes.split(',')

    for json_path in tqdm(json_paths):
        path = os.path.join(json_dir, json_path)
        with open(path, 'r') as load_f:
            json_dict = json.load(load_f)
        h, w = json_dict['imageHeight'], json_dict['imageWidth']

        # save txt path
        txt_path = os.path.join(save_dir, json_path.replace('json', 'txt'))
        with open(txt_path, 'w') as txt_file:
            for shape_dict in json_dict['shapes']:
                label = shape_dict['label']
                label_index = classes.index(label)
                points = shape_dict['points']

                if shape_dict['shape_type'] == 'rectangle':  # Ensure it's a rectangle
                    # Extract coordinates (4 corner points)
                    x1, y1 = points[0]
                    x2, y2 = points[1]
                    x3, y3 = points[2]
                    x4, y4 = points[3]

                    # Calculate center, width, height
                    x_min = min(x1, x2, x3, x4)
                    x_max = max(x1, x2, x3, x4)
                    y_min = min(y1, y2, y3, y4)
                    y_max = max(y1, y2, y3, y4)

                    x_center = (x_min + x_max) / 2
                    y_center = (y_min + y_max) / 2
                    width = x_max - x_min
                    height = y_max - y_min

                    # Normalize coordinates
                    x_center /= w
                    y_center /= h
                    width /= w
                    height /= h

                    # Write to txt in YOLO format
                    label_str = f"{label_index} {x_center} {y_center} {width} {height}\n"
                    txt_file.writelines(label_str)


if __name__ == "__main__":
    json_dir = '/home/zsy/ultralytics_yolov8/datasets-noclass/cropped_json'
    save_dir = '/home/zsy/ultralytics_yolov8/datasets-noclass/cropped_txt'
    classes = 'people,pole,car'

    convert_label(json_dir, save_dir, classes)

