from ultralytics import YOLO


def main():
    model = YOLO("baselines/baseline_v8s_train4.pt")
    model.train(
        data="ultralytics/cfg/datasets/data_exp10.yaml",
        project="/home/eav-nanjin/hzh_ws/ultralytics_yolov8/runs/detect",
        name="exp10_ref_ft_uavpart_hn",
        exist_ok=False,
        epochs=40,
        patience=25,
        close_mosaic=15,
        save_period=50,
        batch=64,
        imgsz=640,
        device="0,1",
        workers=8,
        amp=True,
        seed=42,
        deterministic=True,
        optimizer="SGD",
        cos_lr=True,
        lr0=0.0015,
        lrf=0.05,
        warmup_epochs=2.0,
        warmup_momentum=0.8,
        warmup_bias_lr=0.1,
        momentum=0.937,
        weight_decay=0.0005,
        box=6.0,
        cls=1.6,
        dfl=1.5,
        tal_topk=16,
        fp_neg_weight=1.1,
        fp_hard_weight=1.2,
        fp_hard_gamma=2.0,
        fp_person_bg_mult=1.4,
        mosaic=0.35,
        mixup=0.0,
        copy_paste=0.0,
        scale=0.8,
        degrees=10.0,
        translate=0.15,
        fliplr=0.5,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        erasing=0.4,
    )


if __name__ == "__main__":
    main()
