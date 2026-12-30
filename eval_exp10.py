import glob
import os
from collections import Counter
import cv2
import numpy as np
from ultralytics import YOLO

DST = "/home/eav-nanjin/hzh_ws/ultralytics_yolov8"
VAL_IMG_DIR = os.path.join(DST, "datasets/val/images")
VAL_LBL_DIR = os.path.join(DST, "datasets/val/labels")
SUITE_DIR = os.path.join(DST, "video_test_suite")
HOLDOUT_VID = "/home/eav-nanjin/hzh_ws/ultralytics_yolov8/video_test_suite/video_input_2026_07_20_02_21_33.mp4"
NAMES = ["person", "pole", "car", "wire"]

MODELS = [
    ("REF_train4_480x640", os.path.join(DST, "baselines/baseline_v8s_train4.pt"), (480, 640)),
    ("EXP9_best_480x640",  os.path.join(DST, "runs/detect/exp9_ref_ft_fpv1203/weights/best.pt"), (480, 640)),
    ("EXP10_best_480x640", os.path.join(DST, "runs/detect/exp10_ref_ft_uavpart_hn/weights/best.pt"), (480, 640)),
]

def iou_mat(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    xx1 = np.maximum(a[:, None, 0], b[None, :, 0])
    yy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    xx2 = np.minimum(a[:, None, 2], b[None, :, 2])
    yy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + ab[None, :] - inter, 1e-6)

imgs = sorted(glob.glob(os.path.join(VAL_IMG_DIR, "*")))
gts = []
for p in imgs:
    im = cv2.imread(p)
    h, w = im.shape[:2]
    stem = os.path.splitext(os.path.basename(p))[0]
    lp = os.path.join(VAL_LBL_DIR, stem + ".txt")
    cls_l, box_l, hf_l = [], [], []
    if os.path.exists(lp):
        with open(lp) as f:
            for line in f:
                ps = line.strip().split()
                if len(ps) == 5:
                    c, xc, yc, bw, bh = int(ps[0]), *map(float, ps[1:])
                    cls_l.append(c)
                    box_l.append([(xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h])
                    hf_l.append(bh)
    gts.append((p, stem, np.array(cls_l, np.int32), np.array(box_l, np.float32).reshape(-1, 4), np.array(hf_l, np.float32)))

def score_cls(sub_gts, sub_preds, cid, thr):
    tp = fp = fn = bg_fp = 0
    for (_, _, gc, gb, _), (pc, pcf, pb) in zip(sub_gts, sub_preds):
        gt_b = gb[gc == cid]
        pm = (pc == cid) & (pcf >= thr)
        pr_b, pr_c = pb[pm], pcf[pm]
        if len(gc) == 0:
            bg_fp += len(pr_b)
        if len(pr_b) == 0:
            fn += len(gt_b)
            continue
        if len(gt_b) == 0:
            fp += len(pr_b)
            continue
        order = np.argsort(-pr_c)
        pr_b = pr_b[order]
        ious = iou_mat(pr_b, gt_b)
        matched = set()
        for pi in range(len(pr_b)):
            bg = int(np.argmax(ious[pi]))
            if ious[pi, bg] >= 0.50 and bg not in matched:
                matched.add(bg)
                tp += 1
            else:
                fp += 1
        fn += len(gt_b) - len(matched)
    P = tp / max(1, tp + fp)
    R = tp / max(1, tp + fn)
    return tp, fp, fn, bg_fp, P, R

def pole_bins(sub_gts, sub_preds):
    bins = [("very_near>=0.70", 0.70, 9.0), ("near_0.45-0.70", 0.45, 0.70), ("mid_0.20-0.45", 0.20, 0.45), ("far<0.20", 0.0, 0.20)]
    out = {}
    for bname, lo, hi in bins:
        confs = []
        tot = 0
        for (_, _, gc, gb, gh), (pc, pcf, pb) in zip(sub_gts, sub_preds):
            m = (gc == 1) & (gh >= lo) & (gh < hi)
            gt_b = gb[m]
            if len(gt_b) == 0:
                continue
            tot += len(gt_b)
            pm = (pc == 1)
            pr_b, pr_c = pb[pm], pcf[pm]
            if len(pr_b) == 0:
                confs.extend([0.0] * len(gt_b))
                continue
            ious = iou_mat(gt_b, pr_b)
            for gi in range(len(gt_b)):
                hits = pr_c[ious[gi] >= 0.50]
                confs.append(float(hits.max()) if len(hits) else 0.0)
        arr = np.array(confs)
        out[bname] = (
            tot,
            float((arr >= 0.45).mean()),
            float((arr >= 0.55).mean()),
            float((arr >= 0.60).mean()),
            float(np.median(arr)),
            float(np.percentile(arr, 25)),
        )
    return out

paths = [g[0] for g in gts]
all_preds = {}
loaded = {}
for tag, mp, imgsz in MODELS:
    m = YOLO(mp)
    loaded[(mp, imgsz)] = m
    preds = []
    for i in range(0, len(paths), 64):
        ch = paths[i:i + 64]
        for r in m.predict(ch, imgsz=imgsz, conf=0.20, iou=0.50, device="1", batch=len(ch), verbose=False):
            b = r.boxes
            preds.append(
                (b.cls.cpu().numpy().astype(np.int32), b.conf.cpu().numpy().astype(np.float32), b.xyxy.cpu().numpy().astype(np.float32))
                if len(b) else
                (np.zeros(0, np.int32), np.zeros(0, np.float32), np.zeros((0, 4), np.float32))
            )
    all_preds[tag] = preds

splits = [
    ("PART 1A: ALL VAL (1080 imgs)", [i for i in range(len(gts))]),
    ("PART 1B: OLD INDEPENDENT VAL (1058 imgs)", [i for i, g in enumerate(gts) if not g[1].startswith("fpv_20261203_")]),
    ("PART 1C: NEW 8.0 FPV VAL (22 imgs)", [i for i, g in enumerate(gts) if g[1].startswith("fpv_20261203_")]),
]

checks = [(0, 0.58), (0, 0.64), (1, 0.55), (1, 0.60), (2, 0.50), (3, 0.50), (3, 0.65)]
for title, idxs in splits:
    sub_gts = [gts[i] for i in idxs]
    print(f"\n=== {title} (n={len(sub_gts)}, nms=0.50) ===", flush=True)
    for tag, _, _ in MODELS:
        sub_preds = [all_preds[tag][i] for i in idxs]
        print(f"--- {tag} ---", flush=True)
        for cid, thr in checks:
            tp, fp, fn, bg_fp, P, R = score_cls(sub_gts, sub_preds, cid, thr)
            print(f"  {NAMES[cid]:6s} @{thr:.2f}: P={P*100:5.1f}% R={R*100:5.1f}% (TP={tp:4d} FP={fp:3d} FN={fn:4d} bgFP={bg_fp:2d})")
        if len(sub_gts) > 50:
            for bname, (tot, r45, r55, r60, med, p25) in pole_bins(sub_gts, sub_preds).items():
                print(f"  POLE {bname:15s} (n={tot:3d}): R@0.45={r45*100:5.1f}% R@0.55={r55*100:5.1f}% R@0.60={r60*100:5.1f}% med={med:.3f} p25={p25:.3f}")

print("\n=== PART 2: 10-VIDEO REAL-WORLD SUITE (FULL 1800f for 8.0 FPV, 10Hz for others) ===", flush=True)
THRS = [0.58, 0.55, 0.50, 0.65]
for vp in sorted(glob.glob(os.path.join(SUITE_DIR, "*.mp4"))):
    vname = os.path.basename(vp)
    cap = cv2.VideoCapture(vp)
    stride = 1 if "10hz" in vname else 3
    frames = []
    idx = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if idx % stride == 0:
            frames.append(fr)
        idx += 1
    cap.release()
    print(f"\n--- VIDEO: {vname} ({len(frames)}f) ---", flush=True)
    for tag, mp, imgsz in MODELS:
        m = loaded[(mp, imgsz)]
        cnt = Counter()
        pp, npp, vnpp, nconfs = [], [], [], []
        for i in range(0, len(frames), 32):
            ch = frames[i:i + 32]
            for r in m.predict(ch, imgsz=imgsz, conf=0.25, iou=0.50, device="1", batch=len(ch), verbose=False):
                b = r.boxes
                hi = float(r.orig_shape[0])
                p = np_ = vnp = False
                if len(b):
                    xy = b.xyxy.cpu().numpy()
                    hf = (xy[:, 3] - xy[:, 1]) / max(1.0, hi)
                    for c, cf, hfv in zip(b.cls.cpu().numpy().astype(int), b.conf.cpu().numpy(), hf):
                        if cf >= THRS[c]:
                            cnt[c] += 1
                            if c == 1:
                                p = True
                                if hfv >= 0.35:
                                    np_ = True
                                    nconfs.append(float(cf))
                                if hfv >= 0.60:
                                    vnp = True
                pp.append(p); npp.append(np_); vnpp.append(vnp)
        pf = sum(1 for a, b in zip(pp, pp[1:]) if a != b)
        nf = sum(1 for a, b in zip(npp, npp[1:]) if a != b)
        ms = cur = 0
        for x in npp:
            cur = cur + 1 if x else 0
            ms = max(ms, cur)
        medc = np.median(nconfs) if nconfs else 0.0
        print(
            f"  {tag:20s} | P={cnt[0]:4d} Pole={cnt[1]:4d} (f={sum(pp):4d}, flk={pf:3d}) "
            f"| Near(>=.35)={sum(npp):3d}f (vNear>=.60={sum(vnpp):2d}f, flk={nf:2d}, maxStk={ms:3d}, medC={medc:.2f}) "
            f"| Car={cnt[2]:4d} Wire={cnt[3]:3d}",
            flush=True,
        )

print("\n=== PART 3: UNSEEN UAV-PART HOLDOUT (video_input_2026_07_20_02_21_33.mp4, stride=1) ===", flush=True)
cap = cv2.VideoCapture(HOLDOUT_VID)
frames = []
while True:
    ok, fr = cap.read()
    if not ok:
        break
    frames.append(fr)
cap.release()
print(f"Holdout video frames: {len(frames)}f", flush=True)
for tag, mp, imgsz in MODELS:
    m = loaded[(mp, imgsz)]
    p45 = p58 = p64 = pole = car = wire = 0
    max_p_conf = 0.0
    for i in range(0, len(frames), 32):
        ch = frames[i:i + 32]
        for r in m.predict(ch, imgsz=imgsz, conf=0.25, iou=0.50, device="1", batch=len(ch), verbose=False):
            b = r.boxes
            if not len(b):
                continue
            for c, cf in zip(b.cls.cpu().numpy().astype(int), b.conf.cpu().numpy()):
                if c == 0:
                    max_p_conf = max(max_p_conf, float(cf))
                    if cf >= 0.45: p45 += 1
                    if cf >= 0.58: p58 += 1
                    if cf >= 0.64: p64 += 1
                elif c == 1 and cf >= 0.55:
                    pole += 1
                elif c == 2 and cf >= 0.50:
                    car += 1
                elif c == 3 and cf >= 0.65:
                    wire += 1
    print(f"  {tag:20s} | P@45={p45:3d} P@58={p58:3d} P@64={p64:3d} maxP={max_p_conf:.3f} | Pole={pole:3d} Car={car:4d} Wire={wire:3d}", flush=True)
