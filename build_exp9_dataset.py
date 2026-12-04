import glob
import os
import random
import shutil
import cv2
import numpy as np

DST = "/home/eav-nanjin/hzh_ws/ultralytics_yolov8"
SRC_IMG = os.path.join(DST, "datasets/train/images")
SRC_LBL = os.path.join(DST, "datasets/train/labels")
OUT_IMG = os.path.join(DST, "datasets_exp9/train/images")
OUT_LBL = os.path.join(DST, "datasets_exp9/train/labels")

for d in (OUT_IMG, OUT_LBL):
    if os.path.exists(d):
        shutil.rmtree(d)
    os.makedirs(d, exist_ok=True)

rng = random.Random(42)
np_rng = np.random.default_rng(42)

# 1. Symlink all base train images & labels + 2x oversample existing h>=0.70 very-near poles
#    + 2x extra symlinks (3x total) for new fpv_20261203_* 1600x992 images
all_imgs = sorted(glob.glob(os.path.join(SRC_IMG, '*')))
oversamp_cnt = 0
fpv1203_cnt = 0
crop_cands = []

for img_p in all_imgs:
    bn = os.path.basename(img_p)
    stem = os.path.splitext(bn)[0]
    ext = os.path.splitext(bn)[1]
    lbl_p = os.path.join(SRC_LBL, stem + ".txt")
    os.symlink(img_p, os.path.join(OUT_IMG, bn))
    if os.path.exists(lbl_p):
        os.symlink(lbl_p, os.path.join(OUT_LBL, stem + ".txt"))

    if stem.startswith("fpv_20261203_"):
        for rep in (1, 2):
            os.symlink(img_p, os.path.join(OUT_IMG, f"oversamp_fpv1203_{rep}_{stem}{ext}"))
            if os.path.exists(lbl_p):
                os.symlink(lbl_p, os.path.join(OUT_LBL, f"oversamp_fpv1203_{rep}_{stem}.txt"))
        fpv1203_cnt += 1

    if not os.path.exists(lbl_p):
        continue
    boxes = []
    with open(lbl_p) as f:
        for line in f:
            ps = line.strip().split()
            if len(ps) == 5:
                boxes.append((int(ps[0]), *map(float, ps[1:])))

    if any(c == 1 and bh >= 0.70 for c, _, _, _, bh in boxes):
        for rep in (1, 2):
            os.symlink(img_p, os.path.join(OUT_IMG, f"oversamp_nearpole_{rep}_{stem}{ext}"))
            os.symlink(lbl_p, os.path.join(OUT_LBL, f"oversamp_nearpole_{rep}_{stem}.txt"))
        oversamp_cnt += 1

    mid_poles = [idx for idx, (c, xc, yc, bw, bh) in enumerate(boxes) if c == 1 and 0.18 <= bh <= 0.70]
    if mid_poles:
        crop_cands.append((img_p, stem, boxes, mid_poles))

print(
    f"Base symlinks={len(all_imgs)}, oversamp_very_near_imgs={oversamp_cnt} (+{oversamp_cnt*2}), "
    f"oversamp_fpv1203_imgs={fpv1203_cnt} (+{fpv1203_cnt*2}, total 3x={fpv1203_cnt*3}), "
    f"crop_candidates={len(crop_cands)}",
    flush=True,
)

FPV_ASPECT = 1600.0 / 992.0  # ~1.6129

def clip_boxes(boxes, crop_x1, crop_y1, crop_x2, crop_y2, W, H):
    cw = crop_x2 - crop_x1
    ch = crop_y2 - crop_y1
    kept = []
    for c, xc, yc, bw, bh in boxes:
        bx1 = (xc - bw / 2.0) * W
        by1 = (yc - bh / 2.0) * H
        bx2 = (xc + bw / 2.0) * W
        by2 = (yc + bh / 2.0) * H
        orig_w = max(1e-6, bx2 - bx1)
        orig_area = max(1e-6, orig_w * (by2 - by1))

        nx1 = max(bx1, float(crop_x1))
        ny1 = max(by1, float(crop_y1))
        nx2 = min(bx2, float(crop_x2))
        ny2 = min(by2, float(crop_y2))
        iw = nx2 - nx1
        ih = ny2 - ny1
        if iw <= 1.0 or ih <= 1.0:
            continue
        ncw = iw / cw
        nch = ih / ch
        if ncw < 0.012 or nch < 0.012:
            continue

        area_ratio = (iw * ih) / orig_area
        w_ratio = iw / orig_w
        touches_v_edge = (ny1 <= crop_y1 + 2.0) or (ny2 >= crop_y2 - 2.0)
        if area_ratio >= 0.30 or (c in (1, 3) and touches_v_edge and w_ratio >= 0.40 and nch >= 0.20):
            nxc = ((nx1 + nx2) * 0.5 - crop_x1) / cw
            nyc = ((ny1 + ny2) * 0.5 - crop_y1) / ch
            kept.append((c, min(max(nxc, 0.0), 1.0), min(max(nyc, 0.0), 1.0), min(ncw, 1.0), min(nch, 1.0)))
    return kept

def maybe_augment(im):
    if rng.random() < 0.30:
        if rng.random() < 0.65:
            k = rng.choice([3, 5, 7])
            kernel = np.zeros((k, k), dtype=np.float32)
            if rng.random() < 0.5:
                kernel[k // 2, :] = 1.0 / k
            else:
                kernel[:, k // 2] = 1.0 / k
            im = cv2.filter2D(im, -1, kernel)
        else:
            alpha = rng.uniform(0.85, 1.15)
            beta = rng.uniform(-12.0, 12.0)
            im = np.clip(im.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    return im

def make_crops(mode, target_count):
    pool = crop_cands[:]
    rng.shuffle(pool)
    made = 0
    attempt = 0
    while made < target_count and attempt < target_count * 6:
        img_p, stem, boxes, mid_poles = pool[attempt % len(pool)]
        attempt += 1
        im = cv2.imread(img_p)
        if im is None:
            continue
        H, W = im.shape[:2]
        p_idx = rng.choice(mid_poles)
        c, xc, yc, bw, bh = boxes[p_idx]
        px_cx = xc * W
        px_y1 = (yc - bh / 2.0) * H
        px_y2 = (yc + bh / 2.0) * H
        px_h = px_y2 - px_y1
        if px_h < 90:
            continue

        if mode == "near":
            desired_ratio = rng.uniform(0.62, 0.95)
            ch = int(round(px_h / desired_ratio))
        else:
            trunc_frac = rng.uniform(0.45, 0.85)
            ch = int(round(px_h * trunc_frac))
        cw = int(round(ch * FPV_ASPECT))
        if ch < 96 or cw < 128 or ch >= H or cw >= W:
            if ch < 96 or ch >= H:
                continue
            cw = min(W - 1, max(128, cw))

        rel_x = rng.uniform(0.15, 0.85)
        x1 = int(round(px_cx - rel_x * cw))
        x1 = max(0, min(W - cw, x1))
        x2 = x1 + cw

        if mode == "near":
            pad_top = max(0, ch - int(round(px_h)))
            off = int(round(pad_top * rng.uniform(0.05, 0.95)))
            y1 = int(round(px_y1 - off))
            y1 = max(0, min(H - ch, y1))
        else:
            kind = rng.choice(["both", "top", "bottom"])
            if kind == "both":
                margin = max(1, int(round(px_h - ch)))
                y1 = int(round(px_y1 + rng.randint(0, margin)))
            elif kind == "top":
                y1 = int(round(px_y1 + rng.uniform(0.10, 0.35) * px_h))
            else:
                y2_t = int(round(px_y2 - rng.uniform(0.10, 0.35) * px_h))
                y1 = y2_t - ch
            y1 = max(0, min(H - ch, y1))
        y2 = y1 + ch

        kept = clip_boxes(boxes, x1, y1, x2, y2, W, H)
        if not any(kc == 1 and kh >= (0.60 if mode == "near" else 0.80) for kc, _, _, _, kh in kept):
            continue

        crop = maybe_augment(im[y1:y2, x1:x2])
        tag = f"crop_{mode}_{made:04d}_{stem}"
        cv2.imwrite(os.path.join(OUT_IMG, tag + ".jpg"), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        with open(os.path.join(OUT_LBL, tag + ".txt"), "w") as f:
            for kc, kxc, kyc, kw, kh in kept:
                f.write(f"{kc} {kxc:.6f} {kyc:.6f} {kw:.6f} {kh:.6f}\n")
        made += 1
    print(f"Generated mode={mode}: {made}/{target_count} crops (attempts={attempt})", flush=True)

make_crops("near", 700)
make_crops("trunc", 500)

lbls = glob.glob(os.path.join(OUT_LBL, "*.txt"))
cls_cnt = [0, 0, 0, 0]
bins = [0, 0, 0, 0]
bg = 0
for f in lbls:
    lines = [l.strip().split() for l in open(f) if l.strip()]
    if not lines:
        bg += 1; continue
    for ps in lines:
        c = int(ps[0]); bh = float(ps[4])
        if 0 <= c < 4: cls_cnt[c] += 1
        if c == 1:
            if bh < 0.20: bins[0] += 1
            elif bh < 0.45: bins[1] += 1
            elif bh < 0.70: bins[2] += 1
            else: bins[3] += 1
print(f"FINAL datasets_exp9/train: imgs={len(glob.glob(os.path.join(OUT_IMG, '*')))} lbls={len(lbls)} bg={bg} cls={cls_cnt} pole_bins(<.2/.2-.45/.45-.7/>=.7)={bins}", flush=True)
