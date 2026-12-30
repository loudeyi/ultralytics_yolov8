import glob
import json
import os
import random
import shutil
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from rknn.api import RKNN

DST = Path("/home/eav-nanjin/hzh_ws/ultralytics_yolov8")
WEIGHTS_DIR = DST / "runs/detect/exp10_ref_ft_uavpart_hn/weights"
EXP10_ONNX = WEIGHTS_DIR / "exp10_480x640.onnx"
EXP10_RKNN = WEIGHTS_DIR / "exp10_uva_yolov8s_480x640_int8.rknn"
CALIB_DIR = WEIGHTS_DIR / "calib_480x640_300"

DST_H, DST_W = 480, 640
THRS = {0: 0.58, 1: 0.55, 2: 0.50, 3: 0.65}
NAMES = ["person", "pole", "car", "wire"]


def letterbox_cpp(rgb, dst_h=DST_H, dst_w=DST_W):
    h, w = rgb.shape[:2]
    scale = min(dst_w / w, dst_h / h)
    nw, nh = int(w * scale), int(h * scale)
    nw -= nw % 4
    nh -= nh % 2
    res = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top = (dst_h - nh) // 2
    top -= top % 2
    left = (dst_w - nw) // 2
    left -= left % 2
    can = np.full((dst_h, dst_w, 3), 114, dtype=np.uint8)
    can[top : top + nh, left : left + nw] = res
    return can, scale, left, top


def build_calib_300():
    if CALIB_DIR.exists():
        shutil.rmtree(CALIB_DIR)
    CALIB_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)
    frames_rgb = []

    def load_paths(ps, tag, limit):
        out = []
        for p in ps[:limit]:
            im = cv2.imread(p)
            if im is not None:
                out.append((tag, cv2.cvtColor(im, cv2.COLOR_BGR2RGB)))
        return out

    # 1. 40 real 8.0 FPV 1600x992 video frames (near-pole + general)
    cap0 = cv2.VideoCapture(str(DST / "video_test_suite/fpv80_0824_part00_1600x992_10hz.mp4"))
    idx = 0
    near_pool, gen_pool = [], []
    while True:
        ok, fr = cap0.read()
        if not ok:
            break
        if 1050 <= idx <= 1550 and idx % 22 == 0:
            near_pool.append(("fpv80_p0_near", cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)))
        elif idx % 120 == 0:
            gen_pool.append(("fpv80_p0_gen", cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)))
        idx += 1
    cap0.release()
    cap2 = cv2.VideoCapture(str(DST / "video_test_suite/fpv80_0824_part02_1600x992_10hz.mp4"))
    idx = 0
    p2_pool = []
    while True:
        ok, fr = cap2.read()
        if not ok:
            break
        if idx % 120 == 0:
            p2_pool.append(("fpv80_p2", cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)))
        idx += 1
    cap2.release()
    rng.shuffle(near_pool); rng.shuffle(gen_pool); rng.shuffle(p2_pool)
    frames_rgb.extend((near_pool[:20] + gen_pool[:10] + p2_pool[:10])[:40])

    # 2. 40 NEW fpv_20261203_* 1600x992 training images (20 pos + 20 bg)
    new_tr_imgs = sorted(glob.glob(str(DST / "datasets/train/images/fpv_20261203_*.png")))
    new_pos, new_bg = [], []
    for ip in new_tr_imgs:
        stem = os.path.splitext(os.path.basename(ip))[0]
        lp = DST / "datasets/train/labels" / f"{stem}.txt"
        lines = [l.strip() for l in open(lp) if l.strip()] if lp.exists() else []
        (new_pos if lines else new_bg).append(ip)
    rng.shuffle(new_pos); rng.shuffle(new_bg)
    frames_rgb.extend(load_paths(new_pos, "fpv1203_pos", 20))
    frames_rgb.extend(load_paths(new_bg, "fpv1203_bg", 20))

    # 3. 21 clean UAV-part HN frames (7 orig + 7 rot90 + 7 fpvcrop) from datasets_exp10/train
    hn_orig = sorted(glob.glob(str(DST / "datasets_exp10/train/images/hn_uavpart_orig_*.jpg")))
    hn_rot = sorted(glob.glob(str(DST / "datasets_exp10/train/images/hn_uavpart_rot90_*.jpg")))
    hn_fpv = sorted(glob.glob(str(DST / "datasets_exp10/train/images/hn_uavpart_fpvcrop_*.jpg")))
    rng.shuffle(hn_orig); rng.shuffle(hn_rot); rng.shuffle(hn_fpv)
    frames_rgb.extend(load_paths(hn_orig, "hn_orig", 7))
    frames_rgb.extend(load_paths(hn_rot, "hn_rot90", 7))
    frames_rgb.extend(load_paths(hn_fpv, "hn_fpvcrop", 7))

    # 4. Sample from datasets_exp10/train (near-pole, general objs, night, backgrounds)
    train_imgs = sorted(glob.glob(str(DST / "datasets_exp10/train/images/*")))
    lbl_dir = DST / "datasets_exp10/train/labels"
    near_pole_imgs, obj_imgs, night_imgs, bg_imgs = [], [], [], []
    for ip in train_imgs:
        bn = os.path.basename(ip)
        if bn.startswith("oversamp_") or bn.startswith("hn_uavpart_"):
            continue
        stem = os.path.splitext(bn)[0]
        lp = lbl_dir / f"{stem}.txt"
        lines = [l.strip().split() for l in open(lp)] if lp.exists() else []
        lines = [ps for ps in lines if len(ps) == 5]
        if "night" in bn.lower() or "0716n" in bn.lower():
            night_imgs.append(ip)
        elif not lines:
            bg_imgs.append(ip)
        elif any(int(ps[0]) == 1 and float(ps[4]) >= 0.45 for ps in lines):
            near_pole_imgs.append(ip)
        else:
            obj_imgs.append(ip)
    rng.shuffle(near_pole_imgs); rng.shuffle(obj_imgs); rng.shuffle(night_imgs); rng.shuffle(bg_imgs)
    frames_rgb.extend(load_paths(near_pole_imgs, "near_pole_tr", 60))
    frames_rgb.extend(load_paths(obj_imgs, "obj_tr", 40))
    frames_rgb.extend(load_paths(night_imgs, "night_tr", 50))

    # 5. Hard-negatives (1226 night video + bg_tr) to fill to 300
    neg_pick = []
    cap1226 = cv2.VideoCapture(str(DST / "video_test_suite/video_input_2025_12_26_10_08_13.mp4"))
    idx = 0
    while len(neg_pick) < 25:
        ok, fr = cap1226.read()
        if not ok:
            break
        if idx % 35 == 0:
            neg_pick.append(("1226_neg", cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)))
        idx += 1
    cap1226.release()
    frames_rgb.extend(neg_pick)
    frames_rgb.extend(load_paths(bg_imgs, "bg_tr", max(0, 300 - len(frames_rgb))))
    frames_rgb = frames_rgb[:300]

    txt_p = CALIB_DIR / "dataset.txt"
    lines = []
    for i, (tag, rgb) in enumerate(frames_rgb):
        lb, _, _, _ = letterbox_cpp(rgb, DST_H, DST_W)
        nchw = np.ascontiguousarray(lb.transpose(2, 0, 1)[None, ...])
        np_p = CALIB_DIR / f"calib_{i:04d}.npy"
        np.save(np_p, nchw)
        lines.append(str(np_p.resolve()))
    txt_p.write_text("\n".join(lines) + "\n")
    print(f"Built stratified 480x640 calibration set: {len(lines)} images -> {txt_p}", flush=True)
    return txt_p


def decode_cpp(outs, scale, pad_x, pad_y, conf_thr=0.25, nms_thr=0.50):
    boxes, scores, cids = [], [], []
    for bi in range(3):
        b_t = outs[bi * 3][0]
        s_t = outs[bi * 3 + 1][0]
        gh, gw = b_t.shape[1], b_t.shape[2]
        stride = DST_H // gh
        ms = s_t.max(axis=0)
        mc = s_t.argmax(axis=0)
        ys, xs = np.where(ms >= conf_thr)
        for y, x in zip(ys, xs):
            dfl = b_t[:, y, x].reshape(4, 16)
            dfl = dfl - dfl.max(axis=1, keepdims=True)
            e = np.exp(dfl)
            prob = e / e.sum(axis=1, keepdims=True)
            d = (prob * np.arange(16, dtype=np.float32)).sum(axis=1)
            x1 = (np.clip((-d[0] + x + 0.5) * stride - pad_x, 0, DST_W)) / scale
            y1 = (np.clip((-d[1] + y + 0.5) * stride - pad_y, 0, DST_H)) / scale
            x2 = (np.clip((d[2] + x + 0.5) * stride - pad_x, 0, DST_W)) / scale
            y2 = (np.clip((d[3] + y + 0.5) * stride - pad_y, 0, DST_H)) / scale
            boxes.append([x1, y1, x2, y2])
            scores.append(float(ms[y, x]))
            cids.append(int(mc[y, x]))
    if not boxes:
        return np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, np.int32)
    boxes = np.array(boxes, np.float32)
    scores = np.array(scores, np.float32)
    cids = np.array(cids, np.int32)
    keep = []
    for c in np.unique(cids):
        idxs = np.where(cids == c)[0]
        idxs = idxs[np.argsort(-scores[idxs])]
        while len(idxs) > 0:
            i = idxs[0]
            keep.append(i)
            if len(idxs) == 1:
                break
            xx1 = np.maximum(boxes[i, 0], boxes[idxs[1:], 0])
            yy1 = np.maximum(boxes[i, 1], boxes[idxs[1:], 1])
            xx2 = np.minimum(boxes[i, 2], boxes[idxs[1:], 2])
            yy2 = np.minimum(boxes[i, 3], boxes[idxs[1:], 3])
            inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
            a1 = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
            a2 = (boxes[idxs[1:], 2] - boxes[idxs[1:], 0]) * (boxes[idxs[1:], 3] - boxes[idxs[1:], 1])
            iou = inter / np.maximum(a1 + a2 - inter, 1e-6)
            idxs = idxs[1:][iou <= nms_thr]
    keep = np.array(keep, dtype=np.int32)
    return boxes[keep], scores[keep], cids[keep]


def load_val_near():
    out = []
    for p in sorted(glob.glob(str(DST / "datasets/val/images/*"))):
        stem = os.path.splitext(os.path.basename(p))[0]
        lp = DST / "datasets/val/labels" / f"{stem}.txt"
        if not lp.exists():
            continue
        boxes = []
        for l in open(lp):
            ps = l.strip().split()
            if len(ps) == 5 and int(ps[0]) == 1 and float(ps[4]) >= 0.45:
                boxes.append(tuple(map(float, ps[1:])))
        if boxes:
            im = cv2.imread(p)
            if im is not None:
                out.append((cv2.cvtColor(im, cv2.COLOR_BGR2RGB), boxes))
    return out


def load_val_new22():
    out = []
    for p in sorted(glob.glob(str(DST / "datasets/val/images/fpv_20261203_*.png"))):
        stem = os.path.splitext(os.path.basename(p))[0]
        lp = DST / "datasets/val/labels" / f"{stem}.txt"
        boxes = []
        if lp.exists():
            for l in open(lp):
                ps = l.strip().split()
                if len(ps) == 5:
                    boxes.append((int(ps[0]), *map(float, ps[1:])))
        im = cv2.imread(p)
        if im is not None:
            out.append((cv2.cvtColor(im, cv2.COLOR_BGR2RGB), boxes))
    return out


def load_fpv_near():
    cap = cv2.VideoCapture(str(DST / "video_test_suite/fpv80_0824_part00_1600x992_10hz.mp4"))
    frames = []
    idx = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if 1050 <= idx <= 1550 and idx % 10 == 0:
            frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
        idx += 1
    cap.release()
    return frames


def load_1226_neg():
    cap = cv2.VideoCapture(str(DST / "video_test_suite/video_input_2025_12_26_10_08_13.mp4"))
    frames = []
    idx = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if idx % 30 == 0:
            frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
        idx += 1
    cap.release()
    return frames


def load_0720_risk():
    want = set(int(l.strip()) for l in open("/tmp/exp10_0720_risk_idx.txt") if l.strip())
    max_idx = max(want) if want else -1
    cap = cv2.VideoCapture(str(DST / "video_test_suite/video_input_2026_07_20_02_21_33.mp4"))
    frames = []
    idx = 0
    while idx <= max_idx:
        ok, fr = cap.read()
        if not ok:
            break
        if idx in want:
            frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
        idx += 1
    cap.release()
    return frames


def eval_sim(tag, infer_fn, val_near, val_new22, fpv_near, neg_frames, risk0720, ref_cache=None):
    vn_confs, n_confs, fp32_cache = [], [], []
    for rgb, gts in val_near:
        H, W = rgb.shape[:2]
        lb, sc, px, py = letterbox_cpp(rgb)
        outs = infer_fn(lb)
        bb, ss, cc = decode_cpp(outs, sc, px, py, conf_thr=0.20, nms_thr=0.50)
        pm = cc == 1
        pb, ps = bb[pm], ss[pm]
        for xc, yc, bw, bh in gts:
            gx1, gy1, gx2, gy2 = (xc - bw / 2) * W, (yc - bh / 2) * H, (xc + bw / 2) * W, (yc + bh / 2) * H
            best_c = 0.0
            if len(pb):
                xx1 = np.maximum(gx1, pb[:, 0]); yy1 = np.maximum(gy1, pb[:, 1])
                xx2 = np.minimum(gx2, pb[:, 2]); yy2 = np.minimum(gy2, pb[:, 3])
                inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
                iou = inter / np.maximum((gx2 - gx1) * (gy2 - gy1) + (pb[:, 2] - pb[:, 0]) * (pb[:, 3] - pb[:, 1]) - inter, 1e-6)
                hits = ps[iou >= 0.50]
                if len(hits):
                    best_c = float(hits.max())
            (vn_confs if bh >= 0.70 else n_confs).append(best_c)
            fp32_cache.append(best_c)
    vn_a, n_a = np.array(vn_confs), np.array(n_confs)
    delta_str = ""
    if ref_cache is not None:
        d = np.array(fp32_cache) - np.array(ref_cache)
        delta_str = f" | d(I8-F32): mean={d.mean():+.4f} min={d.min():+.4f} drops>.10={(d<-0.10).sum()}"

    tp = [0] * 4; fp = [0] * 4; fn = [0] * 4; bg_fp = 0
    for rgb, gts in val_new22:
        H, W = rgb.shape[:2]
        lb, sc, px, py = letterbox_cpp(rgb)
        outs = infer_fn(lb)
        bb, ss, cc = decode_cpp(outs, sc, px, py, conf_thr=0.45, nms_thr=0.50)
        keep = [i for i in range(len(cc)) if ss[i] >= THRS[int(cc[i])]]
        pb, ps, pc = bb[keep], ss[keep], cc[keep]
        if not gts and len(pc):
            bg_fp += len(pc)
        for c in range(4):
            gc = np.array([[(xc - bw / 2) * W, (yc - bh / 2) * H, (xc + bw / 2) * W, (yc + bh / 2) * H] for gc_c, xc, yc, bw, bh in gts if gc_c == c], np.float32).reshape(-1, 4)
            cm = pc == c
            cb = pb[cm][np.argsort(-ps[cm])] if cm.any() else np.zeros((0, 4), np.float32)
            matched = set()
            for row in cb:
                if len(gc):
                    xx1 = np.maximum(row[0], gc[:, 0]); yy1 = np.maximum(row[1], gc[:, 1])
                    xx2 = np.minimum(row[2], gc[:, 2]); yy2 = np.minimum(row[3], gc[:, 3])
                    inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
                    iou = inter / np.maximum((row[2] - row[0]) * (row[3] - row[1]) + (gc[:, 2] - gc[:, 0]) * (gc[:, 3] - gc[:, 1]) - inter, 1e-6)
                    bi = int(np.argmax(iou))
                    if iou[bi] >= 0.50 and bi not in matched:
                        matched.add(bi); tp[c] += 1
                    else:
                        fp[c] += 1
                else:
                    fp[c] += 1
            fn[c] += len(gc) - len(matched)

    p55 = p60 = n55 = n60 = 0
    near_cs = []
    for rgb in fpv_near:
        lb, sc, px, py = letterbox_cpp(rgb)
        outs = infer_fn(lb)
        bb, ss, cc = decode_cpp(outs, sc, px, py, conf_thr=0.25, nms_thr=0.50)
        pm = cc == 1
        if pm.any():
            pb, ps = bb[pm], ss[pm]
            hf = (pb[:, 3] - pb[:, 1]) / float(rgb.shape[0])
            if (ps >= 0.55).any(): p55 += 1
            if (ps >= 0.60).any(): p60 += 1
            nm = hf >= 0.35
            if nm.any():
                if (ps[nm] >= 0.55).any(): n55 += 1
                if (ps[nm] >= 0.60).any(): n60 += 1
                near_cs.append(float(ps[nm].max()))
            else:
                near_cs.append(0.0)
        else:
            near_cs.append(0.0)

    nfp50 = nfp55 = 0; nmax = 0.0
    for rgb in neg_frames:
        lb, sc, px, py = letterbox_cpp(rgb)
        outs = infer_fn(lb)
        bb, ss, cc = decode_cpp(outs, sc, px, py, conf_thr=0.25, nms_thr=0.50)
        if len(ss):
            nmax = max(nmax, float(ss.max()))
            nfp50 += int((ss >= 0.50).sum())
            nfp55 += int((ss >= 0.55).sum())

    rp45 = rp58 = rp64 = 0; rmaxp = 0.0
    for rgb in risk0720:
        lb, sc, px, py = letterbox_cpp(rgb)
        outs = infer_fn(lb)
        bb, ss, cc = decode_cpp(outs, sc, px, py, conf_thr=0.25, nms_thr=0.50)
        pm = cc == 0
        if pm.any():
            ps = ss[pm]
            rmaxp = max(rmaxp, float(ps.max()))
            rp45 += int((ps >= 0.45).sum())
            rp58 += int((ps >= 0.58).sum())
            rp64 += int((ps >= 0.64).sum())

    print(f"\n[{tag}]", flush=True)
    print(f"  val very_near(>=.70, n={len(vn_a)}): R@0.45={(vn_a>=0.45).mean()*100:5.1f}% R@0.55={(vn_a>=0.55).mean()*100:5.1f}% R@0.60={(vn_a>=0.60).mean()*100:5.1f}% med={np.median(vn_a):.3f} p25={np.percentile(vn_a,25):.3f}")
    print(f"  val near(.45-.70,    n={len(n_a)}): R@0.45={(n_a>=0.45).mean()*100:5.1f}% R@0.55={(n_a>=0.55).mean()*100:5.1f}% R@0.60={(n_a>=0.60).mean()*100:5.1f}% med={np.median(n_a):.3f} p25={np.percentile(n_a,25):.3f}{delta_str}")
    new_str = " | ".join(f"{NAMES[c]}={tp[c]}/{tp[c]+fn[c]}(FP={fp[c]})" for c in range(4))
    print(f"  val new_22@brd (bgFP={bg_fp}): {new_str}")
    print(f"  fpv80_p0({len(fpv_near)}f): Pole@55={p55}/{len(fpv_near)} @60={p60}/{len(fpv_near)} | Near(>=.35)@55={n55}/{len(fpv_near)} @60={n60}/{len(fpv_near)} medC={np.median(near_cs):.3f} | 1226_neg({len(neg_frames)}f): FP@50={nfp50} FP@55={nfp55} maxC={nmax:.3f}")
    print(f"  07_20_risk({len(risk0720)}f): P@45={rp45} P@58={rp58} P@64={rp64} maxP={rmaxp:.3f}", flush=True)
    return fp32_cache


if __name__ == "__main__":
    _s = ort.InferenceSession(str(EXP10_ONNX), providers=["CPUExecutionProvider"])
    print("EXP10 ONNX IN :", [(i.name, i.shape) for i in _s.get_inputs()], flush=True)
    print("EXP10 ONNX OUT:", [(o.name, o.shape) for o in _s.get_outputs()], flush=True)
    assert len(_s.get_outputs()) == 9
    del _s
    calib_txt = build_calib_300()
    val_near = load_val_near()
    val_new22 = load_val_new22()
    fpv_near = load_fpv_near()
    neg_frames = load_1226_neg()
    risk0720 = load_0720_risk()
    print(f"Loaded simulator eval sets: val_near={len(val_near)}, val_new22={len(val_new22)}, fpv_near={len(fpv_near)}f, 1226_neg={len(neg_frames)}f, 07_20_risk={len(risk0720)}f", flush=True)

    sess = ort.InferenceSession(str(EXP10_ONNX), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    fp32_cache = eval_sim(
        "EXP10_480x640_FP32_ONNX",
        lambda lb: sess.run(None, {in_name: (lb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]}),
        val_near, val_new22, fpv_near, neg_frames, risk0720,
    )

    rknn = RKNN(verbose=False)
    assert rknn.config(mean_values=[[0, 0, 0]], std_values=[[255, 255, 255]], target_platform="rk3588", quantized_algorithm="normal") == 0
    assert rknn.load_onnx(model=str(EXP10_ONNX)) == 0
    assert rknn.build(do_quantization=True, dataset=str(calib_txt)) == 0
    assert rknn.export_rknn(str(EXP10_RKNN)) == 0
    assert rknn.init_runtime() == 0
    eval_sim(
        "EXP10_480x640_INT8_normal",
        lambda lb, r=rknn: r.inference(inputs=[lb[None]], data_format="nhwc"),
        val_near, val_new22, fpv_near, neg_frames, risk0720, fp32_cache,
    )
    rknn.release()

    data = EXP10_RKNN.read_bytes()
    idx = data.find(b'{"connection"')
    depth = 0
    for i in range(idx, len(data)):
        if data[i] == ord('{'): depth += 1
        elif data[i] == ord('}'):
            depth -= 1
            if depth == 0:
                meta = json.loads(data[idx : i + 1].decode("utf-8"))
                break
    inp = meta.get("norm_tensor", [{}])[0]
    print(f"RKNN HEADER: platform={meta.get('target_platform')} sdk={meta.get('version')} outputs={meta.get('output_num')} input={inp.get('size')} qnt={inp.get('dtype',{}).get('qnt_type')}", flush=True)
