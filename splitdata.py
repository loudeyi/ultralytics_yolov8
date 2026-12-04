import os
import re
import shutil
import random
from collections import Counter, defaultdict

VAL_SPLIT_RATIO = 0.10
SEED = 42
SOURCE_DIR = "dataset"
DEST_DIR = "datasets"
IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp")
CLASS_NAMES = {0: "person", 1: "pole", 2: "car", 3: "wire"}


def get_group_key(fname: str) -> str:
    """Derive a leak-free group key so adjacent frames and crops stay in the same split."""
    stem = os.path.splitext(fname)[0]
    base = re.sub(r"(_y\d+|_crop_(?:top|middle|bottom)|_angle-?[\d.]+)$", "", stem)

    m = re.match(r"^(video_input_\d{4}_\d{2}_\d{2}_\d{2}_\d{2}_\d{2})", base)
    if m:
        return m.group(1)
    if base.isdigit():
        return f"num_{int(base) // 50}"
    m = re.match(r"^frame_11-3_(\d+)$", base)
    if m:
        return f"frame_11-3_{int(m.group(1)) // 40}"
    m = re.match(r"^framenight_(\d+)$", base)
    if m:
        return f"framenight_{int(m.group(1)) // 30}"
    m = re.match(r"^(.+?-\d{2}:\d{2}:\d{2})(?:_\d+)?$", base)
    if m:
        return m.group(1)
    m = re.match(r"^(\d{4}_\d{1,2}_\d{1,2}_\d{1,2}_\d{1,2}_\d{1,2})_\d+$", base)
    if m:
        return m.group(1)
    m = re.match(r"^(\d{6,}(?:-middle)?)_\d+$", base)
    if m:
        return m.group(1)
    if "_" in base and base.rsplit("_", 1)[1].isdigit():
        return base.rsplit("_", 1)[0]
    return base


def clean_destination_folders(base_dir: str):
    folders_to_clean = [
        os.path.join(base_dir, "train", "images"),
        os.path.join(base_dir, "train", "labels"),
        os.path.join(base_dir, "val", "images"),
        os.path.join(base_dir, "val", "labels"),
    ]
    for folder in folders_to_clean:
        if os.path.exists(folder):
            shutil.rmtree(folder)
        os.makedirs(folder, exist_ok=True)
    for cache_file in [
        os.path.join(base_dir, "train", "labels.cache"),
        os.path.join(base_dir, "val", "labels.cache"),
    ]:
        if os.path.exists(cache_file):
            os.remove(cache_file)


def link_or_copy(src: str, dst: str):
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def split_dataset():
    src_img_dir = os.path.join(SOURCE_DIR, "images")
    src_lbl_dir = os.path.join(SOURCE_DIR, "labels")
    if not os.path.isdir(src_img_dir) or not os.path.isdir(src_lbl_dir):
        raise FileNotFoundError(f"Missing {src_img_dir} or {src_lbl_dir}")

    items = []
    for img_name in sorted(os.listdir(src_img_dir)):
        if not img_name.lower().endswith(IMG_EXTS):
            continue
        stem = os.path.splitext(img_name)[0]
        lbl_name = stem + ".txt"
        lbl_path = os.path.join(src_lbl_dir, lbl_name)
        if not os.path.isfile(lbl_path):
            continue
        cls_cnt = Counter()
        with open(lbl_path, "r") as f:
            lines = [ln.strip() for ln in f if ln.strip()]
        for ln in lines:
            parts = ln.split()
            if len(parts) >= 5:
                cls_cnt[int(parts[0])] += 1
        items.append({
            "img": img_name,
            "lbl": lbl_name,
            "group": get_group_key(img_name),
            "empty": 1 if len(lines) == 0 else 0,
            "cls": cls_cnt,
        })

    groups_map = defaultdict(list)
    total_cls = Counter()
    total_empty = 0
    for it in items:
        groups_map[it["group"]].append(it)
        total_empty += it["empty"]
        total_cls.update(it["cls"])

    total_n = len(items)
    target_val_n = int(round(total_n * VAL_SPLIT_RATIO))
    target_val_empty = total_empty * VAL_SPLIT_RATIO
    target_val_cls = {c: total_cls[c] * VAL_SPLIT_RATIO for c in CLASS_NAMES}

    group_list = []
    for g in sorted(groups_map.keys()):
        g_items = groups_map[g]
        g_cls = Counter()
        g_empty = 0
        for it in g_items:
            g_empty += it["empty"]
            g_cls.update(it["cls"])
        group_list.append({
            "name": g,
            "items": g_items,
            "n": len(g_items),
            "empty": g_empty,
            "cls": g_cls,
        })

    rng = random.Random(SEED)
    rng.shuffle(group_list)

    val_groups = set()
    cur_n = 0
    cur_empty = 0
    cur_cls = Counter()

    def balance_score(cand_n, cand_empty, cand_cls):
        err = ((cand_n - target_val_n) / max(target_val_n, 1)) ** 2
        err += ((cand_empty - target_val_empty) / max(target_val_empty, 1)) ** 2
        for c in CLASS_NAMES:
            err += ((cand_cls[c] - target_val_cls[c]) / max(target_val_cls[c], 1)) ** 2
        return err

    eligible = [g for g in group_list if g["n"] <= 350]
    for g in eligible:
        if cur_n >= target_val_n * 1.03:
            break
        if cur_n + g["n"] > target_val_n * 1.08:
            continue
        before = balance_score(cur_n, cur_empty, cur_cls)
        after_cls = cur_cls.copy()
        after_cls.update(g["cls"])
        after = balance_score(cur_n + g["n"], cur_empty + g["empty"], after_cls)
        if after < before:
            val_groups.add(g["name"])
            cur_n += g["n"]
            cur_empty += g["empty"]
            cur_cls = after_cls

    train_groups = set(groups_map.keys()) - val_groups
    assert len(train_groups & val_groups) == 0, "Group leakage detected!"

    clean_destination_folders(DEST_DIR)

    split_stats = {
        "train": {"n": 0, "empty": 0, "cls": Counter()},
        "val": {"n": 0, "empty": 0, "cls": Counter()},
    }
    for it in items:
        split = "val" if it["group"] in val_groups else "train"
        link_or_copy(os.path.join(src_img_dir, it["img"]), os.path.join(DEST_DIR, split, "images", it["img"]))
        link_or_copy(os.path.join(src_lbl_dir, it["lbl"]), os.path.join(DEST_DIR, split, "labels", it["lbl"]))
        split_stats[split]["n"] += 1
        split_stats[split]["empty"] += it["empty"]
        split_stats[split]["cls"].update(it["cls"])

    print(f"Total items: {total_n}, total groups: {len(groups_map)}")
    print(f"Train groups: {len(train_groups)}, Val groups: {len(val_groups)}, Overlap: {len(train_groups & val_groups)}")
    for sp in ("train", "val"):
        st = split_stats[sp]
        pct = st["n"] / total_n * 100
        emp_pct = st["empty"] / max(st["n"], 1) * 100
        cls_str = ", ".join(f"{CLASS_NAMES[c]}={st['cls'][c]}" for c in sorted(CLASS_NAMES))
        print(f"  {sp:5s}: {st['n']} imgs ({pct:.1f}%), empty_bg={st['empty']} ({emp_pct:.1f}%), boxes: [{cls_str}]")


if __name__ == "__main__":
    split_dataset()
