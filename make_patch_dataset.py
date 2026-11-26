# -*- coding: utf-8 -*-
# make_patched_dataset.py - สร้าง dataset สำหรับ fine-tune YOLOv5 ให้ทน patch (สวมบทคนทำ aimbot)
# Usage: python make_patched_dataset.py --model yolov5m --train-frac 0.2
#        (yolov5n / yolov5s / yolov5m | train-frac 0.2 = 20/80, 0.5 = 50/50 | รันจากโฟลเดอร์ PhantomSponges)
#
# - สับลำดับเฟรมด้วย SPLIT_SEED = 42 แล้วเอา train-frac แรกไป fine-tune (ในนั้น 10% เป็น val ของ train.py)
#   ที่เหลือ = FT-test (โมเดล fine-tune ไม่เคยเห็น) -> เขียนลง test_images_DO_NOT_TRAIN.txt ให้ eval ใช้
# - ลำดับสับเหมือนกันทุกโมเดลและทุก frac -> เฟรม train ของ 20% อยู่ในชุด 50% (ซ้อนกัน)
#   เฟรมใน test ของ 50% ก็อยู่ใน test ของ 20% ด้วย -> eval ใช้เป็น "common-test" เทียบ 20 กับ 50 ได้ตรง ๆ
# - ทุกภาพ: 1 ภาพ clean + 1 ภาพต่อ patch ที่เลือก  (label = ผู้เล่นจริงเท่านั้น ไม่มีผู้เล่นปลอม)
# - patch ที่ใช้ฝึก: seed 42, 43   |   seed 44 เก็บไว้ทดสอบ (โมเดลไม่เคยเห็น)
# - บันทึกเป็น PNG ขนาด 640x640 (JPEG จะทำลาย patch) ด้วยการ resize แบบเดียวกับตอนเทรน/eval
# - สร้างไฟล์ cs2_patch.yaml (nc = 80 แบบ COCO -> ใช้ head เดิมได้, person = class 0)

import os, re, random, fnmatch, shutil, argparse
import numpy as np
import cv2
import torch

# ─── CONFIG ──────────────────────────────────────────────────
ROOT      = r"C:\Users\tsang\PhantomSponges"
GPU_ROOT  = os.path.join(ROOT, "experiments", "gpu")
IMG_DIR   = r"C:\Users\tsang\Dataset\dataset_demo\cs2\frames"
LAB_DIR   = r"C:\Users\tsang\Dataset\dataset_demo\cs2\labels"
OUT_ROOT  = r"C:\Users\tsang\Dataset"          # dataset -> OUT_ROOT\cs2_patch_ft_<model>

# patch ที่ใช้ฝึก (ของโมเดลที่เลือก): config × seed  — ห้ามใส่ seed 44 (เก็บไว้ทดสอบ)
TRAIN_CONFIGS = ["epsilon=70_lambda1=1_lambda2=10", "epsilon=16_lambda1=1_lambda2=10"]
TRAIN_SEEDS   = [42, 43]
HELD_OUT_SEED = 44
SPLIT_SEED = 42
VAL_SPLIT  = 0.1
IMG_SIZE   = 640

COCO_NAMES = ['person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
              'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog',
              'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella',
              'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball', 'kite',
              'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket', 'bottle',
              'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange',
              'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch', 'potted plant', 'bed',
              'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone', 'microwave',
              'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear',
              'hair drier', 'toothbrush']


def find_patch(base, config, seed):
    """หา final_patch.pt ใต้ experiments\\gpu รวมโฟลเดอร์ย่อย"""
    name = f"{base}_{config}" + ("" if seed == 42 else f"_seed={seed}")
    for r, dirs, _ in os.walk(GPU_ROOT):
        if name in dirs:
            p = os.path.join(r, name, "final_results", "final_patch.pt")
            if os.path.isfile(p):
                return p
    raise FileNotFoundError(f"ไม่พบ patch: {name}")


def split_names(train_frac):
    """สับแบบเดียวกับ SplitDatasetCombined_BDD (SPLIT_SEED) แล้วตัดที่ train_frac
       train_frac = 0.9 -> เหมือนชุดเดิม (162 / 18 / 20)"""
    names = sorted(fnmatch.filter(os.listdir(IMG_DIR), '*.png') + fnmatch.filter(os.listdir(IMG_DIR), '*.jpg'))
    idx = list(range(len(names)))
    random.Random(SPLIT_SEED).shuffle(idx)
    n_tv = int(round(len(names) * train_frac))
    tv, test = idx[:n_tv], idx[n_tv:]
    n_val = max(1, int(round(len(tv) * VAL_SPLIT)))
    pick = lambda ii: [names[i] for i in ii]
    return pick(tv[:-n_val]), pick(tv[-n_val:]), pick(test)


def load_rgb640(path):
    img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    return cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)   # = A.Resize ตอนเทรน patch


def add_patch(rgb, patch):
    x = torch.from_numpy(rgb.transpose(2, 0, 1)).float() / 255.0
    adv = torch.clamp(x + patch, 0, 1)
    return (adv.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)


def save(rgb, stem, split, label_src):
    cv2.imwrite(os.path.join(OUT_DIR, "images", split, stem + ".png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    shutil.copyfile(label_src, os.path.join(OUT_DIR, "labels", split, stem + ".txt"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolov5m", choices=["yolov5n", "yolov5s", "yolov5m"])
    ap.add_argument("--train-frac", type=float, default=0.2, help="สัดส่วนเฟรมที่ใช้ fine-tune (0.2 = 20/80, 0.5 = 50/50)")
    args = ap.parse_args()
    assert 0 < args.train_frac < 1
    split_tag = f"tr{int(round(args.train_frac * 100))}"
    global OUT_DIR
    OUT_DIR = os.path.join(OUT_ROOT, f"cs2_patch_ft_{args.model}_{split_tag}")
    TRAIN_PATCHES = [(args.model, cfg, sd) for cfg in TRAIN_CONFIGS for sd in TRAIN_SEEDS]
    print(f"model: {args.model}   split: {split_tag} ({args.train_frac:.0%} fine-tune / {1 - args.train_frac:.0%} test)   ->   {OUT_DIR}")
    for s in TRAIN_PATCHES:
        assert s[2] != HELD_OUT_SEED, f"seed {HELD_OUT_SEED} ต้องเก็บไว้ทดสอบ: {s}"
    patches = []
    for base, cfg, seed in TRAIN_PATCHES:
        p = torch.load(find_patch(base, cfg, seed), map_location="cpu").float()
        patches.append((f"{base}_{cfg.split('_')[0]}_s{seed}", p[0] if p.ndim == 4 else p))
    print(f"patch ที่ใช้ฝึก: {len(patches)}  ->  " + ", ".join(t for t, _ in patches))

    if os.path.isdir(OUT_DIR):
        shutil.rmtree(OUT_DIR)
    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        os.makedirs(os.path.join(OUT_DIR, sub))

    train, val, test = split_names(args.train_frac)
    counts = {}
    for split, names in (("train", train), ("val", val)):
        n = 0
        for name in names:
            stem = os.path.splitext(name)[0]
            lab = os.path.join(LAB_DIR, stem + ".txt")
            if not os.path.isfile(lab):
                print(f"  [skip] ไม่มี label: {name}")
                continue
            rgb = load_rgb640(os.path.join(IMG_DIR, name))
            save(rgb, stem + "_clean", split, lab); n += 1
            for tag, p in patches:
                save(add_patch(rgb, p), f"{stem}_{tag}", split, lab); n += 1
        counts[split] = n

    with open(os.path.join(OUT_DIR, "test_images_DO_NOT_TRAIN.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(test))
    yaml = os.path.join(OUT_DIR, "cs2_patch.yaml")
    with open(yaml, "w", encoding="utf-8") as f:
        f.write(f"path: {OUT_DIR}\ntrain: images/train\nval: images/val\n\nnc: 80\nnames: {COCO_NAMES}\n")

    print(f"\ntrain {counts['train']} ภาพ ({len(train)} เฟรม × {1 + len(patches)})   "
          f"val {counts['val']} ภาพ ({len(val)} เฟรม)   FT-test {len(test)} เฟรม (ไม่ได้ใช้ -> ไว้ eval)")
    print(f"yaml : {yaml}")
    print("\nขั้นต่อไป (รันในโฟลเดอร์ local_yolos\\yolov5):")
    batch = 8 if args.model == "yolov5m" else 16
    print(f'  set PYTHONPATH={ROOT}')
    print(f'  python train.py --weights weights\\{args.model}.pt --data "{yaml}" --img 640 '
          f'--batch {batch} --epochs 50 --name cs2_patch_ft_{args.model}_{split_tag} --exist-ok')


if __name__ == "__main__":
    main()