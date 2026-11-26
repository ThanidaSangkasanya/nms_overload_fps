# -*- coding: utf-8 -*-
# fix_yolov5_imports.py - แก้ import ที่พังใน local_yolos\yolov5 ให้ train.py รันได้
# Usage: python fix_yolov5_imports.py      (รันจากโฟลเดอร์ PhantomSponges)
# สำรองไฟล์เดิมเป็น *.bak ก่อนแก้ / รันซ้ำได้ไม่เป็นไร

import os, re, shutil, glob

YOLO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "local_yolos", "yolov5")

FIXES = {
    "train.py": [
        ("from local_yolos.experimental import attempt_load",
         "from local_yolos.yolov5.models.experimental import attempt_load"),
        ("from local_yolos.yolo import Model",
         "from local_yolos.yolov5.models.yolo import Model"),
    ],
    "val.py": [
        ("from local_yolos.common import DetectMultiBackend",
         "from local_yolos.yolov5.models.common import DetectMultiBackend"),
    ],
}

for fname, pairs in FIXES.items():
    path = os.path.join(YOLO, fname)
    src = open(path, encoding="utf-8").read()
    new = src
    for old, fixed in pairs:
        if fixed in new:
            print(f"[ok]    {fname}: แก้แล้ว -> {fixed}")
        elif old in new:
            new = new.replace(old, fixed)
            print(f"[fix]   {fname}: {old}\n        -> {fixed}")
        else:
            print(f"[??]    {fname}: ไม่เจอบรรทัด '{old}' — เช็กไฟล์เอง")
    if new != src:
        if not os.path.exists(path + ".bak"):
            shutil.copyfile(path, path + ".bak")
        open(path, "w", encoding="utf-8").write(new)

# ── numpy >= 1.24 ลบ np.int / np.float / np.bool แล้ว -> เปลี่ยนเป็น int / float / bool ──
NP_ALIAS = re.compile(r"\bnp\.(int|float|bool|object|str)(?![\w])")
n_files = 0
for path in glob.glob(os.path.join(YOLO, "**", "*.py"), recursive=True):
    src = open(path, encoding="utf-8", errors="ignore").read()
    new, n = NP_ALIAS.subn(lambda m: m.group(1), src)
    if n:
        if not os.path.exists(path + ".bak"):
            shutil.copyfile(path, path + ".bak")
        open(path, "w", encoding="utf-8").write(new)
        n_files += 1
        print(f"[numpy] {os.path.relpath(path, YOLO)}: แก้ {n} จุด (np.int -> int ฯลฯ)")
if n_files == 0:
    print("[numpy] ไม่มี np.int / np.float / np.bool เหลือแล้ว")

print("\nเสร็จแล้ว ต่อไปรัน (cmd):")
print(f"  cd {YOLO}")
print(f"  set PYTHONPATH={os.path.dirname(os.path.dirname(YOLO))}")
print("  python train.py --weights weights\\yolov5m.pt --data \"C:\\Users\\tsang\\Dataset\\cs2_patch_ft\\cs2_patch.yaml\" "
      "--img 640 --batch 8 --epochs 50 --name cs2_patch_ft_yolov5m")