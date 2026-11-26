# -*- coding: utf-8 -*-
# cleanup_old_results.py - ลบโมเดล fine-tune ชุดเก่าใน runs\train (ผล eval ไม่ต้องลบ เพราะรันใหม่จะทับเอง)
# Usage: python cleanup_old_results.py      (รันจากโฟลเดอร์ PhantomSponges)
#
# ลบ:   runs\train\cs2_patch_ft_*   ที่ไม่ใช่ชุดใน KEEP_TAGS
#        เช่น cs2_patch_ft_yolov5m, cs2_patch_ft_yolov5n, cs2_patch_ft_yolov5s (ชุดเก่า 90%),
#             cs2_patch_ft_yolov5m2, cs2_patch_ft_yolov5n_tr202 (โฟลเดอร์ซ้ำที่ YOLOv5 สร้างเอง)
# เก็บ: cs2_patch_ft_<model>_tr20 / _tr50  (eval_ft_simple.py ใช้อยู่) และโฟลเดอร์อื่นใน runs\train ทั้งหมด
# แสดงรายชื่อก่อน แล้วถามยืนยัน (พิมพ์ y) — ลบถาวร กู้คืนไม่ได้

import os, shutil

ROOT      = r"C:\Users\tsang\PhantomSponges"
RUNS      = os.path.join(ROOT, "local_yolos", "yolov5", "runs", "train")
KEEP_TAGS = ["tr20", "tr50"]
MODELS    = ["yolov5n", "yolov5s", "yolov5m"]


def dir_size(p):
    return sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(p) for f in fs)


def main():
    if not os.path.isdir(RUNS):
        print(f"ไม่พบ {RUNS}"); return
    keep_names = {f"cs2_patch_ft_{m}_{t}" for m in MODELS for t in KEEP_TAGS}
    all_ft = sorted(d for d in os.listdir(RUNS) if d.startswith("cs2_patch_ft_") and os.path.isdir(os.path.join(RUNS, d)))
    old = [d for d in all_ft if d not in keep_names]
    keep = [d for d in all_ft if d in keep_names]

    print("เก็บไว้:")
    for d in keep:
        ok = os.path.isfile(os.path.join(RUNS, d, "weights", "best.pt"))
        print(f"  {d}" + ("" if ok else "   <- [warn] ไม่มี weights\\best.pt"))
    missing = sorted(keep_names - set(keep))
    if missing:
        print("  [warn] ยังไม่มี: " + ", ".join(missing) + "  (ต้อง fine-tune ก่อนรัน eval_ft_simple.py)")
    if not old:
        print("\nไม่มีโมเดล fine-tune ชุดเก่าให้ลบ"); return
    print("\nจะลบ:")
    total = 0
    for d in old:
        s = dir_size(os.path.join(RUNS, d)); total += s
        print(f"  {d:<40} {s / 1e6:8.1f} MB")
    print(f"\nรวม {len(old)} โฟลเดอร์ ({total / 1e6:.1f} MB)")
    if input("ลบถาวร? พิมพ์ y เพื่อยืนยัน: ").strip().lower() != "y":
        print("ยกเลิก ไม่ได้ลบอะไร"); return
    for d in old:
        try:
            shutil.rmtree(os.path.join(RUNS, d))
            print(f"  ลบแล้ว {d}")
        except PermissionError as e:
            print(f"  ลบไม่ได้ {d}: {e}  (ปิดโปรแกรมที่เปิดไฟล์ในโฟลเดอร์นี้อยู่แล้วรันใหม่)")


if __name__ == "__main__":
    main()