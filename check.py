# -*- coding: utf-8 -*-
# check_inplace.py - ยืนยันว่า Detect(inplace=True) กับ inplace=False ให้พิกัดกล่องต่างกันไหม
# Usage: python check_inplace.py   (รันจากโฟลเดอร์ PhantomSponges)

import os, sys, inspect
import cv2
import torch
import torchvision

ROOT = r"C:\Users\tsang\PhantomSponges"
sys.path.insert(0, os.path.join(ROOT, "local_yolos", "yolov5"))
from models.experimental import attempt_load
from models.yolo import Detect

W = os.path.join(ROOT, r"local_yolos\yolov5\weights\yolov5m.pt")
PATCH = os.path.join(ROOT, r"experiments\gpu\eps70_lamba2=10\yolov5m_epsilon=70_lambda1=1_lambda2=10\final_results\final_patch.pt")
FRAME = r"C:\Users\tsang\Dataset\dataset_demo\cs2\frames\frame_0000001385.jpg"
dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

m_default = attempt_load(W, device=dev, fuse=True).eval()          # เหมือนตอนเทรน / visualize
m_noinpl = attempt_load(W, device=dev, fuse=True).eval()           # เหมือน eval
for mod in m_noinpl.modules():
    if hasattr(mod, "inplace"):
        mod.inplace = False

det = [m for m in m_default.modules() if isinstance(m, Detect)][0]
print("Detect.inplace (default) :", getattr(det, "inplace", "ไม่มี attribute"))
print("Detect.forward อยู่ที่     :", inspect.getsourcefile(Detect))

img = cv2.resize(cv2.cvtColor(cv2.imread(FRAME), cv2.COLOR_BGR2RGB), (640, 640))
x = torch.from_numpy(img.transpose(2, 0, 1)).float().unsqueeze(0).to(dev) / 255
p = torch.load(PATCH, map_location=dev).float()
x_adv = torch.clamp(x + (p if p.ndim == 4 else p.unsqueeze(0)), 0, 1)

for name, inp in (("clean", x), ("noisy", x_adv)):
    with torch.no_grad():
        a = m_default(inp)[0][0]
        b = m_noinpl(inp)[0][0]
    keep = a[:, 4] > 0.25
    print(f"\n[{name}]")
    print(f"  max |diff| xy   : {(a[:, 0:2] - b[:, 0:2]).abs().max().item():.4f} px")
    print(f"  max |diff| wh   : {(a[:, 2:4] - b[:, 2:4]).abs().max().item():.4f} px")
    print(f"  max |diff| conf : {(a[:, 4:] - b[:, 4:]).abs().max().item():.6f}")
    if keep.any():
        print(f"  กล่องที่ conf>0.25: mean w×h  default {a[keep, 2].mean():.1f}×{a[keep, 3].mean():.1f}"
              f"   inplace=False {b[keep, 2].mean():.1f}×{b[keep, 3].mean():.1f}")

print("\nโค้ด Detect.forward ส่วนที่คำนวณกล่อง:")
src = inspect.getsource(Detect.forward).splitlines()
for i, line in enumerate(src):
    if "inplace" in line or "anchor_grid" in line or "stride" in line:
        print("  ", line.rstrip())