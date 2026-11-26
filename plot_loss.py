# -*- coding: utf-8 -*-
# plot_phantom_losses.py - light theme, easier to read
# auto-detect experiment folder ตามเวลาสร้างล่าสุด (รองรับ nested cpu/gpu folders)

import pickle, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE = r"C:\Users\tsang\PhantomSponges\experiments"

# ─── CONFIG ──────────────────────────────────────────────────
DEVICE_FILTER = None   # ตั้งเป็น "cpu" หรือ "gpu" เพื่อกรองเฉพาะฝั่งนั้น, None = ล่าสุดทั้งหมดไม่กรอง

# หาโฟลเดอร์ experiment จริง (ชั้นในสุดที่มี losses/) ไล่ทั้ง cpu/ และ gpu/
search_roots = []
if DEVICE_FILTER is not None:
    search_roots = [os.path.join(BASE, DEVICE_FILTER)]
else:
    search_roots = [os.path.join(BASE, d) for d in ("cpu", "gpu") if os.path.isdir(os.path.join(BASE, d))]

exp_folders = []
for root in search_roots:
    if not os.path.isdir(root):
        continue
    for f in os.listdir(root):
        full = os.path.join(root, f)
        if os.path.isdir(full) and os.path.isdir(os.path.join(full, "losses")):
            exp_folders.append(full)

if not exp_folders:
    raise FileNotFoundError(f"ไม่พบ experiment folder ใต้ {search_roots}")

LATEST_PATH = max(exp_folders, key=os.path.getmtime)
LATEST      = os.path.relpath(LATEST_PATH, BASE)   # เช่น "cpu\yolov_5_epsilon=30..."
print(f"Latest experiment: {LATEST}")

LOSS_DIR = os.path.join(LATEST_PATH, "losses")
OUT_DIR  = LATEST_PATH

def load_loss(fname):
    with open(os.path.join(LOSS_DIR, fname), 'rb') as f:
        data = pickle.load(f)
    return [float(x) for x in data]

train_losses = load_loss('train_losses')
val_losses   = load_loss('val_losses')
obj_losses   = load_loss('max_objects_losses')
cls_losses   = load_loss('orig_classification_losses')

epochs = list(range(1, len(train_losses) + 1))

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

def style_ax(ax, title, ylabel):
    ax.set_title(title, fontsize=14, fontweight='bold', pad=12)
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.grid(True, linestyle='--', alpha=0.4)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.tick_params(labelsize=10)

ax = axes[0]
ax.plot(epochs, train_losses, color='#E63946', linewidth=2.5,
        label='Train Loss', marker='o', markersize=3)
ax.plot(epochs, val_losses,   color='#06A77D', linewidth=2.5,
        label='Val Loss',   marker='s', markersize=3)
style_ax(ax, 'Train vs Validation Loss', 'Loss')
ax.legend(fontsize=11, loc='best', frameon=True, framealpha=0.9)

ax = axes[1]
ax.plot(epochs, obj_losses, color='#F77F00', linewidth=2.5, marker='o', markersize=3)
ax.fill_between(epochs, obj_losses, min(obj_losses), color='#F77F00', alpha=0.15)
style_ax(ax, 'Max Objects Loss', 'Loss')
ax.annotate(f'{obj_losses[0]:.3f} to {obj_losses[-1]:.3f}',
            xy=(0.5, 0.95), xycoords='axes fraction',
            fontsize=11, ha='center', va='top',
            bbox=dict(boxstyle='round', facecolor='#FFF3E0', edgecolor='#F77F00'))

ax = axes[2]
ax.plot(epochs, cls_losses, color='#7209B7', linewidth=2.5, marker='o', markersize=3)
ax.fill_between(epochs, cls_losses, max(cls_losses), color='#7209B7', alpha=0.15)
style_ax(ax, 'Classification Loss', 'Loss')
ax.axhline(y=0, color='black', linestyle=':', alpha=0.5, linewidth=1)
ax.annotate(f'{cls_losses[0]:.2f} to {cls_losses[-1]:.2f}',
            xy=(0.5, 0.05), xycoords='axes fraction',
            fontsize=11, ha='center', va='bottom',
            bbox=dict(boxstyle='round', facecolor='#F3E5F5', edgecolor='#7209B7'))

fig.suptitle(f'Phantom Sponges Training - {LATEST}',
             fontsize=15, fontweight='bold', y=1.02)

plt.tight_layout()
out_path = os.path.join(OUT_DIR, 'loss_curves.png')
plt.savefig(out_path, dpi=150, bbox_inches='tight', facecolor='white')
plt.close()

print(f"Saved to: {out_path}")
print(f"\nTotal epochs: {len(epochs)}")
print(f"Train:  {train_losses[0]:.3f} to {train_losses[-1]:.3f}")
print(f"Val:    {val_losses[0]:.3f} to {val_losses[-1]:.3f}")
print(f"Object: {obj_losses[0]:.3f} to {obj_losses[-1]:.3f}")
print(f"Class:  {cls_losses[0]:.3f} to {cls_losses[-1]:.3f}")