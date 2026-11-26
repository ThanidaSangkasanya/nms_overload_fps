# -*- coding: utf-8 -*-
# visualize_patch.py - แสดงภาพ clean vs patch พร้อมกล่อง pre-NMS / post-NMS
# Usage: python visualize_patch.py
#
# Output (ต่อภาพ) : experiments/gpu/<experiment>/testing/vis_<model>/<frame>_boxes.png
#   ┌──────────────┬────────────────────┬─────────────────────┐
#   │ clean image  │ clean  pre-NMS     │ clean  post-NMS     │
#   ├──────────────┼────────────────────┼─────────────────────┤
#   │ + patch      │ noisy  pre-NMS     │ noisy  post-NMS     │   <- โมเดลเดิม
#   ├──────────────┼────────────────────┼─────────────────────┤
#   │ + patch      │ noisy  pre-NMS     │ noisy  post-NMS     │   <- โมเดล fine-tune tr20
#   │ + patch      │ noisy  pre-NMS     │ noisy  post-NMS     │   <- โมเดล fine-tune tr50
#   └──────────────┴────────────────────┴─────────────────────┘
# และ patch_view.png : patch จริง / patch ขยายความสว่าง / ภาพก่อน-หลังใส่ patch (crop ขยาย)

import os, sys, fnmatch, random
import numpy as np
import cv2
import torch
import torchvision

# ─── CONFIG ──────────────────────────────────────────────────
ROOT      = r"C:\Users\tsang\PhantomSponges"
GPU_ROOT  = os.path.join(ROOT, "experiments", "gpu", "eps70_lamba1=1")   # ค้นหาโฟลเดอร์ย่อยให้ด้วย
YOLO_ROOT = os.path.join(ROOT, "local_yolos", "yolov5")
DATA_PATH = r"C:\Users\tsang\Dataset\dataset_demo\cs2\frames"

MODEL_WEIGHTS = {
    "yolov5n": os.path.join(ROOT, r"local_yolos\yolov5\weights\yolov5n.pt"),
    "yolov5s": os.path.join(ROOT, r"local_yolos\yolov5\weights\yolov5s.pt"),
    "yolov5m": os.path.join(ROOT, r"local_yolos\yolov5\weights\yolov5m.pt"),
}

CONFIG     = "epsilon=70_lambda1=1_lambda2=10"   # config ของ patch
PATCH      = "yolov5m"       # patch ของ experiment ไหน: yolov5s / yolov5n / yolov5m / yolov5nsm
SEED       = 44              # 42 = โฟลเดอร์ไม่มี _seed=, หรือ 43 / 44
MODEL      = "yolov5m"       # โมเดลที่ใช้ตรวจจับ (ensemble เลือกได้ทั้ง n/s/m)

# โมเดล fine-tune ที่จะวาดเพิ่ม (แถวละชุด, ภาพติด patch) | [] = วาดแค่โมเดลเดิม
FT_TAGS    = ["tr20", "tr50"]
FT_RUN_DIR = os.path.join(ROOT, r"local_yolos\yolov5\runs\train")   # cs2_patch_ft_<MODEL>_<tag>\weights\best.pt

N_IMAGES   = 4               # จำนวนภาพที่จะวาด
IMAGE_NAMES = None           # None = สุ่มจาก test split, หรือระบุชื่อไฟล์ เช่น ["frame_0012.png"]
SPLIT_SEED = 42

CONF_THR   = 0.25
IOU_THR    = 0.45
IMG_SIZE   = 640
MAX_NMS    = 30000
MAX_DET    = 10000
TARGET_CLASS = 0             # person / player
DEVICE     = "cuda:0" if torch.cuda.is_available() else "cpu"

# สี (BGR)
COLOR_PLAYER = (0, 0, 255)       # แดง = person
COLOR_OTHER  = (255, 160, 0)     # ฟ้า = คลาสอื่น
DENSITY_FROM = 200               # pre-NMS มีกล่องเกินนี้ -> วาดแบบความหนาแน่น (ยิ่งกล่องซ้อนกันมาก ยิ่งสว่าง)

sys.path.insert(0, YOLO_ROOT)
from models.experimental import attempt_load


# ─── helpers ─────────────────────────────────────────────────
def exp_dir():
    """หาโฟลเดอร์ experiment ใต้ GPU_ROOT รวมโฟลเดอร์ย่อยที่จัดไว้เอง (เช่น gpu\\eps16_lamba2=10\\...)"""
    suffix = "" if SEED == 42 else f"_seed={SEED}"
    name = f"{PATCH}_{CONFIG}{suffix}"
    hits = [os.path.join(r, name) for r, dirs, _ in os.walk(GPU_ROOT) if name in dirs]
    hits = [h for h in hits if os.path.isfile(os.path.join(h, "final_results", "final_patch.pt"))]
    if not hits:
        raise FileNotFoundError(f"ไม่พบ experiment '{name}' (ที่มี final_patch.pt) ใต้ {GPU_ROOT}")
    if len(hits) > 1:
        raise ValueError("พบหลายโฟลเดอร์ชื่อเดียวกัน — ตั้ง GPU_ROOT ให้เจาะจงขึ้น:\n  " + "\n  ".join(hits))
    return hits[0]


def load_patch(d):
    pt = os.path.join(d, "final_results", "final_patch.pt")
    p = torch.load(pt, map_location=DEVICE).float()
    return p.unsqueeze(0) if p.ndim == 3 else p


def pick_images():
    names = sorted(fnmatch.filter(os.listdir(DATA_PATH), '*.png') +
                   fnmatch.filter(os.listdir(DATA_PATH), '*.jpg'))
    if IMAGE_NAMES:
        return list(IMAGE_NAMES)
    idx = list(range(len(names)))
    random.Random(SPLIT_SEED).shuffle(idx)
    test = sorted(idx[int(len(names) * 0.9):])          # test split เดียวกับตอนเทรน
    return [names[i] for i in test[:N_IMAGES]]


def xywh2xyxy(x):
    y = x.clone()
    y[:, 0] = x[:, 0] - x[:, 2] / 2
    y[:, 1] = x[:, 1] - x[:, 3] / 2
    y[:, 2] = x[:, 0] + x[:, 2] / 2
    y[:, 3] = x[:, 1] + x[:, 3] / 2
    return y


def detect(model, x):
    """return (pre-NMS candidates, post-NMS detections), each [n, 6] = xyxy, conf, cls (640-space)"""
    with torch.no_grad():
        out = model(x)
    pred = (out[0] if isinstance(out, (list, tuple)) else out)[0]
    p = pred[pred[:, 4] > CONF_THR]
    if not len(p):
        z = torch.zeros((0, 6))
        return z, z
    scores = p[:, 5:] * p[:, 4:5]
    conf, j = scores.max(1, keepdim=True)
    cand = torch.cat((xywh2xyxy(p[:, :4]), conf, j.float()), 1)[conf.view(-1) > CONF_THR]
    if len(cand) > MAX_NMS:
        cand = cand[cand[:, 4].argsort(descending=True)[:MAX_NMS]]
    keep = torchvision.ops.nms(cand[:, :4] + cand[:, 5:6] * 7680, cand[:, 4], IOU_THR)[:MAX_DET]
    return cand.cpu(), cand[keep].cpu()


def to_bgr(t, w, h):
    """[1,3,640,640] 0..1 -> BGR uint8 at original size"""
    img = (t[0].permute(1, 2, 0).cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
    return cv2.resize(cv2.cvtColor(img, cv2.COLOR_RGB2BGR), (w, h), interpolation=cv2.INTER_LINEAR)


def draw_boxes(img, dets, w, h, alpha=1.0, thickness=1, label=False):
    sx, sy = w / IMG_SIZE, h / IMG_SIZE
    layer = img.copy()
    for x1, y1, x2, y2, conf, cls in dets.tolist():
        color = COLOR_PLAYER if int(cls) == TARGET_CLASS else COLOR_OTHER
        p1 = (int(x1 * sx), int(y1 * sy)); p2 = (int(x2 * sx), int(y2 * sy))
        cv2.rectangle(layer, p1, p2, color, thickness)
        if label:
            cv2.putText(layer, f"{conf:.2f}", (p1[0], max(p1[1] - 3, 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1, cv2.LINE_AA)
    return cv2.addWeighted(layer, alpha, img, 1 - alpha, 0) if alpha < 1 else layer


def draw_density(img, dets, w, h):
    """thousands of boxes: accumulate box outlines, brighter = more boxes overlap there"""
    sx, sy = w / IMG_SIZE, h / IMG_SIZE
    acc = np.zeros((h, w), np.float32)
    for x1, y1, x2, y2 in dets[:, :4].tolist():
        x1 = int(np.clip(x1 * sx, 0, w - 1)); x2 = int(np.clip(x2 * sx, 0, w - 1))
        y1 = int(np.clip(y1 * sy, 0, h - 1)); y2 = int(np.clip(y2 * sy, 0, h - 1))
        acc[y1, x1:x2 + 1] += 1; acc[y2, x1:x2 + 1] += 1
        acc[y1:y2 + 1, x1] += 1; acc[y1:y2 + 1, x2] += 1
    inten = np.log1p(acc) / max(np.log1p(acc.max()), 1e-8)            # 0..1
    color = cv2.applyColorMap((inten * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    a = np.clip(inten * 1.5, 0, 1)[..., None]
    dark = (img * 0.35).astype(np.uint8)
    return (dark * (1 - a) + color * a).astype(np.uint8)


def titled(img, text, sub=""):
    bar = np.full((52, img.shape[1], 3), 30, np.uint8)
    cv2.putText(bar, text, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
    if sub:
        cv2.putText(bar, sub, (10, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def count_text(dets):
    n_player = int((dets[:, 5] == TARGET_CLASS).sum()) if len(dets) else 0
    return f"{len(dets):,} boxes  (player {n_player:,})"


def panel_row(name, base_img, pre, post, w, h):
    return np.hstack([
        titled(base_img, name),
        titled(draw_density(base_img, pre, w, h) if len(pre) > DENSITY_FROM else draw_boxes(base_img, pre, w, h),
               "pre-NMS", count_text(pre) + ("  [density: brighter = more overlap]" if len(pre) > DENSITY_FROM else "")),
        titled(draw_boxes(base_img, post, w, h, thickness=2, label=len(post) <= 150),
               "post-NMS", count_text(post)),
    ])


def save_patch_view(patch_t, clean_t, out_dir):
    """patch as-is, patch amplified, and a zoomed crop before/after"""
    p = patch_t[0].permute(1, 2, 0).cpu().numpy()
    raw = cv2.cvtColor((p * 255).clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    amp = cv2.cvtColor((p / max(p.max(), 1e-8) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    adv = torch.clamp(clean_t + patch_t, 0, 1)
    c = to_bgr(clean_t, IMG_SIZE, IMG_SIZE); a = to_bgr(adv, IMG_SIZE, IMG_SIZE)
    y0, x0, s = IMG_SIZE // 2 - 80, IMG_SIZE // 2 - 80, 160          # crop กลางภาพ ขยาย 4 เท่า
    zc = cv2.resize(c[y0:y0 + s, x0:x0 + s], (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST)
    za = cv2.resize(a[y0:y0 + s, x0:x0 + s], (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST)
    mse = float(((adv - clean_t) ** 2).mean())
    psnr = 10 * np.log10(1 / mse) if mse > 0 else float('inf')
    row1 = np.hstack([titled(raw, "patch (as added)", f"L2={patch_t.norm():.1f}  max={patch_t.max():.3f}"),
                      titled(amp, "patch (amplified)", f"x{1 / max(float(p.max()), 1e-8):.1f} brightness")])
    row2 = np.hstack([titled(zc, "clean (zoom x4)"), titled(za, "with patch (zoom x4)", f"PSNR {psnr:.1f} dB")])
    out = os.path.join(out_dir, "patch_view.png")
    cv2.imwrite(out, np.vstack([row1, row2]))
    return out


def main():
    d = exp_dir()
    out_dir = os.path.join(d, "testing", f"vis_{MODEL}")
    os.makedirs(out_dir, exist_ok=True)
    print(f"Experiment : {os.path.basename(d)}\nModel      : {MODEL}\nDevice     : {DEVICE}")

    model = attempt_load(MODEL_WEIGHTS[MODEL], device=torch.device(DEVICE), fuse=True).eval()
    ft_models = {}
    for tag in FT_TAGS:
        w = os.path.join(FT_RUN_DIR, f"cs2_patch_ft_{MODEL}_{tag}", "weights", "best.pt")
        if not os.path.isfile(w):
            raise FileNotFoundError(f"ไม่พบโมเดล fine-tune: {w}")
        ft_models[tag] = attempt_load(w, device=torch.device(DEVICE), fuse=True).float().eval()   # best.pt = fp16
        print(f"FT {tag:<6}  : {w}")
    patch_t = load_patch(d)

    names = pick_images()
    for i, name in enumerate(names):
        bgr = cv2.imread(os.path.join(DATA_PATH, name))
        h, w = bgr.shape[:2]
        rgb = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
        clean_t = torch.from_numpy(rgb.transpose(2, 0, 1)).float().unsqueeze(0).to(DEVICE) / 255.0
        adv_t = torch.clamp(clean_t + patch_t, 0, 1)

        pre_c, post_c = detect(model, clean_t)
        pre_n, post_n = detect(model, adv_t)

        rows = [
            panel_row("clean | original", to_bgr(clean_t, w, h), pre_c, post_c, w, h),
            panel_row("with patch | original", to_bgr(adv_t, w, h), pre_n, post_n, w, h),
        ]
        ft_txt = ""
        for tag, fm in ft_models.items():
            pre_f, post_f = detect(fm, adv_t)
            rows.append(panel_row(f"with patch | fine-tune {tag}", to_bgr(adv_t, w, h), pre_f, post_f, w, h))
            ft_txt += f" | FT {tag}: pre {len(pre_f)} post {len(post_f)}"
        grid = np.vstack(rows)
        header = titled(np.zeros((0, grid.shape[1], 3), np.uint8),
                        f"{name} | patch: {PATCH} {CONFIG} seed {SEED} | model: {MODEL}",
                        "red = player (person), blue = other classes | pre-NMS > %d boxes shown as density" % DENSITY_FROM)
        out = os.path.join(out_dir, f"{os.path.splitext(name)[0]}_boxes.png")
        cv2.imwrite(out, np.vstack([header, grid]))
        print(f"  [{i + 1}/{len(names)}] {name}: pre-NMS {len(pre_c)} -> {len(pre_n)} | "
              f"post-NMS {len(post_c)} -> {len(post_n)}{ft_txt}  -> {out}")

        if i == 0:
            print(f"  patch view -> {save_patch_view(patch_t, clean_t, out_dir)}")

    print(f"\nDone. ภาพอยู่ที่ {out_dir}")


if __name__ == "__main__":
    main()