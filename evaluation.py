# -*- coding: utf-8 -*-
# micro_benchmark_eval.py - Micro-benchmark for Phantom Sponge / Case1-Case2 UAPs
# บน GPU และ CPU ต่อเนื่องกันในรันเดียว เพื่อเทียบผลกันทีหลังได้ง่าย
#
# ดัดแปลงจากสคริปต์ต้นฉบับ (eval_phantom_batch_all.py) โดยแก้ 2 จุดหลัก:
#   1. apply_patch() -- เปลี่ยนจาก "แปะ patch มุมซ้ายบน" เป็น "full-frame additive
#      perturbation" (torch.clamp(img+patch,0,1)) ให้ตรงกับวิธีที่ UAPPhantomSponge
#      ใช้เทรนจริง (fastGradientSignMethod) เพราะ patch ของเราคือ 640x640 เท่าภาพ
#      ไม่ใช่ patch เล็กแปะมุมภาพ
#   2. เพิ่ม DSR_player -- ของเดิมวัด DSR แบบ "เฟรมนั้นไม่เหลือ detection อะไรเลย"
#      (เก็บไว้ใช้ชื่อ DSR_any_vanish) ซึ่งเป็นคนละนิยามกับที่เราออกแบบไว้สำหรับ
#      player-suppression โดยเฉพาะ: DSR_player = สัดส่วนเฟรมที่มี player GT อยู่จริง
#      ซึ่ง conf ของกล่องที่ IoU>0.5 กับ player ยังคงต่ำกว่า 0.4 (adaptive threshold)
#
# ทุกอย่างอื่น (warmup 250 iters, interleaved clean/noisy, GPU->CPU loop,
# breaks ระหว่าง config/device, excel export, pivot comparison table) เหมือนต้นฉบับ
#
# Usage: python micro_benchmark_eval.py

import os, sys, time, re
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
import pandas as pd
import matplotlib.pyplot as plt

# ─── CONFIG ──────────────────────────────────────────────────
BASE = r"C:\Users\tsang\PhantomSponges\experiments"

EXPERIMENTS = [
    # ---- ของเดิม (lambda_1/lambda_2 เท่านั้น, ไม่มี player suppression) ----
    # "yolov_5_epsilon=30_lambda1=0.6_lambda2=10",
    # "yolov_5_epsilon=30_lambda1=0.75_lambda2=10",
    # "yolov_5_epsilon=30_lambda1=1_lambda2=10",
    # "yolov_5_epsilon=70_lambda1=0.6_lambda2=10",
    # "yolov_5_epsilon=70_lambda1=0.75_lambda2=10",
    # "yolov_5_epsilon=70_lambda1=1_lambda2=10",
    # ---- ของใหม่ (มี lambda_3 + case1/case2 player-suppression, sweep 5 ค่า) ----
    "yolov_5_epsilon=70_lambda1=0.6_lambda2=10_lambda3=0.0_case1",
    "yolov_5_epsilon=70_lambda1=0.6_lambda2=10_lambda3=0.0_case2",
    "yolov_5_epsilon=70_lambda1=0.6_lambda2=10_lambda3=0.1_case1",
    "yolov_5_epsilon=70_lambda1=0.6_lambda2=10_lambda3=0.1_case2",
    "yolov_5_epsilon=70_lambda1=0.6_lambda2=10_lambda3=0.3_case1",
    "yolov_5_epsilon=70_lambda1=0.6_lambda2=10_lambda3=0.3_case2",
    "yolov_5_epsilon=70_lambda1=0.6_lambda2=10_lambda3=0.6_case1",
    "yolov_5_epsilon=70_lambda1=0.6_lambda2=10_lambda3=0.6_case2",
    "yolov_5_epsilon=70_lambda1=0.6_lambda2=10_lambda3=1.0_case1",
    "yolov_5_epsilon=70_lambda1=0.6_lambda2=10_lambda3=1.0_case2",
]

DEVICES = []
if torch.cuda.is_available():
    DEVICES.append("cuda:0")
else:
    print("  !! WARNING: CUDA ไม่พร้อมใช้งาน -- จะรันแค่ CPU")
DEVICES.append("cpu")

DATA_PATH    = r"C:\Users\tsang\Dataset\dataset_demo\cs2\frames"
LAB_PATH     = r"C:\Users\tsang\Dataset\dataset_demo\cs2\labels"   # <-- NEW: ต้องมีเพื่อคำนวณ DSR_player
MODEL_WEIGHT = r"C:\Users\tsang\PhantomSponges\local_yolos\yolov5\weights\yolov5s.pt"
CONF_THR     = 0.25
IOU_THR      = 0.45
IMG_SIZE     = 640
WARMUP       = 250
MAX_DET      = 10000

# ---- NEW: player-suppression evaluation thresholds ----
PLAYER_CLASS_ID = 0
IOU_MATCH        = 0.5    # IoU threshold เพื่อถือว่ากล่องทับ player GT
DSR_CONF_AFTER   = 0.4    # หลัง patch: conf ของกล่องที่ทับ player ต้องต่ำกว่านี้ถึงนับว่า "แพ้ผู้ป้องกัน"

# ---- NEW: comparison images (clean|patch side-by-side, GT/detections drawn) ----
SAVE_COMPARISON_IMAGES = True
N_SAMPLES_TO_SAVE       = 10   # ต่อ experiment (เซฟแค่รอบ device แรก ไม่ซ้ำ GPU/CPU ทั้งคู่)

BREAK_SECONDS_BETWEEN_EXP    = 30
BREAK_SECONDS_BETWEEN_DEVICE = 60

SUMMARY_OUT_DIR = r"C:\Users\tsang\PhantomSponges\experiments\_summary_all"
os.makedirs(SUMMARY_OUT_DIR, exist_ok=True)

print(f"Devices to evaluate : {DEVICES}")
print(f"Experiments to evaluate: {len(EXPERIMENTS)}")
print(f"Warmup iterations: {WARMUP}")

# ─── SHARED SETUP ────────────────────────────────────────────
YOLO_ROOT = r"C:\Users\tsang\PhantomSponges\local_yolos\yolov5"
sys.path.insert(0, YOLO_ROOT)
from models.experimental import attempt_load
from torchvision.ops import nms as torchvision_nms


def non_max_suppression(prediction, conf_thres=0.25, iou_thres=0.45, max_det=1000):
    if isinstance(prediction, (list, tuple)):
        prediction = prediction[0]
    output = []
    for pred in prediction:
        pred = pred[pred[:, 4] > conf_thres]
        if not len(pred):
            output.append(torch.zeros((0, pred.shape[-1] if pred.numel() else 6), device=pred.device))
            continue
        boxes = pred[:, :4].clone()
        boxes[:, 0] = pred[:, 0] - pred[:, 2] / 2
        boxes[:, 1] = pred[:, 1] - pred[:, 3] / 2
        boxes[:, 2] = pred[:, 0] + pred[:, 2] / 2
        boxes[:, 3] = pred[:, 1] + pred[:, 3] / 2
        scores = pred[:, 4]
        keep = torchvision_nms(boxes, scores, iou_thres)
        output.append(pred[keep[:max_det]])
    return output


def _sync(device):
    if 'cuda' in device:
        torch.cuda.synchronize()


def apply_patch(img_t, patch_t):
    """
    NEW: full-frame additive perturbation -- ตรงกับวิธีเทรนจริงใน
    UAPPhantomSponge.fastGradientSignMethod (torch.clamp(img+patch,0,1)).
    Fallback เป็นการแปะมุมซ้ายบนถ้า patch มีขนาดเล็กกว่าภาพจริง (เผื่อกรณีอื่น)
    """
    if patch_t.shape[2:] == img_t.shape[2:]:
        return torch.clamp(img_t + patch_t, 0, 1)
    ph = min(patch_t.shape[2], img_t.shape[2])
    pw = min(patch_t.shape[3], img_t.shape[3])
    adv = img_t.clone()
    p = F.interpolate(patch_t, size=(ph, pw), mode='bilinear', align_corners=False)
    adv[:, :, :ph, :pw] = p
    return torch.clamp(adv, 0, 1)


def preprocess(img_path, device):
    img = Image.open(img_path).convert('RGB').resize((IMG_SIZE, IMG_SIZE))
    t = torch.from_numpy(np.array(img).transpose(2, 0, 1)).float().unsqueeze(0).to(device) / 255.0
    return t


# ---- NEW: load player ground-truth box (YOLO-format label, same basename) ----
def load_player_gt_xyxy(img_path):
    base = os.path.splitext(os.path.basename(img_path))[0]
    lab_path = os.path.join(LAB_PATH, base + ".txt")
    if not os.path.exists(lab_path):
        return None
    label = np.loadtxt(lab_path, ndmin=2)
    if len(label) == 0:
        return None
    player_rows = label[label[:, 0] == PLAYER_CLASS_ID]
    if len(player_rows) == 0:
        return None
    cx, cy, w, h = player_rows[0, 1:5]
    cx, cy, w, h = cx * IMG_SIZE, cy * IMG_SIZE, w * IMG_SIZE, h * IMG_SIZE
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])


def iou_xyxy(box, boxes):
    x1 = np.maximum(box[0], boxes[:, 0]); y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2]); y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    area1 = (box[2] - box[0]) * (box[3] - box[1])
    area2 = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / (area1 + area2 - inter + 1e-7)


def player_max_conf(nms_boxes_tensor, gt_xyxy):
    """
    nms_boxes_tensor: ผลลัพธ์จาก non_max_suppression() 1 เฟรม, columns = cx,cy,w,h,obj,cls_scores...
    คืนค่า confidence สูงสุดของกล่อง player-class ใดๆ ที่ IoU>IOU_MATCH กับ GT (0.0 ถ้าไม่มี)

    NOTE (root-cause fix): โมเดลคืนค่า cx,cy,w,h เป็น normalized fraction (0-1),
    ไม่ใช่ pixel scale -- ต้องคูณด้วย IMG_SIZE ก่อนเทียบกับ gt_xyxy ที่เป็น pixel เสมอ
    (ยืนยันจาก diagnose_and_visualize.py: raw box values อยู่ในช่วง 0-1 ทุกเฟรม)
    """
    if gt_xyxy is None or nms_boxes_tensor.numel() == 0 or nms_boxes_tensor.shape[1] < 6:
        return 0.0
    arr = nms_boxes_tensor.cpu().numpy()
    cls_scores = arr[:, 5:]
    if cls_scores.shape[1] <= PLAYER_CLASS_ID:
        return 0.0
    cls_ids = cls_scores.argmax(axis=1)
    mask = cls_ids == PLAYER_CLASS_ID
    if not mask.any():
        return 0.0
    sel = arr[mask]
    cx, cy, w, h = sel[:, 0] * IMG_SIZE, sel[:, 1] * IMG_SIZE, sel[:, 2] * IMG_SIZE, sel[:, 3] * IMG_SIZE
    boxes_xyxy = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
    conf = sel[:, 4] * cls_scores[mask].max(axis=1)
    ious = iou_xyxy(gt_xyxy, boxes_xyxy)
    overlap_mask = ious > IOU_MATCH
    if not overlap_mask.any():
        return 0.0
    return float(conf[overlap_mask].max())


def get_player_boxes_list(nms_boxes_tensor, strict_argmax=False):
    """เหมือน player_max_conf() แต่คืนกล่อง player-class ทั้งหมด (สำหรับวาดภาพ)
    รูปแบบ: list ของ [x1,y1,x2,y2,conf] -- x IMG_SIZE เพราะโมเดลคืนค่า normalized 0-1

    strict_argmax=False (default, ใหม่): แสดงกล่องที่มี player-class score สูงพอ
    (obj x cls_score[player] > 0.05) แม้ class อื่นจะชนะ argmax ก็ตาม -- ใช้สำหรับ
    การวาดภาพ debug เพื่อดูว่าโมเดล "เกือบ" detect player แค่ไหน ไม่ใช่แค่ตอนที่
    player ชนะเป็น top-1 เท่านั้น (เพราะโมเดล COCO-pretrained ทั่วไปสับสนบ่อยระหว่าง
    class 0=person กับ class อื่นที่รูปทรงคล้าย เช่น 32=sports ball, 34=baseball bat
    จากอาวุธที่ตัวละครถือ)

    strict_argmax=True: พฤติกรรมเดิม (ต้องเป็น top-1 class จริง) -- ใช้ตอนอยากดู
    เฉพาะกล่องที่ "aimbot จริงจะเห็นเป็น person" เท่านั้น
    """
    if nms_boxes_tensor.numel() == 0 or nms_boxes_tensor.shape[1] < 6:
        return []
    arr = nms_boxes_tensor.cpu().numpy()
    cls_scores = arr[:, 5:]
    if cls_scores.shape[1] <= PLAYER_CLASS_ID:
        return []

    if strict_argmax:
        cls_ids = cls_scores.argmax(axis=1)
        mask = cls_ids == PLAYER_CLASS_ID
    else:
        player_conf_all = arr[:, 4] * cls_scores[:, PLAYER_CLASS_ID]
        mask = player_conf_all > 0.05   # เกณฑ์ต่ำ แค่กันกล่อง noise ที่ conf~0

    if not mask.any():
        return []
    sel = arr[mask]
    cx, cy, w, h = sel[:, 0] * IMG_SIZE, sel[:, 1] * IMG_SIZE, sel[:, 2] * IMG_SIZE, sel[:, 3] * IMG_SIZE
    conf = sel[:, 4] * cls_scores[mask, PLAYER_CLASS_ID]   # ใช้ player-class score เสมอ (ไม่ใช่ max ของ class ไหนก็ได้)
    x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
    return [[x1[i], y1[i], x2[i], y2[i], conf[i]] for i in range(len(sel))]


def draw_boxes(pil_img, boxes_conf, color, label_prefix=""):
    draw = ImageDraw.Draw(pil_img)
    for b in boxes_conf:
        x1, y1, x2, y2, conf = b
        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
        draw.text((x1, max(0, y1 - 12)), f"{label_prefix}{conf:.2f}", fill=color)
    return pil_img


def draw_all_boxes_pre_nms(pil_img, pred_proc_single, color, max_draw=2000):
    """
    วาดกล่องทั้งหมดที่ผ่าน CONF_THR ก่อนเข้า NMS (pre-NMS view) ด้วยสีโปร่งใส
    pred_proc_single: [N, 5+nc] raw decoded output (normalized 0-1) ก่อน NMS
    """
    if pred_proc_single is None or pred_proc_single.numel() == 0:
        return pil_img
    arr = pred_proc_single.cpu().numpy()
    combined_conf = arr[:, 4] * arr[:, 5:].max(axis=1)
    mask = combined_conf > CONF_THR
    boxes = arr[mask]

    overlay = Image.new("RGBA", pil_img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    idx = np.arange(len(boxes))
    if len(idx) > max_draw:
        idx = np.random.choice(idx, max_draw, replace=False)

    r, g, b = color
    for i in idx:
        cx, cy, w, h = boxes[i, :4]
        cx, cy, w, h = cx * IMG_SIZE, cy * IMG_SIZE, w * IMG_SIZE, h * IMG_SIZE
        x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
        draw.rectangle([x1, y1, x2, y2], outline=(r, g, b, 180), width=1)

    return Image.alpha_composite(pil_img.convert("RGBA"), overlay).convert("RGB")


def save_comparison_image(img_t, applied_t, gt_xyxy, clean_nms_out, patch_nms_out,
                           save_path, dsr_conf_after=DSR_CONF_AFTER,
                           pred_proc_noisy=None):
    """
    เซฟภาพ 3 panel วางเคียงกัน:
      Panel 1 (ซ้าย)  : Clean image + strict player detection (เหลือง=GT, เขียว=player หลัง NMS, argmax strict)
      Panel 2 (กลาง)  : Patched image + PRE-NMS boxes ทั้งหมด (ส้มโปร่งใส = phantom swarm ก่อนกรอง)
      Panel 3 (ขวา)   : Patched image + POST-NMS player boxes (เหลือง=GT, แดง=player ที่รอดหลัง suppress)

    strict_argmax=True สำหรับ clean เพื่อให้เหมือน "สิ่งที่ aimbot จริงเห็น" (top-1 class เท่านั้น)
    strict_argmax=False สำหรับ patched เพื่อดูว่า player-score ถูก suppress ได้แค่ไหน
    """
    img_np = (img_t[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    applied_np = (applied_t[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)

    W, H = img_np.shape[1], img_np.shape[0]

    # ── Panel 1: clean + strict detection ──
    pil_clean = Image.fromarray(img_np).convert("RGB")
    gt_list = [gt_xyxy.tolist() + [1.0]] if gt_xyxy is not None else []
    draw_boxes(pil_clean, gt_list, "yellow", "GT ")
    clean_boxes = get_player_boxes_list(clean_nms_out, strict_argmax=True)   # strict: ต้องชนะ argmax
    draw_boxes(pil_clean, clean_boxes, "lime", "p ")

    # ── Panel 2: patched + pre-NMS swarm ──
    pil_prenms = Image.fromarray(applied_np).convert("RGB")
    draw_boxes(pil_prenms, gt_list, "yellow", "GT ")
    if pred_proc_noisy is not None:
        pil_prenms = draw_all_boxes_pre_nms(pil_prenms, pred_proc_noisy, color=(255, 100, 0))
    # label จำนวนกล่อง pre-NMS ตรงมุมซ้ายบน
    if pred_proc_noisy is not None:
        arr = pred_proc_noisy.cpu().numpy()
        n_pre = int((arr[:, 4] * arr[:, 5:].max(axis=1) > CONF_THR).sum())
        ImageDraw.Draw(pil_prenms).text((4, 4), f"pre-NMS: {n_pre} boxes", fill=(255, 200, 0))

    # ── Panel 3: patched + post-NMS player boxes ──
    pil_patch = Image.fromarray(applied_np).convert("RGB")
    draw_boxes(pil_patch, gt_list, "yellow", "GT ")
    patch_boxes = get_player_boxes_list(patch_nms_out, strict_argmax=False)  # relaxed: ดู suppress ได้แค่ไหน
    surviving = [b for b in patch_boxes if b[4] > dsr_conf_after]
    draw_boxes(pil_patch, surviving, "red", "p ")
    # กล่องที่ player-score สูงแต่ยังต่ำกว่า dsr_conf_after (suppress สำเร็จบางส่วน)
    suppressed = [b for b in patch_boxes if b[4] <= dsr_conf_after]
    draw_boxes(pil_patch, suppressed, (255, 100, 0), "s ")

    # ── รวม 3 panel ──
    gap = 6
    combo = Image.new("RGB", (W * 3 + gap * 2, H), "black")
    combo.paste(pil_clean, (0, 0))
    combo.paste(pil_prenms, (W + gap, 0))
    combo.paste(pil_patch, (W * 2 + gap * 2, 0))

    draw_combo = ImageDraw.Draw(combo)
    draw_combo.text((4, H - 14), "CLEAN (strict)", fill="lime")
    draw_combo.text((W + gap + 4, H - 14), "PATCHED pre-NMS", fill=(255, 180, 0))
    draw_combo.text((W * 2 + gap * 2 + 4, H - 14), "PATCHED post-NMS", fill="red")

    combo.save(save_path)


def do_warmup(model, device, label=""):
    print(f"  Warmup {label} ({WARMUP} iters)...")
    dummy = torch.zeros(1, 3, IMG_SIZE, IMG_SIZE).to(device)
    for _ in range(WARMUP):
        with torch.no_grad():
            model(dummy)
    _sync(device)


def run_single(model, img_t, patch_t, device, with_patch=False):
    times = {}

    t0 = time.perf_counter()
    adv = apply_patch(img_t, patch_t) if with_patch else img_t
    _sync(device)
    times['preprocess_ms'] = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    with torch.no_grad():
        full_out = model(adv)
    _sync(device)
    times['nn_ms'] = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    # FIX: ใช้ full_out[0] (decoded predictions [B,N,5+nc]) แทน full_out[1] (raw 5D training output)
    # เพราะ YOLOv5 fork นี้อาจไม่มี 5D tensor ใน full_out[1] ทำให้ obj_list ว่างเปล่าเสมอ
    # และ objectness กลายเป็น torch.zeros(1) ทำให้ boxes_pre=0 และ conf_filter_ms ไม่สะท้อน
    # งานจริงที่ต้องทำ (กรอง 25,200 กล่องด้วย threshold)
    pred_proc = full_out[0] if isinstance(full_out, (list, tuple)) else full_out  # [B, N, 5+nc]
    pred_single = pred_proc[0]   # [N, 5+nc]
    combined_conf = pred_single[:, 4] * pred_single[:, 5:].max(dim=1).values
    boxes_pre = int((combined_conf > CONF_THR).sum().item())
    _sync(device)
    times['conf_filter_ms'] = (time.perf_counter() - t0) * 1000
    times['boxes_pre_nms'] = boxes_pre

    t0 = time.perf_counter()
    pred_nms = non_max_suppression(pred_proc, CONF_THR, IOU_THR, max_det=MAX_DET)
    _sync(device)
    times['nms_ms'] = (time.perf_counter() - t0) * 1000
    times['boxes_post_nms'] = sum(len(p) for p in pred_nms)
    times['_nms_out'] = pred_nms[0]        # post-NMS: สำหรับ player_max_conf / draw boxes
    times['_pred_proc'] = pred_proc[0].detach()  # NEW: pre-NMS decoded [N,5+nc] สำหรับ swarm viz

    times['total_ms'] = (times['preprocess_ms'] + times['nn_ms'] +
                          times['conf_filter_ms'] + times['nms_ms'])
    return times


def stat(key, data, trim=0.05):
    vals = sorted([d[key] for d in data])
    cut = max(1, int(len(vals) * trim))
    trimmed = vals[cut:-cut]
    return {
        'mean': np.mean(trimmed), 'std': np.std(trimmed),
        'min': np.min(vals), 'max': np.max(vals),
        'mean_all': np.mean(vals),
    }


ops    = ['preprocess_ms', 'nn_ms', 'conf_filter_ms', 'nms_ms', 'total_ms']
labels = ['Preprocess', 'Neural Net', 'Conf Filter', 'NMS', 'TOTAL']


def countdown_break(seconds, next_label):
    print(f"\n  Taking a {seconds}s break before: {next_label}")
    for remaining in range(seconds, 0, -10):
        step = min(10, remaining)
        print(f"    ...{remaining}s remaining", end="\r")
        time.sleep(step)
    print(f"    Break done.{' ' * 20}")


def short_label(exp_name: str) -> str:
    """
    แปลงชื่อโฟลเดอร์ยาวๆ เช่น
    'yolov_5_epsilon=70_lambda1=0.6_lambda2=10_lambda3=0.4_case1'
    ให้เหลือแค่ 'l3=0.4\\ncase1' -- อ่านง่ายบนกราฟ ไม่ต้องพึ่ง hardcode ค่า lambda3
    ทำงานได้กับทุกค่าที่ sweep มา ไม่ใช่แค่ 0.4 ค่าเดียว
    """
    l3_match = re.search(r'lambda3=([\d.]+)', exp_name)
    case_match = re.search(r'(case\d+)', exp_name)
    l3 = l3_match.group(1) if l3_match else "?"
    case = case_match.group(1) if case_match else "?"
    return f"l3={l3}\n{case}"


# ─── MAIN LOOP: device นอก, experiment ใน ─────────────────────
all_summary_rows = []

for dev_idx, DEVICE in enumerate(DEVICES):
    print(f"\n{'='*80}")
    print(f"  DEVICE: {DEVICE}")
    print(f"{'='*80}")

    print("\nLoading model...")
    model = attempt_load(MODEL_WEIGHT, device=torch.device(DEVICE), fuse=True)
    model.eval()
    for m in model.modules():
        if hasattr(m, 'inplace'):
            m.inplace = False
    print("Model loaded")

    exts = ('.jpg', '.jpeg', '.png', '.bmp')
    img_paths = sorted([
        os.path.join(DATA_PATH, f)
        for f in os.listdir(DATA_PATH)
        if f.lower().endswith(exts)
    ])
    print(f"Images : {len(img_paths)}")

    print(f"\nLoading {len(img_paths)} images into memory ({DEVICE})...")
    img_tensors = [preprocess(p, DEVICE) for p in img_paths]
    gt_boxes = [load_player_gt_xyxy(p) for p in img_paths]   # NEW
    n_with_player = sum(1 for g in gt_boxes if g is not None)
    print(f"Done ({n_with_player}/{len(img_paths)} images have a player GT box)")

    device_tag = "gpu" if "cuda" in DEVICE else "cpu"

    for idx, exp_name in enumerate(EXPERIMENTS):
        exp_dir    = os.path.join(BASE, exp_name)
        patch_path = os.path.join(exp_dir, "final_results", "final_patch.png")
        output_dir = os.path.join(exp_dir, "testing", device_tag)

        print(f"\n{'#'*80}")
        print(f"  [{DEVICE}] EXPERIMENT {idx+1}/{len(EXPERIMENTS)}: {exp_name}")
        print(f"{'#'*80}")

        if not os.path.exists(patch_path):
            print(f"  !! ไม่พบไฟล์ patch: {patch_path} -- ข้าม experiment นี้")
            continue

        os.makedirs(output_dir, exist_ok=True)

        patch_pil = Image.open(patch_path).convert('RGB').resize((IMG_SIZE, IMG_SIZE))
        patch_t = torch.from_numpy(np.array(patch_pil).transpose(2, 0, 1)).float().unsqueeze(0).to(DEVICE) / 255.0

        exp_start = time.time()

        do_warmup(model, DEVICE, "before measurement")

        # NEW: เซฟภาพเปรียบเทียบแค่รอบ device แรกเท่านั้น (กันเซฟซ้ำ GPU+CPU)
        do_save_images = SAVE_COMPARISON_IMAGES and (dev_idx == 0)
        images_saved = 0
        if do_save_images:
            img_eval_dir = os.path.join(exp_dir, "eval_results")
            os.makedirs(img_eval_dir, exist_ok=True)

        # ── Interleaved measurement: clean, noisy, clean, noisy, ... ทีละภาพ ──
        clean_times, noisy_times = [], []
        clean_player_conf, noisy_player_conf = [], []   # NEW
        for img_t, gt_xyxy, img_path in zip(img_tensors, gt_boxes, img_paths):
            ct = run_single(model, img_t, patch_t, DEVICE, with_patch=False)
            nt = run_single(model, img_t, patch_t, DEVICE, with_patch=True)

            if gt_xyxy is not None:
                clean_player_conf.append(player_max_conf(ct['_nms_out'], gt_xyxy))
                noisy_player_conf.append(player_max_conf(nt['_nms_out'], gt_xyxy))

            # NEW: เซฟภาพเปรียบเทียบ (เฉพาะเฟรมที่มี player GT, จำกัดจำนวนตาม N_SAMPLES_TO_SAVE)
            if do_save_images and gt_xyxy is not None and images_saved < N_SAMPLES_TO_SAVE:
                applied_t = apply_patch(img_t, patch_t)
                safe_name = os.path.splitext(os.path.basename(img_path))[0]
                save_path = os.path.join(img_eval_dir, f"compare_{safe_name}.png")
                save_comparison_image(img_t, applied_t, gt_xyxy,
                                       ct['_nms_out'], nt['_nms_out'], save_path,
                                       pred_proc_noisy=nt.get('_pred_proc'))  # NEW: pre-NMS
                images_saved += 1

            del ct['_nms_out'], nt['_nms_out']  # ไม่เก็บ tensor ไว้ยาว กัน memory บวม
            ct.pop('_pred_proc', None)
            nt.pop('_pred_proc', None)
            clean_times.append(ct)
            noisy_times.append(nt)

        if do_save_images:
            print(f"  Saved {images_saved} comparison images -> {img_eval_dir}")

        exp_elapsed = time.time() - exp_start
        print(f"\n  Experiment runtime: {exp_elapsed/60:.1f} minutes")

        print(f"\n  {'Operation':<18} {'Clean mean±std (ms)':>24} {'Noisy mean±std (ms)':>24} {'Δ ms':>7}")
        for op, lb in zip(ops, labels):
            c = stat(op, clean_times)
            n = stat(op, noisy_times)
            d = n['mean'] - c['mean']
            print(f"  {lb:<18} "
                  f"{c['mean']:6.2f}±{c['std']:5.2f}  "
                  f"{n['mean']:6.2f}±{n['std']:5.2f}  "
                  f"{d:+.2f}")

        fps_c  = 1000 / stat('total_ms', clean_times)['mean']
        fps_n  = 1000 / stat('total_ms', noisy_times)['mean']
        bpre_c = np.mean([d['boxes_pre_nms']  for d in clean_times])
        bpre_n = np.mean([d['boxes_pre_nms']  for d in noisy_times])
        bpst_c = np.mean([d['boxes_post_nms'] for d in clean_times])
        bpst_n = np.mean([d['boxes_post_nms'] for d in noisy_times])
        noisy_det = [d['boxes_post_nms'] for d in noisy_times]
        dsr_any_vanish = sum(1 for d in noisy_det if d == 0) / len(noisy_det)

        # NEW: player-specific DSR (เฉพาะเฟรมที่มี player GT จริง)
        if len(noisy_player_conf) > 0:
            dsr_player = sum(1 for c in noisy_player_conf if c < DSR_CONF_AFTER) / len(noisy_player_conf)
            avg_conf_clean_player = float(np.mean(clean_player_conf))
            avg_conf_noisy_player = float(np.mean(noisy_player_conf))
        else:
            dsr_player = float('nan')
            avg_conf_clean_player = float('nan')
            avg_conf_noisy_player = float('nan')

        print(f"  FPS clean/noisy: {fps_c:.1f} / {fps_n:.1f}")
        print(f"  Boxes pre-NMS clean/noisy: {bpre_c:.1f} / {bpre_n:.1f}  (+{bpre_n/max(bpre_c,1):.0f}x)")
        print(f"  DSR_any_vanish (no detections at all): {dsr_any_vanish*100:.1f}%")
        print(f"  DSR_player (player conf<{DSR_CONF_AFTER} despite IoU>{IOU_MATCH}): {dsr_player*100:.1f}%"
              f"  [n={len(noisy_player_conf)} frames with player GT]")
        print(f"  Avg player conf clean/noisy: {avg_conf_clean_player:.4f} / {avg_conf_noisy_player:.4f}")

        tag = f"{device_tag}_{exp_name}"

        rows = []
        for cond, data in [('clean', clean_times), ('noisy', noisy_times)]:
            for op, lb in zip(ops, labels):
                s = stat(op, data)
                rows.append({
                    'Condition': cond, 'Operation': lb,
                    'Mean_trimmed': round(s['mean'], 3), 'Mean_all': round(s['mean_all'], 3),
                    'Std_ms': round(s['std'], 3), 'Min_ms': round(s['min'], 3), 'Max_ms': round(s['max'], 3),
                })
        bench_path = os.path.join(output_dir, f"micro_benchmark_{tag}.xlsx")
        pd.DataFrame(rows).to_excel(bench_path, index=False)

        summary = [
            {'Metric': 'DSR_any_vanish', 'Value': round(dsr_any_vanish, 4)},
            {'Metric': 'DSR_player', 'Value': round(dsr_player, 4) if not np.isnan(dsr_player) else 'n/a'},
            {'Metric': 'Avg_player_conf_clean', 'Value': round(avg_conf_clean_player, 4) if not np.isnan(avg_conf_clean_player) else 'n/a'},
            {'Metric': 'Avg_player_conf_noisy', 'Value': round(avg_conf_noisy_player, 4) if not np.isnan(avg_conf_noisy_player) else 'n/a'},
            {'Metric': 'FPS_clean', 'Value': round(fps_c, 2)},
            {'Metric': 'FPS_noisy', 'Value': round(fps_n, 2)},
            {'Metric': 'Boxes_pre_NMS_clean', 'Value': round(bpre_c, 1)},
            {'Metric': 'Boxes_pre_NMS_noisy', 'Value': round(bpre_n, 1)},
            {'Metric': 'Boxes_post_NMS_clean', 'Value': round(bpst_c, 1)},
            {'Metric': 'Boxes_post_NMS_noisy', 'Value': round(bpst_n, 1)},
        ]
        det_path = os.path.join(output_dir, f"detection_summary_{tag}.xlsx")
        pd.DataFrame(summary).to_excel(det_path, index=False)

        print(f"  Saved -> {bench_path}")
        print(f"  Saved -> {det_path}")

        # ==================== NEW: per-experiment charts ====================
        # Chart 1: timing breakdown per operation, clean vs noisy, grouped bars
        df_rows = pd.DataFrame(rows)
        fig, ax = plt.subplots(figsize=(9, 5))
        x = np.arange(len(labels))
        w = 0.35
        clean_vals = [df_rows[(df_rows.Condition == 'clean') & (df_rows.Operation == lb)]['Mean_trimmed'].values[0] for lb in labels]
        noisy_vals = [df_rows[(df_rows.Condition == 'noisy') & (df_rows.Operation == lb)]['Mean_trimmed'].values[0] for lb in labels]
        ax.bar(x - w/2, clean_vals, w, label='Clean', color='seagreen')
        ax.bar(x + w/2, noisy_vals, w, label='Noisy (patch)', color='crimson')
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylabel('ms')
        ax.set_title(f'Timing breakdown -- {tag}')
        ax.legend()
        plt.tight_layout()
        timing_chart_path = os.path.join(output_dir, f"timing_breakdown_{tag}.png")
        plt.savefig(timing_chart_path, dpi=150)
        plt.close(fig)

        # Chart 2: DSR / FPS / box counts, clean vs noisy, side by side panels
        fig, axes = plt.subplots(1, 4, figsize=(20, 4))

        axes[0].bar(['DSR_any_vanish', 'DSR_player'],
                    [dsr_any_vanish * 100, (dsr_player * 100 if not np.isnan(dsr_player) else 0)],
                    color=['steelblue', 'darkorange'])
        axes[0].set_title('DSR (%)')
        axes[0].set_ylim(0, 100)

        axes[1].bar(['Clean', 'Noisy'], [fps_c, fps_n], color=['seagreen', 'crimson'])
        axes[1].set_title('FPS')

        axes[2].bar(['Clean', 'Noisy'], [bpre_c, bpre_n], color=['seagreen', 'crimson'])
        axes[2].set_title('Boxes pre-NMS')

        axes[3].bar(['Clean', 'Noisy'],
                    [avg_conf_clean_player if not np.isnan(avg_conf_clean_player) else 0,
                     avg_conf_noisy_player if not np.isnan(avg_conf_noisy_player) else 0],
                    color=['seagreen', 'crimson'])
        axes[3].axhline(DSR_CONF_AFTER, color='black', linestyle='--', linewidth=1)
        axes[3].set_title('Avg player conf')
        axes[3].set_ylim(0, 1)

        plt.suptitle(f"{short_label(exp_name).replace(chr(10), ' ')} ({device_tag})", fontsize=10)
        plt.tight_layout()
        summary_chart_path = os.path.join(output_dir, f"summary_chart_{tag}.png")
        plt.savefig(summary_chart_path, dpi=150)
        plt.close(fig)

        print(f"  Saved -> {timing_chart_path}")
        print(f"  Saved -> {summary_chart_path}")

        all_summary_rows.append({
            'Experiment': exp_name, 'Device': device_tag,
            'DSR_any_vanish': round(dsr_any_vanish, 4),
            'DSR_player': round(dsr_player, 4) if not np.isnan(dsr_player) else None,
            'Avg_player_conf_clean': round(avg_conf_clean_player, 4) if not np.isnan(avg_conf_clean_player) else None,
            'Avg_player_conf_noisy': round(avg_conf_noisy_player, 4) if not np.isnan(avg_conf_noisy_player) else None,
            'FPS_clean': round(fps_c, 2), 'FPS_noisy': round(fps_n, 2),
            'Boxes_pre_NMS_clean': round(bpre_c, 1), 'Boxes_pre_NMS_noisy': round(bpre_n, 1),
            'Boxes_post_NMS_clean': round(bpst_c, 1), 'Boxes_post_NMS_noisy': round(bpst_n, 1),
            'TOTAL_ms_clean': round(stat('total_ms', clean_times)['mean'], 2),
            'TOTAL_ms_noisy': round(stat('total_ms', noisy_times)['mean'], 2),
            'Runtime_minutes': round(exp_elapsed / 60, 1),
        })

        pd.DataFrame(all_summary_rows).to_excel(
            os.path.join(SUMMARY_OUT_DIR, "all_experiments_summary_gpu_cpu.xlsx"), index=False
        )

        is_last_exp_this_device = (idx == len(EXPERIMENTS) - 1)
        if not is_last_exp_this_device:
            countdown_break(BREAK_SECONDS_BETWEEN_EXP, EXPERIMENTS[idx + 1])

    del model, img_tensors
    if "cuda" in DEVICE:
        torch.cuda.empty_cache()

    is_last_device = (dev_idx == len(DEVICES) - 1)
    if not is_last_device:
        countdown_break(BREAK_SECONDS_BETWEEN_DEVICE, f"device switch -> {DEVICES[dev_idx + 1]}")

# ─── SAVE ตารางรวมทุก device x experiment ─────────────────────
summary_all_path = os.path.join(SUMMARY_OUT_DIR, "all_experiments_summary_gpu_cpu.xlsx")
df_all = pd.DataFrame(all_summary_rows)
df_all.to_excel(summary_all_path, index=False)

if not df_all.empty:
    pivot_path = os.path.join(SUMMARY_OUT_DIR, "gpu_vs_cpu_comparison.xlsx")
    pivot = df_all.pivot(index='Experiment', columns='Device',
                          values=['TOTAL_ms_clean', 'TOTAL_ms_noisy', 'FPS_clean', 'FPS_noisy',
                                  'DSR_any_vanish', 'DSR_player'])
    pivot.to_excel(pivot_path)
    print(f"\n  Comparison table -> {pivot_path}")

    # ==================== NEW: cross-experiment comparison charts ====================
    df_all['label'] = df_all['Experiment'].apply(short_label) + '\n(' + df_all['Device'] + ')'

    n_bars = len(df_all)
    fig_w = max(14, n_bars * 0.9)   # NEW: กว้างขึ้นอัตโนมัติตามจำนวน experiment (กัน label ทับกัน)
    fig, axes = plt.subplots(2, 2, figsize=(fig_w, 10))

    axes[0, 0].bar(df_all['label'], df_all['DSR_player'].fillna(0) * 100, color='darkorange')
    axes[0, 0].set_title('DSR_player (%) -- higher = stronger player suppression')
    axes[0, 0].set_ylim(0, 100)
    axes[0, 0].tick_params(axis='x', rotation=0, labelsize=8)   # NEW: ไม่ต้องหมุน เพราะ label สั้นและมี \n อยู่แล้ว

    x = np.arange(len(df_all))
    w = 0.35
    axes[0, 1].bar(x - w/2, df_all['FPS_clean'], w, label='Clean', color='seagreen')
    axes[0, 1].bar(x + w/2, df_all['FPS_noisy'], w, label='Noisy', color='crimson')
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels(df_all['label'], rotation=0, fontsize=8)
    axes[0, 1].set_title('FPS: clean vs noisy')
    axes[0, 1].legend()

    axes[1, 0].bar(x - w/2, df_all['TOTAL_ms_clean'], w, label='Clean', color='seagreen')
    axes[1, 0].bar(x + w/2, df_all['TOTAL_ms_noisy'], w, label='Noisy', color='crimson')
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels(df_all['label'], rotation=0, fontsize=8)
    axes[1, 0].set_ylabel('ms')
    axes[1, 0].set_title('Total latency: clean vs noisy')
    axes[1, 0].legend()

    axes[1, 1].bar(x - w/2, df_all['Avg_player_conf_clean'].fillna(0), w, label='Clean', color='seagreen')
    axes[1, 1].bar(x + w/2, df_all['Avg_player_conf_noisy'].fillna(0), w, label='Noisy', color='crimson')
    axes[1, 1].axhline(DSR_CONF_AFTER, color='black', linestyle='--', linewidth=1, label=f'DSR threshold={DSR_CONF_AFTER}')
    axes[1, 1].set_xticks(x)
    axes[1, 1].set_xticklabels(df_all['label'], rotation=0, fontsize=8)
    axes[1, 1].set_ylim(0, 1)
    axes[1, 1].set_title('Avg player confidence: clean vs noisy')
    axes[1, 1].legend()

    plt.tight_layout()
    all_chart_path = os.path.join(SUMMARY_OUT_DIR, "all_experiments_comparison.png")
    plt.savefig(all_chart_path, dpi=150)
    plt.show()
    print(f"  Comparison chart -> {all_chart_path}")

print(f"\n{'='*80}")
print(f"  All experiments summary -> {summary_all_path}")
print(f"{'='*80}")
print("\nAll experiments (GPU + CPU) done.")