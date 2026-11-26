# -*- coding: utf-8 -*-
# eval_phantom_batch_all.py - Evaluate multiple Phantom Sponges experiments
# บน GPU และ CPU ต่อเนื่องกันในรันเดียว เพื่อเทียบผลกันทีหลังได้ง่าย
#
# แก้ไขจากเวอร์ชันเดิม:
#   1. รันทั้ง GPU และ CPU ในสคริปต์เดียว (ไม่ต้องรันแยก 2 ไฟล์)
#   2. Interleaved measurement: วัด clean/noisy สลับกันทีละภาพ
#      แทนที่จะวัด clean ทั้งชุดแล้วค่อยวัด noisy ทั้งชุด
#      ลดผลกระทบจาก GPU clock ramp-up / thermal drift ระหว่าง 2 condition
#   3. WARMUP เพิ่มจาก 50 -> 250 iterations ให้ GPU/CPU ถึง steady-state ก่อนวัดจริง
#   4. เซฟไฟล์รวมเปรียบเทียบ GPU vs CPU ต่อ config ไว้ด้วย
#
# Usage: python eval_phantom_batch_all.py

import os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import pandas as pd

# ─── CONFIG ──────────────────────────────────────────────────
BASE = r"C:\Users\tsang\PhantomSponges\experiments"

EXPERIMENTS = [
    "yolov_5_epsilon=30_lambda1=0.6_lambda2=10",
    # "yolov_5_epsilon=30_lambda1=0.75_lambda2=10",
    # "yolov_5_epsilon=30_lambda1=1_lambda2=10",
    # "yolov_5_epsilon=70_lambda1=0.6_lambda2=10",
    # "yolov_5_epsilon=70_lambda1=0.75_lambda2=10",
    # "yolov_5_epsilon=70_lambda1=1_lambda2=10",
]

DEVICES = []
if torch.cuda.is_available():
    DEVICES.append("cuda:0")
else:
    print("  !! WARNING: CUDA ไม่พร้อมใช้งาน -- จะรันแค่ CPU")
DEVICES.append("cpu")

DATA_PATH    = r"C:\Users\tsang\Dataset\dataset_demo\cs2\frames"
MODEL_WEIGHT = r"C:\Users\tsang\PhantomSponges\local_yolos\yolov5\weights\yolov5s.pt"
CONF_THR     = 0.25
IOU_THR      = 0.45
IMG_SIZE     = 640
WARMUP       = 250          # ← เพิ่มจาก 50 เป็น 250
MAX_DET      = 10000

BREAK_SECONDS_BETWEEN_EXP    = 30   # พักระหว่าง config
BREAK_SECONDS_BETWEEN_DEVICE = 60   # พักระหว่างเปลี่ยน device (GPU -> CPU หรือกลับกัน) นานกว่า

SUMMARY_OUT_DIR = r"C:\Users\tsang\PhantomSponges\experiments\_summary_all"
os.makedirs(SUMMARY_OUT_DIR, exist_ok=True)

print(f"Devices to evaluate : {DEVICES}")
print(f"Experiments to evaluate: {len(EXPERIMENTS)}")
print(f"Warmup iterations: {WARMUP}")

# ─── SHARED SETUP (โมเดล/nms function ไม่ผูกกับ device ยังโหลดใหม่ต่อ device) ──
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
            output.append(torch.zeros((0, 6), device=pred.device))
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
    """แปะ patch ที่มุมซ้ายบนของภาพ (แทนที่พิกเซลเดิม)"""
    ph = min(patch_t.shape[2], img_t.shape[2])
    pw = min(patch_t.shape[3], img_t.shape[3])
    adv = img_t.clone()
    p = F.interpolate(patch_t, size=(ph, pw), mode='bilinear', align_corners=False)
    adv[:, :, :ph, :pw] = p
    return adv


def preprocess(img_path, device):
    img = Image.open(img_path).convert('RGB').resize((IMG_SIZE, IMG_SIZE))
    t = torch.from_numpy(np.array(img).transpose(2, 0, 1)).float().unsqueeze(0).to(device) / 255.0
    return t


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
    raw_list = full_out[1] if (isinstance(full_out, (list, tuple)) and len(full_out) >= 2) else full_out
    obj_list = []
    if isinstance(raw_list, (list, tuple)):
        for r in raw_list:
            if isinstance(r, torch.Tensor) and r.ndim == 5:
                obj_list.append(torch.sigmoid(r[..., 4]).reshape(-1))
    objectness = torch.cat(obj_list) if obj_list else torch.zeros(1)
    boxes_pre = int((objectness > CONF_THR).sum().item())
    _sync(device)
    times['conf_filter_ms'] = (time.perf_counter() - t0) * 1000
    times['boxes_pre_nms'] = boxes_pre

    t0 = time.perf_counter()
    pred_proc = full_out[0] if isinstance(full_out, (list, tuple)) else full_out
    pred_nms = non_max_suppression(pred_proc, CONF_THR, IOU_THR, max_det=MAX_DET)
    _sync(device)
    times['nms_ms'] = (time.perf_counter() - t0) * 1000
    times['boxes_post_nms'] = sum(len(p) for p in pred_nms)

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


# ─── MAIN LOOP: device นอก, experiment ใน ─────────────────────
all_summary_rows = []   # รวมทั้ง gpu และ cpu ไว้ในตารางเดียว เทียบกันได้ทีหลังง่าย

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
    print("Done")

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

        # ── Interleaved measurement: clean, noisy, clean, noisy, ... ทีละภาพ ──
        clean_times, noisy_times = [], []
        for img_t in img_tensors:
            clean_times.append(run_single(model, img_t, patch_t, DEVICE, with_patch=False))
            noisy_times.append(run_single(model, img_t, patch_t, DEVICE, with_patch=True))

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
        dsr = sum(1 for d in noisy_det if d == 0) / len(noisy_det)

        print(f"  FPS clean/noisy: {fps_c:.1f} / {fps_n:.1f}")
        print(f"  Boxes pre-NMS clean/noisy: {bpre_c:.1f} / {bpre_n:.1f}  (+{bpre_n/max(bpre_c,1):.0f}x)")
        print(f"  DSR: {dsr*100:.1f}%")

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
            {'Metric': 'DSR', 'Value': round(dsr, 4)},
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

        all_summary_rows.append({
            'Experiment': exp_name, 'Device': device_tag,
            'DSR': round(dsr, 4), 'FPS_clean': round(fps_c, 2), 'FPS_noisy': round(fps_n, 2),
            'Boxes_pre_NMS_clean': round(bpre_c, 1), 'Boxes_pre_NMS_noisy': round(bpre_n, 1),
            'Boxes_post_NMS_clean': round(bpst_c, 1), 'Boxes_post_NMS_noisy': round(bpst_n, 1),
            'TOTAL_ms_clean': round(stat('total_ms', clean_times)['mean'], 2),
            'TOTAL_ms_noisy': round(stat('total_ms', noisy_times)['mean'], 2),
            'Runtime_minutes': round(exp_elapsed / 60, 1),
        })

        # เซฟไฟล์รวมทุกครั้งที่ config หนึ่งเสร็จ (กันข้อมูลหายถ้า crash กลางทาง)
        pd.DataFrame(all_summary_rows).to_excel(
            os.path.join(SUMMARY_OUT_DIR, "all_experiments_summary_gpu_cpu.xlsx"), index=False
        )

        is_last_exp_this_device = (idx == len(EXPERIMENTS) - 1)
        if not is_last_exp_this_device:
            countdown_break(BREAK_SECONDS_BETWEEN_EXP, EXPERIMENTS[idx + 1])

    # เคลียร์โมเดล/tensor ของ device นี้ก่อนสลับไป device ถัดไป
    del model, img_tensors
    if "cuda" in DEVICE:
        torch.cuda.empty_cache()

    is_last_device = (dev_idx == len(DEVICES) - 1)
    if not is_last_device:
        countdown_break(BREAK_SECONDS_BETWEEN_DEVICE, f"device switch -> {DEVICES[dev_idx + 1]}")

# ─── SAVE ตารางรวมทุก device x experiment (รอบสุดท้าย) ───────
summary_all_path = os.path.join(SUMMARY_OUT_DIR, "all_experiments_summary_gpu_cpu.xlsx")
df_all = pd.DataFrame(all_summary_rows)
df_all.to_excel(summary_all_path, index=False)

# ── เพิ่มตารางเปรียบเทียบ GPU vs CPU แบบ pivot ให้ดูง่ายขึ้น ──
if not df_all.empty:
    pivot_path = os.path.join(SUMMARY_OUT_DIR, "gpu_vs_cpu_comparison.xlsx")
    pivot = df_all.pivot(index='Experiment', columns='Device',
                          values=['TOTAL_ms_clean', 'TOTAL_ms_noisy', 'FPS_clean', 'FPS_noisy', 'DSR'])
    pivot.to_excel(pivot_path)
    print(f"\n  Comparison table -> {pivot_path}")

print(f"\n{'='*80}")
print(f"  All experiments summary -> {summary_all_path}")
print(f"{'='*80}")
print("\nAll experiments (GPU + CPU) done.")