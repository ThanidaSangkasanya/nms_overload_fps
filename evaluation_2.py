# -*- coding: utf-8 -*-
# micro_benchmark_eval_itereps.py - Phantom Sponge UAP evaluation (GPU)
# ปรับจาก micro_benchmark_eval.py เพื่อประเมิน iter_eps sweep:
#   epsilon=30, lambda_1=1, lambda_2=10, iter_eps in {paper(0.0005), cur(0.005)}
#   patch folders ที่ต้องมีอยู่แล้ว (จาก training sweep):
#     <patch>_epsilon=30_lambda1=1_lambda2=10_itereps-paper
#     <patch>_epsilon=30_lambda1=1_lambda2=10_itereps-cur
#   สำหรับ patch in {yolov5s, yolov5n, yolov5m, yolov5s_5n_5m}
#
# คู่ที่ประเมิน (epsilon / lambda1 ตั้งใน CONFIG):
#   1. patch yolov5s        -> yolov5s
#   2. patch yolov5n        -> yolov5n
#   3. patch yolov5m        -> yolov5m
#   4. patch yolov5s_5n_5m  -> yolov5s, yolov5n, yolov5m
# วนทั้งหมดนี้ซ้ำ 2 รอบ (iter_eps = paper, cur) -> รวม 8 รายการ
#
# ผลลัพธ์ต่อ 1 รายการ (patch, model, iter_eps) = 2 ไฟล์ ใน
#   experiments/<patch>_..._itereps-<tag>/testing/gpu/<model>/
#   1. detection_summary_<tag>.xlsx  : Metric | Value
#   2. micro_benchmark_<tag>.xlsx    : Condition | Operation | Mean_trimmed | Mean_all | Std_ms | Min_ms | Max_ms
# และไฟล์รวมทุกรายการใน experiments/_summary_all/ (คอลัมน์ IterEps แยก paper/cur ให้)
#
# ความแนบเนียนของ patch (เทียบ clean กับ noisy ต่อภาพ แล้วเฉลี่ย):
#   SSIM (1 = เหมือนเดิม), PSNR (dB, ยิ่งสูงยิ่งมองไม่เห็น), Patch_L2, Patch_Linf (หน่วย 0-255)
#
# DSR (นิยามเดียวกับ eval_cloaked.py / AVCA):
#   เฟรมที่ "ไม่มี" กล่อง class player (0) ที่ conf >= PLAYER_CONF เลย = สำเร็จ
#   DSR = จำนวนเฟรมที่สำเร็จ / จำนวนเฟรมทั้งหมด  (ไม่ใช้ GT)
#   - DSR_player_clean = DSR ของภาพ clean (baseline: โมเดลพลาดเองโดยไม่มี patch)
#   - DSR_player       = DSR ของภาพ noisy
#   - DSR_player_cond  = DSR ของภาพ noisy นับเฉพาะเฟรมที่ clean ยังเจอ player
#
# การวัดเวลา: 3 conditions
#   clean   = ภาพเดิม
#   placebo = ผ่านขั้นแปะ patch เหมือน noisy แต่ patch = 0  -> วัด overhead ของการวัดเอง
#   noisy   = ภาพ + patch
#   ผลของ sponge จริง = noisy - placebo
#   สลับลำดับ 3 conditions ทุกภาพ/ทุกรอบ, วัดซ้ำ REPEATS รอบ ใช้ median ต่อภาพ
#   p-value: Wilcoxon signed-rank (paired ต่อภาพ) ระหว่าง noisy กับ placebo
#
# Usage: python micro_benchmark_eval_itereps.py

import os, sys, time, random, math
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import pandas as pd
from torchvision.ops import nms as torchvision_nms, box_iou

try:
    from scipy.stats import wilcoxon
except ImportError:
    wilcoxon = None
    print("  !! ไม่มี scipy -> ใช้ sign test แทน Wilcoxon (pip install scipy เพื่อใช้ Wilcoxon)")

# ─── CONFIG ──────────────────────────────────────────────────
ROOT = r"C:\Users\tsang\PhantomSponges"
BASE = os.path.join(ROOT, "experiments")

EPSILON, LAMBDA_1, LAMBDA_2 = 30, 1, 10

# เปลี่ยน: ต้องมี tag iter_eps ประกอบชื่อโฟลเดอร์ เพราะเทรนมา 2 ชุดคนละ iter_eps
ITER_EPS_TAGS = ["paper", "cur"]   # paper=0.0005 (ตามเปเปอร์), cur=0.005 (ค่าที่ใช้อยู่เดิม)
EXP_DIR_NAME = lambda p, tag: f"{p}_epsilon={EPSILON}_lambda1={LAMBDA_1}_lambda2={LAMBDA_2}_itereps-{tag}"

# patch -> โมเดลที่ใช้ประเมิน
EVAL_PLAN = {
    "yolov5s":       ["yolov5s"],
    "yolov5n":       ["yolov5n"],
    "yolov5m":       ["yolov5m"],
    "yolov5s_5n_5m": ["yolov5s", "yolov5n", "yolov5m"],
}

MODEL_WEIGHTS = {
    "yolov5n": os.path.join(ROOT, r"local_yolos\yolov5\weights\yolov5n.pt"),
    "yolov5s": os.path.join(ROOT, r"local_yolos\yolov5\weights\yolov5s.pt"),
    "yolov5m": os.path.join(ROOT, r"local_yolos\yolov5\weights\yolov5m.pt"),
}

if not torch.cuda.is_available():
    raise RuntimeError("CUDA ไม่พร้อมใช้งาน -- สคริปต์นี้ตั้งให้รันเฉพาะ GPU")
DEVICE = "cuda:0"
DEVICE_TAG = "gpu"

DATA_PATH      = r"C:\Users\tsang\Dataset\dataset_demo\cs2\frames"
USE_TEST_SPLIT = True    # True = เฉพาะภาพ test (10%) แบบเดียวกับตอนเทรน, False = ทุกภาพ
SPLIT_SEED     = 42
MAX_IMAGES     = None

# NMS_MODE: 'gpu' = torchvision NMS บน GPU (YOLOv5 ปกติ)
#           'cpu' = ย้าย candidates ไป CPU แล้วทำ NMS
#           'loop' = greedy NMS ทีละกล่อง O(n^2) บน CPU
NMS_MODE = 'gpu'

REPEATS   = 5            # วัดซ้ำต่อภาพต่อ condition แล้วใช้ median
WARMUP    = 250
CONF_THR  = 0.25         # threshold ของ YOLOv5 ก่อน NMS (นับ Boxes_pre/post_NMS)
IOU_THR   = 0.45
IMG_SIZE  = 640
MAX_DET   = 30000

PLAYER_CLASS_ID = 0
PLAYER_CONF     = 0.4    # threshold ของ cheating model (เหมือน eval_cloaked.py --conf 0.4)
ALPHA           = 0.05   # ระดับนัยสำคัญ

BREAK_SECONDS_BETWEEN_EXP = 30

SUMMARY_OUT_DIR = os.path.join(BASE, "_summary_all")
os.makedirs(SUMMARY_OUT_DIR, exist_ok=True)
SUMMARY_FILE = os.path.join(SUMMARY_OUT_DIR,
                            f"summary_eps={EPSILON}_lambda1={LAMBDA_1}_lambda2={LAMBDA_2}_itereps-sweep_nms-{NMS_MODE}.xlsx")

CONDITIONS = ['clean', 'placebo', 'noisy']

# ─── YOLOv5 import ───────────────────────────────────────────
YOLO_ROOT = os.path.join(ROOT, r"local_yolos\yolov5")
sys.path.insert(0, YOLO_ROOT)
from models.experimental import attempt_load


# ─── HELPERS ─────────────────────────────────────────────────
def _sync():
    torch.cuda.synchronize()


def xywh2xyxy(x):
    y = x.clone()
    y[:, 0] = x[:, 0] - x[:, 2] / 2
    y[:, 1] = x[:, 1] - x[:, 3] / 2
    y[:, 2] = x[:, 0] + x[:, 2] / 2
    y[:, 3] = x[:, 1] + x[:, 3] / 2
    return y


BOX_SCALE = 1.0   # ตั้งอัตโนมัติ: 640 ถ้าโมเดลคืน box แบบ normalized 0-1


def detect_box_scale(model, img_t):
    with torch.no_grad():
        out = model(img_t)
    pred = out[0] if isinstance(out, (list, tuple)) else out
    p = pred[0][pred[0][:, 4] > 0.05]
    if len(p) == 0:
        p = pred[0]
    return float(IMG_SIZE) if p[:, :4].abs().max().item() <= 2.0 else 1.0


def filter_candidates(pred):
    """conf filter แบบ YOLOv5: obj > conf แล้ว obj*cls > conf -> candidates ที่ส่งเข้า NMS"""
    cands = []
    for x in pred:
        x = x[x[:, 4] > CONF_THR]
        if not len(x):
            cands.append(None)
            continue
        score, cls = (x[:, 5:] * x[:, 4:5]).max(1)
        keep = score > CONF_THR
        cands.append((xywh2xyxy(x[keep, :4]) * BOX_SCALE, score[keep], cls[keep].float()))
    return cands


def loop_nms(boxes, scores, iou_thres):
    order = scores.argsort(descending=True)
    keep = []
    while order.numel() > 0:
        i = order[0]
        keep.append(i)
        if order.numel() == 1:
            break
        ious = box_iou(boxes[i].unsqueeze(0), boxes[order[1:]]).squeeze(0)
        order = order[1:][ious <= iou_thres]
    return torch.stack(keep) if keep else torch.zeros(0, dtype=torch.long)


def run_nms(cands):
    """คืน list ต่อภาพ: [N, 6] = x1, y1, x2, y2 (pixel), score, cls"""
    out = []
    for c in cands:
        if c is None or len(c[0]) == 0:
            out.append(torch.zeros((0, 6)))
            continue
        boxes, score, cls = c
        if NMS_MODE in ('cpu', 'loop'):
            boxes, score, cls = boxes.cpu(), score.cpu(), cls.cpu()
        b = boxes + cls[:, None] * 4096          # แยก class
        if NMS_MODE == 'loop':
            i = loop_nms(b, score, IOU_THR)[:MAX_DET]
        else:
            i = torchvision_nms(b, score, IOU_THR)[:MAX_DET]
        out.append(torch.cat([boxes[i], score[i, None], cls[i, None]], 1))
    return out


def apply_patch(img_t, patch_t):
    """full-frame additive perturbation เหมือน UAPPhantomSponge ตอนเทรน"""
    return torch.clamp(img_t + patch_t, 0, 1)


def load_patch(exp_dir):
    pt_path = os.path.join(exp_dir, "final_results", "final_patch.pt")
    png_path = os.path.join(exp_dir, "final_results", "final_patch.png")
    if os.path.exists(pt_path):
        patch, src = torch.load(pt_path, map_location='cpu').float(), "pt"
    elif os.path.exists(png_path):
        arr = np.array(Image.open(png_path).convert('RGB'))
        patch, src = torch.from_numpy(arr.transpose(2, 0, 1)).float() / 255.0, "png"
    else:
        return None, None
    if patch.ndim == 3:
        patch = patch.unsqueeze(0)
    if patch.shape[-2:] != (IMG_SIZE, IMG_SIZE):
        patch = F.interpolate(patch, size=(IMG_SIZE, IMG_SIZE), mode='bilinear', align_corners=False)
    return patch.to(DEVICE), src


def preprocess(img_path):
    img = Image.open(img_path).convert('RGB').resize((IMG_SIZE, IMG_SIZE))
    return torch.from_numpy(np.array(img).transpose(2, 0, 1)).float().unsqueeze(0).to(DEVICE) / 255.0


def get_image_paths():
    if USE_TEST_SPLIT:
        # ต้องตรงกับ SplitDatasetCombined_BDD.create_random_indices
        names = sorted([f for f in os.listdir(DATA_PATH) if f.endswith('.png')] +
                       [f for f in os.listdir(DATA_PATH) if f.endswith('.jpg')])
        idx = list(range(len(names)))
        random.Random(SPLIT_SEED).shuffle(idx)
        names = [names[i] for i in idx[int(len(names) * 0.9):]]
    else:
        exts = ('.jpg', '.jpeg', '.png', '.bmp')
        names = sorted(f for f in os.listdir(DATA_PATH) if f.lower().endswith(exts))
    if MAX_IMAGES:
        names = names[:MAX_IMAGES]
    return [os.path.join(DATA_PATH, n) for n in names]


def _gauss_window(size=11, sigma=1.5):
    g = torch.arange(size, dtype=torch.float32) - size // 2
    g = torch.exp(-(g ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    w = (g[:, None] * g[None, :]).expand(3, 1, size, size).contiguous()
    return w.to(DEVICE)


SSIM_WIN = None


def ssim(a, b):
    """SSIM มาตรฐาน (Gaussian 11x11, sigma 1.5) ภาพ [1,3,H,W] ค่า 0-1, เฉลี่ย 3 channel"""
    global SSIM_WIN
    if SSIM_WIN is None:
        SSIM_WIN = _gauss_window()
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    conv = lambda x: F.conv2d(x, SSIM_WIN, groups=3)
    mu_a, mu_b = conv(a), conv(b)
    s_aa = conv(a * a) - mu_a ** 2
    s_bb = conv(b * b) - mu_b ** 2
    s_ab = conv(a * b) - mu_a * mu_b
    m = ((2 * mu_a * mu_b + C1) * (2 * s_ab + C2)) / ((mu_a ** 2 + mu_b ** 2 + C1) * (s_aa + s_bb + C2))
    return float(m.mean())


def psnr(a, b):
    mse = float(torch.mean((a - b) ** 2))
    return float('inf') if mse == 0 else 10 * math.log10(1.0 / mse)


def player_conf(dets):
    """conf สูงสุดของกล่อง class player ในเฟรม (0 ถ้าไม่มี)"""
    p = dets[dets[:, 5] == PLAYER_CLASS_ID]
    return float(p[:, 4].max()) if len(p) else 0.0


def load_model(weight):
    model = attempt_load(weight, device=torch.device(DEVICE), fuse=True)
    model.eval()
    for m in model.modules():
        if hasattr(m, 'inplace'):
            m.inplace = False
    return model


def run_single(model, img_t, patch_t):
    """patch_t=None -> clean (ไม่ผ่านขั้นแปะ patch), ไม่งั้นผ่าน apply_patch (placebo/noisy)"""
    t = {}
    _sync()
    t0 = time.perf_counter()
    x = img_t if patch_t is None else apply_patch(img_t, patch_t)
    _sync()
    t1 = time.perf_counter()
    with torch.no_grad():
        out = model(x)
    pred = out[0] if isinstance(out, (list, tuple)) else out
    _sync()
    t2 = time.perf_counter()
    cands = filter_candidates(pred)
    _sync()
    t3 = time.perf_counter()
    dets = run_nms(cands)
    _sync()
    t4 = time.perf_counter()

    t['preprocess_ms'] = (t1 - t0) * 1000
    t['nn_ms'] = (t2 - t1) * 1000
    t['conf_filter_ms'] = (t3 - t2) * 1000
    t['nms_ms'] = (t4 - t3) * 1000
    t['total_ms'] = (t4 - t0) * 1000
    t['boxes_pre_nms'] = sum(0 if c is None else len(c[0]) for c in cands)
    t['boxes_post_nms'] = sum(len(d) for d in dets)
    return t, dets[0].cpu()


def measure_image(model, img_t, patches, img_idx):
    """วัดซ้ำ REPEATS รอบ หมุนลำดับ 3 conditions ทุกรอบ -> median ต่อภาพ"""
    runs = {c: [] for c in CONDITIONS}
    dets = {}
    for rep in range(REPEATS):
        s = (img_idx + rep) % len(CONDITIONS)
        for cond in CONDITIONS[s:] + CONDITIONS[:s]:
            t, d = run_single(model, img_t, patches[cond])
            runs[cond].append(t)
            dets.setdefault(cond, d)
    med = {c: {k: float(np.median([r[k] for r in runs[c]])) for k in runs[c][0]} for c in runs}
    return med, dets


def do_warmup(model, imgs, patches):
    print(f"  Warmup ({WARMUP} iters)...")
    for k in range(WARMUP):
        run_single(model, imgs[k % len(imgs)], patches[CONDITIONS[k % len(CONDITIONS)]])
    _sync()


def stat(key, data, trim=0.05):
    vals = sorted(d[key] for d in data)
    cut = int(len(vals) * trim)
    trimmed = vals[cut:len(vals) - cut] if len(vals) - 2 * cut > 0 else vals
    return {'mean': np.mean(trimmed), 'std': np.std(trimmed),
            'min': np.min(vals), 'max': np.max(vals), 'mean_all': np.mean(vals)}


def paired_p(a, b):
    """p-value สองทาง ของ a vs b แบบ paired ต่อภาพ (Wilcoxon, หรือ sign test ถ้าไม่มี scipy)"""
    d = np.array(a) - np.array(b)
    d = d[d != 0]
    if len(d) < 2:
        return float('nan')
    if wilcoxon is not None:
        return float(wilcoxon(d).pvalue)
    n, k = len(d), int((d > 0).sum())
    tail = sum(math.comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


ops    = ['preprocess_ms', 'nn_ms', 'conf_filter_ms', 'nms_ms', 'total_ms']
labels = ['Preprocess', 'Neural Net', 'Conf Filter', 'NMS', 'TOTAL']


def countdown_break(seconds, next_label):
    if seconds <= 0:
        return
    print(f"\n  Taking a {seconds}s break before: {next_label}")
    for remaining in range(seconds, 0, -10):
        print(f"    ...{remaining}s remaining", end="\r")
        time.sleep(min(10, remaining))
    print(f"    Break done.{' ' * 20}")


def r4(v):
    return round(v, 4) if not np.isnan(v) else 'n/a'


def fmt_p(p):
    if np.isnan(p):
        return 'n/a'
    return '<0.0001' if p < 0.0001 else round(p, 4)


# ─── MAIN ────────────────────────────────────────────────────
img_paths = get_image_paths()
# จัดกลุ่มตามโมเดล: โหลดโมเดลครั้งเดียวแล้วประเมินทุก patch ที่ต้องใช้โมเดลนั้น
plan_by_model = {m: [p for p, ms in EVAL_PLAN.items() if m in ms] for m in MODEL_WEIGHTS}
n_total = sum(len(v) for v in plan_by_model.values()) * len(ITER_EPS_TAGS)

print(f"epsilon : {EPSILON} | lambda1 : {LAMBDA_1} | iter_eps tags : {ITER_EPS_TAGS}")
for m, ps in plan_by_model.items():
    print(f"  {m:<8} <- patches {ps}")
print(f"Images  : {len(img_paths)} ({'test split' if USE_TEST_SPLIT else 'all'})")
print(f"NMS     : {NMS_MODE} | repeats/image: {REPEATS} | warmup: {WARMUP} | player conf: {PLAYER_CONF}")

img_tensors = [preprocess(p) for p in img_paths]
zero_patch = torch.zeros(1, 3, IMG_SIZE, IMG_SIZE, device=DEVICE)

all_rows = []
n_done = 0

for iter_tag in ITER_EPS_TAGS:
    print(f"\n{'=' * 80}\n  ITER_EPS TAG: {iter_tag}\n{'=' * 80}")

    for model_name, patch_list in plan_by_model.items():
        if not patch_list:
            continue
        print(f"\n{'=' * 80}\n  MODEL: {model_name}\n{'=' * 80}")
        model = load_model(MODEL_WEIGHTS[model_name])
        BOX_SCALE = detect_box_scale(model, img_tensors[0])
        names = getattr(model, 'names', None)
        print(f"  classes: {len(names) if names else '?'} | class {PLAYER_CLASS_ID} = "
              f"{names[PLAYER_CLASS_ID] if names else '?'} | box scale: "
              f"{'normalized 0-1 (x640)' if BOX_SCALE != 1 else 'pixel'}")

        for patch_name in patch_list:
            n_done += 1
            exp_dir = os.path.join(BASE, EXP_DIR_NAME(patch_name, iter_tag))
            exp_label = f"{patch_name}_patch_on_{model_name}_itereps-{iter_tag}"
            tag = f"{DEVICE_TAG}_{exp_label}"
            print(f"\n{'#' * 80}\n  [{n_done}/{n_total}] {exp_label}\n{'#' * 80}")

            patch_t, src = load_patch(exp_dir)
            if patch_t is None:
                print(f"  !! ไม่พบ patch ใน {exp_dir}\\final_results -- ข้าม")
                continue
            print(f"  patch from .{src}")
            patches = {'clean': None, 'placebo': zero_patch, 'noisy': patch_t}

            output_dir = os.path.join(exp_dir, "testing", DEVICE_TAG, model_name)
            os.makedirs(output_dir, exist_ok=True)

            exp_start = time.time()
            do_warmup(model, img_tensors[:10], patches)

            times = {c: [] for c in CONDITIONS}
            pconf = {c: [] for c in CONDITIONS}
            any_vanish = 0
            for i, img_t in enumerate(img_tensors):
                med, dets = measure_image(model, img_t, patches, i)
                for c in CONDITIONS:
                    times[c].append(med[c])
                    pconf[c].append(player_conf(dets[c]))
                any_vanish += int(len(dets['noisy']) == 0)

            exp_elapsed = time.time() - exp_start
            N = len(img_tensors)

            # ── DSR (นิยาม AVCA) ──
            succ_clean = [c < PLAYER_CONF for c in pconf['clean']]
            succ_noisy = [c < PLAYER_CONF for c in pconf['noisy']]
            dsr_clean = sum(succ_clean) / N
            dsr_noisy = sum(succ_noisy) / N
            detected_clean = [i for i in range(N) if not succ_clean[i]]   # เฟรมที่ clean เจอ player
            dsr_cond = (sum(succ_noisy[i] for i in detected_clean) / len(detected_clean)
                        if detected_clean else float('nan'))
            dsr_any_vanish = any_vanish / N
            conf_c = float(np.mean(pconf['clean']))
            conf_n = float(np.mean(pconf['noisy']))

            # ── ความแนบเนียน (ไม่นับเวลา) ──
            with torch.no_grad():
                ssim_vals, psnr_vals = [], []
                for img_t in img_tensors:
                    adv = apply_patch(img_t, patch_t)
                    ssim_vals.append(ssim(img_t, adv))
                    psnr_vals.append(psnr(img_t, adv))
            avg_ssim = float(np.mean(ssim_vals))
            avg_psnr = float(np.mean(psnr_vals))
            patch_l2 = float(patch_t.norm())
            patch_linf = float(patch_t.abs().max()) * 255

            # ── เวลา + paired test (noisy vs placebo, ต่อภาพ) ──
            tot = {c: stat('total_ms', times[c])['mean'] for c in CONDITIONS}
            nms = {c: stat('nms_ms', times[c])['mean'] for c in CONDITIONS}
            fps = {c: 1000 / tot[c] for c in CONDITIONS}
            bpre = {c: np.mean([d['boxes_pre_nms'] for d in times[c]]) for c in CONDITIONS}
            bpst = {c: np.mean([d['boxes_post_nms'] for d in times[c]]) for c in CONDITIONS}
            sponge_ms = tot['noisy'] - tot['placebo']
            sponge_nms_ms = nms['noisy'] - nms['placebo']
            p_total = paired_p([t['total_ms'] for t in times['noisy']], [t['total_ms'] for t in times['placebo']])
            p_nms = paired_p([t['nms_ms'] for t in times['noisy']], [t['nms_ms'] for t in times['placebo']])

            # ── ตาราง 2: micro benchmark ──
            rows = []
            for cond in CONDITIONS:
                for op, lb in zip(ops, labels):
                    s = stat(op, times[cond])
                    rows.append({'Condition': cond, 'Operation': lb,
                                 'Mean_trimmed': round(s['mean'], 3), 'Mean_all': round(s['mean_all'], 3),
                                 'Std_ms': round(s['std'], 3), 'Min_ms': round(s['min'], 3),
                                 'Max_ms': round(s['max'], 3)})
            bench_path = os.path.join(output_dir, f"micro_benchmark_{tag}.xlsx")
            pd.DataFrame(rows).to_excel(bench_path, index=False)

            # ── ตาราง 1: detection summary ──
            summary = [
                {'Metric': 'IterEps',                'Value': iter_tag},
                {'Metric': 'DSR_any_vanish',        'Value': round(dsr_any_vanish, 4)},
                {'Metric': 'DSR_player_clean',      'Value': round(dsr_clean, 4)},
                {'Metric': 'DSR_player',            'Value': round(dsr_noisy, 4)},
                {'Metric': 'DSR_player_cond',       'Value': r4(dsr_cond)},
                {'Metric': 'Frames_player_clean',   'Value': len(detected_clean)},
                {'Metric': 'Avg_player_conf_clean', 'Value': round(conf_c, 4)},
                {'Metric': 'Avg_player_conf_noisy', 'Value': round(conf_n, 4)},
                {'Metric': 'SSIM',                  'Value': round(avg_ssim, 4)},
                {'Metric': 'PSNR_dB',               'Value': round(avg_psnr, 2)},
                {'Metric': 'Patch_L2',              'Value': round(patch_l2, 2)},
                {'Metric': 'Patch_Linf_255',        'Value': round(patch_linf, 1)},
                {'Metric': 'FPS_clean',             'Value': round(fps['clean'], 2)},
                {'Metric': 'FPS_placebo',           'Value': round(fps['placebo'], 2)},
                {'Metric': 'FPS_noisy',             'Value': round(fps['noisy'], 2)},
                {'Metric': 'Boxes_pre_NMS_clean',   'Value': round(bpre['clean'], 1)},
                {'Metric': 'Boxes_pre_NMS_noisy',   'Value': round(bpre['noisy'], 1)},
                {'Metric': 'Boxes_post_NMS_clean',  'Value': round(bpst['clean'], 1)},
                {'Metric': 'Boxes_post_NMS_noisy',  'Value': round(bpst['noisy'], 1)},
                {'Metric': 'NMS_ms_placebo',        'Value': round(nms['placebo'], 3)},
                {'Metric': 'NMS_ms_noisy',          'Value': round(nms['noisy'], 3)},
                {'Metric': 'Sponge_ms (TOTAL noisy-placebo)', 'Value': round(sponge_ms, 3)},
                {'Metric': 'p_TOTAL',               'Value': fmt_p(p_total)},
                {'Metric': 'Sponge_NMS_ms (NMS noisy-placebo)', 'Value': round(sponge_nms_ms, 3)},
                {'Metric': 'p_NMS',                 'Value': fmt_p(p_nms)},
            ]
            det_path = os.path.join(output_dir, f"detection_summary_{tag}.xlsx")
            pd.DataFrame(summary).to_excel(det_path, index=False)

            # ── แสดงบนจอ ──
            print(f"\n  {'Operation':<12} {'clean':>9} {'placebo':>9} {'noisy':>9} {'noisy-placebo':>14}")
            for op, lb in zip(ops, labels):
                m = {c: stat(op, times[c])['mean'] for c in CONDITIONS}
                print(f"  {lb:<12} {m['clean']:9.3f} {m['placebo']:9.3f} {m['noisy']:9.3f} "
                      f"{m['noisy'] - m['placebo']:+14.3f}")
            for s in summary:
                print(f"  {s['Metric']:<36} {s['Value']}")
            sig = lambda p: "significant" if (not np.isnan(p) and p < ALPHA) else "not significant"
            print(f"  -> TOTAL: {sig(p_total)} | NMS: {sig(p_nms)} (alpha={ALPHA})")
            print(f"  Runtime: {exp_elapsed / 60:.2f} min")
            print(f"  Saved -> {det_path}")
            print(f"  Saved -> {bench_path}")

            # ── ไฟล์รวมทุก experiment ──
            all_rows.append({
                'Experiment': exp_label, 'Device': DEVICE_TAG,
                'Epsilon': EPSILON, 'Lambda_1': LAMBDA_1, 'IterEps': iter_tag,
                'DSR_any_vanish': round(dsr_any_vanish, 4),
                'DSR_player_clean': round(dsr_clean, 4),
                'DSR_player': round(dsr_noisy, 4),
                'DSR_player_cond': r4(dsr_cond),
                'Avg_player_conf_clean': round(conf_c, 4), 'Avg_player_conf_noisy': round(conf_n, 4),
                'SSIM': round(avg_ssim, 4), 'PSNR_dB': round(avg_psnr, 2),
                'Patch_L2': round(patch_l2, 2), 'Patch_Linf_255': round(patch_linf, 1),
                'FPS_clean': round(fps['clean'], 2), 'FPS_placebo': round(fps['placebo'], 2),
                'FPS_noisy': round(fps['noisy'], 2),
                'Boxes_pre_NMS_clean': round(bpre['clean'], 1), 'Boxes_pre_NMS_noisy': round(bpre['noisy'], 1),
                'Boxes_post_NMS_clean': round(bpst['clean'], 1), 'Boxes_post_NMS_noisy': round(bpst['noisy'], 1),
                'TOTAL_ms_clean': round(tot['clean'], 3), 'TOTAL_ms_placebo': round(tot['placebo'], 3),
                'TOTAL_ms_noisy': round(tot['noisy'], 3),
                'Sponge_ms': round(sponge_ms, 3), 'p_TOTAL': fmt_p(p_total),
                'NMS_ms_placebo': round(nms['placebo'], 3), 'NMS_ms_noisy': round(nms['noisy'], 3),
                'Sponge_NMS_ms': round(sponge_nms_ms, 3), 'p_NMS': fmt_p(p_nms),
                'Runtime_minutes': round(exp_elapsed / 60, 2),
            })
            pd.DataFrame(all_rows).to_excel(SUMMARY_FILE, index=False)

            if n_done < n_total:
                countdown_break(BREAK_SECONDS_BETWEEN_EXP, "next experiment")

        del model
        torch.cuda.empty_cache()

print(f"\n{'=' * 80}\n  All experiments summary -> {SUMMARY_FILE}\n{'=' * 80}")
print("All done.")