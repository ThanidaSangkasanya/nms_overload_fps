# -*- coding: utf-8 -*-
# eval_phantom_gpu.py - Evaluation + Micro Benchmark for Phantom Sponges (GPU / CUDA)
# Usage: python eval_phantom_gpu.py
#
# Conditions (per image, interleaved, order alternates every image):
#   clean   = original frame
#   noisy   = frame + trained patch: clamp(img + patch, 0, 1)  (same as training)
# - ALL frames in DATA_PATH (200 ภาพ); recall also reported on the held-out test subset
# - ROUNDS rounds per model (default 3); stats pool every image of every round
# - torch.cuda.synchronize() around every timed block; YOLOv5-style NMS without time limit
# - EVAL_PLAN: yolov5s->s, yolov5n->n, yolov5m->m, yolov5nsm->s,n,m
# - DSR (Defense Success Rate) = สัดส่วนภาพที่ผู้เล่นจริงทุกคนหายไปเมื่อใส่ patch
#   (นับเฉพาะภาพที่ตอน clean เจอผู้เล่น) | clean = 0 เสมอ | สูง = patch ซ่อนผู้เล่นได้ดี
# - multi-seed: folder without "_seed=" = seed 42, "_seed=43" = 43, "_seed=42_repeat" = repro run
#
# Output (easy to read):
#   <experiment>/testing/eval_gpu.xlsx        one sheet per model: benchmark table + detection table
#   experiments/gpu/eval_summary_<config>.xlsx
#       benchmark_across_seeds / detection_across_seeds  <- ตารางหลักสำหรับรายงาน
#       benchmark_per_seed / detection_per_seed / repro_seed42

import os, re, sys, time, fnmatch, random
import numpy as np
import cv2
import torch
import torchvision
import pandas as pd

# ─── CONFIG ──────────────────────────────────────────────────
ROOT      = r"C:\Users\tsang\PhantomSponges"
BASE      = os.path.join(ROOT, "experiments")
GPU_ROOT  = os.path.join(BASE, "gpu", "eps70_lamba2=10")      # โฟลเดอร์ของ config ที่จะวัด
YOLO_ROOT = os.path.join(ROOT, "local_yolos", "yolov5")

MODEL_WEIGHTS = {
    "yolov5n": os.path.join(ROOT, r"local_yolos\yolov5\weights\yolov5n.pt"),
    "yolov5s": os.path.join(ROOT, r"local_yolos\yolov5\weights\yolov5s.pt"),
    "yolov5m": os.path.join(ROOT, r"local_yolos\yolov5\weights\yolov5m.pt"),
}

# ── โมเดลที่ fine-tune แล้ว ──  {} = ใช้โมเดลเดิมทั้งหมด (ก่อน fine-tune)
# ใส่ไว้ = แทนที่ weights ของโมเดลนั้น และผลจะถูกบันทึกเป็นไฟล์ *_ft.xlsx (ไม่ทับผลเดิม)
FINETUNED_WEIGHTS = {
    "yolov5n": os.path.join(ROOT, r"local_yolos\yolov5\runs\train\cs2_patch_ft_yolov5n\weights\best.pt"),
    "yolov5s": os.path.join(ROOT, r"local_yolos\yolov5\runs\train\cs2_patch_ft_yolov5s\weights\best.pt"),
    "yolov5m": os.path.join(ROOT, r"local_yolos\yolov5\runs\train\cs2_patch_ft_yolov5m\weights\best.pt"),
}   # ลบบรรทัดของโมเดลที่ยังไม่ได้ fine-tune ออก
MODEL_WEIGHTS.update(FINETUNED_WEIGHTS)

# experiment base name (ชื่อหน้า "_epsilon=") -> โมเดลที่ใช้วัดผล
EVAL_PLAN = {
    "yolov5s":   ["yolov5s"],
    "yolov5n":   ["yolov5n"],
    "yolov5m":   ["yolov5m"],
    "yolov5nsm": ["yolov5s", "yolov5n", "yolov5m"],
}

# config ที่จะวัดผล (ส่วนของชื่อโฟลเดอร์หลังชื่อโมเดล) — วัดทีละ config
# None = ถ้าเจอ config เดียวใช้ตัวนั้น, ถ้าเจอหลาย config จะแสดงรายชื่อให้เลือก
CONFIG = "epsilon=70_lambda1=1_lambda2=10"   # รอบ 2: "epsilon=16_lambda1=1_lambda2=10" (และแก้ GPU_ROOT)

# None = ทุก experiment ใต้ experiments/gpu, หรือระบุ เช่น ["yolov5nsm"]
EXPERIMENTS_TO_EVAL = list(FINETUNED_WEIGHTS) or None   # วัดเฉพาะ patch ของโมเดลที่ fine-tune แล้ว (patch yolov5n -> yolov5n ที่ fine-tune ฯลฯ)

# ต่อท้ายชื่อไฟล์ผล เพื่อไม่ทับผลของโมเดลเดิม
OUTPUT_TAG = "_ft" if FINETUNED_WEIGHTS else ""

DATA_PATH    = r"C:\Users\tsang\Dataset\dataset_demo\cs2\frames"   # โฟลเดอร์เดียวกับตอนเทรน
SPLIT_SEED   = 42        # = SPLIT_SEED ใน run_attack_gpu.ipynb (ระบุว่าภาพไหนเป็น test split)
SEEDS        = None      # None = ทุก seed (42, 43 = patch ที่ใช้ fine-tune | 44 = patch ที่โมเดลไม่เคยเห็น)
INCLUDE_REPEAT = True    # วัดผล _seed=42_repeat ด้วย (แสดงแยก ไม่รวมใน across_seeds)
ROUNDS       = 3         # วัดซ้ำกี่รอบต่อโมเดล
# True = วัดเฉพาะ 20 ภาพ test split (ไม่เคยถูกใช้ทั้งตอนเทรน patch และตอน fine-tune)
# ใช้ตอนพิสูจน์ว่าโมเดลที่ fine-tune แล้ว bypass ได้จริง | ถ้าเปลี่ยน DATA_PATH เป็นภาพชุดใหม่ ให้ตั้ง False
TEST_ONLY    = False

DEVICE       = "cuda:0"
USE_TF32     = False     # False = full fp32 (same numerics as training)
CONF_THR     = 0.25
IOU_THR      = 0.45
IMG_SIZE     = 640
WARMUP       = 50
MAX_DET      = 10000
MAX_NMS      = 30000     # same cap as YOLOv5 NMS
TARGET_CLASS = 0         # person / player
MATCH_IOU    = 0.5       # IoU for "real player still detected"
CONDITIONS   = ("clean", "noisy")

if not torch.cuda.is_available():
    raise RuntimeError("CUDA ไม่พร้อมใช้งาน — ใช้ eval_phantom_cpu.py แทน")
torch.backends.cudnn.benchmark = False
torch.backends.cuda.matmul.allow_tf32 = USE_TF32
torch.backends.cudnn.allow_tf32 = USE_TF32


def _sync():
    torch.cuda.synchronize()


# ─── LOAD YOLOv5 CODE ────────────────────────────────────────
sys.path.insert(0, YOLO_ROOT)
from models.experimental import attempt_load


def load_model(name):
    path = MODEL_WEIGHTS[name]
    if not os.path.isfile(path):
        raise FileNotFoundError(f"ไม่พบ weights: {path}")
    # โหลดแบบเดียวกับตอนเทรน (uap_phantom_sponge.get_model) — ห้ามตั้ง inplace=False:
    # Detect ของ local_yolos คำนวณพิกัดกล่องต่างกันระหว่าง inplace True/False
    # (pre-NMS เท่ากัน แต่ post-NMS ต่างกันมาก)
    print(f"  weights: {path}")
    m = attempt_load(path, device=torch.device(DEVICE), fuse=True)
    m.eval()
    return m


# ─── EXPERIMENTS ─────────────────────────────────────────────
def parse_folder(name):
    """'yolov5s_epsilon=30_lambda1=0.6_lambda2=10_seed=43'
       -> ('yolov5s', 'epsilon=30_lambda1=0.6_lambda2=10', 43, False); no _seed= -> seed 42"""
    base, _, rest = name.partition("_epsilon=")
    config = "epsilon=" + re.split(r"_seed=", rest)[0]
    m = re.search(r"_seed=(\d+)", name)
    seed = int(m.group(1)) if m else 42
    repeat = name.endswith("_repeat")
    return base, config, seed, repeat


def pick_config():
    configs = sorted({parse_folder(f)[1] for f in os.listdir(GPU_ROOT)
                      if "_epsilon=" in f and os.path.isdir(os.path.join(GPU_ROOT, f, "final_results"))})
    if CONFIG is not None:
        if CONFIG not in configs:
            raise ValueError(f"ไม่พบ CONFIG = {CONFIG}\nconfig ที่มี: {configs}")
        return CONFIG
    if len(configs) == 1:
        return configs[0]
    raise ValueError("พบหลาย config — ตั้งค่า CONFIG ด้านบนให้เป็นหนึ่งในนี้:\n  " + "\n  ".join(configs))


def find_experiments(config):
    """return [(exp_path, base, seed, repeat, [models])] of ONE config, sorted by EVAL_PLAN order, seed"""
    found = {}
    for f in os.listdir(GPU_ROOT):
        path = os.path.join(GPU_ROOT, f)
        if not os.path.isdir(os.path.join(path, "final_results")):
            continue
        if "_epsilon=" not in f:
            continue
        base, cfg, seed, repeat = parse_folder(f)
        if cfg != config:
            continue
        if base not in EVAL_PLAN:
            print(f"[skip] {f}: '{base}' ไม่อยู่ใน EVAL_PLAN")
            continue
        if repeat and not INCLUDE_REPEAT:
            continue
        if SEEDS is not None and seed not in SEEDS:
            continue
        key = (base, seed, repeat)
        if key in found:
            print(f"[warn] พบซ้ำ {key}: ใช้ {os.path.basename(path)} แทน {os.path.basename(found[key])}"
                  if os.path.getmtime(path) > os.path.getmtime(found[key]) else
                  f"[warn] พบซ้ำ {key}: ข้าม {f}")
            if os.path.getmtime(path) <= os.path.getmtime(found[key]):
                continue
        found[key] = path

    wanted = EXPERIMENTS_TO_EVAL or list(EVAL_PLAN)
    plan = [(found[k], k[0], k[1], k[2], EVAL_PLAN[k[0]])
            for k in sorted(found, key=lambda k: (list(EVAL_PLAN).index(k[0]), k[2], k[1]))
            if k[0] in wanted]
    for b in wanted:
        seeds = sorted(k[1] for k in found if k[0] == b and not k[2])
        print(f"  {b:<10} seeds: {seeds if seeds else '— ยังไม่มีผลเทรน'}")
    if not plan:
        raise FileNotFoundError(f"ไม่พบ experiment ที่มี final_results ใต้ {GPU_ROOT}")
    return plan


def load_patch(exp_path):
    pt  = os.path.join(exp_path, "final_results", "final_patch.pt")
    png = os.path.join(exp_path, "final_results", "final_patch.png")
    if os.path.isfile(pt):
        p = torch.load(pt, map_location=DEVICE).float()
        src = "final_patch.pt"
    else:
        img = cv2.cvtColor(cv2.imread(png), cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
        p = torch.from_numpy(img.transpose(2, 0, 1)).float() / 255.0
        src = "final_patch.png (8-bit)"
    if p.ndim == 3:
        p = p.unsqueeze(0)
    print(f"Patch  : {src}  shape={tuple(p.shape)}  L2={p.norm().item():.2f}  max={p.max().item():.4f}")
    return p.to(DEVICE)


# ─── IMAGES (same naming/sorting/split as split_data_set_combined.py) ─────
def get_image_list():
    """all frames + boolean mask: True = test split (never seen during training)"""
    names = sorted(fnmatch.filter(os.listdir(DATA_PATH), '*.png') +
                   fnmatch.filter(os.listdir(DATA_PATH), '*.jpg'))
    idx = list(range(len(names)))
    random.Random(SPLIT_SEED).shuffle(idx)
    test_set = set(idx[int(len(names) * 0.9):])
    paths = [os.path.join(DATA_PATH, n) for n in names]
    is_test = [i in test_set for i in range(len(names))]
    return paths, is_test


def preprocess(img_path):
    # cv2 + INTER_LINEAR = same resize as albumentations A.Resize used in training
    img = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
    return torch.from_numpy(img.transpose(2, 0, 1)).float().unsqueeze(0).to(DEVICE) / 255.0


# ─── NMS (YOLOv5 logic, no time limit) ───────────────────────
def xywh2xyxy(x):
    y = x.clone()
    y[:, 0] = x[:, 0] - x[:, 2] / 2
    y[:, 1] = x[:, 1] - x[:, 3] / 2
    y[:, 2] = x[:, 0] + x[:, 2] / 2
    y[:, 3] = x[:, 1] + x[:, 3] / 2
    return y


def conf_filter(pred, conf_thres=CONF_THR, max_nms=MAX_NMS):
    """pred: [N, 85] for ONE image -> candidates [n, 6] (xyxy, conf, cls)"""
    x = pred[pred[:, 4] > conf_thres]
    if not x.shape[0]:
        return torch.zeros((0, 6), device=pred.device)
    scores = x[:, 5:] * x[:, 4:5]
    conf, j = scores.max(1, keepdim=True)
    x = torch.cat((xywh2xyxy(x[:, :4]), conf, j.float()), 1)[conf.view(-1) > conf_thres]
    if x.shape[0] > max_nms:
        x = x[x[:, 4].argsort(descending=True)[:max_nms]]
    return x


def nms(cand, iou_thres=IOU_THR, max_det=MAX_DET, max_wh=7680):
    if not cand.shape[0]:
        return cand
    c = cand[:, 5:6] * max_wh  # class-aware
    keep = torchvision.ops.nms(cand[:, :4] + c, cand[:, 4], iou_thres)[:max_det]
    return cand[keep]


# ─── BENCHMARK ───────────────────────────────────────────────
OPS    = ['preprocess_ms', 'nn_ms', 'conf_filter_ms', 'nms_ms', 'total_ms']
LABELS = ['Preprocess', 'Neural Net', 'Conf Filter', 'NMS', 'TOTAL']


def run_single(model, img_t, perturb=None):
    times = {}

    _sync()
    t0 = time.perf_counter()
    adv = torch.clamp(img_t + perturb, 0, 1) if perturb is not None else img_t
    _sync()
    times['preprocess_ms'] = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    with torch.no_grad():
        out = model(adv)
    pred = out[0] if isinstance(out, (list, tuple)) else out
    _sync()
    times['nn_ms'] = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    cand = conf_filter(pred[0])
    _sync()
    times['conf_filter_ms'] = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    dets = nms(cand)
    _sync()
    times['nms_ms'] = (time.perf_counter() - t0) * 1000

    times['total_ms'] = sum(times[k] for k in OPS[:-1])
    times['boxes_pre_nms']   = int(cand.shape[0])
    times['boxes_post_nms']  = int(dets.shape[0])
    times['target_post_nms'] = int((dets[:, 5] == TARGET_CLASS).sum().item()) if len(dets) else 0
    return times, dets.cpu()


def do_warmup(model):
    dummy = torch.zeros(1, 3, IMG_SIZE, IMG_SIZE, device=DEVICE)
    with torch.no_grad():
        for _ in range(WARMUP):
            model(dummy)
    _sync()


def trimmed_mean(vals, trim=0.05):
    vals = sorted(vals)
    cut = int(len(vals) * trim)
    t = vals[cut:len(vals) - cut] if cut > 0 and len(vals) > 2 * cut else vals
    return float(np.mean(t))


def player_recall(clean_dets, other_dets, mask):
    """fraction of real players (clean detections of TARGET_CLASS) still found (IoU >= MATCH_IOU)"""
    matched, total = 0, 0
    for c, n, m in zip(clean_dets, other_dets, mask):
        if not m:
            continue
        c = c[c[:, 5] == TARGET_CLASS]
        if not len(c):
            continue
        total += len(c)
        n = n[n[:, 5] == TARGET_CLASS]
        if len(n):
            matched += int((torchvision.ops.box_iou(c[:, :4], n[:, :4]).max(1).values >= MATCH_IOU).sum())
    return matched / total if total else float('nan')


def defense_success_rate(clean_dets, other_dets, mask):
    """DSR = สัดส่วนภาพที่ผู้เล่นจริง 'ทุกคน' หายไป (ไม่มีกล่องผู้เล่นที่ IoU >= MATCH_IOU กับกล่องตอน clean)
       นับเฉพาะภาพที่ตอน clean ตรวจเจอผู้เล่นอย่างน้อย 1 คน  (นิยามเดียวกับ Invisibility Cloak)"""
    defended, total = 0, 0
    for c, n, m in zip(clean_dets, other_dets, mask):
        if not m:
            continue
        c = c[c[:, 5] == TARGET_CLASS]
        if not len(c):
            continue
        total += 1
        n = n[n[:, 5] == TARGET_CLASS]
        found = len(n) and bool((torchvision.ops.box_iou(c[:, :4], n[:, :4]).max(1).values >= MATCH_IOU).any())
        defended += 0 if found else 1
    return defended / total if total else float('nan')


def run_round(model, img_tensors, perturbs):
    """one round: all conditions per image back-to-back, order rotates every image"""
    do_warmup(model)
    times = {c: [] for c in CONDITIONS}
    dets = {c: [] for c in CONDITIONS}
    k = len(CONDITIONS)
    for i, img_t in enumerate(img_tensors):
        order = CONDITIONS[i % k:] + CONDITIONS[:i % k]
        for cond in order:
            t, d = run_single(model, img_t, perturbs[cond])
            times[cond].append(t); dets[cond].append(d)
    return times, dets


def evaluate_model(model_name, img_tensors, is_test, patch_t, exp_name, base, seed=42, repeat=False):
    print(f"\n{'#' * 80}\n  MODEL: {model_name}   ({ROUNDS} rounds × {len(img_tensors)} images × {len(CONDITIONS)} conditions)\n{'#' * 80}")
    model = load_model(model_name)
    perturbs = {"clean": None, "noisy": patch_t}

    all_times = {c: [] for c in CONDITIONS}     # pooled over rounds
    round_means = {c: {op: [] for op in OPS} for c in CONDITIONS}
    first_dets, first_counts = None, None
    for r in range(1, ROUNDS + 1):
        times, dets = run_round(model, img_tensors, perturbs)
        for c in CONDITIONS:
            all_times[c] += times[c]
            for op in OPS:
                round_means[c][op].append(trimmed_mean([d[op] for d in times[c]]))
        counts = {c: [d['boxes_pre_nms'] for d in times[c]] for c in CONDITIONS}
        if first_dets is None:
            first_dets, first_counts, first_times = dets, counts, times
        elif counts != first_counts:
            print(f"  [warn] round {r}: จำนวนกล่องไม่ตรงกับรอบแรก (GPU non-determinism)")
        print(f"  Round {r}: TOTAL ms  " + "  ".join(f"{c} {round_means[c]['total_ms'][-1]:.2f}" for c in CONDITIONS))

    tag = {'Patch': base, 'Seed': seed, 'Repeat': repeat, 'Model': model_name}

    # ── benchmark table: Condition × Operation ──
    bench = []
    for c in CONDITIONS:
        for op, lb in zip(OPS, LABELS):
            vals = [d[op] for d in all_times[c]]
            bench.append({**tag, 'Condition': c, 'Operation': lb,
                          'Mean_trimmed': round(trimmed_mean(vals), 3),
                          'Mean_all': round(float(np.mean(vals)), 3),
                          'Std_ms': round(float(np.std(vals)), 3),
                          'Min_ms': round(float(np.min(vals)), 3),
                          'Max_ms': round(float(np.max(vals)), 3),
                          'Std_between_rounds': round(float(np.std(round_means[c][op], ddof=1)), 3) if ROUNDS > 1 else 0.0})

    # ── detection table: Metric × Condition (deterministic -> round 1) ──
    total_of = {b['Condition']: b['Mean_trimmed'] for b in bench if b['Operation'] == 'TOTAL'}
    all_mask = [True] * len(img_tensors)
    mean = lambda c, k: round(float(np.mean([d[k] for d in first_times[c]])), 2)
    metrics = [
        ('FPS',                     {c: round(1000 / total_of[c], 2) for c in CONDITIONS}),
        ('Boxes pre-NMS',           {c: mean(c, 'boxes_pre_nms') for c in CONDITIONS}),
        ('Boxes post-NMS',          {c: mean(c, 'boxes_post_nms') for c in CONDITIONS}),
        ('Player boxes',            {c: mean(c, 'target_post_nms') for c in CONDITIONS}),
        ('Real-player recall (all)',  {c: round(player_recall(first_dets['clean'], first_dets[c], all_mask), 4) for c in CONDITIONS}),
        ('Real-player recall (test)', {c: round(player_recall(first_dets['clean'], first_dets[c], is_test), 4) for c in CONDITIONS}),
        ('DSR (all)',                 {c: round(defense_success_rate(first_dets['clean'], first_dets[c], all_mask), 4) for c in CONDITIONS}),
        ('DSR (test)',                {c: round(defense_success_rate(first_dets['clean'], first_dets[c], is_test), 4) for c in CONDITIONS}),
    ]
    det = [{**tag, 'Metric': m, **v} for m, v in metrics]

    print_tables(model_name, seed, repeat, bench, det)
    del model
    torch.cuda.empty_cache()
    return bench, det


BENCH_COLS = ['Condition', 'Operation', 'Mean_trimmed', 'Mean_all', 'Std_ms', 'Min_ms', 'Max_ms', 'Std_between_rounds']


def print_tables(model_name, seed, repeat, bench, det):
    print(f"\n  ── {model_name} | seed {seed}{' (repeat)' if repeat else ''} ──")
    print(pd.DataFrame(bench)[BENCH_COLS].to_string(index=False))
    print()
    print(pd.DataFrame(det)[['Metric', *CONDITIONS]].to_string(index=False))


def write_per_experiment(out_path, bench, det):
    """one sheet per model: benchmark table, empty rows, detection table"""
    bdf, ddf = pd.DataFrame(bench), pd.DataFrame(det)
    with pd.ExcelWriter(out_path) as w:
        for model in bdf['Model'].unique():
            b = bdf[bdf['Model'] == model][BENCH_COLS]
            d = ddf[ddf['Model'] == model][['Metric', *CONDITIONS]]
            b.to_excel(w, sheet_name=model, index=False, startrow=0)
            d.to_excel(w, sheet_name=model, index=False, startrow=len(b) + 3)


def main():
    print(f"Device : {DEVICE}  ({torch.cuda.get_device_name(0)})  torch={torch.__version__}  cuda={torch.version.cuda}")
    print(f"Mode   : {'FINE-TUNED ' + str(list(FINETUNED_WEIGHTS)) if FINETUNED_WEIGHTS else 'original models'}  "
          f"| output tag '{OUTPUT_TAG}'")
    for k, v in FINETUNED_WEIGHTS.items():
        if not os.path.isfile(v):
            raise FileNotFoundError(f"ไม่พบ weights ที่ fine-tune แล้ว ({k}): {v}\n"
                                    f"เช็กชื่อโฟลเดอร์ใน runs\\train (อาจเป็น cs2_patch_ft_yolov5m2)")
    img_paths, is_test = get_image_list()
    if TEST_ONLY:
        img_paths = [p for p, t in zip(img_paths, is_test) if t]
        is_test = [True] * len(img_paths)
        print("TEST_ONLY: วัดเฉพาะภาพ test split")
    print(f"Images : {len(img_paths)} ทั้งหมด  (ในนี้เป็น test split {sum(is_test)} ภาพ)  | rounds={ROUNDS}")
    img_tensors = [preprocess(p) for p in img_paths]

    config = pick_config()
    print(f"\nConfig : {config}")
    print("Experiments found:")
    plan = find_experiments(config)
    missing_w = {m for p in plan for m in p[4] if not os.path.isfile(MODEL_WEIGHTS[m])}
    if missing_w:
        raise FileNotFoundError(f"ไม่พบ weights: {[MODEL_WEIGHTS[m] for m in missing_w]}")

    print("\nEvaluation plan:")
    for _, base, seed, repeat, models in plan:
        print(f"  {base:<10} seed {seed}{' (repeat)' if repeat else '':<9} -> {', '.join(models)}")

    all_bench, all_det = [], []
    for exp_path, base, seed, repeat, models in plan:
        exp_name = os.path.relpath(exp_path, BASE)
        print(f"\n{'=' * 80}\n  EXPERIMENT: {exp_name}   (seed {seed}{', repeat' if repeat else ''})\n{'=' * 80}")
        patch_t = load_patch(exp_path)
        out_dir = os.path.join(exp_path, "testing")
        os.makedirs(out_dir, exist_ok=True)

        exp_bench, exp_det = [], []
        for name in models:
            b, d = evaluate_model(name, img_tensors, is_test, patch_t, exp_name, base, seed, repeat)
            exp_bench += b; exp_det += d

        out_path = os.path.join(out_dir, f"eval_gpu{OUTPUT_TAG}.xlsx")
        write_per_experiment(out_path, exp_bench, exp_det)
        print(f"\n  Saved → {out_path}")
        all_bench += exp_bench; all_det += exp_det

    bdf, ddf = pd.DataFrame(all_bench), pd.DataFrame(all_det)
    b_across, d_across = across_seeds(bdf, ddf)
    repro = repro_table(ddf, bdf)

    all_path = os.path.join(GPU_ROOT, f"eval_summary_{config}{OUTPUT_TAG}.xlsx")
    with pd.ExcelWriter(all_path) as w:
        b_across.to_excel(w, sheet_name="benchmark_across_seeds", index=False)
        d_across.to_excel(w, sheet_name="detection_across_seeds", index=False)
        if repro is not None:
            repro.to_excel(w, sheet_name="repro_seed42", index=False)
        bdf[['Patch', 'Model', 'Seed', 'Repeat', *BENCH_COLS]].to_excel(w, sheet_name="benchmark_per_seed", index=False)
        ddf[['Patch', 'Model', 'Seed', 'Repeat', 'Metric', *CONDITIONS]].to_excel(w, sheet_name="detection_per_seed", index=False)

    print(f"\n{'=' * 80}\n  ACROSS SEEDS — TOTAL ms และ detection (mean ± std ข้าม seed)\n{'=' * 80}")
    print(b_across[b_across['Operation'].isin(['NMS', 'TOTAL'])].to_string(index=False))
    print()
    print(d_across.to_string(index=False))
    if repro is not None:
        print("\n  Reproducibility (yolov5s: seed 42 เดิม vs repeat):")
        print(repro.to_string(index=False))
    print(f"\n  Overall summary → {all_path}")
    print("\nDone.")


def across_seeds(bdf, ddf):
    """mean ± std across training seeds (repeat excluded). Each seed value = pooled 3-round result."""
    b = bdf[~bdf['Repeat']]
    b_rows = []
    for (patch, model, cond, op), g in b.groupby(['Patch', 'Model', 'Condition', 'Operation'], sort=False):
        b_rows.append({'Patch': patch, 'Model': model, 'Condition': cond, 'Operation': op,
                       'Seeds': ','.join(str(x) for x in sorted(g['Seed'])),
                       'Mean_trimmed': round(float(g['Mean_trimmed'].mean()), 3),
                       'Std_between_seeds': round(float(g['Mean_trimmed'].std(ddof=1)), 3) if len(g) > 1 else float('nan'),
                       'Min_seed': round(float(g['Mean_trimmed'].min()), 3),
                       'Max_seed': round(float(g['Mean_trimmed'].max()), 3)})
    d = ddf[~ddf['Repeat']]
    d_rows = []
    for (patch, model, metric), g in d.groupby(['Patch', 'Model', 'Metric'], sort=False):
        row = {'Patch': patch, 'Model': model, 'Metric': metric}
        for c in CONDITIONS:
            row[c] = round(float(g[c].mean()), 4)
            row[f'{c}_std'] = round(float(g[c].std(ddof=1)), 4) if len(g) > 1 else float('nan')
        d_rows.append(row)
    return pd.DataFrame(b_rows), pd.DataFrame(d_rows)


def repro_table(ddf, bdf):
    """yolov5s seed 42 original vs repeat (noisy condition)"""
    sel = lambda df, rep: df[(df['Patch'] == 'yolov5s') & (df['Seed'] == 42) & (df['Repeat'] == rep)]
    o, r = sel(ddf, False), sel(ddf, True)
    if o.empty or r.empty:
        return None
    rows = []
    for metric in o['Metric']:
        a = float(o[o['Metric'] == metric]['noisy'].iloc[0]); b = float(r[r['Metric'] == metric]['noisy'].iloc[0])
        rows.append({'Metric (noisy)': metric, 'seed42': a, 'seed42_repeat': b, 'diff': round(b - a, 4)})
    bo, br = sel(bdf, False), sel(bdf, True)
    for op in ['NMS', 'TOTAL']:
        a = float(bo[(bo['Condition'] == 'noisy') & (bo['Operation'] == op)]['Mean_trimmed'].iloc[0])
        b = float(br[(br['Condition'] == 'noisy') & (br['Operation'] == op)]['Mean_trimmed'].iloc[0])
        rows.append({'Metric (noisy)': f'{op} ms', 'seed42': a, 'seed42_repeat': b, 'diff': round(b - a, 4)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    main()