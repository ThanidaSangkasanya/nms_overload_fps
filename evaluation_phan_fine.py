# -*- coding: utf-8 -*-
# eval_ft_simple.py - รันครั้งเดียว ได้ผลแยกไฟล์ วางไว้ข้าง patch แต่ละตัว
# Usage: python eval_ft_simple.py        (รันจากโฟลเดอร์ PhantomSponges)
#
# ทุกโฟลเดอร์ experiment (patch n, s, m, nsm × seed × config) จะได้ในโฟลเดอร์ testing\ :
#   eval_gpu.xlsx          clean + noisy  ด้วยโมเดลเดิม
#   eval_gpu_ft_tr20.xlsx  clean + noisy  ด้วยโมเดลที่ fine-tune ชุด tr20
#   eval_gpu_ft_tr50.xlsx  clean + noisy  ด้วยโมเดลที่ fine-tune ชุด tr50
# 1 sheet ต่อโมเดลที่ใช้วัด (patch nsm -> 3 sheet: yolov5m / yolov5s / yolov5n)
# รูปแบบในไฟล์เหมือนเดิม: ตาราง Condition × Operation (ms)  แล้วตามด้วยตาราง Metric × clean/noisy
#
# วัดทุกเงื่อนไขของภาพเดียวกันติดกัน (สลับลำดับทุกภาพ) ในรอบเดียวกัน -> ตัวเลข ms ข้ามไฟล์เทียบกันได้ตรง ๆ

import os, re, sys, time, fnmatch, random
import numpy as np
import cv2
import torch
import torchvision
import pandas as pd

# ─── CONFIG ──────────────────────────────────────────────────
ROOT      = r"C:\Users\tsang\PhantomSponges"
GPU_DIR   = os.path.join(ROOT, "experiments", "gpu", "eps70_lamba1=0.8")   # ค้นหา experiment ใต้โฟลเดอร์นี้ (รวมโฟลเดอร์ย่อย)
#           ทั้งหมด: os.path.join(ROOT, "experiments", "gpu")
YOLO_ROOT = os.path.join(ROOT, "local_yolos", "yolov5")
DATA_PATH = r"C:\Users\tsang\Dataset\dataset_demo\cs2\frames"

MODEL_WEIGHTS = {
    "yolov5n": os.path.join(YOLO_ROOT, r"weights\yolov5n.pt"),
    "yolov5s": os.path.join(YOLO_ROOT, r"weights\yolov5s.pt"),
    "yolov5m": os.path.join(YOLO_ROOT, r"weights\yolov5m.pt"),
}

# ชุด fine-tune: tag -> runs\train\cs2_patch_ft_<model>_<tag>\weights\best.pt
# ใส่ [] = วัดแค่โมเดลเดิม | ใส่ชุดเดียว เช่น ["tr20"] ก็ได้
FT_TAGS    = ["tr20", "tr50"]
FT_RUN_DIR = os.path.join(YOLO_ROOT, "runs", "train")
FT_DATA    = r"C:\Users\tsang\Dataset"        # Dataset\cs2_patch_ft_<model>_<tag>\test_images_DO_NOT_TRAIN.txt

# config ที่จะวัด (ชื่อโฟลเดอร์หลัง "_epsilon=") | None = ทุก config ที่เจอ
CONFIGS = ["epsilon=70_lambda1=0.8_lambda2=10"]      # รอบนี้วัดแค่ λ1 = 0.8 (โมเดล fine-tune ไม่เคยเห็น patch ชุดนี้)
# ชุดอื่นที่วัดไปแล้ว: "epsilon=70_lambda1=1_lambda2=10", "epsilon=16_lambda1=1_lambda2=10", "epsilon=70_lambda1=0.9_lambda2=10"

EVAL_PLAN = {                                   # patch -> โมเดลที่ใช้วัด
    "yolov5n":   ["yolov5n"],
    "yolov5s":   ["yolov5s"],
    "yolov5m":   ["yolov5m"],
    "yolov5nsm": ["yolov5m", "yolov5s", "yolov5n"],
}
SEEDS          = None     # None = ทุก seed
INCLUDE_REPEAT = False
SKIP_DONE      = False    # True = ข้าม experiment ที่มีไฟล์ผลครบแล้ว (ใช้ตอนรันต่อหลังหยุดกลางทาง)

OUT_ORIG = "eval_gpu.xlsx"
OUT_FT   = "eval_gpu_ft_{tag}.xlsx"

SPLIT_SEED   = 42
ROUNDS       = 3
DEVICE       = "cuda:0"
CONF_THR     = 0.25
IOU_THR      = 0.45
IMG_SIZE     = 640
WARMUP       = 50
MAX_DET      = 10000
MAX_NMS      = 30000
TARGET_CLASS = 0
MATCH_IOU    = 0.5

if not torch.cuda.is_available():
    raise RuntimeError("CUDA ไม่พร้อมใช้งาน")
torch.backends.cudnn.benchmark = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

sys.path.insert(0, YOLO_ROOT)
from models.experimental import attempt_load


def _sync():
    torch.cuda.synchronize()


def load_model(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"ไม่พบ weights: {path}")
    m = attempt_load(path, device=torch.device(DEVICE), fuse=True)   # ห้ามตั้ง inplace=False
    return m.float().eval()                                          # best.pt เก็บเป็น fp16 -> fp32


def ft_path(model, tag):
    return os.path.join(FT_RUN_DIR, f"cs2_patch_ft_{model}_{tag}", "weights", "best.pt")


def ft_test_frames(model, tag):
    p = os.path.join(FT_DATA, f"cs2_patch_ft_{model}_{tag}", "test_images_DO_NOT_TRAIN.txt")
    if not os.path.isfile(p):
        return None
    return {l.strip() for l in open(p, encoding="utf-8") if l.strip()}


# ─── EXPERIMENTS ─────────────────────────────────────────────
def parse_folder(name):
    base, _, rest = name.partition("_epsilon=")
    config = "epsilon=" + re.split(r"_seed=", rest)[0]
    m = re.search(r"_seed=(\d+)", name)
    return base, config, int(m.group(1)) if m else 42, name.endswith("_repeat")


def find_experiments():
    plan = []
    for r, dirs, _ in os.walk(GPU_DIR):
        for d in dirs:
            if "_epsilon=" not in d or not os.path.isdir(os.path.join(r, d, "final_results")):
                continue
            base, cfg, seed, rep = parse_folder(d)
            if base not in EVAL_PLAN or (CONFIGS and cfg not in CONFIGS):
                continue
            if (rep and not INCLUDE_REPEAT) or (SEEDS and seed not in SEEDS):
                continue
            plan.append((os.path.join(r, d), base, cfg, seed, rep))
    seen = {}
    for item in list(plan):                     # โฟลเดอร์ชื่อซ้ำ (เช่น ก๊อปไว้ 2 ที่) -> วัดแค่ที่เดียว
        key = item[1:]
        if key in seen:
            print(f"[warn] พบซ้ำ: {item[0]}\n       ใช้ {seen[key]} แทน")
            plan.remove(item)
        else:
            seen[key] = item[0]
    cfg_order = {c: i for i, c in enumerate(CONFIGS or [])}
    plan.sort(key=lambda x: (cfg_order.get(x[2], 99), x[2], list(EVAL_PLAN).index(x[1]), x[3], x[4]))
    return plan


def load_patch(exp_path):
    p = torch.load(os.path.join(exp_path, "final_results", "final_patch.pt"), map_location=DEVICE).float()
    return p.unsqueeze(0) if p.ndim == 3 else p


# ─── IMAGES ──────────────────────────────────────────────────
def get_images():
    names = sorted(fnmatch.filter(os.listdir(DATA_PATH), '*.png') + fnmatch.filter(os.listdir(DATA_PATH), '*.jpg'))
    idx = list(range(len(names)))
    random.Random(SPLIT_SEED).shuffle(idx)
    test_set = set(idx[int(len(names) * 0.9):])
    is_test = [i in test_set for i in range(len(names))]
    tensors = []
    for n in names:
        img = cv2.resize(cv2.cvtColor(cv2.imread(os.path.join(DATA_PATH, n)), cv2.COLOR_BGR2RGB),
                         (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
        tensors.append(torch.from_numpy(img.transpose(2, 0, 1)).float().unsqueeze(0).to(DEVICE) / 255.0)
    return names, is_test, tensors


# ─── INFERENCE + NMS ─────────────────────────────────────────
def xywh2xyxy(x):
    y = x.clone()
    y[:, 0] = x[:, 0] - x[:, 2] / 2; y[:, 1] = x[:, 1] - x[:, 3] / 2
    y[:, 2] = x[:, 0] + x[:, 2] / 2; y[:, 3] = x[:, 1] + x[:, 3] / 2
    return y


def conf_filter(pred):
    x = pred[pred[:, 4] > CONF_THR]
    if not x.shape[0]:
        return torch.zeros((0, 6), device=pred.device)
    conf, j = (x[:, 5:] * x[:, 4:5]).max(1, keepdim=True)
    x = torch.cat((xywh2xyxy(x[:, :4]), conf, j.float()), 1)[conf.view(-1) > CONF_THR]
    if x.shape[0] > MAX_NMS:
        x = x[x[:, 4].argsort(descending=True)[:MAX_NMS]]
    return x


def nms(cand):
    if not cand.shape[0]:
        return cand
    keep = torchvision.ops.nms(cand[:, :4] + cand[:, 5:6] * 7680, cand[:, 4], IOU_THR)[:MAX_DET]
    return cand[keep]


OPS    = ['preprocess_ms', 'nn_ms', 'conf_filter_ms', 'nms_ms', 'total_ms']
LABELS = ['Preprocess', 'Neural Net', 'Conf Filter', 'NMS', 'TOTAL']


def run_single(model, img_t, perturb):
    t = {}
    _sync(); t0 = time.perf_counter()
    adv = torch.clamp(img_t + perturb, 0, 1) if perturb is not None else img_t
    _sync(); t['preprocess_ms'] = (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model(adv)
    pred = out[0] if isinstance(out, (list, tuple)) else out
    _sync(); t['nn_ms'] = (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter()
    cand = conf_filter(pred[0])
    _sync(); t['conf_filter_ms'] = (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter()
    dets = nms(cand)
    _sync(); t['nms_ms'] = (time.perf_counter() - t0) * 1000
    t['total_ms'] = sum(t[k] for k in OPS[:-1])
    t['boxes_pre_nms'] = int(cand.shape[0])
    t['boxes_post_nms'] = int(dets.shape[0])
    t['target_post_nms'] = int((dets[:, 5] == TARGET_CLASS).sum().item()) if len(dets) else 0
    return t, dets.cpu()


def warmup(model):
    dummy = torch.zeros(1, 3, IMG_SIZE, IMG_SIZE, device=DEVICE)
    with torch.no_grad():
        for _ in range(WARMUP):
            model(dummy)
    _sync()


def trimmed_mean(v, trim=0.05):
    v = sorted(v); c = int(len(v) * trim)
    return float(np.mean(v[c:len(v) - c] if c > 0 and len(v) > 2 * c else v))


def player_recall(clean, other, mask):
    hit, tot = 0, 0
    for c, n, m in zip(clean, other, mask):
        if not m:
            continue
        c = c[c[:, 5] == TARGET_CLASS]
        if not len(c):
            continue
        tot += len(c)
        n = n[n[:, 5] == TARGET_CLASS]
        if len(n):
            hit += int((torchvision.ops.box_iou(c[:, :4], n[:, :4]).max(1).values >= MATCH_IOU).sum())
    return hit / tot if tot else float('nan')


def dsr(clean, other, mask):
    """ภาพที่ผู้เล่นจริงทุกคนหายไป / ภาพที่ตอน clean เจอผู้เล่น (กล่องปลอมไม่นับว่าเจอ)"""
    ok, tot = 0, 0
    for c, n, m in zip(clean, other, mask):
        if not m:
            continue
        c = c[c[:, 5] == TARGET_CLASS]
        if not len(c):
            continue
        tot += 1
        n = n[n[:, 5] == TARGET_CLASS]
        found = len(n) and bool((torchvision.ops.box_iou(c[:, :4], n[:, :4]).max(1).values >= MATCH_IOU).any())
        ok += 0 if found else 1
    return ok / tot if tot else float('nan')


# ─── EVALUATE ONE (patch, model) ─────────────────────────────
def evaluate(model_name, tensors, names, is_test, patch, tags):
    """groups: 'orig' + แต่ละ tag -> แต่ละกลุ่มมี clean / noisy ของโมเดลตัวเอง"""
    models = {"orig": load_model(MODEL_WEIGHTS[model_name])}
    for tag in tags:
        models[tag] = load_model(ft_path(model_name, tag))
    conds = [(g, c) for g in models for c in ("clean", "noisy")]
    times = {k: [] for k in conds}
    rmeans = {k: {op: [] for op in OPS} for k in conds}
    first = None
    for r in range(1, ROUNDS + 1):
        for m in models.values():
            warmup(m)
        rt = {k: [] for k in conds}; rd = {k: [] for k in conds}
        for i, img in enumerate(tensors):
            s = i % len(conds)
            for g, c in conds[s:] + conds[:s]:          # สลับลำดับทุกภาพ
                t, d = run_single(models[g], img, patch if c == "noisy" else None)
                rt[(g, c)].append(t); rd[(g, c)].append(d)
        for k in conds:
            times[k] += rt[k]
            for op in OPS:
                rmeans[k][op].append(trimmed_mean([x[op] for x in rt[k]]))
        if first is None:
            first = (rt, rd)
        print(f"    round {r}: TOTAL ms  " + "  ".join(f"{g}/{c} {rmeans[(g, c)]['total_ms'][-1]:.2f}" for g, c in conds))
    del models
    torch.cuda.empty_cache()

    ft_masks = {}
    for tag in tags:
        s = ft_test_frames(model_name, tag)
        ft_masks[tag] = [n in s for n in names] if s is not None else None

    out = {}
    for g in ["orig", *tags]:
        bench = []
        for c in ("clean", "noisy"):
            for op, lb in zip(OPS, LABELS):
                v = [x[op] for x in times[(g, c)]]
                bench.append({'Condition': c, 'Operation': lb,
                              'Mean_trimmed': round(trimmed_mean(v), 3), 'Mean_all': round(float(np.mean(v)), 3),
                              'Std_ms': round(float(np.std(v)), 3), 'Min_ms': round(float(np.min(v)), 3),
                              'Max_ms': round(float(np.max(v)), 3),
                              'Std_between_rounds': round(float(np.std(rmeans[(g, c)][op], ddof=1)), 3) if ROUNDS > 1 else 0.0})
        tot = {b['Condition']: b['Mean_trimmed'] for b in bench if b['Operation'] == 'TOTAL'}
        ft, fd = first[0], first[1]
        clean_d = fd[(g, "clean")]
        allm = [True] * len(names)
        mean = lambda c, k: round(float(np.mean([x[k] for x in ft[(g, c)]])), 2)
        rows = [
            ('FPS',                       {c: round(1000 / tot[c], 2) for c in ("clean", "noisy")}),
            ('Boxes pre-NMS',             {c: mean(c, 'boxes_pre_nms') for c in ("clean", "noisy")}),
            ('Boxes post-NMS',            {c: mean(c, 'boxes_post_nms') for c in ("clean", "noisy")}),
            ('Player boxes',              {c: mean(c, 'target_post_nms') for c in ("clean", "noisy")}),
            ('Real-player recall (all)',  {c: round(player_recall(clean_d, fd[(g, c)], allm), 4) for c in ("clean", "noisy")}),
            ('Real-player recall (test)', {c: round(player_recall(clean_d, fd[(g, c)], is_test), 4) for c in ("clean", "noisy")}),
            ('DSR (all)',                 {c: round(dsr(clean_d, fd[(g, c)], allm), 4) for c in ("clean", "noisy")}),
        ]
        if g != "orig" and ft_masks.get(g):
            mk = ft_masks[g]
            rows += [
                (f'Real-player recall (FT-test {sum(mk)} frames)', {c: round(player_recall(clean_d, fd[(g, c)], mk), 4) for c in ("clean", "noisy")}),
                (f'DSR (FT-test {sum(mk)} frames)',                {c: round(dsr(clean_d, fd[(g, c)], mk), 4) for c in ("clean", "noisy")}),
            ]
        det = [{'Metric': m, **v} for m, v in rows]
        out[g] = (pd.DataFrame(bench), pd.DataFrame(det))
        label = "โมเดลเดิม" if g == "orig" else f"fine-tune {g}"
        print(f"\n    ── {model_name} | {label} ──")
        print(out[g][1].to_string(index=False))
    return out


def write(path, sheets):
    """sheets: {model: (bench_df, det_df)} -> 1 sheet ต่อโมเดล: bench แล้วเว้น 2 แถว แล้ว det"""
    with pd.ExcelWriter(path) as w:
        for model, (b, d) in sheets.items():
            b.to_excel(w, sheet_name=model, index=False, startrow=0)
            d.to_excel(w, sheet_name=model, index=False, startrow=len(b) + 3)


def main():
    print(f"GPU: {torch.cuda.get_device_name(0)}  torch {torch.__version__}")
    for tag in FT_TAGS:                                 # เช็กก่อนเริ่ม จะได้ไม่พังกลางทาง
        for m in {x for v in EVAL_PLAN.values() for x in v}:
            if not os.path.isfile(ft_path(m, tag)):
                raise FileNotFoundError(f"ไม่พบโมเดล fine-tune ({tag}, {m}): {ft_path(m, tag)}")
            if ft_test_frames(m, tag) is None:
                print(f"[warn] ไม่พบ test_images_DO_NOT_TRAIN.txt ของ {m}/{tag} -> ไฟล์ ft จะไม่มีแถว FT-test")
    names, is_test, tensors = get_images()
    plan = find_experiments()
    if not plan:
        raise FileNotFoundError(f"ไม่พบ experiment ของ {CONFIGS} ใต้ {GPU_DIR}")
    for cfg in CONFIGS or []:
        n = sum(1 for x in plan if x[2] == cfg)
        print(f"  config {cfg:<38} {n} โฟลเดอร์" + ("   <- [warn] ไม่พบ (ยังไม่ได้เทรน / ชื่อไม่ตรง) ข้ามไป" if n == 0 else ""))
    print(f"ภาพ {len(names)} | rounds {ROUNDS} | fine-tune {FT_TAGS or '-'} | experiment {len(plan)} โฟลเดอร์:")
    for p, base, cfg, seed, rep in plan:
        print(f"  {os.path.relpath(p, GPU_DIR)}  ->  {', '.join(EVAL_PLAN[base])}")

    t_all = time.time()
    saved = []
    for k, (exp_path, base, cfg, seed, rep) in enumerate(plan, 1):
        out_dir = os.path.join(exp_path, "testing")
        files = [os.path.join(out_dir, OUT_ORIG)] + [os.path.join(out_dir, OUT_FT.format(tag=t)) for t in FT_TAGS]
        if SKIP_DONE and all(os.path.isfile(f) for f in files):
            print(f"\n[{k}/{len(plan)}] skip (มีผลแล้ว) {os.path.relpath(exp_path, GPU_DIR)}")
            continue
        print(f"\n{'=' * 90}\n[{k}/{len(plan)}] {os.path.relpath(exp_path, GPU_DIR)}   "
              f"({(time.time() - t_all) / 60:.0f} min ผ่านไป)\n{'=' * 90}")
        patch = load_patch(exp_path)
        results = {}
        for model_name in EVAL_PLAN[base]:
            print(f"\n  MODEL {model_name}")
            results[model_name] = evaluate(model_name, tensors, names, is_test, patch, FT_TAGS)
        os.makedirs(out_dir, exist_ok=True)
        write(files[0], {m: r["orig"] for m, r in results.items()})
        for tag, f in zip(FT_TAGS, files[1:]):
            write(f, {m: r[tag] for m, r in results.items()})
        saved += files
        print("\n  saved:\n    " + "\n    ".join(files))

    print(f"\n{'=' * 90}\nเสร็จ ({(time.time() - t_all) / 60:.1f} min)  ไฟล์ {len(saved)} ไฟล์ อยู่ในโฟลเดอร์ testing ของแต่ละ experiment")


if __name__ == "__main__":
    main()