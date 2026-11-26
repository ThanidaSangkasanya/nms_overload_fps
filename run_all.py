# -*- coding: utf-8 -*-
# run_all_ft.py - รันทั้ง pipeline ต่อกันอัตโนมัติ: สร้าง dataset -> fine-tune -> evaluation
# Usage: python run_all_ft.py          (รันจากโฟลเดอร์ PhantomSponges แล้วปล่อยทิ้งไว้ได้)
#
# มี "break" 2 แบบ
#   1) CHECK  : ตรวจผลทุกขั้น ถ้าผิดปกติจะ "หยุดทันที" พร้อมบอกสาเหตุ (ไม่รันต่อจนได้ผลเพี้ยน)
#   2) COOL   : พักเครื่องระหว่างขั้น + รอ GPU เย็นก่อน evaluation (โน้ตบุ๊กร้อน -> ms เพี้ยน)
#
# รันซ้ำได้: ขั้นที่ผ่านแล้ว (dataset ตรวจผ่าน / train ครบ 50 epoch) จะข้าม -> ถ้าหยุดกลางทาง แก้แล้วรันใหม่ได้เลย
# log ทั้งหมด: experiments\gpu\ft_logs\run_all_ft_<เวลา>.log  (train แต่ละรอบมี log ของตัวเองในโฟลเดอร์เดียวกัน)

import os, sys, time, csv, glob, shutil, subprocess, importlib.util, traceback, math
import numpy as np
import cv2

# ─── CONFIG ──────────────────────────────────────────────────
ROOT       = r"C:\Users\tsang\PhantomSponges"
YOLO       = os.path.join(ROOT, "local_yolos", "yolov5")
DATA_OUT   = r"C:\Users\tsang\Dataset"
MAKE_FILE  = os.path.join(ROOT, "make_patch_dataset.py")
EVAL_FILE  = os.path.join(ROOT, "evaluation_phan_fine.py")     # ใส่โค้ดของ eval_ft_simple.py -> ได้ eval_gpu / eval_gpu_ft_* ใน testing
LOG_DIR    = os.path.join(ROOT, "experiments", "gpu", "ft_logs")

MODELS     = ["yolov5n", "yolov5s", "yolov5m"]
FRACS      = {"tr20": 0.2, "tr50": 0.5}
EPOCHS     = 50
BATCH      = {"yolov5n": 16, "yolov5s": 16, "yolov5m": 8}
N_PATCHES  = 4               # patch ต่อเฟรม (ε70, ε16 × seed 42, 43) -> 1 clean + 4 = 5 ภาพต่อเฟรม
N_FRAMES   = 200

STEPS      = ["dataset", "train", "eval"]     # ลบขั้นที่ไม่อยากรันออกได้
FORCE_DATASET = False        # True = สร้าง dataset ใหม่ทุกชุดแม้ตรวจผ่านแล้ว
FORCE_TRAIN   = False        # True = เทรนใหม่แม้มี best.pt ครบแล้ว (ระวัง: เขียนทับผลเดิม)

COOL_BETWEEN_TRAIN = 120     # วินาทีที่พักระหว่าง train แต่ละรอบ (พักอย่างน้อยเท่านี้เสมอ)
TRAIN_TEMP_TARGET  = 60      # °C — หลังพักแล้ว รอต่อจน GPU เย็นกว่านี้ก่อนเริ่มรอบถัดไป
TRAIN_WAIT_MAX     = 600     # รอเพิ่มสูงสุดกี่วินาที
GPU_TEMP_TARGET    = 55      # °C — ก่อน eval รอจน GPU เย็นกว่านี้
GPU_WAIT_MAX       = 900     # รอสูงสุดกี่วินาที (ถ้ายังไม่เย็นก็เริ่มเลย แต่เตือนใน log)
MIN_MAP50          = 0.05    # mAP@0.5 สูงสุดของการเทรนต่ำกว่านี้ = เทรนพัง -> หยุด


# ─── LOG ─────────────────────────────────────────────────────
class Tee:
    def __init__(self, *s): self.s = s
    def write(self, x):
        for st in self.s:
            st.write(x); st.flush()
    def flush(self):
        for st in self.s: st.flush()


class Stop(Exception):
    """break: เจอสิ่งผิดปกติ -> หยุดทั้ง pipeline"""


def banner(t):
    print(f"\n{'=' * 90}\n  {t}   [{time.strftime('%H:%M:%S')}]\n{'=' * 90}", flush=True)


def check(cond, msg):
    if not cond:
        raise Stop(msg)
    print(f"    [ok] {msg.split(' — ')[0] if ' — ' in msg else msg}")


def keep_awake():
    """กัน Windows sleep ระหว่างรันทิ้งไว้ (จอดับได้ แต่เครื่องไม่หลับ)"""
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
        print("Windows: กันเครื่อง sleep แล้ว (ถ้าเป็นโน้ตบุ๊ก เสียบสายชาร์จไว้)")


def gpu_temp():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout.strip().splitlines()
        return int(out[0])
    except Exception:
        return None


def cool_down(seconds=0, target=None, max_wait=0):
    if seconds:
        print(f"  [cool] พัก {seconds} วินาที ...", flush=True)
        time.sleep(seconds)
    if target is not None:
        t0 = time.time()
        while True:
            t = gpu_temp()
            if t is None:
                print("  [cool] อ่านอุณหภูมิ GPU ไม่ได้ (nvidia-smi) -> พักเพิ่ม 180 วินาทีแทน")
                time.sleep(180); return
            if t <= target:
                print(f"  [cool] GPU {t}°C <= {target}°C พร้อมแล้ว"); return
            if time.time() - t0 > max_wait:
                print(f"  [cool][WARN] รอ {max_wait} วินาทีแล้ว GPU ยัง {t}°C -> เริ่มเลย (ms อาจสูงกว่าปกติเล็กน้อย)"); return
            print(f"  [cool] GPU {t}°C > {target}°C รอ 30 วินาที ...", flush=True)
            time.sleep(30)


# ─── STEP 1: DATASET ─────────────────────────────────────────
def ds_dir(model, tag):
    return os.path.join(DATA_OUT, f"cs2_patch_ft_{model}_{tag}")


def frame_of(img_name):
    """'frame_0001_clean.png' / 'frame_0001_yolov5m_epsilon=70_s42.png' -> 'frame_0001'"""
    stem = os.path.splitext(img_name)[0]
    return stem[:-len("_clean")] if stem.endswith("_clean") else stem.split("_yolov5")[0]


def read_dataset(model, tag):
    d = ds_dir(model, tag)
    info = {}
    for sp in ("train", "val"):
        imgs = sorted(os.listdir(os.path.join(d, "images", sp)))
        labs = sorted(os.listdir(os.path.join(d, "labels", sp)))
        info[sp] = (imgs, labs)
    test = [l.strip() for l in open(os.path.join(d, "test_images_DO_NOT_TRAIN.txt"), encoding="utf-8") if l.strip()]
    return d, info, test


def verify_dataset(model, tag, quiet=False):
    """คืน set ของเฟรมที่ใช้ fine-tune (train + val) — ถ้าผิดปกติ raise Stop"""
    frac = FRACS[tag]
    d = ds_dir(model, tag)
    need = [os.path.join(d, "cs2_patch.yaml"), os.path.join(d, "test_images_DO_NOT_TRAIN.txt")]
    for p in need:
        if not os.path.isfile(p):
            raise Stop(f"{model}/{tag}: ไม่พบ {p}")
    d, info, test = read_dataset(model, tag)
    p = (lambda *a, **k: None) if quiet else print
    if not quiet:
        print(f"  ตรวจ dataset {model} / {tag}")
    used = set()
    for sp, (imgs, labs) in info.items():
        if len(imgs) == 0:
            raise Stop(f"{model}/{tag}: images/{sp} ว่าง")
        if [os.path.splitext(x)[0] for x in imgs] != [os.path.splitext(x)[0] for x in labs]:
            raise Stop(f"{model}/{tag}: images/{sp} กับ labels/{sp} ไม่ตรงกัน ({len(imgs)} vs {len(labs)})")
        if len(imgs) % (1 + N_PATCHES):
            raise Stop(f"{model}/{tag}: {sp} มี {len(imgs)} ภาพ หาร {1 + N_PATCHES} ไม่ลงตัว (patch ขาด?)")
        frames = {frame_of(x) for x in imgs}
        if len(frames) * (1 + N_PATCHES) != len(imgs):
            raise Stop(f"{model}/{tag}: {sp} บางเฟรมมีภาพไม่ครบ {1 + N_PATCHES} แบบ")
        others = {x for x in imgs if not x.endswith("_clean.png") and model not in x}
        if others:
            raise Stop(f"{model}/{tag}: เจอ patch ของโมเดลอื่นใน {sp}: {sorted(others)[:3]}")
        if any("_s44" in x for x in imgs):
            raise Stop(f"{model}/{tag}: เจอ patch seed 44 ใน {sp} (ต้องเก็บไว้ทดสอบ)")
        used |= frames
        p(f"    [ok] {sp}: {len(frames)} เฟรม × {1 + N_PATCHES} = {len(imgs)} ภาพ, label ครบ")
    test_frames = {os.path.splitext(x)[0] for x in test}
    if used & test_frames:
        raise Stop(f"{model}/{tag}: เฟรม test รั่วเข้า train/val: {sorted(used & test_frames)[:5]}")
    p(f"    [ok] test {len(test_frames)} เฟรม ไม่ซ้ำกับ train/val")
    exp_tv = int(round(N_FRAMES * frac))
    if len(test_frames) != N_FRAMES - exp_tv:
        raise Stop(f"{model}/{tag}: test มี {len(test_frames)} เฟรม แต่ควรเป็น {N_FRAMES - exp_tv}")
    if len(used) + len(test_frames) > N_FRAMES or len(used) > exp_tv:
        raise Stop(f"{model}/{tag}: จำนวนเฟรมรวมผิด (train+val {len(used)}, test {len(test_frames)})")
    if len(used) < exp_tv:
        print(f"    [WARN] train+val {len(used)} < {exp_tv} เฟรม (บางเฟรมไม่มี label ถูกข้าม)")
    # patch ถูกใส่จริง: ภาพติด patch ต้องต่างจาก clean
    imgs = info["train"][0]
    f0 = frame_of(imgs[0])
    clean = cv2.imread(os.path.join(d, "images", "train", f"{f0}_clean.png")).astype(np.float32)
    for x in [i for i in imgs if frame_of(i) == f0 and not i.endswith("_clean.png")]:
        adv = cv2.imread(os.path.join(d, "images", "train", x)).astype(np.float32)
        diff = np.abs(adv - clean).mean()
        if diff < 0.5:
            raise Stop(f"{model}/{tag}: {x} แทบไม่ต่างจาก clean (diff {diff:.2f}) — patch ไม่ถูกใส่?")
    p(f"    [ok] ภาพติด patch ต่างจาก clean จริง")
    return used, test_frames


def step_dataset():
    banner("STEP 1/3 : สร้าง + ตรวจ dataset")
    sets = {}
    for tag, frac in FRACS.items():
        for m in MODELS:
            ok = False
            if not FORCE_DATASET:
                try:
                    sets[(m, tag)] = verify_dataset(m, tag, quiet=True)
                    ok = True
                    print(f"  [skip] {m}/{tag}: มีอยู่แล้วและตรวจผ่าน")
                except Stop:
                    pass
            if not ok:
                print(f"\n  สร้าง {m} / {tag} ...", flush=True)
                r = subprocess.run([sys.executable, MAKE_FILE, "--model", m, "--train-frac", str(frac)],
                                   cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace",
                                   env=dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1"))
                print("\n".join("    | " + l for l in r.stdout.strip().splitlines()[-4:]))
                if r.returncode != 0:
                    print(r.stderr)
                    raise Stop(f"{os.path.basename(MAKE_FILE)} {m} {tag} error (code {r.returncode})")
                sets[(m, tag)] = verify_dataset(m, tag)
    # ทุกโมเดลต้องใช้เฟรมชุดเดียวกัน และ tr20 ต้องอยู่ใน tr50
    print("\n  ตรวจข้ามชุด")
    for tag in FRACS:
        ref = sets[(MODELS[0], tag)]
        for m in MODELS[1:]:
            check(sets[(m, tag)] == ref, f"{tag}: {m} ใช้เฟรมชุดเดียวกับ {MODELS[0]} — เฟรมไม่ตรงกันระหว่างโมเดล")
    if "tr20" in FRACS and "tr50" in FRACS:
        for m in MODELS:
            check(sets[(m, "tr20")][0] <= sets[(m, "tr50")][0], f"{m}: เฟรม tr20 อยู่ในชุด tr50 ทั้งหมด — ไม่ซ้อนกัน")


# ─── STEP 2: TRAIN ───────────────────────────────────────────
def run_name(m, tag):
    return f"cs2_patch_ft_{m}_{tag}"


def read_results(run_dir):
    p = os.path.join(run_dir, "results.csv")
    if not os.path.isfile(p):
        return None
    with open(p, newline="") as f:
        rows = [{k.strip(): v.strip() for k, v in r.items()} for r in csv.DictReader(f)]
    return rows


def train_done(m, tag):
    run_dir = os.path.join(YOLO, "runs", "train", run_name(m, tag))
    rows = read_results(run_dir)
    return bool(rows) and len(rows) == EPOCHS and os.path.isfile(os.path.join(run_dir, "weights", "best.pt"))


def verify_train(m, tag):
    run_dir = os.path.join(YOLO, "runs", "train", run_name(m, tag))
    print(f"  ตรวจผล train {run_name(m, tag)}")
    check(os.path.isfile(os.path.join(run_dir, "weights", "best.pt")), f"มี weights\\best.pt — ไม่พบ best.pt ใน {run_dir}")
    rows = read_results(run_dir)
    check(rows is not None, f"มี results.csv — ไม่พบ results.csv ใน {run_dir}")
    check(len(rows) == EPOCHS, f"เทรนครบ {EPOCHS} epoch — results.csv มี {len(rows)} แถว (เทรนไม่จบ / ต่อท้ายไฟล์เก่า)")
    loss_cols = [k for k in rows[0] if "loss" in k]
    bad = [(i, k) for i, r in enumerate(rows) for k in loss_cols if not math.isfinite(float(r[k]))]
    check(not bad, f"loss ไม่มี NaN/inf — เจอ NaN/inf ที่ epoch {bad[:3]}")
    mk = [k for k in rows[0] if k.endswith("mAP_0.5")]
    if mk:
        maps = [float(r[mk[0]]) for r in rows]
        check(max(maps) >= MIN_MAP50, f"mAP@0.5 สูงสุด {max(maps):.3f} >= {MIN_MAP50} — เทรนพัง (mAP@0.5 สูงสุด {max(maps):.3f})")
        l0 = sum(float(rows[0][k]) for k in loss_cols if k.startswith("train/"))
        l1 = sum(float(rows[-1][k]) for k in loss_cols if k.startswith("train/"))
        print(f"    train loss {l0:.4f} -> {l1:.4f}   mAP@0.5 epoch1 {maps[0]:.3f} -> best {max(maps):.3f}")
        if l1 > l0:
            print("    [WARN] train loss ตอนจบสูงกว่าตอนเริ่ม — ดู log ของรอบนี้")


def step_train():
    banner("STEP 2/3 : fine-tune")
    os.makedirs(LOG_DIR, exist_ok=True)
    jobs = [(m, tag) for tag in FRACS for m in MODELS]
    env = dict(os.environ, PYTHONPATH=ROOT, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    for k, (m, tag) in enumerate(jobs, 1):
        name = run_name(m, tag)
        print(f"\n  [{k}/{len(jobs)}] {name}")
        if not FORCE_TRAIN and train_done(m, tag):
            print("  [skip] เทรนครบแล้ว")
            verify_train(m, tag)
            continue
        run_dir = os.path.join(YOLO, "runs", "train", name)
        if os.path.isdir(run_dir):      # ผลค้างจากรอบที่ไม่จบ -> ลบ (กัน results.csv ต่อท้ายของเก่า)
            print(f"  ลบผลค้าง {run_dir}")
            shutil.rmtree(run_dir)
        verify_dataset(m, tag, quiet=True)
        cmd = [sys.executable, "train.py", "--weights", os.path.join("weights", f"{m}.pt"),
               "--data", os.path.join(ds_dir(m, tag), "cs2_patch.yaml"), "--img", "640",
               "--batch", str(BATCH[m]), "--epochs", str(EPOCHS), "--name", name, "--exist-ok"]
        print("  " + " ".join(cmd), flush=True)
        log_path = os.path.join(LOG_DIR, f"{name}.log")
        t0 = time.time()
        with open(log_path, "w", encoding="utf-8") as lf:
            p = subprocess.Popen(cmd, cwd=YOLO, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True, encoding="utf-8", errors="replace")
            last = time.time()
            for line in p.stdout:
                lf.write(line); lf.flush()
                if time.time() - last > 60 or "Epoch" in line or "Error" in line or "error" in line:
                    sys.__stdout__.write("    " + line.rstrip()[:160] + "\n"); last = time.time()
            code = p.wait()
        mins = (time.time() - t0) / 60
        print(f"  train จบ code {code}  ({mins:.1f} min)  log: {log_path}")
        if code != 0:
            tail = open(log_path, encoding="utf-8", errors="replace").read().splitlines()[-25:]
            print("\n".join("    | " + l for l in tail))
            raise Stop(f"train.py {name} error (code {code}) — ดู log ด้านบน")
        verify_train(m, tag)
        if k < len(jobs):
            print(f"  [break] พักก่อนรอบถัดไป ({jobs[k][0]}/{jobs[k][1]})")
            cool_down(COOL_BETWEEN_TRAIN, TRAIN_TEMP_TARGET, TRAIN_WAIT_MAX)
    print(f"\n  [break] fine-tune ครบ {len(jobs)} รอบแล้ว")


# ─── STEP 3: EVAL ────────────────────────────────────────────
def step_eval():
    banner("STEP 3/3 : evaluation (โมเดลเดิม + fine-tune, tr20 + tr50)")
    for tag in FRACS:
        for m in MODELS:
            check(train_done(m, tag), f"มีโมเดล fine-tune {m}/{tag} ครบ — ยังไม่มี best.pt / เทรนไม่ครบของ {m}/{tag}")
    print("  [break] พักเครื่องก่อน evaluation")
    cool_down(60, GPU_TEMP_TARGET, GPU_WAIT_MAX)
    spec = importlib.util.spec_from_file_location("E", EVAL_FILE)
    E = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(E)
    check(hasattr(E, "FT_TAGS"), f"{os.path.basename(EVAL_FILE)} เป็นตัวใหม่ (มี FT_TAGS) — ยังเป็น eval ตัวเก่า")
    if hasattr(E, "OUT_ORIG"):          # eval แบบแยกไฟล์ (eval_ft_simple): testing\eval_gpu.xlsx + eval_gpu_ft_<tag>.xlsx
        return eval_simple(E)
    check("inplace = False" not in open(EVAL_FILE, encoding="utf-8").read(), "eval ไม่ตั้ง inplace=False — eval ตัวเก่าที่มี bug")
    E.FT_TAGS[:] = list(FRACS)
    E.FT_MODELS[:] = MODELS
    E.main()

    # ตรวจผลหลัง eval (เตือน ไม่หยุด เพราะ eval จบแล้ว)
    import pandas as pd
    print("\n  ตรวจผล evaluation")
    for tag in FRACS:
        p = os.path.join(E.BASE, "gpu", f"eval_report_cmp_{tag}.xlsx")
        check(os.path.isfile(p), f"มี {os.path.basename(p)} — ไม่พบไฟล์ผล {p}")
        df = pd.read_excel(p, sheet_name="report_per_seed")
        print(f"    {tag}: {len(df)} แถว  ({df['Pair'].nunique()} คู่ × config × seed)")
        for col in ("recall_all | clean", "recall_FTtest | clean_ft"):
            if col in df and not np.allclose(df[col].dropna(), 1.0):
                print(f"    [WARN] {col} ไม่เท่ากับ 1 ทุกแถว — clean ควรเทียบกับตัวเองได้ 1.0")
        o = df.filter(like="preNMS | clean").iloc[:, 0]
        n = df.filter(like="preNMS | noisy").iloc[:, 0]
        if (n <= o).all():
            print("    [WARN] patch ไม่ทำให้ pre-NMS ของโมเดลเดิมเพิ่มเลย — เช็กว่าโหลด patch ถูกไหม")


def eval_simple(E):
    print(f"  eval แบบแยกไฟล์: {E.OUT_ORIG} + " + ", ".join(E.OUT_FT.format(tag=t) for t in FRACS))
    E.FT_TAGS[:] = list(FRACS)
    t_start = time.time()
    E.main()
    print("\n  ตรวจผล evaluation")
    plan = E.find_experiments()
    missing, stale = [], []
    for exp_path, *_ in plan:
        for f in [E.OUT_ORIG] + [E.OUT_FT.format(tag=t) for t in FRACS]:
            p = os.path.join(exp_path, "testing", f)
            if not os.path.isfile(p):
                missing.append(p)
            elif os.path.getmtime(p) < t_start and not getattr(E, "SKIP_DONE", False):
                stale.append(p)
    print(f"    {len(plan)} โฟลเดอร์ experiment × {1 + len(FRACS)} ไฟล์")
    check(not missing, f"มีไฟล์ผลครบทุกโฟลเดอร์ — ขาด {len(missing)} ไฟล์ เช่น {missing[:2]}")
    if stale:
        print(f"    [WARN] {len(stale)} ไฟล์ไม่ได้ถูกเขียนใหม่ในรอบนี้ เช่น {stale[0]}")
    import pandas as pd
    p = os.path.join(plan[0][0], "testing", E.OUT_ORIG)
    d = pd.read_excel(p, sheet_name=0, header=None)
    row = d[d[0] == 'Real-player recall (all)']
    if not row.empty and float(row.iloc[0, 1]) != 1.0:
        print(f"    [WARN] recall ของ clean ใน {p} ไม่เท่ากับ 1")


# ─── MAIN ────────────────────────────────────────────────────
def main():
    os.makedirs(LOG_DIR, exist_ok=True)
    log_path = os.path.join(LOG_DIR, f"run_all_ft_{time.strftime('%Y%m%d_%H%M%S')}.log")
    log = open(log_path, "w", encoding="utf-8")
    sys.stdout = Tee(sys.__stdout__, log)
    sys.stderr = Tee(sys.__stderr__, log)
    print(f"run_all_ft  start {time.strftime('%Y-%m-%d %H:%M:%S')}   steps {STEPS}\nlog: {log_path}")
    for f in (MAKE_FILE, EVAL_FILE, os.path.join(YOLO, "train.py")):
        if not os.path.isfile(f):
            print(f"[STOP] ไม่พบไฟล์ {f}"); return
    keep_awake()
    t0 = time.time()
    try:
        if "dataset" in STEPS: step_dataset()
        if "train" in STEPS:   step_train()
        if "eval" in STEPS:    step_eval()
    except Stop as e:
        print(f"\n{'!' * 90}\n  [STOP] {e}\n  หยุดแล้ว ({(time.time() - t0) / 60:.1f} min) — แก้แล้วรันใหม่ได้ ขั้นที่ผ่านแล้วจะถูกข้าม\n{'!' * 90}")
        print(f"log: {log_path}")
        sys.exit(1)
    except Exception:
        traceback.print_exc()
        print(f"\n[STOP] error ที่ไม่คาดคิด ({(time.time() - t0) / 60:.1f} min)  log: {log_path}")
        sys.exit(1)
    banner(f"เสร็จทั้งหมด ({(time.time() - t0) / 60:.1f} min)")
    print("ผล: ในโฟลเดอร์ testing ของแต่ละ patch -> eval_gpu.xlsx (โมเดลเดิม) + eval_gpu_ft_tr20.xlsx + eval_gpu_ft_tr50.xlsx")
    print(f"log: {log_path}")


if __name__ == "__main__":
    main()