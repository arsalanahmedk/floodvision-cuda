#!/usr/bin/env python3
"""FloodVision real-data model improvement experiments (v2).

Downloads ALL official Sen1Floods11 hand-labeled split chips
(train 252 / valid 89 / test 90), then compares, on the SAME chips:
 A full-data baseline 5-feature logistic
 B richer RGB features (ratios, excess-green, squares/interactions)
 C per-chip 2-98 percentile stretch vs fixed 0..0.35 scaling
 D sampling ratios water:not = 1:1, 1:2, 1:3 (+ threshold sweep on valid)
 E post-processing: majority iterations, opening, closing
 F ceiling only: + NIR NDWI feature (not deployable in RGB pipeline)

Selection by VALID mean per-chip IoU; test reported once for the winner
(and for every experiment, for transparency). Writes
results/real_training_v2.json. Does NOT touch model.json / website.
"""
import csv, json, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import tifffile

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))
from pipeline import gaussian_blur, majority_cleanup, otsu_threshold  # noqa
from train_real import chip_metrics, mean_metrics, download_one  # noqa

RNG = np.random.default_rng(42)
SPLITS = {"train": "flood_train_data.csv", "valid": "flood_valid_data.csv",
          "test": "flood_test_data.csv"}
EPS = 1e-6

FEATURE_FORMULAS = {
 "base5": "[B-R, G-R, B-G, (R+G+B)/3, max(RGB)-min(RGB)] on blurred 0..1 RGB",
 "rich": "base5 + [(G-B)/(G+B+eps), (B-R)/(B+R+eps), 2G-R-B]",
 "rich_sq": "rich + [(B-R)^2, (G-B)^2, brightness^2, (B-R)*(G-R)]",
 "ndwi": "base5 + [(G-NIR)/(G+NIR+eps)]  (NIR=B8 idx7; ceiling only)",
}

def chip_ids(csv_name):
    with open(ROOT/"data/real/splits"/csv_name) as fh:
        return [r[0].replace("_S1Hand.tif","") for r in csv.reader(fh) if r]

def load_raw(split, cid):
    d = ROOT/"data/real"/split
    try:
        s2 = tifffile.imread(d/f"{cid}_S2Hand.tif")
        lab = tifffile.imread(d/f"{cid}_LabelHand.tif")
    except Exception as e:
        print("LOAD FAIL", split, cid, e); return None
    if s2.ndim != 3: return None
    if s2.shape[0] == 13 and s2.shape[1] > 13: s2 = np.moveaxis(s2,0,-1)
    if s2.shape[2] < 8: return None
    sel = s2[:,:,[3,2,1,7]].astype(np.float32)/10000.0  # slice before float (OOM)
    rgb = sel[:,:,:3].astype(np.float16)   # R,G,B reflectance
    nir = sel[:,:,3].astype(np.float16)
    lab = np.asarray(lab).reshape(rgb.shape[:2]).astype(np.int16)
    return rgb, nir, lab

def to_rgb01(rgb_refl, norm):
    if norm == "fixed":
        return np.clip(rgb_refl/0.35, 0, 1)
    # per-chip per-channel 2-98 percentile stretch (histogram-implementable)
    out = np.empty_like(rgb_refl)
    for c in range(3):
        lo, hi = np.percentile(rgb_refl[:,:,c], [2, 98])
        out[:,:,c] = np.clip((rgb_refl[:,:,c]-lo)/max(hi-lo,1e-6), 0, 1)
    return out

def blur01(rgb01):
    u8 = np.clip(np.rint(rgb01*255),0,255).astype(np.uint8)
    return gaussian_blur(u8).astype(np.float32)/255.0

def features(rgb01, nir_refl, featset):
    r,g,b = rgb01[:,:,0], rgb01[:,:,1], rgb01[:,:,2]
    bright = (r+g+b)/3.0
    sat = rgb01.max(2)-rgb01.min(2)
    base = [b-r, g-r, b-g, bright, sat]
    if featset == "base5": cols = base
    elif featset in ("rich","rich_sq"):
        cols = base + [(g-b)/(g+b+EPS), (b-r)/(b+r+EPS), 2*g-r-b]
        if featset == "rich_sq":
            cols += [(b-r)**2, (g-b)**2, bright**2, (b-r)*(g-r)]
    elif featset == "ndwi":
        nir01 = np.clip(nir_refl/0.35,0,1)
        cols = base + [(g-nir01)/(g+nir01+EPS)]
    else: raise ValueError(featset)
    return np.stack(cols, axis=-1).astype(np.float32)

def train_logistic(X, y, lam_frac=1e-4):
    Xb = np.concatenate([np.ones((len(X),1)), X.astype(np.float64)],1)
    w = np.zeros(Xb.shape[1]); lam = lam_frac*len(X)
    reg = np.ones(len(w)); reg[0]=0
    for _ in range(40):
        p = 1/(1+np.exp(-(Xb@w)))
        grad = Xb.T@(p-y) + lam*reg*w
        s = np.maximum(p*(1-p),1e-9)
        H = (Xb*s[:,None]).T@Xb + lam*np.diag(reg)
        step = np.linalg.solve(H, grad); w -= step
        if np.max(np.abs(step)) < 1e-8: break
    return w

def score_map(feats, w):
    z = w[0] + feats @ w[1:].astype(np.float32)
    return np.clip(np.rint(255/(1+np.exp(-z))),0,255).astype(np.uint8)

def post(mask_u8, mode):
    if mode == "none": return mask_u8 > 0
    if mode == "majority1": return majority_cleanup(mask_u8) > 0
    if mode == "majority2": return majority_cleanup(majority_cleanup(mask_u8)) > 0
    m = mask_u8 > 0
    def erode(x):
        return (x & np.roll(x,1,0) & np.roll(x,-1,0) & np.roll(x,1,1) & np.roll(x,-1,1))
    def dilate(x):
        return (x | np.roll(x,1,0) | np.roll(x,-1,0) | np.roll(x,1,1) | np.roll(x,-1,1))
    if mode == "opening": return dilate(erode(m))
    if mode == "closing": return erode(dilate(m))
    if mode == "majority1_closing":
        mm = majority_cleanup(mask_u8) > 0
        return erode(dilate(mm))
    raise ValueError(mode)

def eval_scores(scores_labels, thr, post_mode="majority1"):
    rows=[]
    for score, lab in scores_labels:
        mask = post(np.where(score>thr,255,0).astype(np.uint8), post_mode)
        rows.append(chip_metrics(mask, lab))
    return mean_metrics(rows)

def main():
    # ---- download all ----
    wanted = {s: chip_ids(c) for s,c in SPLITS.items()}
    jobs = [(s,c) for s in SPLITS for c in wanted[s]]
    with ThreadPoolExecutor(max_workers=16) as pool:
        res = list(pool.map(download_one, jobs))
    downloaded = {s:[c for sp,c,ok in res if sp==s and ok] for s in SPLITS}
    for s in SPLITS: print(s, "downloaded", len(downloaded[s]), "/", len(wanted[s]), flush=True)

    data = {}
    for s in SPLITS:
        chips=[]
        for cid in downloaded[s]:
            loaded = load_raw(s,cid)
            if loaded: chips.append((cid,)+loaded)
        data[s]=chips; print(s,"loaded",len(chips), flush=True)

    # ---- experiment grid ----
    # (name, norm, featset, neg_ratio)  neg_ratio = not-water per water
    configs = [
        ("A_full_base5_fixed_1to1", "fixed","base5",1),
        ("B_rich_fixed_1to1",       "fixed","rich",1),
        ("B_rich_sq_fixed_1to1",    "fixed","rich_sq",1),
        ("C_base5_pct_1to1",        "pct","base5",1),
        ("C_rich_pct_1to1",         "pct","rich",1),
        ("C_rich_sq_pct_1to1",      "pct","rich_sq",1),
        ("D_rich_fixed_1to2",       "fixed","rich",2),
        ("D_rich_fixed_1to3",       "fixed","rich",3),
        ("D_rich_pct_1to2",         "pct","rich",2),
        ("D_rich_pct_1to3",         "pct","rich",3),
        ("F_ndwi_ceiling_fixed_1to1","fixed","ndwi",1),
    ]
    # group by (norm, featset): compute train samples + valid/test feats once
    groups = {}
    for cfg in configs: groups.setdefault((cfg[1],cfg[2]),[]).append(cfg)

    experiments = {}
    score_cache = {}   # name -> (valid_scores, test_scores, weights)
    for (norm, featset), cfgs in groups.items():
        print("group", norm, featset, flush=True)
        # sample train pixels (per chip cap) once
        pos_list, neg_list = [], []
        for cid, rgb, nir, lab in data["train"]:
            fm = features(blur01(to_rgb01(rgb,norm)), nir, featset); feats = fm.reshape(-1, fm.shape[-1])
            y = lab.ravel()
            for cls, bucket in ((1,pos_list),(0,neg_list)):
                idx = np.flatnonzero(y==cls)
                if len(idx) > 6000: idx = RNG.choice(idx,6000,replace=False)
                bucket.append(feats[idx])
        pos = np.concatenate(pos_list); neg = np.concatenate(neg_list)
        print("  sampled pos",len(pos),"neg",len(neg), flush=True)
        # valid/test feature maps computed per model below via score pass:
        # precompute blurred rgb01 per chip to avoid redoing blur per config
        def chip_feats(split):
            out=[]
            for cid, rgb, nir, lab in data[split]:
                out.append((features(blur01(to_rgb01(rgb,norm)), nir, featset), lab))
            return out
        valid_feats = chip_feats("valid"); test_feats = chip_feats("test")
        for name, _, _, neg_ratio in cfgs:
            n_pos = min(len(pos), 200_000)
            n_neg = min(len(neg), n_pos*neg_ratio)
            X = np.concatenate([pos[RNG.choice(len(pos),n_pos,replace=False)],
                                neg[RNG.choice(len(neg),n_neg,replace=False)]])
            y = np.concatenate([np.ones(n_pos),np.zeros(n_neg)])
            w = train_logistic(X,y)
            v_scores = [(score_map(f,w),lab) for f,lab in valid_feats]
            t_scores = [(score_map(f,w),lab) for f,lab in test_feats]
            # threshold sweep on valid
            best_thr, best_iou = None,-1
            for thr in range(20,241,5):
                m = eval_scores(v_scores,thr)["iou"]
                if m>best_iou: best_iou,best_thr=m,thr
            vm = eval_scores(v_scores,best_thr); tm = eval_scores(t_scores,best_thr)
            vo = mean_metrics([chip_metrics(post(np.where(s>otsu_threshold(s),255,0).astype(np.uint8),"majority1"),lab) for s,lab in v_scores])
            experiments[name] = {
                "norm":norm,"featset":featset,"neg_ratio":neg_ratio,
                "train_pixels":int(len(X)),"weights":[float(v) for v in w],
                "threshold":int(best_thr),"valid":vm,"valid_otsu":vo,"test":tm}
            score_cache[name]=(v_scores,t_scores)
            print(f"  {name}: thr={best_thr} validIoU={vm['iou']:.4f} testIoU={tm['iou']:.4f}", flush=True)
        del valid_feats, test_feats, pos, neg

    # ---- E post-processing on top-3 deployable by valid ----
    deployable = [n for n in experiments if not n.startswith("F_")]
    ranked = sorted(deployable, key=lambda n:-experiments[n]["valid"]["iou"])
    post_results = {}
    for name in ranked[:3]:
        v_scores,t_scores = score_cache[name]
        thr = experiments[name]["threshold"]
        for mode in ("none","majority1","majority2","opening","closing","majority1_closing"):
            # re-sweep threshold per post mode on valid for fairness
            bt,bi=None,-1
            for t in range(20,241,5):
                m=eval_scores(v_scores,t,mode)["iou"]
                if m>bi: bi,bt=m,t
            post_results[f"{name}__{mode}"]={
                "post":mode,"threshold":int(bt),
                "valid":eval_scores(v_scores,bt,mode),
                "test":eval_scores(t_scores,bt,mode)}
            print("post",name,mode,"validIoU",round(bi,4), flush=True)

    # ---- choose best deployable (config+post) by valid ----
    candidates = [(experiments[n]["valid"]["iou"], n, "majority1", experiments[n]["threshold"]) for n in deployable]
    candidates += [(v["valid"]["iou"], k.rsplit("__",1)[0], v["post"], v["threshold"]) for k,v in post_results.items()]
    candidates.sort(reverse=True)
    best_iou, best_name, best_post, best_thr = candidates[0]
    best = experiments[best_name]
    v_scores,t_scores = score_cache[best_name]
    chosen = {
        "experiment":best_name,"norm":best["norm"],"featset":best["featset"],
        "feature_formula":FEATURE_FORMULAS[best["featset"]],
        "neg_ratio":best["neg_ratio"],"post_processing":best_post,
        "weights":best["weights"],"threshold":int(best_thr),
        "valid":eval_scores(v_scores,best_thr,best_post),
        "test":eval_scores(t_scores,best_thr,best_post),
        "selection_rule":"max valid mean per-chip IoU among deployable RGB configs+post variants",
    }
    print("CHOSEN", chosen["experiment"], best_post, "valid", round(chosen["valid"]["iou"],4),
          "test", round(chosen["test"]["iou"],4), flush=True)

    out = {
        "dataset":"Sen1Floods11 v1.1 hand-labeled, ALL official split chips",
        "chips_requested":{s:len(wanted[s]) for s in SPLITS},
        "chips_downloaded":{s:len(downloaded[s]) for s in SPLITS},
        "chips_loaded":{s:len(data[s]) for s in SPLITS},
        "feature_formulas":FEATURE_FORMULAS,
        "norms":{"fixed":"rgb01=clip(reflectance/0.35,0,1)",
                 "pct":"per-chip per-channel 2-98 percentile stretch (histogram-implementable; needs per-image percentile pass before scoring kernel)"},
        "experiments":experiments,
        "post_processing":post_results,
        "chosen":chosen,
        "previous_subset_test_iou":0.262018886632044,
    }
    dest = ROOT/"results/real_training_v2.json"
    dest.write_text(json.dumps(out,indent=2))
    print("wrote",dest)

if __name__ == "__main__":
    main()
