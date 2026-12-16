#!/usr/bin/env python3
"""Extra flaw-fixing experiments on top of train_real_v2:
 G small MLP (24 tanh hidden) on rich RGB features — still a per-pixel
   function, computable in the CUDA score kernel (weights in constant mem)
 H texture/context features: rich + (pixel - large-scale blur) colour
   differences + local brightness contrast (multi-pass blur, CUDA-feasible)
Merges results into results/real_training_v2.json under extra_experiments
and updates chosen only if valid IoU beats the v2 winner.
"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT/"backend")); sys.path.insert(0, str(ROOT/"tools"))
from pipeline import gaussian_blur, majority_cleanup  # noqa
from train_real import chip_metrics, mean_metrics  # noqa
from train_real_v2 import (SPLITS, chip_ids, load_raw, to_rgb01, blur01,
                           features, train_logistic, score_map, post,
                           eval_scores, RNG)

def texture_feats(rgb01):
    small = blur01(rgb01)
    big_u8 = np.clip(np.rint(small*255),0,255).astype(np.uint8)
    for _ in range(6):
        big_u8 = gaussian_blur(big_u8)
    big = big_u8.astype(np.float32)/255.0
    rich = features(small, None, "rich")
    diff = small - big
    bright = small.mean(2); bright_big = big.mean(2)
    extra = np.stack([diff[:,:,0], diff[:,:,1], diff[:,:,2],
                      bright-bright_big, np.abs(diff).mean(2)], -1)
    return np.concatenate([rich, extra.astype(np.float32)], -1)

def train_mlp(X, y, hidden=24, epochs=14, bs=4096, lr=2e-3, wd=1e-4):
    rng = np.random.default_rng(7)
    mu, sd = X.mean(0), X.std(0)+1e-6
    Xn = ((X-mu)/sd).astype(np.float32)
    d = X.shape[1]
    W1 = rng.normal(0, np.sqrt(2/d), (d,hidden)).astype(np.float32); b1 = np.zeros(hidden,np.float32)
    W2 = rng.normal(0, np.sqrt(2/hidden), (hidden,1)).astype(np.float32); b2 = np.zeros(1,np.float32)
    params = [W1,b1,W2,b2]
    m = [np.zeros_like(p) for p in params]; v = [np.zeros_like(p) for p in params]
    t = 0
    for ep in range(epochs):
        idx = rng.permutation(len(Xn))
        for i in range(0, len(idx), bs):
            j = idx[i:i+bs]; xb, yb = Xn[j], y[j].astype(np.float32).reshape(-1,1)
            h = np.tanh(xb@W1+b1); z = h@W2+b2
            p = 1/(1+np.exp(-z)); dz = (p-yb)/len(j)
            gW2 = h.T@dz + wd*W2; gb2 = dz.sum(0)
            dh = (dz@W2.T)*(1-h*h); gW1 = xb.T@dh + wd*W1; gb1 = dh.sum(0)
            t += 1
            for k,g in enumerate([gW1,gb1,gW2,gb2]):
                m[k] = .9*m[k]+.1*g; v[k] = .999*v[k]+.001*g*g
                params[k] -= lr*(m[k]/(1-.9**t))/(np.sqrt(v[k]/(1-.999**t))+1e-8)
            W1,b1,W2,b2 = params
    return {"mu":mu,"sd":sd,"W1":W1,"b1":b1,"W2":W2,"b2":b2}

def mlp_score(feats, model):
    Xn = ((feats-model["mu"])/model["sd"]).astype(np.float32)
    h = np.tanh(Xn@model["W1"]+model["b1"])
    z = (h@model["W2"]+model["b2"])[:,:,0]
    return np.clip(np.rint(255/(1+np.exp(-z))),0,255).astype(np.uint8)

def sample_pixels(data, feat_fn, per_chip=6000):
    pos,neg=[],[]
    for cid,rgb,nir,lab in data:
        fm = feat_fn(rgb); feats = fm.reshape(-1,fm.shape[-1]); y=lab.ravel()
        for cls,bucket in ((1,pos),(0,neg)):
            idx=np.flatnonzero(y==cls)
            if len(idx)>per_chip: idx=RNG.choice(idx,per_chip,replace=False)
            bucket.append(feats[idx])
    return np.concatenate(pos), np.concatenate(neg)

def run_config(name, data, feat_fn, kind):
    pos,neg = sample_pixels(data["train"], feat_fn)
    n=min(len(pos),200_000)
    X=np.concatenate([pos[RNG.choice(len(pos),n,replace=False)],
                      neg[RNG.choice(len(neg),n,replace=False)]])
    y=np.concatenate([np.ones(n),np.zeros(n)])
    if kind=="mlp":
        model=train_mlp(X,y); scorer=lambda f: mlp_score(f,model)
        weights={"type":"mlp24_tanh","mu":model["mu"].tolist(),"sd":model["sd"].tolist(),
                 "W1":model["W1"].tolist(),"b1":model["b1"].tolist(),
                 "W2":model["W2"].ravel().tolist(),"b2":float(model["b2"][0])}
    else:
        w=train_logistic(X,y); scorer=lambda f: score_map(f,w)
        weights={"type":"logistic","weights":[float(v) for v in w]}
    def scores(split):
        return [(scorer(feat_fn(rgb)),lab) for cid,rgb,nir,lab in data[split]]
    v_scores,t_scores=scores("valid"),scores("test")
    best=None
    for post_mode in ("majority1","majority2","opening","none"):
        bt,bi=None,-1
        for thr in range(20,241,5):
            mm=eval_scores(v_scores,thr,post_mode)["iou"]
            if mm>bi: bi,bt=mm,thr
        cand=(bi,post_mode,bt)
        if best is None or cand[0]>best[0]: best=cand
    bi,post_mode,bt=best
    out={"kind":kind,"post_processing":post_mode,"threshold":int(bt),
         "valid":eval_scores(v_scores,bt,post_mode),
         "test":eval_scores(t_scores,bt,post_mode),"model":weights}
    print(name,"validIoU",round(out["valid"]["iou"],4),"testIoU",round(out["test"]["iou"],4),post_mode,bt,flush=True)
    return out

def main():
    data={}
    for s in SPLITS:
        chips=[]
        for cid in chip_ids(SPLITS[s]):
            loaded=load_raw(s,cid)
            if loaded: chips.append((cid,)+loaded)
        data[s]=chips; print(s,len(chips),flush=True)
    extra={}
    extra["G_mlp_rich_fixed"]=run_config("G_mlp_rich_fixed",data,
        lambda rgb: features(blur01(to_rgb01(rgb,"fixed")),None,"rich"),"mlp")
    extra["G_mlp_rich_pct"]=run_config("G_mlp_rich_pct",data,
        lambda rgb: features(blur01(to_rgb01(rgb,"pct")),None,"rich"),"mlp")
    extra["H_texture_logistic_fixed"]=run_config("H_texture_logistic_fixed",data,
        lambda rgb: texture_feats(to_rgb01(rgb,"fixed")),"logistic")
    extra["H_texture_mlp_fixed"]=run_config("H_texture_mlp_fixed",data,
        lambda rgb: texture_feats(to_rgb01(rgb,"fixed")),"mlp")
    extra["H_texture_mlp_pct"]=run_config("H_texture_mlp_pct",data,
        lambda rgb: texture_feats(to_rgb01(rgb,"pct")),"mlp")
    dest=ROOT/"results/real_training_v2.json"
    doc=json.loads(dest.read_text())
    doc["extra_experiments"]=extra
    doc["extra_feature_formulas"]={
      "texture":"rich + [R,G,B minus 6x-blurred RGB, brightness minus large-scale brightness, mean |diff|]"}
    best_name=max(extra,key=lambda k:extra[k]["valid"]["iou"])
    if extra[best_name]["valid"]["iou"]>doc["chosen"]["valid"]["iou"]:
        e=extra[best_name]
        doc["chosen"]={"experiment":best_name,"kind":e["kind"],
          "post_processing":e["post_processing"],"threshold":e["threshold"],
          "valid":e["valid"],"test":e["test"],"model":e["model"],
          "selection_rule":"max valid mean per-chip IoU among deployable RGB configs (v2+v3)"}
        print("NEW CHOSEN",best_name)
    dest.write_text(json.dumps(doc,indent=2))
    print("wrote",dest)

if __name__=="__main__":
    main()
