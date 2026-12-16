import sys, json
sys.path.insert(0,'tools'); sys.path.insert(0,'backend')
import numpy as np
from train_real_v2 import SPLITS, chip_ids, load_raw, to_rgb01, eval_scores, RNG
from train_real_v3 import texture_feats, train_mlp, mlp_score, sample_pixels
data={}
for s in SPLITS:
    chips=[]
    for cid in chip_ids(SPLITS[s]):
        loaded=load_raw(s,cid)
        if loaded: chips.append((cid,)+loaded)
    data[s]=chips
feat=lambda rgb: texture_feats(to_rgb01(rgb,"fixed"))
pos,neg=sample_pixels(data["train"],feat,per_chip=9000)
for name,hidden,epochs,ncap in [("I_texture_mlp48_fixed",48,24,300_000),
                                 ("I_texture_mlp24_long_fixed",24,30,300_000)]:
    n=min(len(pos),ncap)
    X=np.concatenate([pos[RNG.choice(len(pos),n,replace=False)],neg[RNG.choice(len(neg),n,replace=False)]])
    y=np.concatenate([np.ones(n),np.zeros(n)])
    model=train_mlp(X,y,hidden=hidden,epochs=epochs)
    v=[(mlp_score(feat(rgb),model),lab) for cid,rgb,nir,lab in data["valid"]]
    t=[(mlp_score(feat(rgb),model),lab) for cid,rgb,nir,lab in data["test"]]
    best=None
    for pm in ("majority1","majority2","opening","none"):
        bt,bi=None,-1
        for thr in range(20,241,5):
            mm=eval_scores(v,thr,pm)["iou"]
            if mm>bi: bi,bt=mm,thr
        if best is None or bi>best[0]: best=(bi,pm,bt)
    bi,pm,bt=best
    out={"kind":f"mlp{hidden}_tanh","post_processing":pm,"threshold":int(bt),
         "valid":eval_scores(v,bt,pm),"test":eval_scores(t,bt,pm),
         "model":{"type":f"mlp{hidden}_tanh","mu":model["mu"].tolist(),"sd":model["sd"].tolist(),
                  "W1":model["W1"].tolist(),"b1":model["b1"].tolist(),
                  "W2":model["W2"].ravel().tolist(),"b2":float(model["b2"][0])}}
    print(name,"valid",round(out["valid"]["iou"],4),"test",round(out["test"]["iou"],4),pm,bt,flush=True)
    doc=json.load(open("results/real_training_v2.json"))
    doc.setdefault("extra_experiments",{})[name]=out
    if out["valid"]["iou"]>doc["chosen"]["valid"]["iou"]:
        doc["chosen"]={"experiment":name,"kind":out["kind"],"post_processing":pm,
          "threshold":int(bt),"valid":out["valid"],"test":out["test"],"model":out["model"],
          "selection_rule":"max valid mean per-chip IoU among deployable RGB configs (v2+v3+v4)"}
        print("NEW CHOSEN",name)
    json.dump(doc,open("results/real_training_v2.json","w"),indent=2)
print("done")
