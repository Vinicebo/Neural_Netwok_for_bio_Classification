import sys, numpy as np, pandas as pd, scipy.sparse as sp
sys.path[:0]=["experiments","."]; out=sys.argv[1]
from compendium_folds import drawn_samples
from instrument_correction_hmc import instrument_family
meta=pd.read_csv("outputs/round6/compendium/meta.csv",low_memory=False); X=sp.load_npz("outputs/round6/compendium/counts.npz").tocsr()
print([c for c in meta.columns])
meta["row"]=np.arange(len(meta)); ev=drawn_samples(meta); f=pd.read_csv("outputs/round6/compendium/folds_groupkfold10.csv")
assert (ev["sample"].values==f["sample"].values).all()
X=X[ev.row.values].tocsc(); md=pd.read_csv("data/compendium/sample_metadata.tsv",sep="\t",dtype=str,usecols=["project","srr","instrument"])
key=dict(zip(md.project+"_"+md.srr,md.instrument)); cand=ev["sample"].astype(str); inst=cand.map(key)
print("mapped",inst.notna().mean()); fam=inst.fillna("").map(instrument_family); print(fam.value_counts().to_dict())
prev=np.asarray((X>0).mean(0)).ravel(); print("prevalence bins",np.histogram(prev,[-1,0,.0001,.001,.01,.05,.2,.5,1.01])[0])
pick=[int(np.argmin(abs(prev-p))) for p in (.9,.5,.2,.05,.01,.001)]
d=pd.DataFrame(X[:,pick].toarray(),columns=[f"p{prev[j]:.3f}" for j in pick]); d.insert(0,"project",ev.project.values); d.insert(0,"inst",fam.values); d.insert(0,"logdepth",np.log10(np.asarray(X.sum(1)).ravel()))
d.to_csv(out+"/comp6.csv",index=False); print(d.shape)
