import json, os, numpy as np, pandas as pd
rows=[]; meta={}
for m in os.listdir('.'):
    p=os.path.join(m,'all_results.csv')
    if not os.path.exists(p): continue
    try: meta[m]=json.load(open(os.path.join(m,'config.json')))
    except Exception: meta[m]={}
    df=pd.read_csv(p); df['m']=m; rows.append(df[['dataset','m','eval_metrics/mean_weighted_sum_quantile_loss']])
d=pd.concat(rows); d.columns=['ds','m','crps']
P=d.pivot_table(index='m',columns='ds',values='crps')
L=np.log(P.div(P.loc['Seasonal_Naive'],axis=1))            # log relative CRPS vs seasonal naive
typ={m:meta[m].get('model_type','?') for m in P.index}; leak={m:meta[m].get('testdata_leakage','?') for m in P.index}
fm=[m for m in P.index if typ[m] in ('zero-shot','pretrained') and leak[m]=='No']
stat=[m for m in P.index if typ[m]=='statistical' and m!='Seasonal_Naive']
dl=[m for m in P.index if typ[m]=='deep-learning']
agent=[m for m in P.index if typ[m]=='agentic']
print(len(fm),'foundation (no leakage)', len(stat),'statistical', len(dl),'deep', len(agent), 'agentic')
# double-centre within the pool of models considered: remove config difficulty and model skill
pool=fm+stat+dl
X=L.loc[pool]
R=X.sub(X.mean(axis=1),axis=0); R=R.sub(R.mean(axis=0),axis=1)
C=np.corrcoef(R.values)
idx={m:i for i,m in enumerate(pool)}
def mean_corr(a,b):
    v=[C[idx[i],idx[j]] for i in a for j in b if i!=j]; return np.mean(v), np.median(v), len(v)
print('residual corr FM-FM   ', mean_corr(fm,fm))
print('residual corr FM-stat ', mean_corr(fm,stat))
print('residual corr FM-deep ', mean_corr(fm,dl))
print('residual corr stat-stat', mean_corr(stat,stat))
print('residual corr deep-deep', mean_corr(dl,dl))
# raw (difficulty not removed) correlation of log relative CRPS
Craw=np.corrcoef(X.values); 
def mc(a,b,C):
    return np.mean([C[idx[i],idx[j]] for i in a for j in b if i!=j])
print('raw corr FM-FM', mc(fm,fm,Craw), 'FM-stat', mc(fm,stat,Craw))
# which FM pairs are most similar
pairs=sorted(((C[idx[a],idx[b]],a,b) for k,a in enumerate(fm) for b in fm[k+1:]), reverse=True)
print('top pairs', [(round(c,2),a,b) for c,a,b in pairs[:8]])
print('bottom pairs', [(round(c,2),a,b) for c,a,b in pairs[-5:]])
# ensemble headroom: oracle best-of-pool vs best single, FM-only vs FM+stat
best_single = L.loc[fm].mean(axis=1).idxmin()
print('best single FM by mean log rel CRPS', best_single, round(L.loc[best_single].mean(),3))
print('oracle per-config best among FMs', round(L.loc[fm].min(axis=0).mean(),3), ' among FMs+stat', round(L.loc[fm+stat].min(axis=0).mean(),3))
# how often is a statistical model the best per config
print('configs where a stat model beats every FM', int((L.loc[stat].min(axis=0) < L.loc[fm].min(axis=0)).sum()), 'of', L.shape[1])

# effective number of distinct "opinions": participation ratio of the eigenvalues of the residual correlation matrix
def eff_n(models):
    X=L.loc[models]; R=X.sub(X.mean(axis=1),axis=0); R=R.sub(R.mean(axis=0),axis=1)
    ev=np.clip(np.linalg.eigvalsh(np.corrcoef(R.values)),0,None)
    return ev.sum()**2/(ev**2).sum()
allm=fm+stat+dl+agent
print('effective number (participation ratio): FMs', round(eff_n(fm),1), 'of', len(fm), '| all', round(eff_n(allm),1), 'of', len(allm))
# raw similarity: clusters of near-identical leaderboard entries (raw corr of log rel CRPS > 0.98)
Xr=L.loc[allm]; Cr=np.corrcoef(Xr.values)
near=[(allm[i],allm[j]) for i in range(len(allm)) for j in range(i+1,len(allm)) if Cr[i,j]>0.98]
print('pairs with raw correlation > 0.98:', len(near))
import itertools

# deduplicate: keep the best entry per organisation, so families of sizes/variants count once
org={m:(meta[m].get('org') or m) for m in fm}
best_per_org={}
for m in fm:
    o=org[m]
    if o not in best_per_org or L.loc[m].mean() < L.loc[best_per_org[o]].mean():
        best_per_org[o]=m
one=list(best_per_org.values())
print('orgs', len(one), '| effective number, one FM per org:', round(eff_n(one),1))
# null: what participation ratio does the same procedure give if residuals were independent noise of the same size?
rng=np.random.default_rng(0)
X=L.loc[one]; R=X.sub(X.mean(axis=1),axis=0); R=R.sub(R.mean(axis=0),axis=1)
sim=[]
for _ in range(200):
    Z=rng.standard_normal(R.shape)*R.values.std(); Z=Z-Z.mean(1,keepdims=True); Z=Z-Z.mean(0,keepdims=True)
    ev=np.clip(np.linalg.eigvalsh(np.corrcoef(Z)),0,None); sim.append(ev.sum()**2/(ev**2).sum())
print('null (independent residuals): effective number', round(np.mean(sim),1))
ev=np.sort(np.clip(np.linalg.eigvalsh(np.corrcoef(R.values)),0,None))[::-1]
print('share of residual variance in first 3 components', round(ev[:3].sum()/ev.sum(),2))
