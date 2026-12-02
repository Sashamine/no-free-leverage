import json, math, datetime as dt, itertools, bisect
import numpy as np
SP=".."
S=json.load(open(SP+'/dyn/lambda_causal_v2.json'))
n=len(S); D=[dt.date.fromisoformat(s['d']) for s in S]
P=np.array([s['P'] for s in S]); X=np.array([s['X'] for s in S]); Qb=np.array([s['Qb'] for s in S])
LAM=np.array([s['lam'] for s in S]); QEV=Qb+LAM; N=np.array([s['N'] for s in S])
BLK=np.array([s['blk'] for s in S])
H_DAYS=91
# frozen execution rates (second layer only)
PHI_M,S_M,PHI_B,S_B,PHI_R,S_R = 0.00005,0.0005,0.0008,0.0001,0.0010,0.0025
COLL=0.3125
def cost(al,a,b): return al*(S_M+PHI_M)+a*(S_B+PHI_B)+abs(b)*(S_R+PHI_R)
# ---- state at each origin (causal) ----
lnX=np.log(X); rX=np.diff(lnX)
iota=np.full(n,np.nan); sig=np.full(n,np.nan)
for i in range(n):
    j=bisect.bisect_right(D, D[i]-dt.timedelta(days=H_DAYS))-1
    if j>=0: iota[i]=math.log(N[i]/N[j])
    if i>=63: sig[i]=np.std(rX[i-63:i],ddof=0)*math.sqrt(252)
# ---- forward window (end = first session >= d+91) ----
END=np.full(n,-1)
for i in range(n):
    j=bisect.bisect_left(D, D[i]+dt.timedelta(days=H_DAYS))
    if j<n: END[i]=j
RM=np.full(n,np.nan); RX=np.full(n,np.nan); RQ=np.full(n,np.nan); dQEV=np.full(n,np.nan); dLAM=np.full(n,np.nan)
ok=END>=0
RM[ok]=P[END[ok]]/P[ok]-1; RX[ok]=X[END[ok]]/X[ok]-1; RQ[ok]=Qb[END[ok]]/Qb[ok]-1
dQEV[ok]=(QEV[END[ok]]-QEV[ok])/Qb[ok]; dLAM[ok]=(LAM[END[ok]]-LAM[ok])/Qb[ok]   # RQ = dQEV - dLAM exactly
ENDDATE=[D[END[i]] if END[i]>=0 else None for i in range(n)]
# ---- transfer grid ----
GRID=[]
for al in np.round(np.arange(0,1.0001,0.1),2):
    for a in np.round(np.arange(0,al+1e-9,0.1),2):
        for b in np.round(np.arange(-1.0,1.0001,0.1),2):
            if a+COLL*abs(b)<=al+1e-9: GRID.append((float(al),float(a),float(b)))
GRID=sorted(set(GRID)); G=np.array(GRID)           # (m,3)
WM=1-G[:,0]; WA=G[:,1]; WB=G[:,2]
IDX_M=[i for i,g in enumerate(GRID) if g==(0.0,0.0,0.0)][0]
IDX_FH=[i for i,g in enumerate(GRID) if g==(0.5,0.0,-0.5)][0]
IDX_F25=[i for i,g in enumerate(GRID) if g==(0.25,0.0,-0.5)][0] if (0.25,0.0,-0.5) in GRID else None
def port_returns(idx):
    """matrix (len(idx), m) of horizon returns for each grid portfolio over sample windows idx"""
    return np.outer(RM[idx],WM)+np.outer(RX[idx],WA)+np.outer(RQ[idx],WB)
def UL(R):
    """upside/downside partial moments per portfolio (columns)"""
    U=np.mean(np.maximum(R,0),axis=0); L=np.mean(np.maximum(-R,0),axis=0); return U,L
def es20(R):
    k=max(1,int(math.ceil(0.2*R.shape[0]))); s=np.sort(R,axis=0); return -np.mean(s[:k],axis=0)
def crps(sample,y):
    x=np.sort(sample); m=len(x); i=np.arange(1,m+1)
    return np.mean(np.abs(x-y)) - (np.sum((2*i-m-1)*x)/(m*m))
STATE={'1D':lambda i:np.array([Qb[i]]),'2D':lambda i:np.array([Qb[i],LAM[i]]),'3Di':lambda i:np.array([Qb[i],LAM[i],iota[i]]),'3Ds':lambda i:np.array([Qb[i],LAM[i],sig[i]]),'4D':lambda i:np.array([Qb[i],LAM[i],iota[i],sig[i]])}
def state_ok(i,key):
    v=STATE[key](i); return not np.any(np.isnan(v))
def pool_at(i):
    """realized windows whose end date <= origin date i (causal)"""
    return np.array([s for s in range(n) if END[s]>=0 and ENDDATE[s]<=D[i]])
def neighbors(i,pool,key,k):
    Z=np.array([STATE[key](s) for s in pool]); z=STATE[key](i)
    good=~np.isnan(Z).any(1); Z=Z[good]; pool=pool[good]
    assert not np.isnan(z).any()
    mu=Z.mean(0); sd=Z.std(0)+1e-12
    d=np.sqrt((((Z-mu)/sd-(z-mu)/sd)**2).sum(1))
    if k is None or k>=len(pool): return pool
    return pool[np.argsort(d)[:k]]
def episodes(idx):
    ds=sorted(D[s] for s in idx); e=1
    for a,b in zip(ds,ds[1:]):
        if (b-a).days>H_DAYS: e+=1
    return e
def pareto(U,L):
    """indices of non-dominated portfolios (max U, min L)"""
    m=len(U); keep=[]
    for p in range(m):
        dom=np.any((U>=U[p])&(L<=L[p])&((U>U[p])|(L<L[p])))
        if not dom: keep.append(p)
    return sorted(keep,key=lambda p:L[p])
