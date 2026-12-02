import sys, json, math, numpy as np, datetime as dt
sys.path.insert(0,"../dyn")
exec(open('prim5.py').read().split("if __name__=='__main__':")[0])   # Rm,Rx,Sq,Sx,END_IDX,ERA,NW,LEN,stats,feas,UM..QM,evalp3 pieces, engA
from math import log, sqrt, exp, erf
OPT="../opt/"
DV=json.load(open(OPT+'dvol_daily.json')); SK=json.load(open(OPT+'skew_table.json'))
def dvol_at(d):
    for k in range(6):
        v=DV.get((d-dt.timedelta(days=k)).isoformat())
        if v: return v/100.0
    return None
def rel(tenor_days,mon):
    tb='1-3m' if tenor_days<=110 else ('3-6m' if tenor_days<=230 else '6-12m')
    mb='ATM' if mon>=0.95 else ('10%OTM' if mon>=0.85 else ('20%OTM' if mon>=0.75 else ('30%OTM' if mon>=0.65 else '40%OTM')))
    k=f'{tb}|{mb}'; return SK[k]['median'] if k in SK and SK[k]['n']>=5 else None
N_=lambda z:0.5*(1+erf(z/sqrt(2)))
def bs_put(k,sig,T):
    """put value per unit of spot, strike k=K/S, r=0"""
    if T<=0: return max(k-1.0,0.0)
    if sig<=0: return max(k-1.0,0.0)
    v=sig*sqrt(T); d1=(-log(k)+0.5*v*v)/v; d2=d1-v
    return k*N_(-d2)-N_(-d1)
# causal IV proxies per session: BTC = DVOL (observed); MSTR = DVOL x trailing RV ratio (MODEL-IMPLIED)
lnP=np.log(P); lnX=np.log(X); rvM=np.full(n,np.nan); rvB=np.full(n,np.nan)
for i in range(63,n): rvM[i]=np.std(np.diff(lnP[i-63:i+1]))*sqrt(252); rvB[i]=np.std(np.diff(lnX[i-63:i+1]))*sqrt(252)
IVB=np.array([dvol_at(D[i]) or np.nan for i in range(n)]); IVM=IVB*(rvM/rvB)
print('IV proxies: BTC DVOL era mean %.0f%% ; MSTR model-implied era mean %.0f%% (ratio %.2f)'%(100*np.nanmean(IVB[ERA]),100*np.nanmean(IVM[ERA]),np.nanmean((rvM/rvB)[ERA])))
def option_paths(under,tenor,k1,k2=None,ivmult=1.0):
    """per-window daily value path (per unit notional = spot at origin) and premium; long put k1, optionally short put k2 (spread)"""
    Sser=X if under=='BTC' else P; IV=IVB if under=='BTC' else IVM
    V=np.zeros((NW,LEN)); PREM=np.zeros(NW)
    for w,i in enumerate(ERA):
        e=DF.END[i]; S0=Sser[i]; d0=D[i]
        def val(j,days_left):
            sig=IV[j]*ivmult; T=max(days_left,0)/365.0; s=Sser[j]/S0
            mult1=rel(tenor,k1) or 1.0; v=bs_put(k1/s,sig*mult1,T) *s
            if k2: mult2=rel(tenor,k2) or 1.0; v-=bs_put(k2/s,sig*mult2,T)*s
            return v
        PREM[w]=val(i,tenor)
        for t,j in enumerate(range(i+1,e+1)): V[w,t]=val(j,tenor-(D[j]-d0).days)
        V[w,e-i:]=V[w,e-i-1]
    return V,PREM
def base_eq(m,a,b,r):
    ash=min(a,0.0); asp=max(a,0.0); cost=m*CM+asp*CB+(abs(b)+abs(ash))*SR
    eq=1.0-cost+m*Rm+asp*Rx+ash*Sx+b*Sq; free=r-cost+b*Sq+ash*Sx; return eq,bool(free.min()<-1e-12)
def metrics(eq):
    end=eq[np.arange(NW),END_IDX]-1.0; U,L,ES,W=stats(end); return U,L,ES,W,float(eq.min()),end
BASES={'R97 (1.0,0,-0.1)':(1.0,0.0,-0.1,0.2),'R94 (1.0,0,-0.2)':(1.0,0.0,-0.2,0.2),'R-lev (1.1,0,-0.3)':(1.1,0.0,-0.3,0.3),'R-lev (1.2,0,-0.4)':(1.2,0.0,-0.4,0.4),'R-lev (1.3,0,-0.5)':(1.3,0.0,-0.5,0.4),
       'MSTR (1.0)':(1.0,0.0,0.0,0.2),'MSTR-lev (1.1)':(1.1,0.0,0.0,0.2),'MSTR-lev (1.2)':(1.2,0.0,0.0,0.2),'MSTR+BTC (0.9,0.1)':(0.9,0.1,0.0,0.2),'shortBTC book':(1.4,-0.35,-0.4,0.5)}
NS=np.round(np.arange(0.0,2.01,0.05),3)
STRUCT=[(u,ten,k1,k2) for u in ('BTC','MSTR') for ten in (91,182,365) for (k1,k2) in ((0.9,None),(0.8,None),(0.7,None),(0.6,None),(0.9,0.7),(0.8,0.6),(0.7,0.5),(0.6,0.4))]
CACHE={}
def paths(u,ten,k1,k2,ivm=1.0):
    key=(u,ten,k1,k2,ivm)
    if key not in CACHE: CACHE[key]=option_paths(u,ten,k1,k2,ivm)
    return CACHE[key]
def solve(base,u,ten,k1,k2,ivm=1.0,target_U=None):
    m,a,b,r=base; eq0,ex=base_eq(m,a,b,r)
    if ex: return None
    V,PREM=paths(u,ten,k1,k2,ivm); out=[]
    for Nn in NS:
        eq=eq0+Nn*(V-PREM[:,None])       # premium borrowed at 0 (liability), option marked daily
        U,L,ES,W,Q,end=metrics(eq); ok=(L<=LM+1e-12 and ES<=EM+1e-12 and W>=WM-1e-12 and Q>=QM-1e-12)
        out.append(dict(N=float(Nn),U=U,L=L,ES=ES,W=W,Q=Q,ok=ok,prem=float(Nn*PREM.mean())))
    return out
if __name__=='__main__':
    print('MSTR U %.4f L %.4f ES %.4f W %.4f Q %.4f'%(UM,LM,EM,WM,QM))
    RES={}
    for bn,base in BASES.items():
        eq0,ex=base_eq(*base); U0,L0,ES0,W0,Q0,_=metrics(eq0)
        print('\n### base %-22s U %.3f L %.3f ES %.3f W %.3f Q %.3f | feasible-on-all %s'%(bn,U0,L0,ES0,W0,Q0,feas(U0,L0,ES0,W0,Q0,ex)))
        RES[bn]={'base':(U0,L0,ES0,W0,Q0)}
        for (u,ten,k1,k2) in STRUCT:
            out=solve(base,u,ten,k1,k2)
            if out is None: continue
            okN=[o for o in out if o['ok']]; minN=okN[0] if okN else None; bestU=max(okN,key=lambda o:o['U']) if okN else None
            reachU=[o for o in okN if o['U']>=UM-1e-9]; minU=reachU[0] if reachU else None
            RES[bn][f'{u}|{ten}|{k1}|{k2}']=dict(minN=minN,bestU=bestU,minU=minU,prem1=float(paths(u,ten,k1,k2)[1].mean()))
            lab='%s %3dd %s%s'%(u,ten,('%.0f%%OTM'%(100*(1-k1))),(' /%.0f%%'%(100*(1-k2)) if k2 else ''))
            if minN is None: print('   %-22s premium/window %.2f%% of notional | NO N in [0,2] satisfies all four'%(lab,100*RES[bn][f'{u}|{ten}|{k1}|{k2}']['prem1'])); continue
            print('   %-22s prem %.2f%%/w | minN %.2f (budget %.2f pts/w) -> U %.3f W %.3f Q %.3f L %.3f | maxU %.3f at N %.2f | U>=U_M: %s'%(lab,100*RES[bn][f'{u}|{ten}|{k1}|{k2}']['prem1'],minN['N'],100*minN['prem'],minN['U'],minN['W'],minN['Q'],minN['L'],bestU['U'],bestU['N'],('N %.2f budget %.2f pts/w U %.3f'%(minU['N'],100*minU['prem'],minU['U']) if minU else 'no')))
    json.dump(RES,open('opt_tail_results.json','w'),default=str)
