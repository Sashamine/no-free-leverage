import sys, json, math, os, numpy as np, datetime as dt, time
sys.path.insert(0,"../dyn")
import daily_frontier as DF, gate1 as E
from model import D
from multiprocessing import Pool
ROWS=DF.ROWS; K0=E.K0; COLL=0.3125; SR=E.S_R+E.PHI_R; CM=E.S_M+E.PHI_M; CB=E.S_B+E.PHI_B
ERA=[i for i in DF.FULL if D[i]>=dt.date(2022,1,1)]
def run(i0,i1,al,a_,b,rho):
    """fixed-capital book: sell al of MSTR, buy a_ BTC, short |b| basic mNAV with 0.3125 collateral, reserve = al-a_-0.3125|b|.
    D2 daily mechanics (variation, collateral restoration by reserve then proportional MSTR/BTC sales, SCAN cuts, restoration).
    Adverse carry rho on |rc1| ACT/365 deducted from reserve each session (sign-independent)."""
    a=E.Arm(ROWS[i0]["P"]); P0,X0=ROWS[i0]["P"],ROWS[i0]["X"]
    a.sell_mstr(al*K0,P0)
    if a_>0: a.buy_btc(a_*K0,X0)
    intended=b*K0; a.rc1=intended; a.free-=abs(intended)*SR
    need=COLL*abs(a.rc1); a.enc=min(need,a.free); a.free-=a.enc
    if a.free<-1e-9: return None
    prevQ=ROWS[i0]["Q"]; prevT=ROWS[i0]["t"]; defic=0; sold=0.0; nM0=a.nM; mineq=1.0; carry=0.0
    for j in range(i0+1,i1+1):
        s=ROWS[j]; P,X,Q,t=s["P"],s["X"],s["Q"],s["t"]
        tau=(t-prevT).total_seconds()/(365.0*86400.0); c=rho*abs(a.rc1)*tau; a.free-=c; carry+=c
        a.free+=a.rc1*(Q/prevQ-1.0)
        need=COLL*abs(a.rc1); a.free+=a.enc; a.enc=0.0
        if a.free<need:
            defic+=1; short=need-a.free; tot=a.nM*P+a.nB*X; bm=a.nM
            if tot>0:
                a.sell_mstr(min(short*(a.nM*P/tot)*1.05,a.nM*P),P)
                if a.free<need: a.sell_btc(min((need-a.free)*1.05,a.nB*X),X)
            sold+=(bm-a.nM)*P
            if a.free<need:
                for frac in E.SCAN:
                    tgt=a.rc1*frac
                    if COLL*abs(tgt)<=a.free: a.free-=abs(tgt-a.rc1)*SR; a.rc1=tgt; break
                else: a.rc1=0.0
                need=COLL*abs(a.rc1)
        a.enc=min(need,max(a.free,0.0)); a.free-=a.enc
        W=a.wealth(P,X); mineq=min(mineq,W)
        if a.free<-1e-9 or W<=0: return dict(ret=-1.0,mineq=mineq,default=True,defic=defic,sold=sold,carry=carry)
        if abs(a.rc1-intended)>1e-15:
            chosen=a.rc1
            for frac in E.SCAN:
                tZ=a.rc1+(intended-a.rc1)*frac
                if COLL*abs(tZ)<=W+1e-12: chosen=tZ; break
            if abs(chosen-a.rc1)>1e-15:
                a.free-=abs(chosen-a.rc1)*SR; a.rc1=chosen; need=COLL*abs(a.rc1); a.free+=a.enc; a.enc=0.0
                if a.free<need:
                    short=need-a.free; tot=a.nM*P+a.nB*X; bm=a.nM
                    if tot>0:
                        a.sell_mstr(min(short*(a.nM*P/tot)*1.05,a.nM*P),P)
                        if a.free<need: a.sell_btc(min((need-a.free)*1.05,a.nB*X),X)
                    sold+=(bm-a.nM)*P
                a.enc=min(need,max(a.free,0.0)); a.free-=a.enc
        prevQ=Q; prevT=t
    W=a.wealth(ROWS[i1]["P"],ROWS[i1]["X"])
    return dict(ret=max(-1.0,W/K0-1.0),mineq=min(mineq,W),default=W<=0,defic=defic,sold=sold/(K0*(1-al)) if al<1 else 0.0,carry=carry)
def job(args):
    g,rho=args; al,a_,b=g; out=[run(i,DF.END[i],al,a_,b,rho) for i in ERA]
    if any(o is None for o in out): return None
    ret=np.array([o['ret'] for o in out]); k=int(math.ceil(0.2*len(ret)))
    return dict(g=g,rho=rho,U=float(np.mean(np.maximum(ret,0))),L=float(np.mean(np.maximum(-ret,0))),ES=float(-np.mean(np.sort(ret)[:k])),W=float(ret.min()),Q=float(min(o['mineq'] for o in out)),
                defaults=int(sum(o['default'] for o in out)),defic_w=float(np.mean([o['defic']>0 for o in out])),sold=float(np.mean([o['sold'] for o in out])),carry=float(np.mean([o['carry'] for o in out])))
if __name__=='__main__':
    G=set()
    for al in np.round(np.arange(0,1.0001,0.1),2):
        for a_ in np.round(np.arange(0,al+1e-9,0.1),2):
            bmax=(al-a_)/COLL
            for b in np.round(np.arange(-np.floor(bmax*20+1e-9)/20,0.0001,0.05),2): G.add((float(al),float(a_),float(b)))
    for al in np.round(np.arange(0,0.3001,0.05),3):          # dense retail corner
        for a_ in (0.0,0.05,0.1):
            if a_>al+1e-9: continue
            bmax=(al-a_)/COLL
            for b in np.round(np.arange(-np.floor(bmax*20+1e-9)/20,0.0001,0.05),2): G.add((float(al),float(a_),float(b)))
    G=sorted(G); RHOS=[0.0,0.03,0.06,0.09,0.12]; t=time.time()
    print('grid',len(G),'x carry levels',len(RHOS))
    with Pool(os.cpu_count()) as p: res=p.map(job,[(g,r) for r in RHOS for g in G],chunksize=16)
    res=[r for r in res if r is not None]
    json.dump(res,open('carry_frontier.json','w')); print('done',len(res),'in %.0fs'%(time.time()-t))
