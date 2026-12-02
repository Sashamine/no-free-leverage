import sys, os, json, math, time
sys.path.insert(0,"../dyn"); sys.path.insert(0,"../engine")
from model import *
import gate1 as E
from multiprocessing import Pool
CSV="../data/gate1_historical_state_v2_canonical.csv"
ROWS=[r for r in E.load(CSV) if r["bound"]]; assert len(ROWS)==n
COLL=E.RHO*E.STRESS_FACTOR; K0=E.K0; SR=E.S_R+E.PHI_R
FULL=[int(i) for i in np.where(ok)[0]]
def grid(c):
    G=[]
    for al in np.round(np.arange(0,1.0001,0.1),2):
        for a in np.round(np.arange(0,al+1e-9,0.1),2):
            bmax=(al-a)/c
            for b in np.round(np.arange(-np.floor(bmax*10+1e-9)/10, np.floor(bmax*10+1e-9)/10+1e-9,0.1),2):
                G.append((float(al),float(a),float(b)+0.0))
    return sorted(set(G))
GRID_=grid(COLL); assert len(GRID_)==1430
def hold_run(i0,i1,al,a_,b):
    """same adapter as daily_check.py, extended verbatim to the engine's proportional MSTR/BTC spot sale (engine step 2)."""
    a=E.Arm(ROWS[i0]["P"]); P0,X0=ROWS[i0]["P"],ROWS[i0]["X"]
    a.sell_mstr(al*K0,P0)
    if a_>0: a.buy_btc(a_*K0,X0)
    intended=b*K0; a.rc1=intended; a.free-=abs(intended)*SR
    need=COLL*abs(a.rc1); a.enc=min(need,a.free); a.free-=a.enc
    if a.free<-1e-9: return None
    prevQ=ROWS[i0]["Q"]; defic=0; sold=0.0; cuts=0; nM0=a.nM
    for j in range(i0+1,i1+1):
        s=ROWS[j]; P,X,Q=s["P"],s["X"],s["Q"]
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
                cuts+=1; need=COLL*abs(a.rc1)
        a.enc=min(need,max(a.free,0.0)); a.free-=a.enc
        if a.free<-1e-9: return dict(W=None,defic=defic,sold=sold,cuts=cuts,mfrac=0.0)
        W=a.wealth(P,X)
        if W<=0: return dict(W=None,defic=defic,sold=sold,cuts=cuts,mfrac=0.0)
        if abs(a.rc1-intended)>1e-15:                       # immediate restoration when affordable (hold targets)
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
                if a.free<-1e-9: return dict(W=None,defic=defic,sold=sold,cuts=cuts,mfrac=0.0)
        prevQ=Q
    W=a.wealth(ROWS[i1]["P"],ROWS[i1]["X"])
    return dict(W=(W if W>0 else None),defic=defic,sold=sold,cuts=cuts,mfrac=(a.nM/nM0 if nM0>0 else 1.0))
def one(g):
    al,a_,b=g; r=[]; 
    for i in FULL:
        o=hold_run(i,END[i],al,a_,b)
        if o is None: return dict(g=g,infeasible=True)
        r.append(o)
    ret=np.array([(o['W']/K0-1) if o['W'] is not None else -1.0 for o in r])
    return dict(g=g,ret=ret.tolist(),defic_w=float(np.mean([o['defic']>0 for o in r])),defic_days=float(np.mean([o['defic'] for o in r])),
                sold=float(np.mean([o['sold'] for o in r])/(1-al) if al<1 else 0.0),mfrac=float(np.mean([o['mfrac'] for o in r])),
                cuts_w=float(np.mean([o['cuts']>0 for o in r])),defaults=int(sum(o['W'] is None for o in r)))
if __name__=='__main__':
    t=time.time()
    with Pool(os.cpu_count()) as p: res=p.map(one,GRID_,chunksize=8)
    json.dump(res,open('daily_frontier.json','w'))
    print('done',len(res),'portfolios in %.0fs'%(time.time()-t),'infeasible',sum(r.get('infeasible',False) for r in res))
