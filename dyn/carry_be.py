import sys, json, math, os, numpy as np, datetime as dt
sys.path.insert(0,"../dyn")
import daily_frontier as DF
import gate1 as E
from model import D
from multiprocessing import Pool
COLL=0.3125; K0=E.K0; SR=E.S_R+E.PHI_R; ROWS=DF.ROWS
ERA=[i for i in DF.FULL if D[i]>=dt.date(2022,1,1)]
def hold_run_carry(i0,i1,al,a_,b,rate):
    """daily_frontier.hold_run + one added line: sign-independent carry  free -= rate*|rc1|*ACT/365  each session (sensitivity only)."""
    a=E.Arm(ROWS[i0]["P"]); P0,X0=ROWS[i0]["P"],ROWS[i0]["X"]
    a.sell_mstr(al*K0,P0)
    if a_>0: a.buy_btc(a_*K0,X0)
    intended=b*K0; a.rc1=intended; a.free-=abs(intended)*SR
    need=COLL*abs(a.rc1); a.enc=min(need,a.free); a.free-=a.enc
    prevQ=ROWS[i0]["Q"]; prevT=ROWS[i0]["t"]; defic=0; sold=0.0; nM0=a.nM; carry=0.0
    for j in range(i0+1,i1+1):
        s=ROWS[j]; P,X,Q,t=s["P"],s["X"],s["Q"],s["t"]
        tau=(t-prevT).total_seconds()/(365.0*86400.0); c=rate*abs(a.rc1)*tau; a.free-=c; carry+=c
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
        if a.free<-1e-9: return dict(W=None,defic=defic,sold=sold,carry=carry)
        W=a.wealth(P,X)
        if W<=0: return dict(W=None,defic=defic,sold=sold,carry=carry)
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
                if a.free<-1e-9: return dict(W=None,defic=defic,sold=sold,carry=carry)
        prevQ=Q; prevT=t
    W=a.wealth(ROWS[i1]["P"],ROWS[i1]["X"])
    return dict(W=(W if W>0 else None),defic=defic,sold=sold,carry=carry)
def stats(g,rate):
    al,a_,b=g; r=[hold_run_carry(i,DF.END[i],al,a_,b,rate) for i in ERA]
    ret=np.array([(o['W']/K0-1) if o['W'] is not None else -1.0 for o in r]); k=int(math.ceil(0.2*len(ret)))
    return dict(U=float(np.mean(np.maximum(ret,0))),L=float(np.mean(np.maximum(-ret,0))),ES=float(-np.mean(np.sort(ret)[:k])),mean=float(ret.mean()),
                defic_w=float(np.mean([o['defic']>0 for o in r])),sold=float(np.mean([o['sold'] for o in r])/(1-al) if al<1 else 0),defaults=int(sum(o['W'] is None for o in r)),carry=float(np.mean([o['carry'] for o in r])))
def job(args):
    g,Um,Lm,CASHLINE=args
    out={'g':g,'grid':{}}
    for rate in (0.0,0.05,0.10,0.15,0.20): out['grid'][rate]=stats(g,rate)
    def ratio(s): dL=Lm-s['L']; dU=Um-s['U']; return (dU/dL) if dL>1e-9 else float('inf')
    lo,hi=0.0,2.0; slo=out['grid'][0.0]
    if ratio(slo)>=CASHLINE: out['be']=0.0; out['be_stats']=slo; return out
    shi=stats(g,hi)
    if ratio(shi)<CASHLINE: out['be']=float('inf'); out['be_stats']=shi; return out
    for _ in range(14):
        mid=(lo+hi)/2; sm=stats(g,mid)
        if ratio(sm)<CASHLINE: lo,slo=mid,sm
        else: hi,shi=mid,sm
    out['be']=(lo+hi)/2; out['be_stats']=slo; return out
if __name__=='__main__':
    FR=[tuple(f['g']) for f in json.load(open('daily_frontier_summary.json'))['frontier']]
    M=stats((0.0,0.0,0.0),0.0); Um,Lm=M['U'],M['L']; CASHLINE=Um/Lm
    CASH={a:stats((a,0.0,0.0),0.0) for a in (0.1,0.2,0.3,0.4,0.5,0.6,0.8)}
    # post-2022 risk-transfer frontier points (recomputed here at rate 0 to select L<Lm & pareto among 48)
    base={g:stats(g,0.0) for g in FR}
    cand=[g for g in FR if base[g]['L']<Lm and g[0]>0 and g[2]!=0]
    order=sorted(cand,key=lambda g:(base[g]['L'],-base[g]['U'])); fr=[]; best=-1
    for g in order:
        if base[g]['U']>best+1e-12: fr.append(g); best=base[g]['U']
    print('MSTR era U %.4f L %.4f cashline %.3f | frontier pts to solve %d'%(Um,Lm,CASHLINE,len(fr)))
    with Pool(min(os.cpu_count(),len(fr))) as p: res=p.map(job,[(g,Um,Lm,CASHLINE) for g in fr])
    json.dump(dict(Um=Um,Lm=Lm,ESm=M['ES'],cashline=CASHLINE,cash={str(k):v for k,v in CASH.items()},res=[dict(r,grid={str(k):v for k,v in r['grid'].items()}) for r in res]),open('carry_be.json','w'))
    print('done')
