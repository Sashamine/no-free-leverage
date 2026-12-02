import sys, json, math, os, numpy as np, time, datetime as dt
sys.path.insert(0,"../dyn")
exec(open('prim2.py').read().split("Ms=np.round")[0])
from multiprocessing import Pool
Sx=Z()   # BTC daily-reset cumulative return per window (for a short-BTC derivative leg)
for w,i in enumerate(ERA):
    e=DF.END[i]; n_=e-i; js=np.arange(i+1,e+1); Sx[w,:n_]=np.cumsum(rX[js-1]); Sx[w,n_:]=Sx[w,n_-1]
def evalp3(m,a,b,g,h,r,SQ,SB,SC):
    """a>=0: spot BTC (cash-funded). a<0: BTC short as a derivative leg: notional |a|, collateral 0.3125|a|, daily variation a*Sx into reserve."""
    ash=min(a,0.0); asp=max(a,0.0)
    cost=m*CM+asp*CB+(abs(b)+abs(g)+abs(h)+abs(ash))*SR
    eq=1.0-cost+m*Rm+asp*Rx+ash*Sx+b*SQ+g*SB+h*SC
    end=eq[np.arange(NW),END_IDX]-1.0; mineq=float(eq.min()); free=r-cost+b*SQ+g*SB+h*SC+ash*Sx
    U,L,ES,W=stats(end); return U,L,ES,W,mineq,bool(free.min()<-1e-12)
def dcap(m,a,b,g,h,r): ash=min(a,0.0); asp=max(a,0.0); return m+asp+COLL*(abs(b)+abs(g)+abs(h)+abs(ash))+r-1.0
def run3(label,SQ,SB,SC,Ms,As,Bs,Gs,Hs,Rs,sets):
    rows=[]
    for m in Ms:
        for a in As:
            for b in Bs:
                for g in Gs:
                    for h in Hs:
                        for r in Rs:
                            d=dcap(m,a,b,g,h,r)
                            if d<-1e-9: continue
                            U,L,ES,W,Q,ex=evalp3(m,a,b,g,h,r,SQ,SB,SC); rows.append((m,a,b,g,h,r,d,U,L,ES,W,Q,ex,feas(U,L,ES,W,Q,ex)))
    res={}
    for name,(gs,hs) in sets.items():
        R=[rw for rw in rows if rw[3] in gs and rw[4] in hs]; F=[rw for rw in R if rw[13]]
        best=max(F,key=lambda rw:rw[7]); nz=[rw for rw in F if (rw[2]!=0 or rw[3]!=0 or rw[4]!=0 or rw[1]<0)]; bnz=max(nz,key=lambda rw:rw[7]) if nz else None
        fl={}
        for f in (0.95,0.9,0.8,0.7):
            c=[rw for rw in R if rw[7]>=f*UM-1e-12 and not rw[12]]; bl=min(c,key=lambda rw:rw[8]); fl[f]=(bl[8],bl[9],((UM-bl[7])/(LM-bl[8]) if LM-bl[8]>1e-9 else float('nan')),bl[:6])
        sl=(LM-best[8],EM-best[9],best[10]-WM,best[11]-QM)
        res[name]=dict(feasible=len(F),Umax=best[7],best=best[:12],slack=sl,bnz=bnz,floors=fl,top=sorted(F,key=lambda rw:-rw[7])[:40])
        print('[%s] %-16s feasible %4d | U_max %.4f (%+.1f pts) at m %.2f a %+.2f b %+.2f g %+.2f h %+.2f r %.1f d %.2f | slack L %+.4f ES %+.4f W %+.4f Q %+.4f | best non-MSTR %.4f (%.0f%%)'%(label,name,len(F),best[7],100*(best[7]-UM),*best[:7],*sl,(bnz[7] if bnz else float('nan')),(100*bnz[7]/UM if bnz else float('nan'))))
        for f,(L_,ES_,ratio,comp) in fl.items(): print('      U>=%.2f: L %.4f (-%.1f) ES %.1f ratio %5.2f at m %.2f a %+.2f b %+.2f g %+.2f h %+.2f r %.1f'%(f,L_,100*(LM-L_),100*ES_,ratio,*comp))
    return res
Ms=np.round(np.arange(0.5,2.01,0.1),2); As=[-1.0,-0.75,-0.5,-0.25,0.0,0.2]; Bs=np.round(np.arange(-1.2,0.41,0.2),2); GH=[-1.0,-0.5,-0.25,0.0,0.25,0.5,1.0]; Rs=[0.0,0.2,0.4]
import json as _j
_S=_j.load(open('prim4_summary.json'))
if False:
 S1=run3('dn',Sq,Sb_n,Sc_n,Ms,As,Bs,GH,GH,Rs,{'A (MSTR,BTC±,mNAV)':([0.0],[0.0]),'B +b':(GH,[0.0]),'C +C':([0.0],GH),'D +both':(GH,GH)})
if False:
 S2=run3('dn-alt',Sq,Sb_n,Sl_n,Ms,As,Bs,GH,GH,Rs,{'C-alt +lambda':([0.0],GH),'D-alt +lambda+b':(GH,GH)})
# fine refinement of A and D-alt
bA=[0,0,0]; m0,a0,b0=bA[0],bA[1],bA[2]
if False:
 RA=run3('fineA',Sq,Sb_n,Sc_n,np.round(np.arange(max(0.5,m0-0.25),m0+0.26,0.05),3),np.round(np.arange(a0-0.25,min(0.2,a0+0.25)+1e-9,0.05),3),np.round(np.arange(b0-0.2,b0+0.21,0.1),2),[0.0],[0.0],[0.0,0.1,0.2,0.3,0.4,0.5],{'A fine':([0.0],[0.0])})
bD=[0]*6; m0,a0,b0,g0,h0=bD[:5]
if False:
 RD=run3('fineD',Sq,Sb_n,Sl_n,np.round(np.arange(max(0.5,m0-0.25),m0+0.26,0.05),3),np.round(np.arange(a0-0.25,min(0.2,a0+0.25)+1e-9,0.05),3),np.round(np.arange(b0-0.2,b0+0.21,0.1),2),np.round(np.arange(g0-0.25,g0+0.26,0.125),3),np.round(np.arange(h0-0.25,h0+0.26,0.125),3),[0.0,0.2,0.4],{'D-alt fine':('any','any')} if False else {'D-alt fine':(list(np.round(np.arange(g0-0.25,g0+0.26,0.125),3)),list(np.round(np.arange(h0-0.25,h0+0.26,0.125),3)))})

# ---- engine verification for set A finalists (two derivative legs: mNAV and BTC short) ----
ROWS=DF.ROWS; K0=E.K0
def gen2(i0,i1,m,a_,b,r):
    a=E.Arm(ROWS[i0]["P"]); P0,X0=ROWS[i0]["P"],ROWS[i0]["X"]
    ash=min(a_,0.0); asp=max(a_,0.0); a.nM=m/P0; a.nB=asp/X0 if asp>0 else 0.0
    a.free=r-(m*CM+asp*CB+(abs(b)+abs(ash))*SR); legs={'q':b,'x':ash}; inten=dict(legs)
    need=COLL*(abs(legs['q'])+abs(legs['x'])); a.enc=need
    if a.free<-1e-9: return None
    d=dcap(m,a_,b,0,0,r); liab=d; prevQ=ROWS[i0]["Q"]; prevX=X0; defic=0; mineq=1.0
    for j in range(i0+1,i1+1):
        s=ROWS[j]; Pj,Xj,Qj=s["P"],s["X"],s["Q"]
        a.free+=legs['q']*(Qj/prevQ-1.0)+legs['x']*(Xj/prevX-1.0)
        need=COLL*(abs(legs['q'])+abs(legs['x'])); a.free+=a.enc; a.enc=0.0
        if a.free<need:
            defic+=1; short=need-a.free; tot=a.nM*Pj+a.nB*Xj
            if tot>0:
                a.sell_mstr(min(short*(a.nM*Pj/tot)*1.05,a.nM*Pj),Pj)
                if a.free<need: a.sell_btc(min((need-a.free)*1.05,a.nB*Xj),Xj)
            if a.free<need:
                for frac in E.SCAN:
                    tq,tx=legs['q']*frac,legs['x']*frac
                    if COLL*(abs(tq)+abs(tx))<=a.free: a.free-=(abs(tq-legs['q'])+abs(tx-legs['x']))*SR; legs={'q':tq,'x':tx}; break
                else: legs={'q':0.0,'x':0.0}
                need=COLL*(abs(legs['q'])+abs(legs['x']))
        a.enc=min(need,max(a.free,0.0)); a.free-=a.enc
        eq=a.wealth(Pj,Xj)-liab; mineq=min(mineq,eq)
        if a.free<-1e-9 or eq<=0: return dict(ret=-1.0,mineq=mineq,default=True,defic=defic)
        if legs!=inten:
            W=a.wealth(Pj,Xj); chosen=legs
            for frac in E.SCAN:
                tq=legs['q']+(inten['q']-legs['q'])*frac; tx=legs['x']+(inten['x']-legs['x'])*frac
                if COLL*(abs(tq)+abs(tx))<=W+1e-12: chosen={'q':tq,'x':tx}; break
            if chosen!=legs:
                a.free-=(abs(chosen['q']-legs['q'])+abs(chosen['x']-legs['x']))*SR; legs=chosen; need=COLL*(abs(legs['q'])+abs(legs['x'])); a.free+=a.enc; a.enc=0.0
                if a.free<need:
                    short=need-a.free; tot=a.nM*Pj+a.nB*Xj
                    if tot>0:
                        a.sell_mstr(min(short*(a.nM*Pj/tot)*1.05,a.nM*Pj),Pj)
                        if a.free<need: a.sell_btc(min((need-a.free)*1.05,a.nB*Xj),Xj)
                a.enc=min(need,max(a.free,0.0)); a.free-=a.enc
        prevQ=Qj; prevX=Xj
    eq=a.wealth(ROWS[i1]["P"],ROWS[i1]["X"])-liab
    return dict(ret=max(-1.0,eq-1.0),mineq=min(mineq,eq),default=eq<=0,defic=defic)
def engA(g):
    m,a_,b,r=g; out=[gen2(i,DF.END[i],m,a_,b,r) for i in ERA]
    if any(o is None for o in out): return None
    ret=np.array([o['ret'] for o in out]); U,L,ES,W=stats(ret)
    return dict(g=g,U=U,L=L,ES=ES,W=W,Q=float(min(o['mineq'] for o in out)),defaults=int(sum(o['default'] for o in out)),defic_w=float(np.mean([o['defic']>0 for o in out])),ret=ret.tolist())
if __name__=='__main__':
    import ast
    T=lambda k1,k2: [ast.literal_eval(x) if isinstance(x,str) else x for x in _S[k1][k2]['top']]
    cands=[(rw[0],rw[1],rw[2],rw[5]) for rw in T('RA','A fine')]+[(rw[0],rw[1],rw[2],rw[5]) for rw in T('S1','A (MSTR,BTC±,mNAV)')]
    cands=list(dict.fromkeys(cands))
    with Pool(os.cpu_count()) as p: ver=p.map(engA,cands)
    ver=[v for v in ver if v is not None]; vf=[v for v in ver if feas(v['U'],v['L'],v['ES'],v['W'],v['Q'],False) and v['defaults']==0]
    vf.sort(key=lambda v:-v['U'])
    print('\n=== ENGINE VERIFICATION, set A with BTC-short leg: %d candidates, engine-feasible %d ==='%(len(ver),len(vf)))
    for v in vf[:5]: print('   m %.2f a %+.2f b %+.2f r %.2f | U %.4f L %.4f ES %.4f W %.4f Q %.4f defic %.2f'%(*v['g'],v['U'],v['L'],v['ES'],v['W'],v['Q'],v['defic_w']))
    if vf:
        best=vf[0]; ret=np.array(best['ret']); m,a_,b,r=best['g']
        # sub-period robustness and drift decomposition
        mret=np.array(engA((1.0,0.0,0.0,0.0))['ret'])
        for lab,fn in (('2022-2023',lambda d_:d_<dt.date(2024,1,1)),('2024-2026',lambda d_:d_>=dt.date(2024,1,1)),('recent>=2025-07',lambda d_:d_>=dt.date(2025,7,1))):
            idx=[w for w,i in enumerate(ERA) if fn(D[i])]; s=stats(ret[idx]); sm=stats(mret[idx])
            print('   sub-period %-15s book U %.3f L %.3f ES %.3f W %.3f | MSTR U %.3f L %.3f ES %.3f W %.3f | book better on all of U,L,ES,W: %s'%(lab,*s,*sm,s[0]>sm[0] and s[1]<=sm[1] and s[2]<=sm[2] and s[3]>=sm[3]))
        e=END_IDX; print('   drift decomposition (mean per window): MSTR leg %+.3f BTC leg %+.3f mNAV leg %+.3f | book mean %+.3f vs MSTR %+.3f ; MSTR-over-BTC spread mean %+.3f'%(m*Rm[np.arange(NW),e].mean(),a_*Sx[np.arange(NW),e].mean(),b*Sq[np.arange(NW),e].mean(),ret.mean(),mret.mean(),(Rm[np.arange(NW),e]-Rx[np.arange(NW),e]).mean()))
        json.dump(dict(best=best),open('prim4_engine.json','w'))
