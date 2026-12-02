import sys, json, math, numpy as np, time
sys.path.insert(0,"../dyn")
from prim import *
# drift-neutral synthetic legs: subtract the era mean per-step return of each primitive (equal-weight over era steps), cumulated per window
era_steps=np.array(sorted(set(k for i in ERA for k in range(i,DF.END[i]))))
def demean(rstep):
    mu=rstep[era_steps].mean(); Sd=Z()
    for w,i in enumerate(ERA):
        e=DF.END[i]; n_=e-i; js=np.arange(i+1,e+1); Sd[w,:n_]=np.cumsum(rstep[js-1]-mu); Sd[w,n_:]=Sd[w,n_-1]
    return Sd,mu
Sb_n,mub=demean(rb); Sc_n,muc=demean(rC); Sq_n,muq=demean(rQ); Sl_n,mul=demean(rLam)
print('era mean per-step drift: b %+.5f (%.1f%%/qtr) ; C %+.5f (%.1f%%/qtr) ; Q %+.5f (%.1f%%/qtr) ; lambda-settle %+.5f'%(mub,100*mub*63,muc,100*muc*63,muq,100*muq*63,mul))
def evalp2(m,a,b,g,h,r,SQ,SB,SC):
    cost=m*CM+a*CB+(abs(b)+abs(g)+abs(h))*SR
    eq=1.0-cost+m*Rm+a*Rx+b*SQ+g*SB+h*SC
    end=eq[np.arange(NW),END_IDX]-1.0; mineq=float(eq.min()); free=r-cost+b*SQ+g*SB+h*SC
    U,L,ES,W=stats(end); return U,L,ES,W,mineq,bool(free.min()<-1e-12)
def run(label,SQ,SB,SC,Ms,As,Bs,Gs,Hs,Rs,sets):
    rows=[]
    for m in Ms:
        for a in As:
            for b in Bs:
                for g in Gs:
                    for h in Hs:
                        for r in Rs:
                            d=m+a+COLL*(abs(b)+abs(g)+abs(h))+r-1.0
                            if d<-1e-9: continue
                            U,L,ES,W,Q,ex=evalp2(m,a,b,g,h,r,SQ,SB,SC); rows.append((m,a,b,g,h,r,d,U,L,ES,W,Q,ex,feas(U,L,ES,W,Q,ex)))
    res={}
    for name,(gs,hs) in sets.items():
        R=[rw for rw in rows if rw[3] in gs and rw[4] in hs]; F=[rw for rw in R if rw[13]]
        best=max(F,key=lambda rw:rw[7]); nz=[rw for rw in F if (rw[2]!=0 or rw[3]!=0 or rw[4]!=0)]; bnz=max(nz,key=lambda rw:rw[7]) if nz else None
        fl={}
        for f in (0.95,0.9,0.8,0.7):
            c=[rw for rw in R if rw[7]>=f*UM-1e-12 and not rw[12]]; bl=min(c,key=lambda rw:rw[8]); fl[f]=(bl[8],bl[9],((UM-bl[7])/(LM-bl[8]) if LM-bl[8]>1e-9 else float('nan')),bl[:6])
        # slack at best
        sl=(LM-best[8],EM-best[9],best[10]-WM,best[11]-QM)
        res[name]=dict(feasible=len(F),Umax=best[7],best=best[:7],slack=sl,bnz=bnz,floors=fl)
        print('[%s] %-14s feasible %4d | U_max %.4f (%+.1f pts) at m %.1f a %.1f b %+.1f g %+.2f h %+.2f r %.1f d %.2f | slack L %+.4f ES %+.4f W %+.4f Q %+.4f | best non-MSTR U %.4f (%.0f%% of MSTR)'%(label,name,len(F),best[7],100*(best[7]-UM),*best[:7],*sl,(bnz[7] if bnz else float('nan')),(100*bnz[7]/UM if bnz else float('nan'))))
        for f,(L_,ES_,ratio,comp) in fl.items(): print('      U>=%.2f: L %.4f (-%.1f pts) ES %.1f ratio %5.2f at m %.1f a %.1f b %+.1f g %+.2f h %+.2f r %.1f'%(f,L_,100*(LM-L_),100*ES_,ratio,*comp))
    return res,rows
Ms=np.round(np.arange(0.5,1.61,0.1),2); As=[0.0,0.2]; Bs=np.round(np.arange(-1.2,0.41,0.2),2); GH=[-2.0,-1.5,-1.0,-0.5,-0.25,0.0,0.25,0.5,1.0,1.5,2.0]; Rs=[0.0,0.2]
SETS={'A baseline':([0.0],[0.0]),'B +BTC/share':(GH,[0.0]),'C +coverage':([0.0],GH),'D +both':(GH,GH)}
t=time.time()
print('\n=== RAW (as-observed drift), extended g,h grid to +-2 ===')
raw,_=run('raw',Sq,Sb,Sc,Ms,As,Bs,GH,GH,Rs,SETS)
print('\n=== DRIFT-NEUTRAL new primitives (b, C demeaned; Q as observed) ===')
dn,rows_dn=run('dn',Sq,Sb_n,Sc_n,Ms,As,Bs,GH,GH,Rs,SETS)
print('\n=== FULLY DRIFT-NEUTRAL (Q, b, C all demeaned) ===')
fdn,_=run('fdn',Sq_n,Sb_n,Sc_n,Ms,As,Bs,GH,GH,Rs,SETS)
print('\n=== DRIFT-NEUTRAL, alternative coverage settlement (lambda) ===')
alt,_=run('dn-alt',Sq,Sb_n,Sl_n,Ms,As,Bs,GH,GH,Rs,{'C-alt':([0.0],GH),'D-alt':(GH,GH)})
print('grids done in %.0fs'%(time.time()-t))
# local refinement around drift-neutral D optimum
b0=dn['D +both']['best']; m0,a0,bb0,g0,h0,r0=b0[:6]
Mf=np.round(np.arange(max(0.3,m0-0.2),m0+0.21,0.05),3); Af=[0.0,0.1,0.2]; Bf=np.round(np.arange(bb0-0.3,bb0+0.31,0.1),2); Gf=np.round(np.arange(g0-0.5,g0+0.51,0.125),3); Hf=np.round(np.arange(h0-0.5,h0+0.51,0.125),3); Rf=[0.0,0.1,0.2,0.3]
print('\n=== local refinement (drift-neutral) around D optimum ===')
ref,_=run('dn-fine',Sq,Sb_n,Sc_n,Mf,Af,Bf,Gf,Hf,Rf,{'D fine':(list(Gf),list(Hf)),'B fine':(list(Gf),[h for h in Hf if abs(h)<1e-9] or [0.0]),'C fine':([g for g in Gf if abs(g)<1e-9] or [0.0],list(Hf))})
json.dump(dict(raw=raw,dn=dn,fdn=fdn,alt=alt,ref=ref),open('prim2_summary.json','w'),default=str)
