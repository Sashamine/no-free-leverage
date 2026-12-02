import sys, json, math, os, numpy as np, datetime as dt, time, itertools
sys.path.insert(0,"../dyn")
import daily_frontier as DF, gate1 as E
from model import D, P, X, Qb, LAM, S
COLL=0.3125; SR=E.S_R+E.PHI_R; CM=E.S_M+E.PHI_M; CB=E.S_B+E.PHI_B
ERA=[i for i in DF.FULL if D[i]>=dt.date(2022,1,1)]; NW=len(ERA); n=len(S)
H=np.array([s['H'] for s in S]); Cc=np.array([s['debt']+s['pref']-s['cash'] for s in S]); V=H*X; Ecap=Qb*V
# per-step factor returns (identity-exact b from prices; C-primitive = claims change / equity market cap)
rP=P[1:]/P[:-1]-1; rX=X[1:]/X[:-1]-1; rQ=Qb[1:]/Qb[:-1]-1; rb=(1+rP)/((1+rQ)*(1+rX))-1; rC=(Cc[1:]-Cc[:-1])/Ecap[:-1]
rLam=(LAM[1:]-LAM[:-1])/Qb[:-1]     # alternative coverage settlement: change in lambda per unit Q_b (includes BTC-driven part)
LEN=max(DF.END[i]-i for i in ERA); Z=lambda: np.zeros((NW,LEN))
Rm,Rx,Sq,Sb,Sc,Sl=Z(),Z(),Z(),Z(),Z(),Z(); END_IDX=np.zeros(NW,int)
for w,i in enumerate(ERA):
    e=DF.END[i]; n_=e-i; js=np.arange(i+1,e+1); k=js-1
    Rm[w,:n_]=P[js]/P[i]-1; Rx[w,:n_]=X[js]/X[i]-1; Sq[w,:n_]=np.cumsum(rQ[k]); Sb[w,:n_]=np.cumsum(rb[k]); Sc[w,:n_]=np.cumsum(rC[k]); Sl[w,:n_]=np.cumsum(rLam[k])
    for A_ in (Rm,Rx,Sq,Sb,Sc,Sl): A_[w,n_:]=A_[w,n_-1]
    END_IDX[w]=n_-1
def stats(ret):
    k=int(math.ceil(0.2*len(ret))); return float(np.mean(np.maximum(ret,0))),float(np.mean(np.maximum(-ret,0))),float(-np.mean(np.sort(ret)[:k])),float(ret.min())
def evalp(m,a,b,g,h,r,cov=Sc):
    cost=m*CM+a*CB+(abs(b)+abs(g)+abs(h))*SR
    eq=1.0-cost+m*Rm+a*Rx+b*Sq+g*Sb+h*cov
    end=eq[np.arange(NW),END_IDX]-1.0; mineq=float(eq.min())
    free=r-cost+b*Sq+g*Sb+h*cov; exhausted=bool(free.min()<-1e-12)
    U,L,ES,W=stats(end); return U,L,ES,W,mineq,exhausted
UM,LM,EM,WM,QM,_=evalp(1,0,0,0,0,0)
def feas(U,L,ES,W,Q,ex): return (L<=LM+1e-12 and ES<=EM+1e-12 and W>=WM-1e-12 and Q>=QM-1e-12 and not ex)
if __name__=='__main__':
    print('MSTR U %.4f L %.4f ES %.4f W %.4f Q %.4f'%(UM,LM,EM,WM,QM))
    # factor decomposition of MSTR log return over era windows
    lm=np.log1p(Rm[np.arange(NW),END_IDX]); lx=np.log1p(Rx[np.arange(NW),END_IDX]); lq=np.log(Qb[[DF.END[i] for i in ERA]]/Qb[ERA]); lb=lm-lx-lq
    Vt=np.var(lm); print('era window log-return variance of MSTR: total %.4f ; var shares X %.2f Q_b %.2f b %.2f ; 2cov(X,Q) %.2f 2cov(X,b) %.2f 2cov(Q,b) %.2f'%(Vt,np.var(lx)/Vt,np.var(lq)/Vt,np.var(lb)/Vt,2*np.cov(lx,lq)[0,1]/Vt,2*np.cov(lx,lb)[0,1]/Vt,2*np.cov(lq,lb)[0,1]/Vt))
    dl=np.array([LAM[DF.END[i]]-LAM[i] for i in ERA]); dlc=np.array([Sc[w,END_IDX[w]]*Qb[ERA[w]] for w in range(NW)])   # claims-driven part of dlambda (approx, in lambda units)
    print('era window dlambda: var %.4f ; claims-driven part var %.4f ; BTC/NAV-driven remainder var %.4f ; corr(claims part, dlambda) %.2f'%(np.var(dl),np.var(dlc),np.var(dl-dlc),np.corrcoef(dl,dlc)[0,1]))
    print('C-primitive per-step: nonzero steps %d of %d ; era window sum mean %+.4f std %.4f | b-primitive: nonzero %d ; window mean %+.4f std %.4f'%(int((np.abs(rC)>1e-12).sum()),len(rC),Sc[np.arange(NW),END_IDX].mean(),Sc[np.arange(NW),END_IDX].std(),int((np.abs(rb)>1e-12).sum()),Sb[np.arange(NW),END_IDX].mean(),Sb[np.arange(NW),END_IDX].std()))
    # ---- grids ----
    Ms=np.round(np.arange(0.5,1.61,0.1),2); As=[0.0,0.2]; Bs=np.round(np.arange(-1.2,0.41,0.2),2); Gs=[-1.0,-0.5,-0.25,0.0,0.25,0.5,1.0]; Hs=[-1.0,-0.5,-0.25,0.0,0.25,0.5,1.0]; Rs=[0.0,0.2]
    SETS={'A baseline':(Gs[3:4],Hs[3:4]),'B +BTC/share':(Gs,Hs[3:4]),'C +coverage':(Gs[3:4],Hs),'D +both':(Gs,Hs)}
    t=time.time(); rows=[]
    for m in Ms:
        for a in As:
            for b in Bs:
                for g in Gs:
                    for h in Hs:
                        for r in Rs:
                            d=m+a+COLL*(abs(b)+abs(g)+abs(h))+r-1.0
                            if d<-1e-9: continue
                            U,L,ES,W,Q,ex=evalp(m,a,b,g,h,r); rows.append((m,a,b,g,h,r,d,U,L,ES,W,Q,ex,feas(U,L,ES,W,Q,ex)))
    print('grid %d portfolios in %.0fs'%(len(rows),time.time()-t))
    json.dump([[float(x) if not isinstance(x,bool) else bool(x) for x in rw] for rw in rows],open('prim_grid.json','w'))
    def inset(rw,gs,hs): return rw[3] in gs and rw[4] in hs
    out={}
    for name,(gs,hs) in SETS.items():
        R=[rw for rw in rows if inset(rw,gs,hs)]; F=[rw for rw in R if rw[13]]
        best=max(F,key=lambda rw:rw[7]); nz=[rw for rw in F if (rw[3]!=0 or rw[4]!=0 or rw[2]!=0)]
        bestnz=max(nz,key=lambda rw:rw[7]) if nz else None
        # (U,L) frontier: best L at upside floors (no tail constraints), and cheapest ratio bands
        fl={}
        for f in (0.95,0.9,0.8,0.7):
            c=[rw for rw in R if rw[7]>=f*UM-1e-12 and not rw[12]]; bl=min(c,key=lambda rw:rw[8]); fl[f]=(bl[8],bl[9],(UM-bl[7])/(LM-bl[8]) if LM-bl[8]>1e-9 else float('nan'),bl[:6])
        out[name]=dict(n=len(R),feasible=len(F),Umax=best[7],best=best[:7],best_nonMSTR=(bestnz[:12] if bestnz else None),floors=fl)
        print('\n== %s == grid %d feasible %d | constrained U_max %.4f at (m %.1f a %.1f b %+.1f g %+.2f h %+.2f r %.1f d %.2f)'%(name,len(R),len(F),best[7],*best[:7]))
        if bestnz: print('   best feasible NON-MSTR portfolio: U %.4f (%.1f%% of MSTR) at (m %.1f a %.1f b %+.1f g %+.2f h %+.2f r %.1f d %.2f) | L %.3f ES %.3f W %.3f Q %.3f'%(bestnz[7],100*bestnz[7]/UM,*bestnz[:7],bestnz[8],bestnz[9],bestnz[10],bestnz[11]))
        for f,(L_,ES_,ratio,comp) in fl.items(): print('   U>=%.2f U_M: min L %.4f (removed %.1f pts, ES20 %.1f, ratio %s) at m %.1f a %.1f b %+.1f g %+.2f h %+.2f r %.1f'%(f,L_,100*(LM-L_),100*ES_,('%.2f'%ratio),*comp))
    json.dump(out,open('prim_summary.json','w'),default=str)
