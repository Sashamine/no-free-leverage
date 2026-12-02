import sys, json, math, numpy as np, datetime as dt
sys.path.insert(0,"../dyn")
from lev_jobs import *
from model import LAM, Qb
lam0=np.array([LAM[i] for i in ERA]); dates=[D[i] for i in ERA]; q0=np.array([Qb[i] for i in ERA]); TAU=np.array([(D[DF.END[i]]-D[i]).days/365.0 for i in ERA])
MS=base_paths((1.0,0.0,0.0,0.2)); mret=MS[ar,END_IDX]-1
PAIRS=[('no default | J2 BTC-bull',1.40,(1.3,0.0,-0.8,0.4),1.25),('no default | J4 barbell',1.40,(1.3,0.0,-1.0,0.6),1.25),('no default | J1 rally',1.40,(1.0,0.0,-0.1,0.1),1.50),('worst>=-80% | J2',1.20,(1.3,0.0,-0.5,0.4),1.00),('worst>=-80% | J4',1.20,(1.3,0.0,-1.2,1.0),1.00),('worst>=-70% | J3 crash',1.05,(0.8,0.0,-1.1,0.4),1.00),('worst>=-70% | J4',1.05,(0.9,0.0,-0.8,0.8),1.25)]
def conv(k): end,mn,df,_=scaled(MS,k); return end,mn,df
def res(g,s): EQ=base_paths(g); end,mn,df,_=scaled(EQ,s); return end,mn,df,EQ
def fmtj(j): return 'mean %+.3f U %.3f L %.3f ES %.3f worst %+.3f | M>=50 %+.3f M>=100 %+.3f BTC>=50 %+.3f | M-25..-50 %+.3f M<-50 %+.3f | ord %+.3f barbell %+.3f | beat %.0f%%'%(j['mean'],j['U'],j['L'],j['ES'],j['W'],j['j1_50'],j['j1_100'],j['btc50'],j['j3a'],j['j3b'],j['ord'],j['j4'],100*j['beat'])
y=np.array([d_.year for d_ in dates]); e2223=y<2024; e2426=y>=2024
for label,k,g,s in PAIRS:
    ce,cmn,cdf=conv(k); re_,rmn,rdf,EQ=res(g,s); jc=jobs(ce); jr=jobs(re_); sp=re_-ce
    print('\n################ %s ################'%label)
    print(' conventional k=%.2f: %s'%(k,fmtj(jc)))
    print(' resolved (m %.1f b %+.1f r %.1f) x%.2f -> MSTR %.2f mNAV %+.2f reserve %.2f borrowed %.2f gross %.2f: %s'%(g[0],g[2],g[3],s,s*g[0],s*g[2],s*g[3],s*(g[0]+COLL*abs(g[2])+g[3])-1,s*(g[0]+abs(g[2])),fmtj(jr)))
    print(' exposure decomposition (per $1 equity): conventional MSTR %.2f (BTC beta ~%.2f, premium/leverage exp %.2f, accretion exp %.2f, borrowed %.2f) | resolved MSTR %.2f, mNAV short %.2f -> net premium/leverage exp %.2f, BTC beta ~%.2f, accretion exp %.2f, reserve %.2f, borrowed %.2f'%(k,k*(1+lam0.mean()/q0.mean()),k,k,k-1,s*g[0],s*abs(g[2]),s*(g[0]-abs(g[2])),s*(g[0]*(1+lam0.mean()/q0.mean())-abs(g[2])*lam0.mean()/q0.mean()),s*g[0],s*g[3],s*(g[0]+COLL*abs(g[2])+g[3])-1))
    print(' tracking error (rmse of window returns) %.3f ; win %.0f%% ; sub-periods: 2022-23 M>=50 res %+.3f conv %+.3f | M<-50 res %+.3f conv %+.3f | barbell res %+.3f conv %+.3f ;; 2024-26 M>=50 res %+.3f conv %+.3f | M<-50 res %+.3f conv %+.3f | barbell res %+.3f conv %+.3f'%(np.sqrt(np.mean(sp**2)),100*np.mean(sp>0),re_[e2223&M50].mean(),ce[e2223&M50].mean(),re_[e2223&Mlt50].mean(),ce[e2223&Mlt50].mean(),re_[e2223&M50].mean()+re_[e2223&Mneg25].mean(),ce[e2223&M50].mean()+ce[e2223&Mneg25].mean(),re_[e2426&M50].mean(),ce[e2426&M50].mean(),re_[e2426&Mlt50].mean(),ce[e2426&Mlt50].mean(),re_[e2426&M50].mean()+re_[e2426&Mneg25].mean(),ce[e2426&M50].mean()+ce[e2426&Mneg25].mean()))
    print(' MSTR-state map (bin | n | MSTR | conv | resolved | res-conv | median | p10 | p90):')
    for nm,lo,hi in BINS:
        m=(rm>=lo)&(rm<hi)
        if m.sum(): print('   %-9s %4d %+7.3f %+7.3f %+7.3f %+7.3f %+7.3f %+7.3f %+7.3f'%(nm,m.sum(),rm[m].mean(),ce[m].mean(),re_[m].mean(),sp[m].mean(),np.median(sp[m]),np.percentile(sp[m],10),np.percentile(sp[m],90)))
    print(' BTC x mNAV map (BTC bin x mNAV bin | n | conv | resolved | res-conv):')
    for bl,bhi,bn in ((-9,-0.25,'BTC<-25'),(-0.25,0.25,'BTC mid'),(0.25,9,'BTC>+25')):
        for ql,qhi,qn in ((-9,-0.15,'mNAV<-15'),(-0.15,0.15,'mNAV mid'),(0.15,9,'mNAV>+15')):
            m=(rx>=bl)&(rx<bhi)&(rq>=ql)&(rq<qhi)
            if m.sum()>=5: print('   %-8s x %-9s n %3d | conv %+7.3f | res %+7.3f | %+7.3f'%(bn,qn,m.sum(),ce[m].mean(),re_[m].mean(),sp[m].mean()))
    # nearest conventional multiple: min tracking error, and k matching the resolved's M>=50 payoff
    ks=np.round(np.arange(0.5,3.01,0.05),2); te=[np.sqrt(np.mean((scaled(MS,kk)[0]-re_)**2)) for kk in ks]; kte=ks[int(np.argmin(te))]
    kj=min(ks,key=lambda kk:abs(jobs(scaled(MS,kk)[0])['j1_50']-jr['j1_50'])); e_kj,mn_kj,df_kj=conv(kj); jj=jobs(e_kj)
    print(' nearest conventional: min-tracking-error k=%.2f (rmse %.3f, its worst %+.3f minEq %.3f dflt %.1f%%) | k matching M>=50 payoff = %.2f -> its worst %+.3f minEq %.3f dflt %.1f%% M<-50 %+.3f ord %+.3f'%(kte,min(te),jobs(scaled(MS,kte)[0])['W'],scaled(MS,kte)[1],100*scaled(MS,kte)[2],kj,jj['W'],mn_kj,100*df_kj,jj['j3b'],jj['ord']))
    # failure states
    order=np.argsort(re_)[:8]; print(' resolved worst 8 windows (origin | MSTR | BTC | mNAV | lam0 | resolved | conv):'); 
    for w in order: print('   %s | %+.2f | %+.2f | %+.2f | %.2f | %+.2f | %+.2f'%(dates[w],rm[w],rx[w],rq[w],lam0[w],re_[w],ce[w]))
    corder=np.argsort(ce)[:3]; print(' conventional worst 3: '+'; '.join('%s MSTR %+.2f BTC %+.2f mNAV %+.2f conv %+.2f res %+.2f'%(dates[w],rm[w],rx[w],rq[w],ce[w],re_[w]) for w in corder))
    # financing: borrowing on borrowed capital (both), carry on |mNAV| (resolved)
    dres=s*(g[0]+COLL*abs(g[2])+g[3])-1; dconv=k-1
    print(' financing (job metrics M>=50 / M<-50 / barbell / mean) res vs conv; rows borrow 0/3/6/9%, resolved carry 0/3/6/9% across:')
    for cb in (0,0.03,0.06,0.09):
        cee=ce-dconv*cb*TAU; jcc=jobs(cee); row=[]
        for cc in (0,0.03,0.06,0.09):
            ree=re_-(dres*cb+s*abs(g[2])*cc)*TAU; jrr=jobs(ree); row.append('c%d%%: %+.2f/%+.2f/%+.2f/%+.3f'%(100*cc,jrr['j1_50']-jcc['j1_50'],jrr['j3b']-jcc['j3b'],jrr['j4']-jcc['j4'],jrr['mean']-jcc['mean']))
        print('   b%d%%: '%(100*cb)+' | '.join(row))
# linear stress surface for one pair (identity-based, A=0, no path effects)
print('\n=== LINEAR STRESS SURFACE (window return; R_M=(1+R_Q)(1+R_X)-1; no accretion, no path effects) ===')
for label,k,g,s in (PAIRS[0],PAIRS[1]):
    print(' %s : rows R_X, cols R_Q ; cell = resolved / conventional'%label)
    print('   %8s'%'' + ''.join('%14s'%('Q %+.0f%%'%(100*q)) for q in (-0.4,-0.2,0.0,0.5,1.0)))
    for x in (-0.6,-0.4,-0.2,0.0,0.5,1.0):
        print('   X %+4.0f%% '%(100*x)+''.join('%14s'%('%+.2f/%+.2f'%(s*(g[0]*((1+q)*(1+x)-1)+g[2]*q),k*((1+q)*(1+x)-1))) for q in (-0.4,-0.2,0.0,0.5,1.0)))
