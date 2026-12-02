import sys, json, math, os, numpy as np, datetime as dt, time
sys.path.insert(0,"../dyn")
from joint_opt3 import base_paths, ERA, NW, LEN, END_IDX, D, DF, COLL
from model import RM, RX, RQ, LAM, P
from multiprocessing import Pool
ar=np.arange(NW); rm=np.array([RM[i] for i in ERA]); rx=np.array([RX[i] for i in ERA]); rq=np.array([RQ[i] for i in ERA]); rb=(1+rm)/((1+rq)*(1+rx))-1
def stats(r):
    k=int(math.ceil(0.2*len(r))); return dict(mean=float(r.mean()),U=float(np.mean(np.maximum(r,0))),L=float(np.mean(np.maximum(-r,0))),ES=float(-np.mean(np.sort(r)[:k])),W=float(r.min()))
BINS=[('>=+100',1.0,9),('+75..100',0.75,1.0),('+50..75',0.5,0.75),('+25..50',0.25,0.5),('0..+25',0.0,0.25),('-25..0',-0.25,0.0),('-50..-25',-0.5,-0.25),('<-50',-9,-0.5)]
M50=rm>=0.5; M75=rm>=0.75; M100=rm>=1.0; Mneg25=rm<=-0.25; M0_25=(rm>=0)&(rm<0.25); Mn25_50=(rm>=-0.5)&(rm<-0.25); Mlt50=rm<-0.5; B25_50=(rx<=-0.25)&(rx>-0.5); Bup50=rx>=0.5; Bup25=rx>=0.25
def scaled(EQ,s):
    eqs=1+s*(EQ-1); mn=eqs.min(1); dflt=mn<=0; end=np.where(dflt,-1.0,eqs[ar,END_IDX]-1.0); return end,float(max(mn.min(),-9)),float(dflt.mean()),eqs
def jobs(end):
    st=stats(end); return dict(**st,minEq=None,j1_50=float(end[M50].mean()),j1_75=float(end[M75].mean()),j1_100=float(end[M100].mean()),btc50=float(end[Bup50].mean()),btc25=float(end[Bup25].mean()),j3a=float(end[Mn25_50].mean()),j3b=float(end[Mlt50].mean()),j3btc=float(end[B25_50].mean()),j4=float(end[M50].mean()+end[Mneg25].mean()),ord=float(end[M0_25].mean()),beat=float(np.mean(end>rm)))
if __name__=='__main__':
    t=time.time()
    MS=base_paths((1.0,0.0,0.0,0.2)); mret=MS[ar,END_IDX]-1
    print('MSTR 1x: '+' '.join('%s %+.3f'%(k,v) for k,v in jobs(mret).items() if v is not None))
    # ---- 1. conventional leverage (fixed liability, no reset) ----
    print('\n=== 1. CONVENTIONAL LEVERAGED MSTR (fixed liability, daily marks, default = equity<=0 -> -100%) ===')
    print(' %5s | %7s %6s %6s %6s %7s %6s %6s | %7s %7s %7s | %7s %7s | %7s %7s | %5s'%('k','mean','U','L','ES20','worst','minEq','dflt%','M>=50','M>=75','M>=100','M-25-50','M<-50','ord0-25','barbell','beat'))
    CONV={}
    for k in (1.0,1.25,1.5,1.75,2.0,2.25,2.5,3.0):
        end,mn,df,_=scaled(MS,k); j=jobs(end); CONV[k]=dict(j,minEq=mn,dflt=df,end=end)
        print(' %5.2f | %+7.3f %6.3f %6.3f %6.3f %+7.3f %6.3f %5.1f%% | %+7.3f %+7.3f %+7.3f | %+7.3f %+7.3f | %+7.3f %+7.3f | %4.0f%%'%(k,j['mean'],j['U'],j['L'],j['ES'],j['W'],mn,100*df,j['j1_50'],j['j1_75'],j['j1_100'],j['j3a'],j['j3b'],j['ord'],j['j4'],100*j['beat']))
    kdef=1/(1-MS.min()); print(' conventional first default at k = %.3f (MSTR min intra-window equity %.3f)'%(kdef,MS.min()))
    # daily-reset control (labelled): product of (1 + k r_t) over BOUND sessions in the window
    print('\n --- daily-reset leveraged MSTR (ETF-style, labelled secondary control) ---')
    Pp=np.array(P); DR={}
    for k in (1.5,2.0,2.5,3.0):
        end=np.zeros(NW); mn=np.zeros(NW)
        for w,i in enumerate(ERA):
            js=np.arange(i+1,DF.END[i]+1); r=Pp[js]/Pp[js-1]-1; path=np.cumprod(np.maximum(1+k*r,0)); end[w]=path[-1]-1; mn[w]=path.min()
        j=jobs(end); DR[k]=dict(j,end=end); print(' %4.1fx reset | mean %+.3f U %.3f L %.3f ES %.3f worst %+.3f minEq %.3f | M>=50 %+.3f M>=100 %+.3f | M-25-50 %+.3f M<-50 %+.3f | ord %+.3f | beat %.0f%%'%(k,j['mean'],j['U'],j['L'],j['ES'],j['W'],mn.min(),j['j1_50'],j['j1_100'],j['j3a'],j['j3b'],j['ord'],100*j['beat']))
    # ---- 2. resolved universe ----
    G=[(float(m),float(a_),float(b),float(r)) for m in np.round(np.arange(0.8,2.21,0.1),2) for a_ in (0.0,0.2) for b in np.round(np.arange(-1.4,-0.099,0.1),2) for r in (0.1,0.2,0.4,0.6,0.8,1.0)]
    with Pool(os.cpu_count()) as p: P_=p.map(base_paths,G,chunksize=8)
    BASES={g:EQ for g,EQ in zip(G,P_) if EQ is not None}; print('\nresolved shapes %d (%.0fs)'%(len(BASES),time.time()-t))
    SCALES=[1.0,1.25,1.5,1.75,2.0,2.25,2.5,2.75,3.0,3.5,4.0]
    ROWS=[]
    for g,EQ in BASES.items():
        for s in SCALES:
            end,mn,df,_=scaled(EQ,s); j=jobs(end); j.update(minEq=mn,dflt=df,g=g,s=s,d=s*(g[0]+g[1]+COLL*abs(g[2])+g[3])-1); ROWS.append(j)
    print('resolved (shape,scale) rows %d'%len(ROWS))
    # ---- 3/4/5. budgets and equal-catastrophe matching ----
    BUDGETS=[('worst>=-70%',lambda j:j['W']>=-0.70),('worst>=-80%',lambda j:j['W']>=-0.80),('worst>=-90%',lambda j:j['W']>=-0.90),('minEq>=0.25',lambda j:j['minEq']>=0.25),('minEq>=0.10',lambda j:j['minEq']>=0.10),('no default',lambda j:j['dflt']==0 and j['minEq']>0),('defaults<=1%',lambda j:j['dflt']<=0.01)]
    JOBS=[('J1 rally M>=50',lambda j:j['j1_50']),('J1 M>=100',lambda j:j['j1_100']),('J2 BTC>=50',lambda j:j['btc50']),('J3 M-25..-50',lambda j:j['j3a']),('J3 M<-50',lambda j:j['j3b']),('J4 barbell',lambda j:j['j4']),('mean',lambda j:j['mean']),('U',lambda j:j['U'])]
    PAIRS={}
    print('\n=== 3/4. EQUAL-CATASTROPHE MATCHED PAIRS: conventional max-k vs best resolved per job ===')
    # fine conventional k for matching
    CONVF={}
    for k in np.round(np.arange(1.0,3.001,0.05),3):
        end,mn,df,_=scaled(MS,k); j=jobs(end); j.update(minEq=mn,dflt=df,k=float(k)); CONVF[float(k)]=j
    for bn,bf in BUDGETS:
        ks=[k for k,j in CONVF.items() if bf(j)]; 
        if not ks: print('\n[%s] conventional: none feasible'%bn); continue
        kc=max(ks); jc=CONVF[kc]; cand=[j for j in ROWS if bf(j)]
        print('\n[%s] conventional max k = %.2f: mean %+.3f U %.3f L %.3f ES %.3f worst %+.3f minEq %.3f dflt %.1f%% | M>=50 %+.3f M>=100 %+.3f BTC>=50 %+.3f | M-25..-50 %+.3f M<-50 %+.3f | ord %+.3f barbell %+.3f | resolved candidates %d'%(bn,kc,jc['mean'],jc['U'],jc['L'],jc['ES'],jc['W'],jc['minEq'],100*jc['dflt'],jc['j1_50'],jc['j1_100'],jc['btc50'],jc['j3a'],jc['j3b'],jc['ord'],jc['j4'],len(cand)))
        for jn,jf in JOBS:
            if not cand: continue
            b=max(cand,key=jf); g=b['g']; s=b['s']
            print('   %-14s best resolved: (m %.1f a %.1f b %+.1f r %.1f) x%.2f -> MSTR %.2f mNAV %+.2f res %.2f borrowed %.2f | metric %+.3f vs conv %+.3f (%+.3f) | mean %+.3f U %.3f L %.3f ES %.3f worst %+.3f minEq %.3f dflt %.1f%% | M>=50 %+.3f M>=100 %+.3f BTC>=50 %+.3f M-25..-50 %+.3f M<-50 %+.3f ord %+.3f barbell %+.3f beat %.0f%%'%(jn,g[0],g[1],g[2],g[3],s,s*g[0],s*g[2],s*g[3],b['d'],jf(b),jf(jc),jf(b)-jf(jc),b['mean'],b['U'],b['L'],b['ES'],b['W'],b['minEq'],100*b['dflt'],b['j1_50'],b['j1_100'],b['btc50'],b['j3a'],b['j3b'],b['ord'],b['j4'],100*b['beat']))
            PAIRS[(bn,jn)]=dict(res=dict(g=g,s=s),conv_k=kc)
    json.dump({'%s|%s'%k:v for k,v in PAIRS.items()},open('lev_jobs_pairs.json','w'))
    json.dump([dict(r,g=list(r['g'])) for r in ROWS],open('lev_jobs_rows.json','w'))
    print('done %.0fs'%(time.time()-t))
