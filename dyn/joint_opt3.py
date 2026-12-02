import sys, json, math, os, numpy as np, datetime as dt, time
sys.path.insert(0,"../dyn")
from opt_tail import paths, D, ERA, NW, LEN, END_IDX, CM, CB, SR, COLL, stats, UM, LM, EM, WM, QM, DF
import gate1 as E
from multiprocessing import Pool
ROWS=DF.ROWS; ar=np.arange(NW); TAU=np.array([(D[DF.END[i]]-D[i]).days/365.0 for i in ERA])
def gen3(i0,i1,m,a_,b,r):
    """D2 engine with explicit liability; returns daily equity path (len i1-i0) or None if inception infeasible."""
    a=E.Arm(ROWS[i0]["P"]); P0,X0=ROWS[i0]["P"],ROWS[i0]["X"]
    ash=min(a_,0.0); asp=max(a_,0.0); a.nM=m/P0; a.nB=asp/X0 if asp>0 else 0.0
    a.free=r-(m*CM+asp*CB+(abs(b)+abs(ash))*SR); legs={'q':b,'x':ash}; inten=dict(legs)
    need=COLL*(abs(legs['q'])+abs(legs['x'])); a.enc=need
    if a.free<-1e-9: return None
    liab=m+asp+COLL*(abs(b)+abs(ash))+r-1.0; prevQ=ROWS[i0]["Q"]; prevX=X0; path=[]
    for j in range(i0+1,i1+1):
        s=ROWS[j]; P,X,Q=s["P"],s["X"],s["Q"]
        a.free+=legs['q']*(Q/prevQ-1.0)+legs['x']*(X/prevX-1.0)
        need=COLL*(abs(legs['q'])+abs(legs['x'])); a.free+=a.enc; a.enc=0.0
        if a.free<need:
            short=need-a.free; tot=a.nM*P+a.nB*X
            if tot>0:
                a.sell_mstr(min(short*(a.nM*P/tot)*1.05,a.nM*P),P)
                if a.free<need: a.sell_btc(min((need-a.free)*1.05,a.nB*X),X)
            if a.free<need:
                for frac in E.SCAN:
                    tq,tx=legs['q']*frac,legs['x']*frac
                    if COLL*(abs(tq)+abs(tx))<=a.free: a.free-=(abs(tq-legs['q'])+abs(tx-legs['x']))*SR; legs={'q':tq,'x':tx}; break
                else: legs={'q':0.0,'x':0.0}
                need=COLL*(abs(legs['q'])+abs(legs['x']))
        a.enc=min(need,max(a.free,0.0)); a.free-=a.enc
        eq=a.wealth(P,X)-liab
        if a.free<-1e-9 or eq<=0:
            path+= [0.0]*(i1-j+1); return path
        path.append(eq)
        if legs!=inten:
            W=a.wealth(P,X); chosen=legs
            for frac in E.SCAN:
                tq=legs['q']+(inten['q']-legs['q'])*frac; tx=legs['x']+(inten['x']-legs['x'])*frac
                if COLL*(abs(tq)+abs(tx))<=W+1e-12: chosen={'q':tq,'x':tx}; break
            if chosen!=legs:
                a.free-=(abs(chosen['q']-legs['q'])+abs(chosen['x']-legs['x']))*SR; legs=chosen; need=COLL*(abs(legs['q'])+abs(legs['x'])); a.free+=a.enc; a.enc=0.0
                if a.free<need:
                    short=need-a.free; tot=a.nM*P+a.nB*X
                    if tot>0:
                        a.sell_mstr(min(short*(a.nM*P/tot)*1.05,a.nM*P),P)
                        if a.free<need: a.sell_btc(min((need-a.free)*1.05,a.nB*X),X)
                a.enc=min(need,max(a.free,0.0)); a.free-=a.enc
        prevQ=Q; prevX=X
    return path
def base_paths(g):
    m,a_,b,r=g; EQ=np.zeros((NW,LEN),np.float32)
    for w,i in enumerate(ERA):
        p=gen3(i,DF.END[i],m,a_,b,r)
        if p is None: return None
        n_=len(p); EQ[w,:n_]=p; EQ[w,n_:]=p[-1]
    return EQ
STRUCT_B=[('BTC',91,k1,k2) for (k1,k2) in ((0.9,None),(0.8,None),(0.7,None),(0.6,None),(0.9,0.7),(0.8,0.6),(0.7,0.5),(0.6,0.4))]
STRUCT_M=[('MSTR',91,k1,k2) for (k1,k2) in ((0.9,None),(0.8,None),(0.7,None),(0.6,None),(0.9,0.7),(0.8,0.6),(0.7,0.5),(0.6,0.4))]
OPT={}
def opt_paths(s,ivm=1.0):
    key=(s,ivm)
    if key not in OPT:
        V,PR=paths(s[0],s[1],s[2],s[3],ivm); OPT[key]=((V-PR[:,None]).astype(np.float32),PR)
    return OPT[key]
NS=np.array([0.0,0.1,0.2,0.3,0.4,0.5,0.7,1.0,1.5,2.0,2.5,3.0])
def metrics_stack(EQ):
    end=EQ[:,ar,END_IDX]-1.0; k=int(math.ceil(0.2*NW))
    return np.mean(np.maximum(end,0),1),np.mean(np.maximum(-end,0),1),-np.mean(np.sort(end,1)[:,:k],1),end.min(1),EQ.min(2).min(1),end
def feasible(U,L,ES,W,Q,cset):
    ok=np.ones_like(U,bool)
    if 'L' in cset: ok&=L<=LM+1e-12
    if 'ES' in cset: ok&=ES<=EM+1e-12
    if 'W' in cset: ok&=W>=WM-1e-12
    if 'Q' in cset: ok&=Q>=QM-1e-12
    return ok
CSETS={'W only':('W',),'ES only':('ES',),'L only':('L',),'W+ES':('W','ES'),'all four':('L','ES','W','Q')}
def sname(s): return '%s %.0f%%'%(s[0],100*(1-s[2]))+('/%.0f%%'%(100*(1-s[3])) if s[3] else '')
def fmt(x):
    if x is None: return 'none'
    return 'U %.4f (%+.1f pts) | m %.2f a %+.2f b %+.2f r %.2f d %.2f | %s N %.2f prem %.2f/w | L %.4f ES %.4f W %.4f Q %.4f'%(x['U'],100*(x['U']-UM),x['m'],x['a'],x['b'],x['r'],x['d'],sname(x['s']),x['N'],100*x['prem'],x['L'],x['ES'],x['W'],x['Q'])
def search(BASES,structs,ivm=1.0):
    best={cs:None for cs in CSETS}
    for g,EQb in BASES.items():
        m,a_,b,r=g; d=m+max(a_,0)+COLL*(abs(b)+abs(min(a_,0)))+r-1.0
        for s in structs:
            VN,PR=opt_paths(s,ivm); EQ=EQb[None]+NS[:,None,None]*VN[None]
            U,L,ES,W,Q,end=metrics_stack(EQ)
            for cs,c in CSETS.items():
                ok=feasible(U,L,ES,W,Q,c)
                if ok.any():
                    j=int(np.argmax(np.where(ok,U,-9)))
                    if best[cs] is None or U[j]>best[cs]['U']+1e-12:
                        best[cs]=dict(m=m,a=a_,b=b,r=r,d=d,s=s,N=float(NS[j]),U=float(U[j]),L=float(L[j]),ES=float(ES[j]),W=float(W[j]),Q=float(Q[j]),prem=float(NS[j]*PR.mean()))
    return best
if __name__=='__main__':
    t=time.time()
    G=[(float(m),float(a_),float(b),float(r)) for m in np.round(np.arange(0.8,2.21,0.1),2) for a_ in (-0.4,-0.2,0.0,0.2) for b in np.round(np.arange(-1.4,0.001,0.2),2) for r in (0.1,0.2,0.4,0.6,0.8,1.0)]
    # endpoint diagnostic books (exact scaled)
    ENDP=[]
    for (al,b0,s_) in ((0.3,-0.4,1.91),(0.4,-0.5,2.41),(0.5,-0.5,2.91)):
        ENDP.append((round((1-al)*s_,4),0.0,round(b0*s_,4),round((al-COLL*abs(b0))*s_,4)))
    with Pool(os.cpu_count()) as p: P_=p.map(base_paths,G+ENDP,chunksize=8)
    BASES={g:EQ for g,EQ in zip(G+ENDP,P_) if EQ is not None}
    print('engine base paths: %d of %d feasible in %.0fs'%(len(BASES),len(G)+3,time.time()-t))
    print('MSTR U %.4f L %.4f ES %.4f W %.4f Q %.4f'%(UM,LM,EM,WM,QM))
    print('\n=== 6. endpoint diagnostic (engine paths) ===')
    for g in ENDP:
        EQb=BASES[g]; U0,L0,ES0,W0,Q0,_=metrics_stack(EQb[None]); d=g[0]+COLL*abs(g[2])+g[3]-1
        print('book m %.3f b %+.3f r %.3f d %.2f | uninsured U %.4f L %.4f ES %.4f W %.4f Q %.4f'%(g[0],g[2],g[3],d,U0[0],L0[0],ES0[0],W0[0],Q0[0]))
        Nf=np.round(np.arange(0,3.001,0.05),2); bestI=None
        for s in STRUCT_B+STRUCT_M:
            VN,PR=opt_paths(s); EQ=EQb[None]+Nf[:,None,None]*VN[None]; U,L,ES,W,Q,_=metrics_stack(EQ); ok=feasible(U,L,ES,W,Q,('L','ES','W','Q'))
            if ok.any():
                j=int(np.argmax(ok)); cand=dict(s=s,N=float(Nf[j]),prem=float(Nf[j]*PR.mean()),U=float(U[j]),L=float(L[j]),ES=float(ES[j]),W=float(W[j]),Q=float(Q[j]))
                if s[0]=='BTC' and (bestI is None or cand['prem']<bestI['prem']): bestI=cand
        if bestI: print('   MIN-COST (BTC, observed): %s N %.2f premium %.2f pts/window -> insured U %.4f (from %.4f; MSTR %.4f) | L %.4f ES %.4f W %.4f Q %.4f'%(sname(bestI['s']),bestI['N'],100*bestI['prem'],bestI['U'],U0[0],UM,bestI['L'],bestI['ES'],bestI['W'],bestI['Q']))
        else: print('   no BTC structure up to N=3 restores all four')
    RESULTS={}
    for label,afilt,structs,ivm in (('PRIMARY: BTC puts (observed), BTC long only',lambda a_:a_>=0,STRUCT_B,1.0),('SENS: +MSTR puts (model)',lambda a_:a_>=0,STRUCT_B+STRUCT_M,1.0),('SENS: BTC puts, BTC short allowed',lambda a_:True,STRUCT_B,1.0),('SENS: BTC puts IV x1.25, BTC long only',lambda a_:a_>=0,STRUCT_B,1.25)):
        Bres={g:v for g,v in BASES.items() if afilt(g[1]) and g not in ENDP}; Bctl={g:v for g,v in Bres.items() if g[2]==0.0}
        RS=search(Bres,structs,ivm); CT=search(Bctl,structs,ivm); RESULTS[label]=dict(res=RS,ctl=CT)
        print('\n=== %s ==='%label)
        for cs in CSETS: print(' [%-8s] resolved: %s\n            existing: %s'%(cs,fmt(RS[cs]),fmt(CT[cs])))
    json.dump({k:{kk:{cs:v for cs,v in vv.items()} for kk,vv in d.items()} for k,d in RESULTS.items()},open('joint_opt3.json','w'),default=str)
    # save the primary optima base paths + endpoints for the follow-up
    np.savez_compressed('joint_opt3_paths.npz',**{'%s|%s|%s|%s'%g:BASES[g] for g in set([tuple((RESULTS[k]['res']['all four'][kk]) for kk in ('m','a','b','r')) for k in RESULTS]+[tuple((RESULTS[k]['ctl']['all four'][kk]) for kk in ('m','a','b','r')) for k in RESULTS]) if g in BASES})
    print('done %.0fs'%(time.time()-t))
