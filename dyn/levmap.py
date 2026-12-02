import sys, json, math, numpy as np, datetime as dt
sys.path.insert(0,"../dyn")
import daily_frontier as DF
from model import D
ERA=[i for i in DF.FULL if D[i]>=dt.date(2022,1,1)]
FR=[tuple(f['g']) for f in json.load(open('daily_frontier_summary.json'))['frontier']]
CASH=[(round(a,1),0.0,0.0) for a in np.arange(0.1,1.01,0.1)]
BTC=[(round(a,1),round(a,1),0.0) for a in (0.1,0.2,0.3,0.5)]+[(0.3,0.2,0.0),(0.5,0.3,0.0),(0.2,0.1,0.0)]
def run(g):
    al,a,b=g; r=[DF.hold_run(i,DF.END[i],al,a,b) for i in ERA]; ret=np.array([(o['W']/DF.K0-1) if o['W'] is not None else -1.0 for o in r]); kk=int(math.ceil(0.2*len(ret)))
    return dict(U=float(np.mean(np.maximum(ret,0))),L=float(np.mean(np.maximum(-ret,0))),ES=float(-np.mean(np.sort(ret)[:kk])),mean=float(ret.mean()))
ALL={g:run(g) for g in set(FR)|set(CASH)|set(BTC)|{(0.0,0.0,0.0)}}
json.dump({str(k):v for k,v in ALL.items()},open('era_stats.json','w'))
M=ALL[(0.0,0.0,0.0)]; Um,Lm,Em=M['U'],M['L'],M['ES']
COLL=0.3125
def gross(g): al,a,b=g; return (1-al)+a+abs(b)
# era Pareto among frontier candidates
cand=[g for g in FR if ALL[g]['L']<Lm and g[0]>0]
order=sorted(cand,key=lambda g:(ALL[g]['L'],-ALL[g]['U'])); fr=[]; best=-1
for g in order:
    if ALL[g]['U']>best+1e-12: fr.append(g); best=ALL[g]['U']
print('MSTR era: U %.1f L %.1f ES20 %.1f mean %+.1f | U/L %.3f U/ES %.3f'%(100*Um,100*Lm,100*Em,100*M['mean'],Um/Lm,Um/Em))
def row(g,tag=''):
    s=ALL[g]; sL=Lm/s['L']; sE=Em/s['ES']; UL=s['U']*sL; UE=s['U']*sE
    cls=('growth' if UL>Um+1e-9 else 'no surplus')
    if (UL>Um)!=(UE>Um) or abs(UL-UE)>0.02: cls+=' / metric-sensitive'
    return '%-16s %5.0f %4.0f %+5.0f %5.0f | %5.1f %5.1f %5.1f | %5.2f %6.1f %+5.1f %5.2f | %5.2f %6.1f %+5.1f %5.2f | %s%s'%(g,100*(1-g[0]),100*g[1],100*g[2],100*(g[0]-g[1]-COLL*abs(g[2])),100*s['U'],100*s['L'],100*s['ES'],sL,100*UL,100*(UL-Um),sL*gross(g),sE,100*UE,100*(UE-Um),sE*gross(g),cls,tag)
hdr='%-16s %5s %4s %5s %5s | %5s %5s %5s | %5s %6s %5s %5s | %5s %6s %5s %5s | %s'%('(al,a,b)','MSTR','BTC','mNAV','cash','U','L','ES20','s_L','U@L','dU','gross','s_ES','U@ES','dU','gross','class')
print('\n== LEVERAGE MAP: post-2022 daily-consistent frontier (scale s applied to whole book; financing 0) ==\n'+hdr)
for g in fr: print(row(g))
print('\n== CONTROLS ==\n'+hdr)
for g in CASH[:6]: print(row(g,' [cash]'))
for g in sorted(BTC): print(row(g,' [MSTR+BTC]'))
# surplus attributable to resolution per unit of MSTR-equivalent risk
print('\n== surplus per unit of MSTR-equivalent risk (U at L=L_M minus U_M; and per point of L) ==')
for g in fr:
    s=ALL[g]; print('  %-16s U/L %.3f vs MSTR %.3f -> +%.2f pts of U per pt of L ; at L_M: %+.1f pts (%+.0f%% of MSTR upside) ; leverage %.2fx gross %.2f'%(g,s['U']/s['L'],Um/Lm,s['U']/s['L']-Um/Lm,100*(s['U']*Lm/s['L']-Um),100*(s['U']*Lm/s['L']-Um)/Um,Lm/s['L'],Lm/s['L']*gross(g)))
# full-sample reference for the same points (daily-consistent, full)
F={tuple(f['g']):f for f in json.load(open('daily_frontier_summary.json'))['frontier']}
UmF,LmF=0.388,0.1245
print('\nfull-sample daily reference (U at L_M − U_M): ',[(g,round(100*(F[g]['U']*LmF/F[g]['L']-UmF),1)) for g in fr if g in F][:12])
