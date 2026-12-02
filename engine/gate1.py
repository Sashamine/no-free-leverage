"""Gate-1 deterministic economic engine. Study-specific, frozen-contract implementation."""
import csv, math, json
from datetime import datetime, timezone

# ---- FROZEN CONSTANTS (all from founder authority in force) ----
K0        = 1.0                      # pure numeraire (derivable, gate1-collateral-margin-solvency-architecture s30)
C_CLAMP   = 0.05                     # gate1-mark-clamp-magnitude
RHO       = 0.50                     # gate1-collateralization-ratio
KAPPA     = 1095.0                   # gate1-rc1-funding-response-coefficient (per ACT/365 yr)
PHI_M, S_M = 0.00005, 0.0005         # gate1-execution-cost-rates
PHI_B, S_B = 0.0008,  0.0001
PHI_R, S_R = 0.0010,  0.0025
P_R = math.exp(0.57/1095.0) - 1.0    # gate1-rc1-premium-primitive-and-levels
P_A = math.exp(0.88/1095.0) - 1.0
DELTA_L   = 0.005 * 1115.0/365.0     # gate1-materiality-magnitude
Q_SHOCK, X_SHOCK = 0.50, 0.25        # four-corner-battery-authority
L_JOINT   = 0.50 * K0                # ljoint-budget
RM_FLOOR, RM_CEIL = 0.20, 1.00       # rm-band  (IC-1)
STRESS_FACTOR = Q_SHOCK*(1+C_CLAMP) + 2*C_CLAMP   # 0.625

CELLS = [("R+", P_R), ("R-", -P_R), ("A+", P_A), ("A-", -P_A)]

# roster: gate1-joint-searched-roster (frozen enumeration order)
COMMON = []
for beta in (0.60, 0.80, 1.00):
    for mstar in (0.0, 0.25, 0.50, 0.75, 1.00):
        COMMON.append((beta*mstar, beta*(1-mstar)))        # (w_M*, w_B*)
RC1 = [(t0, t1) for t0 in (-1.0,-0.5,0.0,0.5,1.0) for t1 in (-200.0,-100.0,0.0,100.0,200.0)]
SCAN = [i/20.0 for i in range(20, -1, -1)]                  # directional projection scan, furthest->nearest

def load(path):
    out=[]
    for r in csv.DictReader(open(path)):
        out.append(dict(
            date=r["session_date"], block=r["allocation_block"],
            bound = r["origin_state"]=="BOUND",
            P = (float(r["P_common"])/float(r["ca_cumulative_forward_split"]))
                if r["P_common"] and r["ca_cumulative_forward_split"] else None,
            X = float(r["X_BTC"])    if r["X_BTC"]    else None,
            Q = float(r["Q"])        if r["Q"]        else None,
            t = datetime.fromisoformat(r["controller_origin_utc"].replace("Z","+00:00"))
                if r["controller_origin_utc"] else None))
    return out

def stress_loss(wM, wB, nZ):
    """Worst total modeled economic loss over the four corners. wM,wB = current values; nZ = RC1 Q-notional."""
    worst = 0.0
    for q in (Q_SHOCK, -Q_SHOCK):
        for x in (X_SHOCK, -X_SHOCK):
            pnl = wM*((1+q)*(1+x) - 1) + wB*x + nZ*q
            worst = max(worst, -pnl)
    return worst

class Arm:
    def __init__(s, P0):
        s.P0 = P0
        gross = K0/(P0*(1.0+S_M+PHI_M))     # opening all-MSTR acquisition, costed
        s.nM, s.nB, s.free, s.enc = gross, 0.0, 0.0, 0.0
        s.rc1 = 0.0                          # RC1 Q-notional (currency), signed
        s.prevZ = None; s.prevQ = None; s.prevT = None
        s.unbound = False; s.terminated_funding = False

    def wealth(s, P, X):  return s.nM*P + s.nB*X + s.free + s.enc
    def rM(s):            return s.nM*s.P0/K0

    def sell_mstr(s, val, P):
        val=min(val, s.nM*P);  n=val/P if P>0 else 0.0
        s.nM-=n; s.free += val*(1-S_M) - PHI_M*val; return val
    def sell_btc(s, val, X):
        val=min(val, s.nB*X);  n=val/X if X>0 else 0.0
        s.nB-=n; s.free += val*(1-S_B) - PHI_B*val; return val
    def buy_mstr(s, val, P):
        cost=val*(1+S_M)+PHI_M*val
        if cost>s.free: val=s.free/((1+S_M)+PHI_M); cost=s.free
        s.nM+=val/P; s.free-=cost
    def buy_btc(s, val, X):
        cost=val*(1+S_B)+PHI_B*val
        if cost>s.free: val=s.free/((1+S_B)+PHI_B); cost=s.free
        s.nB+=val/X; s.free-=cost

def run(sessions, wM_t, wB_t, th0, th1, p_o):
    """Deterministic path. Returns (W_T, unbound_reason|None)."""
    p_mark = max(-C_CLAMP, min(C_CLAMP, p_o))
    f_rate = KAPPA * p_mark
    bnd = [s for s in sessions if s["bound"]]
    if not bnd: return None, "NO_BOUND_ORIGIN"
    a = Arm(bnd[0]["P"])
    a.prevQ, a.prevZ, a.prevT = bnd[0]["Q"], bnd[0]["Q"]*(1+p_mark), bnd[0]["t"]

    for s in sessions:
        if not s["bound"]:
            continue                                   # blocked origin: no action; position carries
        P,X,Q,t = s["P"],s["X"],s["Q"],s["t"]
        Z = Q*(1+p_mark)

        # 1. funding accrual + settlement (ACT/365, on held position), then variation
        if a.prevT is not None and t > a.prevT:
            tau = (t-a.prevT).total_seconds()/(365.0*86400.0)
            a.free -= a.rc1 * f_rate * tau             # funding: notional * f * dt; longs pay when p>0
        # variation settlement on the Q-notional position: PnL = rc1 * (Z/prevZ - 1)
        if a.prevZ:
            a.free += a.rc1 * (Z/a.prevZ - 1.0)

        # 2. restore solvency: collateral requirement
        need = RHO * STRESS_FACTOR * abs(a.rc1)
        a.free += a.enc; a.enc = 0.0                   # release, re-encumber below
        if a.free < need:                              # raise cash: free USDC first, then proportional spot
            short = need - a.free
            tot = a.nM*P + a.nB*X
            if tot > 0:
                a.sell_mstr(min(short*(a.nM*P/tot)*1.05, a.nM*P), P)
                if a.free < need: a.sell_btc(min((need-a.free)*1.05, a.nB*X), X)
            if a.free < need:                          # still short -> forced directional reduction toward zero
                for frac in SCAN:
                    tgt = a.rc1*frac
                    if RHO*STRESS_FACTOR*abs(tgt) <= a.free:
                        d = abs(tgt-a.rc1); a.free -= d*(S_R+PHI_R); a.rc1 = tgt; break
                else:
                    a.rc1 = 0.0
                need = RHO*STRESS_FACTOR*abs(a.rc1)
        a.enc = min(need, max(a.free,0.0)); a.free -= a.enc

        if a.free < -1e-12: return None, "NEGATIVE_CASH"
        W = a.wealth(P,X)
        if W <= 0: return None, "NONPOSITIVE_WEALTH"

        # 3. controller desired targets
        dM, dB = wM_t*K0, wB_t*K0
        dZ = max(-1.0, min(1.0, th0 + th1*p_o)) * K0

        # 4. directional projection: scan furthest -> nearest on the joint move
        cM, cB, cZ = a.nM*P, a.nB*X, a.rc1
        chosen=None
        for frac in SCAN:
            tM = cM + (dM-cM)*frac; tB = cB + (dB-cB)*frac; tZ = cZ + (dZ-cZ)*frac
            if tM < 0 or tB < 0: continue
            rm = (tM/P)*a.P0/K0
            if rm < RM_FLOOR-1e-12 or rm > RM_CEIL+1e-12: continue
            if stress_loss(tM, tB, tZ) > L_JOINT + 1e-12: continue
            if RHO*STRESS_FACTOR*abs(tZ) > W + 1e-12: continue
            chosen=(tM,tB,tZ); break
        if chosen is None: chosen=(cM,cB,cZ)
        tM,tB,tZ = chosen

        # 5. execute: RC1 first (its collateral drives funding need), then spot rebalance
        if abs(tZ-a.rc1) > 1e-15:
            a.free -= abs(tZ-a.rc1)*(S_R+PHI_R); a.rc1 = tZ
        need = RHO*STRESS_FACTOR*abs(a.rc1)
        a.free += a.enc; a.enc=0.0
        if a.free < need:
            short=need-a.free; tot=a.nM*P+a.nB*X
            if tot>0:
                a.sell_mstr(min(short*(a.nM*P/tot)*1.05, a.nM*P),P)
                if a.free<need: a.sell_btc(min((need-a.free)*1.05,a.nB*X),X)
        a.enc=min(need,max(a.free,0.0)); a.free-=a.enc

        if a.nM*P > tM: a.sell_mstr(a.nM*P-tM, P)
        if a.nB*X > tB: a.sell_btc(a.nB*X-tB, X)
        if a.nM*P < tM: a.buy_mstr(min(tM-a.nM*P, max(a.free,0.0)), P)
        if a.nB*X < tB: a.buy_btc(min(tB-a.nB*X, max(a.free,0.0)), X)
        if a.free < -1e-9: return None, "NEGATIVE_CASH"

        a.prevQ, a.prevZ, a.prevT = Q, Z, t

    last = bnd[-1]
    W = a.wealth(last["P"], last["X"])
    return (W if W>0 else None), (None if W>0 else "NONPOSITIVE_TERMINAL")

def f0(sessions):
    bnd=[s for s in sessions if s["bound"]]
    P0=bnd[0]["P"]; n=K0/(P0*(1+S_M+PHI_M))
    return n*bnd[-1]["P"]
