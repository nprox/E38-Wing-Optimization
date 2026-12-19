r"""Model: GPT 6.2 Astra Extra High

Prompt
Reproduce PIMPLE wall-time forecasting from the saved source, including its 45 s stall test, 90 s first forecast, 15 s interval and 150 s cap. Keep the remaining-time limit caller-configurable. Preserve constants, signatures, and numerical behavior of general/wingtd3/progress.py in TD3_Wing_Source_and_Trial_Examples.zip. Keep original computational code below this attribution.

\begin{response}
"""
"""Estimate wall time remaining from completed OpenFOAM time steps."""
from pathlib import Path
from statistics import median,quantiles
import math,re

HARD_CAP=150.
REMAINING_LIMIT=80.
STALL_CHECK=45.
FIRST_CHECK=90.
CHECK_INTERVAL=15.

number=rb'[+\-\d.eE]+'
lines=re.compile(rb'^(?:Time = ('+number+rb')\s*$|ExecutionTime = [^\n]*?ClockTime = ('+number+rb') s)',re.M)
def end_time(case):
    text=(Path(case)/'system/controlDict').read_bytes()
    m=re.search(rb'\bendTime\s+('+number+rb')\s*;',text)
    if m is None:raise ValueError('Missing numeric endTime in controlDict')
    return float(m[1])

def trace(path):
    # OpenFOAM prints proposed Time before solving and ClockTime after the completed step.
    wall={};proposed=None
    for match in lines.finditer(Path(path).read_bytes()):
        if match[1] is not None:proposed=float(match[1])
        elif proposed is not None:
            wall[float(match[2])]=proposed;proposed=None
    return sorted(wall.items())

def forecast(samples,end,elapsed,window=15.):
    if end<=0:return None
    # Ignore the current rounded wall-second. Offline and live decisions use the same observations.
    w=[(t,y) for t,y in samples if elapsed-window<=t<math.floor(elapsed)]
    if len(w)<4 or w[-1][0]-w[0][0]<window/2:return None
    rates=[(y2-y1)/(t2-t1) for i,(t1,y1) in enumerate(w) for t2,y2 in w[i+1:] if t2-t1>=3]
    if not rates:return None
    typical=median(rates);fast=quantiles(rates,n=4,method='inclusive')[2] if len(rates)>1 else typical
    last_t,last_y=w[-1];remaining=max(0.,end-last_y)
    finish=lambda rate:max(elapsed,last_t+remaining/rate) if rate>0 else None
    return dict(fraction=min(1.,max(0.,last_y/end)),estimate=finish(typical),optimistic=finish(fast))

def decision(case,elapsed,end,cap=HARD_CAP,*,remaining_limit=REMAINING_LIMIT,first=FIRST_CHECK,interval=CHECK_INTERVAL):
    if elapsed>=cap:return dict(reason='hard_cap',cap=cap,elapsed=elapsed)
    if elapsed<first:
        if not STALL_CHECK<=elapsed<STALL_CHECK+interval:return None
        samples=trace(Path(case)/'log.pimpleFoam')
        recent=forecast(samples,end,STALL_CHECK,15.)
        if recent is None or recent['fraction']>=.12:return None
        earlier=forecast(samples,end,STALL_CHECK-15.,15.)
        if earlier is not None and all(f['optimistic'] is None or f['optimistic']>450. for f in (earlier,recent)):
            return dict(reason='sustained_slow_progress',cap=cap,elapsed=elapsed,check=STALL_CHECK,
                        previous_optimistic=earlier['optimistic'],**recent)
        return None
    at=first+interval*math.floor((elapsed-first)/interval)
    pred=forecast(trace(Path(case)/'log.pimpleFoam'),end,at,interval)
    if pred is None:return None
    finish=pred['estimate']
    remaining=max(0.,finish-at) if finish is not None else None
    if remaining is None or remaining>remaining_limit:
        return dict(reason='remaining_over_limit',cap=cap,elapsed=elapsed,check=at,
                    remaining=remaining,remaining_limit=remaining_limit,**pred)
    return None
# \end{response}
