r"""Model: GPT 6.2 Astra Extra High

Prompt
Reproduce the optional thread-safe shared wall-time budget and previous successful-case timing loader from the supplied source. Preserve constants, signatures, and numerical behavior of general/wingtd3/solve_clock.py in TD3_Wing_Source_and_Trial_Examples.zip. Keep original computational code below this attribution.

\begin{response}
"""
"""Wall-clock budgets for a pool of independent CFD processes."""
from collections import deque
from statistics import fmean
from threading import Lock
from time import monotonic
from pathlib import Path
import math,re

class SolveClock:
    def __init__(self,cap=150.,floor=45.,grace=15.,history=(),window=32):
        if not all(math.isfinite(x) and x>0 for x in (cap,floor,grace)) or window<1:
            raise ValueError('Expected positive finite solver budgets and history length')
        self.cap=cap;self.floor=min(floor,cap);self.grace=grace
        self.times=deque(history,maxlen=window)
        self.last=None;self.lock=Lock()

    def start(self):
        start=monotonic()
        with self.lock:
            # Cold start allows one full hard interval to measure a representative solve.
            typical=max(self.floor,fmean(self.times)+self.grace) if self.times else self.cap
        return start,start+min(self.cap,typical)

    def remaining(self,ticket):
        start,deadline=ticket
        with self.lock:
            if self.last is not None and self.last>=start:
                deadline=max(deadline,self.last+self.grace)
        return min(start+self.cap,deadline)-monotonic()

    def success(self,start):
        end=monotonic()
        with self.lock:
            self.times.append(end-start);self.last=end

    def history(self):
        with self.lock:return list(self.times)

def seed_times(cases,limit=32):
    logs=sorted(Path(cases).glob('*/*/*/log.pimpleFoam'),key=lambda p:p.stat().st_mtime,reverse=True)
    times=[]
    for p in logs:
        if not (p.parent/'result.json').is_file():continue
        with p.open('rb') as f:
            f.seek(max(0,p.stat().st_size-8192));tail=f.read()
        matches=re.findall(rb'ClockTime\s*=\s*([\d.]+)\s*s',tail)
        if matches and b'\nEnd' in tail:times.append(float(matches[-1]))
        if len(times)>=limit:break
    return times[::-1]
# \end{response}
