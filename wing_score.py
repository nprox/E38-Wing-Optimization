import math
D0=2.217
MIN_LIFT=39.24
PENALTY=.5
VERSION='gated-2.217-lambda0.5'
def objective(lift,drag):
    if not math.isfinite(lift) or not math.isfinite(drag) or drag<0:raise ValueError('Invalid loads')
    f=lift/MIN_LIFT
    return min(1.,max(f,0.))*D0/(D0+drag)-PENALTY*max(0.,1.-f)
