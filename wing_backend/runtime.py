r"""Model: GPT 6.2 Astra Extra High

Prompt
Write the CFD boundary for the wing project using the supplied seed collector, general
OpenCFD v2412 source and sibling mesh/dictionary modules. Accept finished geometry for
one case, global incidence in radians and reference area in square metres. In 3D
permute (span,chord,height) to (chord,height,span). Keep the 10 m/s Gmsh HXT/SIMPLE
route with its three mesh attempts, wall patch and symmetry planes, serial or four
MPI ranks, 640/1280 iteration checks and 150 s combined solve deadline. Measure Cd/Cl
from named columns, merge restart iterations, retain raw history and save full-wing
forces from half-wing area. Expose 2D C-grid/PIMPLE and structured 3D/PIMPLE with
optional near-wing cell rotation and original progress controls as distinct engines.
Use exclusive attempt directories, record inputs and solver settings, inspect checkMesh,
save a per-attempt journal with the native checkMesh reasons. Distinguish rejected
geometry, infrastructure failures and timeouts, and reap launched
process groups on interruption. Use the existing files rather than decoding actions.
Keep reward, replay, next-state policy and training outside this backend.

\begin{response}
"""
from pathlib import Path
import json
import math
import os
import re
import shutil
import signal
import subprocess
import tempfile
import time

import numpy as np

from . import cgrid,section_dicts
from .blocks import fluid_mesh
from .foam_dicts import RHO,coefficients,dictionaries,fields
from .gmsh_surface import solid_geo
from .progress import decision
from .rotate_grid import rotate_grid
from .steady_template import TEMPLATE


class MeshRejected(ValueError):
    pass


class SolverError(RuntimeError):
    pass


class SolveTimeout(SolverError):
    pass


def _json(path,data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,allow_nan=False,indent=2))
    tmp.replace(path)


def _array(x):
    if hasattr(x,'detach'):
        x=x.detach().cpu().numpy()
    return np.asarray(x)


def _run(case,args,log,limit,watch=None,screen=None):
    exe=shutil.which(args[0])
    if exe is None:
        raise SolverError(f'Missing {args[0]} in PATH. Source the OpenCFD v2412 environment.')
    if limit<=0:
        raise SolveTimeout(f'No time left for {log} in {case}')
    start=time.monotonic()
    next_check=45.
    with (case/log).open('w') as stream:
        proc=subprocess.Popen([exe,*args[1:]],cwd=case,start_new_session=True,
                              stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT)
        try:
            while proc.poll() is None:
                elapsed=time.monotonic()-start
                left=limit-elapsed
                if left<=0:
                    raise SolveTimeout(f'{log} exceeded {limit:.1f} s in {case}')
                if screen is not None:
                    if screen(case):return True
                    left=min(left,.5)
                if watch is not None:
                    end,remaining,clock,ticket=watch
                    if clock is not None:
                        left=min(left,clock.remaining(ticket))
                        if left<=0:
                            raise SolveTimeout(f'Pool deadline exceeded in {case}')
                    if elapsed>=next_check:
                        stop=decision(case,elapsed,end,limit,remaining_limit=remaining)
                        if stop:
                            _json(case/'progress-stop.json',stop)
                            raise SolveTimeout(f'{stop["reason"]} in {case}')
                        next_check=90. if elapsed<90 else 90+15*(1+int((elapsed-90)//15))
                    left=min(left,1.)
                try:
                    proc.wait(timeout=left)
                except subprocess.TimeoutExpired:
                    continue
        finally:
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid,signal.SIGTERM)
                    try:proc.wait(timeout=15)
                    except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
    if proc.returncode:
        raise SolverError(f'{args[0]} exited {proc.returncode}. See {case/log}')


def _check(case):
    _run(case,['checkMesh','-constant'],'log.checkMesh',90)
    report=(case/'log.checkMesh').read_text(errors='replace')
    if 'Mesh OK.' not in report:
        if not re.search(r'Failed \d+ mesh checks?\.',report):
            raise SolverError(f'Incomplete checkMesh report in {case}')
        reasons=[s.strip().lstrip('*').strip() for s in report.splitlines() if s.lstrip().startswith('***')]
        raise MeshRejected(f'{case}: '+(' | '.join(reasons) or 'checkMesh rejected the volume'))
    match=re.search(r'^\s*cells:\s+(\d+)',report,re.M)
    if not match:
        raise SolverError(f'Missing cell count in {case}/log.checkMesh')
    return int(match[1])


def _mesh3d(case,rings,faces,chord,span):
    reasons=[]
    journal=[]
    for tag,fine,threads in [('near',.008,2),('alternate',.008,4),('coarse',.0091,4)]:
        work=case/('mesh-'+tag)
        work.mkdir()
        shutil.copytree(case/'system',work/'system')
        (work/'wing.geo').write_text(solid_geo(rings,faces,chord,span,fine))
        attempt=dict(tag=tag,wall_size_m=fine,threads=threads)
        journal.append(attempt)
        start=time.monotonic()
        try:
            _run(work,['gmsh','wing.geo','-3','-format','msh2','-o','volume.msh','-nt',str(threads),'-v','3'],'log.gmsh',120)
            _run(work,['gmshToFoam','volume.msh'],'log.gmshToFoam',90)
            boundary=work/'constant/polyMesh/boundary'
            content=boundary.read_text()
            for name,kind in [('wing','wall'),('root','symmetryPlane'),('outerSpan','symmetryPlane')]:
                content,count=re.subn(r'(\b'+name+r'\s*\{\s*type\s+)\w+',r'\g<1>'+kind,content)
                if count!=1:
                    raise SolverError(f'Missing or repeated CFD patch {name} in {boundary}')
            boundary.write_text(content)
            count=_check(work)
        except (MeshRejected,SolverError) as exc:
            reasons.append(exc)
            attempt.update(status=type(exc).__name__,reason=str(exc))
        else:
            attempt.update(status='accepted',cells=count)
        finally:
            attempt['elapsed_s']=round(time.monotonic()-start,3)
            _json(case/'mesh_attempts.json',journal)
        if attempt['status']=='accepted':
            shutil.copytree(work/'constant/polyMesh',case/'constant/polyMesh')
            return dict(mesh_attempt=tag,cells=count,wall_size_m=fine,mesh_journal='mesh_attempts.json')
    msg=' | '.join(map(str,reasons))
    if all(isinstance(e,MeshRejected) for e in reasons):
        raise MeshRejected(msg)
    if any(isinstance(e,SolveTimeout) for e in reasons):
        raise SolveTimeout(msg)
    raise SolverError(msg)


def _steady_history(case,end):
    paths=sorted((case/'postProcessing/wingCoeffs').glob('*/coefficient.dat'),key=lambda p:float(p.parent.name))
    rows={}
    for path in paths:
        cols=None
        with path.open() as f:
            for line in f:
                words=line.strip().split()
                if not words:
                    continue
                if words[0].startswith('#'):
                    names=line.lstrip('# ').lower().split()
                    if {'time','cd','cl'}<=set(names):
                        cols=[names.index(k) for k in ('time','cd','cl')]
                elif cols is not None:
                    t,cd,cl=(float(words[i]) for i in cols)
                    rows[t]=(cd,cl)
    history=np.array([(t,*rows[t]) for t in sorted(rows)],dtype=float)
    if len(history)<80 or not np.isfinite(history).all() or not np.array_equal(history[-80:,0],np.arange(end-79,end+1)):
        raise SolverError(f'Incomplete or nonfinite steady history in {case}')
    last=history[-40:,1:]
    mean=last.mean(0)
    denom=np.maximum(abs(mean),1e-9)
    drift=float(np.max(abs(mean-history[-80:-40,1:].mean(0))/denom))
    cv=float(np.max(last.std(0)/denom))
    return history,mean,drift,cv


def _steady(case,rings,faces,alpha,area,chord,span,speed,ranks,timeout,training,audit):
    screen={}
    def early(folder):
        if screen:return False
        path=folder/'postProcessing/wingCoeffs/0/coefficient.dat'
        if not path.exists():return False
        raw=path.read_bytes().splitlines(keepends=True)
        lines=[r for r in raw if r.endswith(b'\n') and r.strip() and not r.startswith(b'#')]
        if len(lines)<120:return False
        a=np.loadtxt(lines[:120],usecols=(0,1,4))
        if not np.array_equal(a[:,0],np.arange(1,121)) or not np.isfinite(a).all():return False
        screen['lift120_N']=float(RHO*speed**2*area*a[80:120,2].mean())
        if audit or screen['lift120_N']>=34 or len(lines)>=640:return False
        np.savetxt(folder/'forces.csv',a,delimiter=',',header='iteration,CD,CL',comments='')
        return True

    for name,body in TEMPLATE.items():
        path=case/name
        path.parent.mkdir(exist_ok=True,parents=True)
        path.write_text(body)
    co,si=math.cos(alpha),math.sin(alpha)
    fields(case,'3d',speed*co,speed*si)
    control=case/'system/controlDict'
    original=control.read_text()
    for key,value in dict(Aref=area,lRef=chord,magUInf=speed,dragDir=f'({co:.14g} {si:.14g} 0)',
                          liftDir=f'({-si:.14g} {co:.14g} 0)').items():
        original,count=re.subn(r'\b'+key+r'\s+[^;]+;',f'{key} {value};',original)
        if count!=1:
            raise SolverError(f'Unexpected {key} in steady template')
    control.write_text(original)
    mesh=_mesh3d(case,rings,faces,chord,span)
    cmd=['simpleFoam']
    if ranks>1:
        p=case/'system/decomposeParDict'
        p.write_text(re.sub(r'numberOfSubdomains\s+\d+;',f'numberOfSubdomains {ranks};',p.read_text()))
        _run(case,['decomposePar'],'log.decomposePar',95)
        cmd=['mpirun','-np',str(ranks),'--bind-to','none',*cmd,'-parallel']
    deadline=time.monotonic()+timeout
    for end in (640,1280):
        if end==1280:
            control.write_text(original.replace('startFrom startTime;','startFrom latestTime;').replace('endTime 640;','endTime 1280;'))
        limit=timeout if training else deadline-time.monotonic()
        stop=early if training and end==640 else None
        if _run(case,cmd,f'log.simpleFoam.{end}',limit,screen=stop):
            return dict(screened=True,history='forces.csv',**screen,**mesh)
        history,(cd,cl),drift,cv=_steady_history(case,end)
        np.savetxt(case/'forces.csv',history,delimiter=',',header='iteration,CD,CL',comments='')
        if 0<cd<4 and abs(cl)<10 and max(drift,cv)<.01:
            return dict(CL=float(cl),CD=float(cd),iterations=end,cv=cv,drift=drift,history='forces.csv',**screen,**mesh)
    raise SolverError(f'Unsettled forces at {end} iterations: drift={drift:g}, cv={cv:g}')


def structured_pimple(case,rings,chord,span,depth,reference,spin):
    """Build the optional blockMesh route. Reference and pivots use CFD axes."""
    m=rings.shape[1]
    if m%8:
        raise MeshRejected('Structured box needs perimeter count divisible by eight for its four boundary patches.')
    base=rings if reference is None else np.asarray(reference,dtype=float)
    if base.shape!=rings.shape or (reference is None)!=(spin is None):
        raise ValueError('Supply both untwisted reference rings and (pivots, radians) for cell shifting.')
    if spin is not None:
        pivots,angles=map(np.asarray,spin)
        if pivots.shape!=(len(base),2) or angles.shape!=(len(base),):
            raise ValueError('Expected one in-plane pivot and angle per ring.')
        co,si=np.cos(angles)[:,None],np.sin(angles)[:,None]
        x,y=(base[:,:,:2]-pivots[:,None]).transpose(2,0,1)
        moved=pivots[:,None]+np.stack((co*x-si*y,si*x+co*y),-1)
        if not (np.allclose(base[:,:,2],base[:,:1,2],rtol=0,atol=1e-8) and
                np.allclose(base[:,:,2],rings[:,:,2],rtol=0,atol=1e-8) and
                np.allclose(moved,rings[:,:,:2],rtol=0,atol=1e-7)):
            raise ValueError('Structured rotation must reproduce the requested wing at every station.')
    # Structured emitter expects TE -> upper -> LE. Keep station zero at the TE.
    order=np.r_[0,np.arange(m-1,0,-1)]
    ring=base[0,:,:2]
    if np.sum(ring[:,0]*np.roll(ring[:,1],-1)-ring[:,1]*np.roll(ring[:,0],-1))<0:
        base=base[:,order]
    fluid_mesh(case,base,'3d',chord,span,depth,20)
    _run(case,['blockMesh'],'log.blockMesh',150)
    if spin is not None:
        rotate_grid(case,base,pivots,angles,chord)


def evaluate(root,vertices,faces=None,*,engine='steady3d',stations=None,alpha,area=None,
             chord=.22,span=1.9,speed=10.,depth=1.,ranks=4,timeout=150.,passages=20.,
             remaining_limit=100.,clock=None,reference=None,spin=None,training=False,audit=False):
    """One isolated case. Scalar radians; lengths in m. See environment_proposal.md."""
    if engine not in ('steady3d','pimple2d','pimple3d'):
        raise ValueError('Unknown engine')
    if not all(math.isfinite(v) and v>0 for v in (chord,span,speed,depth,timeout,passages,remaining_limit)) or not math.isfinite(alpha):
        raise ValueError('Expected finite physical inputs and budgets')
    if type(ranks) is not int or ranks<1:
        raise ValueError('ranks must be a positive integer')
    if (reference is None)!=(spin is None):
        raise ValueError('Supply reference and spin together.')
    if engine!='pimple3d' and (reference is not None or spin is not None):
        raise ValueError('Near-wing rotation requires the structured 3D engine.')
    section=engine=='pimple2d'
    v=np.asarray(_array(vertices),dtype=float)
    if not np.isfinite(v).all():
        raise MeshRejected('Nonfinite surface')
    if section:
        if v.ndim!=2 or v.shape[1]!=2 or len(v)<3:
            raise ValueError('Expected a single TE-first section (R,2) in metres')
        if area is not None and not math.isclose(area,chord*depth):
            raise ValueError('2D reference area is chord times extrusion depth')
        area=chord*depth
    else:
        if not isinstance(stations,(int,np.integer)) or stations<2 or v.ndim!=2 or v.shape[1]!=3 or len(v)%stations or len(v)//stations<3:
            raise ValueError('Expected one flattened (L*R,3) surface and its station count')
        stations=int(stations)
        rings=v.reshape(stations,-1,3)[:,:,[1,2,0]]
        if np.any(abs(rings[0,:,2])>1e-8):
            raise MeshRejected('Root must lie in the span=0 symmetry plane')
        if area is None or not math.isfinite(area) or area<=0:
            raise ValueError('Supply the half-wing reference area in square metres')
        f=_array(faces)
        if f.ndim!=2 or f.shape[1]!=3 or len(f)==0 or f.dtype.kind not in 'iu' or f.min()<0 or f.max()>=len(v):
            raise ValueError('Invalid triangle indices')
        if engine=='steady3d':
            edges=f[:,[0,1,1,2,2,0]].reshape(-1,2)
            _,counts=np.unique(np.sort(edges,axis=1),return_counts=True,axis=0)
            if np.any(counts!=2) or np.any(edges[:,0]==edges[:,1]):
                raise MeshRejected('Surface must be a closed triangle mesh with distinct edge endpoints')
    root=Path(root).resolve()
    root.mkdir(parents=True,exist_ok=True)
    case=Path(tempfile.mkdtemp(prefix=engine+'-',dir=root))
    spec=dict(engine=engine,alpha_rad=float(alpha),area_m2=float(area),chord_m=chord,span_m=span,
              speed_mps=speed,depth_m=depth,rho=RHO,stations=stations,ranks=ranks if engine=='steady3d' else 1,
              timeout_s=timeout,passages=passages,remaining_limit_s=remaining_limit)
    _json(case/'request.json',spec)
    np.save(case/'vertices.npy',v)
    if not section:
        np.save(case/'faces.npy',f)
    if reference is not None:
        np.savez(case/'cell-shift.npz',reference=reference,pivots=spin[0],angles=spin[1])
    try:
        if engine=='steady3d':
            result=_steady(case,rings,f,alpha,area,chord,span,speed,ranks,timeout,training,audit)
            if result.get('screened'):
                result.update(case=str(case),**spec)
                _json(case/'result.json',result)
                return result
        else:
            if section:
                xy=(v-v[0])/chord+[1.,0.]
                if np.sum(xy[:,0]*np.roll(xy[:,1],-1)-xy[:,1]*np.roll(xy[:,0],-1))<0:
                    xy=np.concatenate((xy[:1],xy[:0:-1]))
                cfg=dict(mesh='coarse',chord=chord,depth=depth,up=12.,down=20.,height=12.,
                         profile_xy=xy.tolist(),alpha=math.degrees(alpha),speed=speed,solver='pimple',
                         model='laminar',backend='cpu',tu=.5,length=.01,nu=1.5e-5,rho=RHO,
                         passages=passages,max_co=.5)
                try:
                    cgrid.mesh(case,cfg)
                except ValueError as exc:
                    raise MeshRejected(str(exc)) from exc
                end=section_dicts.configure(case,cfg)['end']
            else:
                fields(case,'3d',speed*math.cos(alpha),speed*math.sin(alpha))
                end=dictionaries(case,'pimpleFoam',chord,area,speed,math.degrees(alpha),passages)
                structured_pimple(case,rings,chord,span,depth,reference,spin)
            cells=_check(case)
            start=time.monotonic()
            watch=(end,remaining_limit,clock,clock.start() if clock is not None else None)
            _run(case,['pimpleFoam'],'log.pimpleFoam',timeout,watch)
            (cl,cd),history=coefficients(case,end)
            if cd<=0:
                raise SolverError('Invalid transient drag')
            result=dict(CL=cl,CD=cd,history=history,cells=cells,end_time=end)
            if clock is not None:
                clock.success(start)
        force_scale=(1 if section else 2)*.5*RHO*speed**2*area
        result.update(lift_n=force_scale*result['CL'],drag_n=force_scale*result['CD'],
                      force_basis='extruded_section' if section else 'full_wing',case=str(case),**spec)
        (case/'wing.foam').touch()
        _json(case/'result.json',result)
        return result
    except Exception as exc:
        _json(case/'failure.json',dict(kind=type(exc).__name__,reason=str(exc)))
        raise
# \end{response}
