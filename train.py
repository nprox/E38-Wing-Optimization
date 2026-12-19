"""Named E38 experiments. Run python train.py -h from Konsole."""
import argparse,fcntl,json,math,os,re,shutil,signal,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import checkpoint
from TD3 import TD3,inputs
from environment import designs,saved,loads,evaluate_design,validate,MIN_LIFT
from replay import replay,result_file,noise

here=Path(__file__).resolve().parent

def positive(x):
    n=int(x)
    if n<1:raise argparse.ArgumentTypeError('Expected a positive integer')
    return n

def arguments(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='mode',required=True)
    for mode in ('start','resume','status','evaluate'):
        c=sub.add_parser(mode)
        c.add_argument('name',help='Unique run name under ../runs/ beside the repository')
        if mode=='status':continue
        c.add_argument('--ranks',type=positive,help='MPI ranks per wing (default 4)')
        if mode=='evaluate':
            c.add_argument('--design',choices=designs,default='TD3_10548')
            c.add_argument('--speed',type=float,default=10.)
            continue
        c.add_argument('--workers',type=positive,help='Simultaneous CFD solves (default 1)')
        limit=c.add_mutually_exclusive_group()
        limit.add_argument('--trials',type=positive,help='Attempts to start or add on resume')
        limit.add_argument('--forever',action='store_true')
        if mode=='start':
            c.add_argument('--seed',type=int,default=1212)
            c.add_argument('--design',choices=[n for n in designs if n!='s00265']+['recent'],
                           help='Use one saved wing or the recent archive as starting parents')
            w=c.add_mutually_exclusive_group()
            w.add_argument('--weights',type=Path,help='Load the actor and twin critics from a compatible export')
            w.add_argument('--scratch',action='store_true',help='Initialize new networks (default)')
    a=p.parse_args(argv)
    if not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_.-]{0,79}',a.name) or a.name.endswith('.lock'):
        p.error('Use a simple run name without a .lock suffix')
    if getattr(a,'seed',0)<0 or getattr(a,'seed',0)>=2**63:p.error('Invalid seed')
    if a.mode=='evaluate' and not 0<a.speed<math.inf:p.error('Invalid speed')
    return a

def check_tools(workers,ranks):
    tools=['gmsh','gmshToFoam','checkMesh','simpleFoam']
    if ranks>1:tools+=['decomposePar','mpirun']
    missing=[k for k in tools if not shutil.which(k)]
    if missing:raise ValueError('Check OpenFOAM and PATH. Missing '+', '.join(missing))
    if workers*ranks>len(os.sched_getaffinity(0)):
        raise ValueError('Reduce --workers or --ranks to fit the available CPUs')

def write(file,row):
    tmp=file.with_suffix('.tmp')
    tmp.write_text(json.dumps(row,allow_nan=False)+'\n')
    os.replace(tmp,file)

def evaluate(folder,a):
    check_tools(1,a.ranks or 4)
    folder.mkdir(parents=True)
    g=designs[a.design]
    m=evaluate_design(folder,g,speed=a.speed,ranks=a.ranks or 4,v=saved[a.design])
    m.update(design=a.design,name=a.name)
    write(folder/'result.json',m)
    print(json.dumps(m,indent=2))

def attempt(folder,job,ranks):
    i=job['id']
    result=result_file(folder,i)
    if result.exists():return json.loads(result.read_text())
    work=folder/'cases'/f'{i:06d}'
    start=time.monotonic()
    try:
        m=evaluate_design(work,job['g'],training=True,audit=job['audit'],ranks=ranks)
        case=Path(m.pop('case'))
        m.pop('mesh_journal',None)
        if m.get('screened'):m.update(status='screened')
        else:m.update(status='done',reward=m['J']-job['parent_J'])
        history=folder/'trials'/f'{i:06d}.csv'
        shutil.copyfile(case/'forces.csv',history)
        m['history']=history.name
    except Exception as exc:
        m=dict(status='failed',error=f'{type(exc).__name__}: {exc}')
    row=dict(**job,**m,elapsed=time.monotonic()-start)
    write(result,row)
    if row['status']!='failed':shutil.rmtree(work,ignore_errors=True)
    return row

def summary(state):
    goal=state['goal'] if state['goal'] is not None else 'unlimited'
    print(f"{state['name']}  {state['count']}/{goal}  updates {state['step']}  pending {len(state['pending'])}")
    print('  '.join(f'{k} {v}' for k,v in state['counts'].items()))
    if state['best']:
        b=state['best']
        print(f"Best qualifying trial {b['id']}   lift {b['lift_n']:.4f} N   drag {b['drag_n']:.4f} N",flush=True)

def initialize(a,model):
    if a.weights is not None:checkpoint.load_weights(model,a.weights)
    seeds={}
    names=[a.design] if a.design else ['TD3_10548','TD3_1324','Trial_2272']
    for k in names:
        if k=='recent':continue
        validate(designs[k])
        seeds[k]=inputs(designs[k],*loads[k]).tolist()
    return dict(name=a.name,seed=a.seed,seeds=seeds,recent=a.design=='recent',
                weights=str(a.weights) if a.weights is not None else None,
                step=0,count=0,goal=None if a.forever else a.trials or 1,
                ranks=a.ranks or 4,workers=a.workers or 1,pending=[],best=None,failures=0,
                counts=dict(done=0,screened=0,failed=0))

def train(folder,a):
    seed=getattr(a,'seed',0)
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    model=TD3()
    if a.mode=='start':
        state=initialize(a,model)
        check_tools(state['workers'],state['ranks'])
        folder.mkdir(parents=True)
        (folder/'trials').mkdir()
        if state['recent']:shutil.copyfile(here/'data/recent.npz',folder/'recent.npz')
    else:
        state=checkpoint.restore(folder,model,rng)
        if a.forever:state['goal']=None
        elif a.trials:state['goal']=(state['goal'] if state['goal'] is not None else state['count']+len(state['pending']))+a.trials
        elif state['goal']==state['count']:
            summary(state)
            print('Target reached. Use --trials N to add attempts or --forever to keep running.')
            checkpoint.export(model,folder/'weights')
            return
        if a.workers:state['workers']=a.workers
        if a.ranks:state['ranks']=a.ranks
        state['failures']=0
        check_tools(state['workers'],state['ranks'])

    pool=replay(folder,state)
    checkpoint.save(folder,model,state,rng)
    stopping=False
    def stop(*_):
        nonlocal stopping
        stopping=True
        print('Finishing the current batch and saving.',flush=True)
    previous={s:signal.signal(s,stop) for s in (signal.SIGTERM,signal.SIGINT)}
    try:
        summary(state)
        with ThreadPoolExecutor(state['workers']) as workers:
            while not stopping:
                remaining=state['workers'] if state['goal'] is None else state['goal']-state['count']
                if remaining<=0:break
                if not state['pending']:
                    n=min(state['workers'],remaining)
                    state['pending']=[pool.propose(model.net[0],rng,state['count']+j+1) for j in range(n)]
                    checkpoint.save(folder,model,state,rng)
                jobs=[workers.submit(attempt,folder,j,state['ranks']) for j in state['pending']]
                for task in jobs:
                    r=task.result()
                    status=r['status']
                    pool.add(r)
                    state['count']+=1
                    state['counts'][status]+=1
                    state['failures']=state['failures']+1 if status=='failed' else 0
                    report=r.get('error','')
                    if status=='done':
                        if r['lift_n']>=MIN_LIFT and (not state['best'] or r['drag_n']<state['best']['drag_n']):
                            state['best']={k:r[k] for k in ('id','lift_n','drag_n')}
                        for _ in range(2):
                            state['step']+=1
                            s,act,t=pool.batch(rng)
                            loss=model.update(s,act,t,noise(len(s)),state['step'])
                        report=f"L={r['lift_n']:.4f} N D={r['drag_n']:.4f} N J={r['J']:.6f} loss={loss:.5g}"
                    print(f"{r['id']:06d} {status} {report}",flush=True)
                state['pending']=[]
                checkpoint.save(folder,model,state,rng)
                if state['failures']>=6:
                    print('Paused after consecutive failures. Inspect cases/ before resuming.')
                    break
        checkpoint.export(model,folder/'weights')
        summary(state)
        if state['failures']>=6 or state['count'] and state['counts']['failed']==state['count']:
            raise SystemExit(1)
    finally:
        for sig,handler in previous.items():signal.signal(sig,handler)

def main(argv=None):
    a=arguments(argv)
    folder=here.parent/'runs'/a.name
    if a.mode=='status' and (folder/'result.json').exists():
        print((folder/'result.json').read_text())
        return
    if a.mode in ('resume','status') and not (folder/'checkpoint.safetensors').exists():
        raise SystemExit(f'No training checkpoint for {a.name}. Use start for a new run.')
    if a.mode=='status':
        summary(checkpoint.read(folder)['run'])
        return
    torch.set_num_threads(1)
    folder.parent.mkdir(exist_ok=True)
    with (folder.parent/(a.name+'.lock')).open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise SystemExit('This run is active')
        if a.mode!='resume' and folder.exists():raise SystemExit('Name already used. Choose another name or resume.')
        if a.mode=='evaluate':evaluate(folder,a)
        else:train(folder,a)

if __name__=='__main__':
    try:main()
    except (FileNotFoundError,ValueError) as exc:raise SystemExit(str(exc))
