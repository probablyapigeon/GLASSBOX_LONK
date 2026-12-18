import contextlib, hashlib, importlib.util, io, json, os, pathlib, random, sys, types
import numpy as np
p=pathlib.Path(os.environ["USERPROFILE"])/"Downloads/dynamicmf"
f=p/"dynamiclonk-py-v13-lonks-finally-have-ears-say-command-fixed.py"
sha=hashlib.sha256(f.read_bytes()).hexdigest()
assert sha=="f7f0318eea43d4271b9bfda0422ca48fa3914921152156b1a4441c9fee4690cf"
sys.path.insert(0,str(p))
spec=importlib.util.spec_from_file_location("dynamicmf_pilot",f)
m=importlib.util.module_from_spec(spec); sys.modules[spec.name]=m
with contextlib.redirect_stdout(io.StringIO()): spec.loader.exec_module(m)


SLOTS=(8,24,40)
def setup(seed):
    random.seed(seed); np.random.seed(seed)
    src=m.Lonk(name="helper")
    rec=[m.Lonk(name=f"recipient_{i}") for i in range(3)]
    world=types.SimpleNamespace(lonks=[src,*rec],tick=0,narrate=lambda line:None)
    src.world=world
    for a in rec:
        a.world=world
        for _ in range(32): a.emotional_update()
    return src,rec

def initial(x):
    return np.array([[a.emotion["anxiety"],a.trauma,a.action_valence,a.state[1],a.state[4],
       max(0.,a.personality.get("anxiety",50)*.25-getattr(a,"structural_anxiety_reduction",0))]
       for a in x],dtype=float)

def shock(x,dose):
    x[...,0]=np.clip(x[...,0]+.6*dose,0,100)
    x[...,1]=np.clip(x[...,1]+dose,0,100)

def help_model(x, mask):
    x[...,0]=np.clip(x[...,0]-4.5*mask,0,100)
    x[...,1]=np.clip(x[...,1]-3*mask,0,100)
    x[...,2]=np.clip(x[...,2]+.15*mask,-1,1)

def step(x):
    anxiety,trauma,av,theta,p,anchor=np.moveaxis(x,-1,0)
    stim=.5+.35*av
    p1=np.clip(p+.1*(np.abs(stim-theta)-p),0,1)
    x[...,3]=np.clip(theta+.1*(stim-theta),0,1)
    x[...,4]=p1
    target=anchor+.7*trauma+20*p1
    x[...,0]=np.clip(anxiety+.06*(target-anxiety),0,100)
    x[...,1]=np.maximum(0.,.99*trauma-.05)
    x[...,2]=.95*av

def pick_rank(scores,order):
    return sorted(order,key=lambda i:-round(float(scores[i]),10))[0]


SEEDS=range(66100,66356)
ARMS=("greedy","named","forecast","placebo")
THRESH=(6,8,10,12)
def inputs(seed):
    rng=random.Random(seed+224771)
    placebo_rng=random.Random(seed+883801)
    events=np.zeros((48,3))
    flags=[]; placebo=[]; truth=[]; details=[]
    order=list(range(3)); rng.shuffle(order)
    for t in SLOTS:
        hit=rng.random()<.5
        target=rng.randrange(3)
        dose=rng.randint(12,18)
        flag=rng.random()<(.75 if hit else .25)
        if hit: events[t+2,target]=dose
        flags.append(target if flag else None)
        placebo.append(placebo_rng.randrange(3) if flag else None)
        truth.append("true" if flag and hit else "false" if flag else "miss" if hit else "clear")
        details.append((t,target if hit else None,dose if hit else 0))
    assert [x is None for x in flags]==[x is None for x in placebo]
    return events,order,flags,placebo,truth,details

def losses(state,baseline,alert,horizon):
    # Eight branches per action: no shock, or one of seven discrete shock doses.
    x=np.broadcast_to(state,(3,8,3,6)).copy()
    help_model(x,np.eye(3)[:,None,:])
    doses=np.zeros((8,3))
    doses[1:,alert]=np.arange(12,19)
    cost=np.zeros((3,8))
    for k in range(horizon):
        if k==2: shock(x,doses)
        step(x)
        cost+=np.sum(np.maximum(x[...,0]-baseline,0.)**2,axis=-1)
    return cost[:,0]*.25 + cost[:,1:].mean(axis=1)*.75

def select(state,baseline,alert,t,order,arm):
    greedy=pick_rank(state[:,0]-baseline,order)
    if arm=="greedy" or alert is None: return greedy
    if arm=="named": return alert
    assert arm in ("forecast","placebo")
    cost=losses(state,baseline,alert,48-t)
    ranked=[greedy]+[i for i in order if i!=greedy]
    return pick_rank(-cost,ranked)

def score(trace,baseline):
    d=trace-baseline
    pos=np.maximum(d,0.)
    return dict(q=float((pos**2).mean()),anxiety=float(trace.mean()),positive=float(pos.mean()),
                worst=float(pos.mean(axis=0).max()),
                **{f"gt{v}":int((d>v).sum()) for v in THRESH})
def simulate(seed,events,order,flags,arm):
    helper,rec=setup(seed); x=initial(rec); base=x[:,0].copy()
    traces=[]; allerr=0.; picks=[]; conflict=[]; floor=[0,0]
    for t in range(48):
        helper.world.tick=t
        shocks=events[t]
        if np.any(shocks): shock(x,shocks)
        for j,a in enumerate(rec):
            if shocks[j]: a.experience(trauma=shocks[j])
        if t in SLOTS and arm!="none":
            alert=flags[len(picks)]
            captured=initial(rec)
            j=select(captured,base,alert,t,order,arm)
            greedy=select(captured,base,None,t,order,"greedy")
            if alert is None: assert j==greedy
            conflict.append(alert is not None and alert!=greedy)
            floor[0]+=int(captured[j,0]<4.5); floor[1]+=int(captured[j,1]<3.)
            act=helper._verb_help(rec[j],None,None)
            assert act["success"] and rec[j].health==rec[j].max_health
            help_model(x,np.eye(3)[j])
            picks.append(j)
        for a in rec: a.emotional_update()
        measured=initial(rec)
        step(x)
        allerr=max(allerr,float(np.max(np.abs(x-measured))))
        traces.append(measured[:,0])
    assert len(picks)==(0 if arm=="none" else 3)
    assert allerr<1e-11,(seed,arm,allerr)
    return score(np.asarray(traces),base)|dict(picks=picks,conflict=conflict,floor=floor,maxerr=allerr)

def interaction(seed):
    # Same fresh state for all four cells: no prior shocks, optional help at 8, shock at 10.
    out={}
    for aid in (False,True):
        for hit in (False,True):
            helper,rec=setup(seed); a=rec[0]; tr=[]; pre=None
            for t in range(48):
                helper.world.tick=t
                if t==8 and aid: assert helper._verb_help(a,None,None)["success"]
                if t==10:
                    pre=a.emotion["anxiety"]
                    if hit: a.experience(trauma=15)
                a.emotional_update()
                tr.append(a.emotion["anxiety"])
            out[aid,hit]=(pre,np.asarray(tr))
    only=out[False,True][1]-out[False,False][1]
    after=out[True,True][1]-out[True,False][1]
    return dict(pre_reduction=out[False,True][0]-out[True,True][0],
                tick10_increment_difference=float(only[10]-after[10]),
                total_increment_difference=float((only-after).sum()),
                max_abs_increment_difference=float(np.max(abs(only-after))))

def main():
    import platform
    rows=[]; counts={k:0 for k in ("true","false","miss","clear")}
    hit_by_type={a:{k:0 for k in counts} for a in ARMS}
    with contextlib.redirect_stdout(io.StringIO()):
        for seed in SEEDS:
            ev,order,flags,placebo,truth,details=inputs(seed)
            row={a:simulate(seed,ev,order,placebo if a=="placebo" else flags,a) for a in (*ARMS,"none")}
            for i,kind in enumerate(truth):
                counts[kind]+=1
                target=details[i][1]
                for a in ARMS:
                    hit_by_type[a][kind]+=int(row[a]["picks"][i]==target)
            rows.append(dict(seed=seed,order=order,flags=flags,placebo=placebo,truth=truth,events=details,arms=row))
        mechanism=[interaction(seed) for seed in range(66360,66376)]
    metrics=("q","anxiety","positive","worst",*(f"gt{v}" for v in THRESH))
    allarms=(*ARMS,"none")
    means={a:{k:float(np.mean([r["arms"][a][k] for r in rows])) for k in metrics} for a in allarms}
    bootstrap=np.random.default_rng(981233).integers(len(rows),size=(5000,len(rows)))
    def paired(a,b):
        d=np.array([r["arms"][b]["q"]-r["arms"][a]["q"] for r in rows])
        return dict(gain=float(d.mean()),ci95=np.quantile(d[bootstrap].mean(axis=1),[.025,.975]).tolist(),
                    wins=int((d>1e-12).sum()),losses=int((d< -1e-12).sum()),ties=int((abs(d)<=1e-12).sum()))
    summary=dict(seeds=[SEEDS.start,SEEDS.stop-1],mechanism_seeds=[66360,66375],slots=SLOTS,
                 engine_sha256=sha,python=platform.python_version(),numpy=np.__version__,
                 counts=counts,target_help_counts=hit_by_type,means=means,
                 floor_totals={a:np.sum([r["arms"][a]["floor"] for r in rows],axis=0).tolist() for a in allarms},
                 forecast_vs_greedy=paired("forecast","greedy"),forecast_vs_named=paired("forecast","named"),
                 forecast_vs_placebo=paired("forecast","placebo"),named_vs_greedy=paired("named","greedy"),
                 episodes_forecast_picks_differ={a:sum(r["arms"]["forecast"]["picks"]!=r["arms"][a]["picks"] for r in rows) for a in ("greedy","named","placebo")},
                 max_native_model_error=max(r["arms"][a]["maxerr"] for r in rows for a in allarms),
                 interaction_means={k:float(np.mean([v[k] for v in mechanism])) for k in mechanism[0]})
    print(json.dumps({"summary":summary,"episodes":rows,"mechanism":mechanism},separators=(",",":"),allow_nan=False))
if __name__=="__main__":
    main()
