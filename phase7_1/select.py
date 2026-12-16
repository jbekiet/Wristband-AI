from .prepare import *
from phase7.freeze import md

def base(tag,parent):
    if parent=='p7':
        b=joblib.load(M/(tag+'.joblib'))
        return b,b['model_id']
    if tag=='final':
        f=OUT/'ref3.bin'
        if not f.exists():
            r=dataset()
            store(f,fitnet(r,r.d.fold!=0,panel()['ref3'],505))
        return joblib.load(f),'ref3'
    row=pd.read_csv(S/'finalists.csv').query("tag==@tag and cell=='MLP'").iloc[0]
    return joblib.load(row.file),'ref3' if row.choice.startswith('MLP3') else 'ref2'

def checkcal(d,ids,p):
    return guard(p[ids],d.y[ids],balanced(d.m.iloc[ids[~d.y[ids]]],False))

def rates(r,ids,p,t,fit):
    y=r.d.y[ids]
    low=y&(r.intensity[ids]<=r.bounds(fit)[0])
    return np.array([len(ids),y.sum(),low.sum(),((p[ids]>=t)&y).sum(),((p[ids]>=t)&low).sum(),((p[ids]>=t)&~y).sum()])

def summarize(a):
    n,pos,low,tp,l,fp=np.sum(a,axis=0)
    return dict(sens=tp/pos,low=l/low,fpr=fp/(n-pos))

def choose(tag,parent):
    r=dataset()
    d=r.d
    dev,test,cf=partitions(d)[tag]
    fit=dev&(d.fold!=cf)
    cal=dev&~fit
    d.check(fit,cal,test)
    b,config=base(tag,parent)
    folder=OUT/(tag+'_'+parent)
    if (folder/'decision.json').exists(): return
    rows=[]; results={rule:[] for rule in POLICIES}
    for j,(a,c,v) in enumerate(inner(d,dev,cf)):
        d.check(a,c,v,cal,test)
        net=joblib.load(path(key(d,a),config,505))
        val,calib=d.ids(v),d.ids(c)
        clean=sequence(net,d.ids(c|v))
        loss=[sequence(net,val,'drop01',h) for h in (False,True)]
        for rule in POLICIES:
            p=peaks(clean,rule)
            check=checkcal(d,calib,p)
            row=dict(rotation=j,rule=rule,fit=key(d,a),cal=key(d,c),validation=key(d,v),**check)
            if check['valid']:
                runs=[rates(r,val,z,check['cut'],a) for z in [p,*[peaks(s,rule) for s in loss]]]
                results[rule].append(runs)
                row.update(summarize([runs[0]]))
            rows.append(row)
    store(folder/'inner.csv',pd.DataFrame(rows))
    rank=[]
    for rule,runs in results.items():
        if not runs: continue
        clean,reset,hold=map(summarize,zip(*runs))
        use=hold['sens']>reset['sens'] and hold['fpr']<=reset['fpr']+.01
        rank.append(dict(rule=rule,valid_rotations=len(runs),hold=use,reset_sens=reset['sens'],hold_sens=hold['sens'],
            reset_fpr=reset['fpr'],hold_fpr=hold['fpr'],stress=(hold if use else reset)['sens'],
            excess=max(0,clean['fpr']-.05),**clean))
    t=pd.DataFrame(rank).sort_values(['valid_rotations','excess','sens','low','stress'],ascending=[False,True,False,False,False],kind='stable')
    store(folder/'rank.csv',t)
    ids=d.ids(cal)
    seq=sequence(b,ids)
    checks={rule:checkcal(d,ids,peaks(seq,rule)) for rule in POLICIES+(['decay'] if tag=='Wout' else [])}
    store(folder/'calibration.json',checks)
    selection=dict(valid=False,tag=tag,parent=parent,config=config)
    for row in t.itertuples():
        if row.valid_rotations==len(list(inner(d,dev,cf))) and row.rule!='max3' and checks[row.rule]['valid']:
            selection.update(valid=True,hold=row.hold,rule=row.rule,cut=checks[row.rule]['cut'])
            break
    if tag=='final' and selection['valid']:
        archive(b,selection)
    store(folder/'decision.json',selection)
    print(selection,flush=True)

def archive(b,decision):
    parent=decision['parent']
    dest=MOD/parent
    f=dest/'model.joblib'
    model=b['model']
    pack=dict(model=model,scale=b['scale'],order=b['order'],rep=b['rep'],**decision)
    if not f.exists(): store(f,pack)
    spec=dict(version='Wristband-AI-P7.1-'+parent,**decision,fit='FW1234',calibration='FW0',
        training=panel()[decision['config']],seed=505,network=model.get_params(),features=b['order'],
        mean=b['scale'].mean_.astype('f4').tolist(),scale=b['scale'].scale_.astype('f4').tolist(),
        weights=[w.tolist() for w in model.coefs_],biases=[v.tolist() for v in model.intercepts_],
        input='50 Hz acceleration m/s^2 then gyro rad/s SI, 100 samples, 25 stride, Wide50 steady initial state',
        filter=WIDE.astype('f4').tolist(),arithmetic='float32, bias first then ascending input index, sigmoid, inclusive comparison',
        operating_point='balanced normal 95th percentile successor in float32, floor .40, feasibility guard',
        gaps='hold first missed tick only then invalidate' if decision['hold'] else 'reset on missing',
        budget=costs(panel()[decision['config']]),temporal_ops=OPS[decision['rule']],
        python=sys.version,packages={k:md.version(k) for k in ['numpy','scipy','scikit-learn','joblib','pandas','threadpoolctl']})
    files=[f,R/'delivery.sha256',OUT/'selection_lock.json',OUT/'lock.json',R/'splits.csv',Path('phase7_1/core.py'),
        Path('phase7_1/select.py'),Path('phase7_1/PROTOCOL.md'),Path('phase5d/features.py'),Path('phase2/signal.py'),Path('phase6/stream.py')]
    spec['hashes']={str(p):digest(p) for p in files}
    if not (dest/'manifest.json').exists(): store(dest/'manifest.json',spec)

def main():
    pin('lock',['PROTOCOL.md','core.py','prepare.py'])
    pin('selection_lock',['select.py'])
    for tag in ['final','Wout',*[f'pool{k}' for k in range(5)]]:
        for parent in (['p7'] if tag=='Wout' else ['p6','p7']):
            choose(tag,parent)
    files=[p for p in OUT.glob('*_*/*') if p.suffix in ['.csv','.json']]+list(MOD.glob('*/*'))
    hashes={str(f):digest(f) for f in files}
    if not (MOD/'freeze.json').exists(): store(MOD/'freeze.json',hashes)
    verify_new()

def verify_new():
    for p,h in json.loads((MOD/'freeze.json').read_text()).items(): require(digest(p)==h,p)

if __name__=='__main__': main()
