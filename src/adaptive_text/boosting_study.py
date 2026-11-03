"""Small CatBoost heads on frozen DLM embeddings, with old-est-only selection."""
from contextlib import ExitStack
import fcntl
import os
from pathlib import Path
import tempfile
import time

import numpy as np
from scipy.special import expit
from scipy.stats import spearmanr

from . import boosting_data
from .allocation import optimize
from .collection import exclusive
from .io import atomic_json,atomic_text,environment,file_hash,fingerprint,read_json
from .router.data import atomic_npz
from .router.policy import calibrate,probabilities

PAIRS=[(0,1),(0,2),(1,2)]


def relative_scores(d):
    d=np.asarray(d);return np.c_[np.zeros(len(d)),d[:,0],d[:,0]+d[:,1]]


def pair_error(pred,y):
    return float(np.mean([((pred[:,j]-pred[:,i])-(y[:,j]-y[:,i]))**2 for i,j in PAIRS]))


def diagnostics(pred,y,family):
    result={'pair_mse':pair_error(pred,y),'pair_mse_by_pair':[], 'pair_spearman':[]}
    for i,j in PAIRS:
        p=pred[:,j]-pred[:,i];t=y[:,j]-y[:,i]
        result['pair_mse_by_pair'].append(float(np.mean((p-t)**2)))
        result['pair_spearman'].append(float(spearmanr(p,t).statistic) if np.ptp(p)>0 and np.ptp(t)>0 else None)
    if family!='gain':
        p=np.clip(pred,1e-9,1-1e-9)
        result.update(bce=float(np.mean(-y*np.log(p)-(1-y)*np.log1p(-p))),utility_mse=float(np.mean((pred-y)**2)))
    return result


def predict(heads,x,trees,family,threads):
    if family=='bce':return np.column_stack([expit(m.predict(x,ntree_end=trees,prediction_type='RawFormulaVal',thread_count=threads)) for m in heads])
    return relative_scores(heads[0].predict(x,ntree_end=trees,thread_count=threads))


def save_model(model,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(dir=path.parent,prefix=path.name+'.');os.close(fd)
    try:model.save_model(tmp,format='cbm');os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)


def train(cfg,data,output,identity):
    from catboost import CatBoostClassifier,CatBoostRegressor
    b=cfg['boosting'];r=cfg['router'];index=[];x=data['arrays']['train'];y=data['targets']
    for family in ['bce','gain']:
        for depth in b['depths']:
            for l2 in b['l2_leaf_regs']:
                group=f'{family}_d{depth}_l2{l2:g}'
                for seed in r['seeds']:
                    folder=output/'models'/group/f'seed_{seed}';marker=folder/'model.json'
                    if marker.exists():
                        desc=read_json(marker)
                        if desc['identity']!=identity:raise ValueError('Boosting model identity differs')
                        for path,digest in desc['artifacts'].items():
                            if file_hash(folder/path)!=digest:raise ValueError('Corrupt boosting model artifact')
                    else:
                        params=dict(iterations=b['checkpoints'][-1],depth=depth,l2_leaf_reg=l2,learning_rate=b['learning_rate'],
                            random_seed=seed,thread_count=b['threads'],border_count=b['border_count'],task_type='CPU',
                            allow_writing_files=False,verbose=False,bootstrap_type='Bayesian',bagging_temperature=1.,random_strength=1.)
                        started=time.perf_counter();heads=[]
                        if family=='bce':
                            for k in range(3):
                                model=CatBoostClassifier(loss_function='CrossEntropy',**params);model.fit(x,y[:,k]);heads.append(model)
                        else:
                            model=CatBoostRegressor(loss_function='MultiRMSE',**params)
                            model.fit(x,np.column_stack([y[:,1]-y[:,0],y[:,2]-y[:,1]]));heads=[model]
                        fit_seconds=time.perf_counter()-started
                        paths=[];stats=[]
                        for k,model in enumerate(heads):
                            path=f'head_{k}.cbm';save_model(model,folder/path);paths.append(path)
                        for trees in b['checkpoints']:
                            p={part:predict(heads,z,trees,family,b['threads']) for part,z in data['arrays'].items()}
                            path=f'predictions_{trees}.npz';atomic_npz(folder/path,**p);paths.append(path)
                            policies=[calibrate(p['calibration'],data['costs'],cap,data['overhead']) for cap in r['primary_budgets']]
                            if any(v is None for v in policies):raise ValueError('Infeasible boost policy')
                            path=f'policies_{trees}.json';atomic_json(folder/path,policies);paths.append(path)
                            stats.append({'trees':trees,'train':diagnostics(p['train'],y,family),
                                          'old_est':diagnostics(p['legacy'],data['est'],family)})
                        desc={'identity':identity,'family':family,'depth':depth,'l2_leaf_reg':l2,'seed':seed,'params':params,
                              'fit_seconds':fit_seconds,'diagnostics':stats,'artifacts':{p:file_hash(folder/p) for p in paths}}
                        atomic_json(marker,desc)
                        print(f'CatBoost complete: {group} seed={seed} fit={fit_seconds:.1f}s',flush=True)
                    index.append({'group':group,'seed':seed,'folder':str(folder),'family':family,'depth':depth,'l2':l2})
    atomic_json(output/'model_index.json',index)
    return index


def members(index,group,trees):
    result=[]
    for row in index:
        if row['group']!=group:continue
        folder=Path(row['folder'])
        with np.load(folder/f'predictions_{trees}.npz',allow_pickle=False) as f:p={k:f[k] for k in f.files}
        result.append({'seed':row['seed'],'scores':p,'policies':read_json(folder/f'policies_{trees}.json')})
    return result


def gains(scores,policies,y,est,costs,overhead):
    gg=[];front=[]
    for policy in policies:
        q=probabilities(policy,scores,costs);budget=float(np.mean(q@costs))+overhead
        ind=optimize(est,costs,budget,'independent').mean(0)
        gg.append(np.sum((q-ind)*y,axis=1))
        front.append({'budget_cap':policy['budget_cap'],'actual_nfe':budget,
                      'accuracy':float(np.sum(q*y,axis=1).mean()),'gain_pp':float(100*gg[-1].mean()),
                      'fractions':q.mean(0).tolist()})
    return np.asarray(gg),front


def select(cfg,data,index,output):
    # No expanded eval outcomes are loaded until this immutable decision is saved.
    rows=[]
    for group in sorted({v['group'] for v in index}):
        spec=next(v for v in index if v['group']==group)
        for trees in cfg['boosting']['checkpoints']:
            mm=members(index,group,trees);values=[];errors=[]
            for m in mm:
                g,_=gains(m['scores']['legacy'],m['policies'],data['est'],data['est'],data['costs'],data['overhead'])
                values.append(float(g.mean()));errors.append(pair_error(m['scores']['legacy'],data['est']))
            rows.append({'group':group,'family':spec['family'],'depth':spec['depth'],'l2':spec['l2'],'trees':trees,
                         'old_est_gain_pp':100*float(np.mean(values)),'old_est_pair_mse':float(np.mean(errors))})
    winners={family:min([v for v in rows if v['family']==family],key=lambda v:(-v['old_est_gain_pp'],v['trees'],v['depth'],-v['l2'])) for family in ['bce','gain']}
    result={'primary':'bce','winners':winners,'candidates':rows,'rule':'Mean old-est gain over seeds/budgets; ties prefer fewer trees, shallower depth, stronger L2.'}
    path=output/'selection.json'
    if path.exists() and read_json(path)!=result:raise ValueError('Frozen boosting selection changed')
    atomic_json(path,result);return result


def evaluate(cfg,data,index,selection,output):
    y=boosting_data.load_evaluation(data);r=cfg['router'];b=cfg['boosting'];results=[];contrasts=[];stored={};utility=[]
    groups={'linear':data['baselines']}
    for family,row in selection['winners'].items():groups[family]=members(index,row['group'],row['trees'])
    for cohort,mask in [('legacy',~data['is_new']),('new',data['is_new']),('combined',np.ones(len(y),bool))]:
        vectors={}
        for family,mm in groups.items():
            gg=[];front=[]
            for m in mm:
                p=np.concatenate([m['scores']['legacy'],m['scores']['new']])[mask]
                g,f=gains(p,m['policies'],y[mask],data['est'],data['costs'],data['overhead']);gg.append(g)
                front.extend([{'seed':m['seed'],**v} for v in f])
                utility.append({'cohort':cohort,'family':family,'seed':m['seed'],**diagnostics(p,y[mask],family)})
            gg=np.asarray(gg);vectors[family]=gg.mean(axis=(0,1));stored[f'{cohort}_{family}']=gg.mean(0)
            results.append({'cohort':cohort,'family':family,'gain_pp':float(100*gg.mean()),
                            'seed_std_pp':float(np.std(100*gg.mean(axis=(1,2)))),'frontier':front})
        size=int(mask.sum());boot=np.random.default_rng(r['bootstrap_seed']).multinomial(size,np.full(size,1/size),size=r['bootstrap'])/size
        changes=np.stack([vectors[family]-vectors['linear'] for family in ['bce','gain']]);means=100*changes.mean(1)
        critical=float(np.quantile(np.max(np.abs(100*boot@changes.T-means),axis=1),.95))
        for row in results:
            if row['cohort']==cohort:row['gain_ci_pp']=(100*np.quantile(boot@vectors[row['family']],[.025,.975])).tolist()
        for j,family in enumerate(['bce','gain']):
            contrasts.append({'cohort':cohort,'family':family,'difference_pp':float(means[j]),
                'ci_pp':(100*np.quantile(boot@changes[j],[.025,.975])).tolist(),
                'simultaneous_ci_pp':[float(means[j]-critical),float(means[j]+critical)],'primary':cohort=='new' and family=='bce'})
    atomic_npz(output/'per_question.npz',ids=data['ids'],is_new=data['is_new'],**stored)
    benchmark=benchmark_selected(cfg,data,index,selection)
    report={'selection':selection,'results':results,'contrasts':contrasts,'utility':utility,'head_latency':benchmark,'notes':[
        'Primary: old-est-selected BCE CatBoost versus saved fixed-epoch linear control on new1536 dev. Gain branch secondary.',
        'New dev already used for research; official test untouched. No generation/scoring/feature extraction.',
        'Three separate soft-label CrossEntropy models for BCE; two signed adjacent gains with shared-tree MultiRMSE for gain.',
        'Gain scores [0,d1,d1+d2] are unbounded, without sigmoid/clipping/monotonicity; BCE/absolute utility error not meaningful for this branch.',
        'Independent fitted on old est only and matched to actual total NFE including frozen-feature overhead.',
        'Policies calibrated on separate calibration questions. No expanded-dev labels used for model/checkpoint selection.',
        'Bootstrap resamples questions, conditional on trained heads/calibration. Simultaneous intervals cover two selected-family contrasts per cohort.',
        'Head timings are CPU amortized milliseconds/question and exclude encoder, model loading and DLM generation; not end-to-end speedup.']}
    atomic_json(output/'analysis.json',report)
    lines=['# CatBoost router study','',*report['notes'],'','| Cohort | Family | Gain pp | Change vs linear pp | Paired95% CI |','|---|---|---:|---:|---|']
    for row in results:
        c=next((v for v in contrasts if v['cohort']==row['cohort'] and v['family']==row['family']),None)
        lines.append(f"| {row['cohort']} | {row['family']} | {row['gain_pp']:.4f} | {c['difference_pp'] if c else 0} | {c['ci_pp'] if c else 'control'} |")
    atomic_text(output/'report.md','\n'.join(lines)+'\n');plot(report,output)
    return report


def benchmark_selected(cfg,data,index,selection):
    from catboost import CatBoostClassifier,CatBoostRegressor
    from .router.models import load_run
    x=data['arrays']['new'];thread_count=cfg['boosting']['threads'];result=[]
    for baseline in data['baselines']:
        desc,w=load_run(Path(baseline['folder']))
        if desc['head']!='linear':raise ValueError('Latency control must be linear')
        def linear():return expit(x.astype(np.float32)@w['weight'].T+w['bias'])
        linear();times=[]
        for _ in range(5):
            start=time.perf_counter();linear();times.append(time.perf_counter()-start)
        result.append({'family':'linear','seed':baseline['seed'],'batch_questions':len(x),
            'median_ms_per_question':1000*float(np.median(times))/len(x),
            'note':'NumPy forward only; BLAS thread settings inherited from launch environment'})
    for family,row in selection['winners'].items():
        for spec in index:
            if spec['group']!=row['group']:continue
            folder=Path(spec['folder']);heads=[]
            for path in sorted(folder.glob('head_*.cbm')):
                m=CatBoostClassifier() if family=='bce' else CatBoostRegressor();m.load_model(str(path));heads.append(m)
            predict(heads,x,row['trees'],family,thread_count);times=[]
            for _ in range(5):
                start=time.perf_counter();predict(heads,x,row['trees'],family,thread_count);times.append(time.perf_counter()-start)
            result.append({'family':family,'seed':spec['seed'],'batch_questions':len(x),'median_ms_per_question':1000*float(np.median(times))/len(x),
                           'full_model_bytes':sum(p.stat().st_size for p in folder.glob('head_*.cbm'))})
    return result


def plot(report,output):
    os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'adaptive-text-mpl'))
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for family in ['linear','bce','gain']:
        row=next(v for v in report['results'] if v['cohort']=='new' and v['family']==family)
        means=[np.mean([v['gain_pp'] for v in row['frontier'] if v['budget_cap']==cap]) for cap in sorted({v['budget_cap'] for v in row['frontier']})]
        axes[0].plot(sorted({v['budget_cap'] for v in row['frontier']}),means,'o-',label=family)
    for j,family in enumerate(['bce','gain']):
        row=next(v for v in report['contrasts'] if v['cohort']=='new' and v['family']==family);m=row['difference_pp'];lo,hi=row['ci_pp']
        axes[1].errorbar(m,j,xerr=[[m-lo],[hi-m]],fmt='o',capsize=4)
    axes[0].set(xlabel='Nominal cap (independent matched to actual NFE)',ylabel='Matched-compute gain (pp)');axes[0].legend()
    axes[1].set(yticks=[0,1],yticklabels=['BCE boost','Gain boost'],xlabel='Improvement over linear (pp)');axes[1].axvline(0,color='gray',linestyle='--')
    fig.tight_layout();fig.savefig(output/'comparison.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for family,ax in zip(['bce','gain'],axes):
        candidates=[v for v in report['selection']['candidates'] if v['family']==family]
        for group in sorted({v['group'] for v in candidates}):
            rows=sorted([v for v in candidates if v['group']==group],key=lambda v:v['trees'])
            ax.plot([v['trees'] for v in rows],[v['old_est_gain_pp'] for v in rows],'o-',label=group)
        ax.set(xlabel='Trees',ylabel='Old-est matched-compute gain (pp)',xscale='log',title=family);ax.legend(fontsize=7)
    fig.tight_layout();fig.savefig(output/'selection_curves.png',dpi=180);plt.close(fig)


def run(cfg,source,output):
    import catboost
    source,original,eval_root,_,_=boosting_data.locations(source);output=Path(output).resolve()
    roots={source,original,eval_root}
    if any(output==p or output in p.parents or p in output.parents for p in roots):raise ValueError('Separate boosting output from inputs')
    with exclusive(output),ExitStack() as stack:
        for p in sorted(roots):
            handle=stack.enter_context((p/'.writer.lock').open('r'));fcntl.flock(handle,fcntl.LOCK_SH|fcntl.LOCK_NB)
        try:
            data=boosting_data.load_inputs(cfg,source)
            codes=[Path(__file__),Path(boosting_data.__file__),Path(__file__).parent/'router/policy.py',Path(__file__).parent/'allocation.py']
            identity=fingerprint({'inputs':data['hashes'],'config':cfg,'catboost':catboost.__version__,'codes':{str(p):file_hash(p) for p in codes}})
            marker=output/'identity.json'
            if marker.exists() and read_json(marker)['identity']!=identity:raise ValueError('Boosting inputs/config/code changed; use new output')
            atomic_json(marker,{'identity':identity,'inputs':data['hashes'],'catboost':catboost.__version__});atomic_json(output/'config.resolved.json',cfg)
            if not (output/'environment.json').exists():atomic_json(output/'environment.json',environment())
            atomic_json(output/'study.json',{'complete':False,'phase':'training'})
            index=train(cfg,data,output,identity);selection=select(cfg,data,index,output)
            atomic_json(output/'study.json',{'complete':False,'phase':'selected-evaluation'})
            evaluate(cfg,data,index,selection,output)
            atomic_json(output/'study.json',{'complete':True,'identity':identity})
        except BaseException as exc:
            atomic_json(output/'study.json',{'complete':False,'error':f'{type(exc).__name__}: {exc}'});raise
