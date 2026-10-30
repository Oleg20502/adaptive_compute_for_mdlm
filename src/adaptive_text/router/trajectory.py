"""Fixed-epoch diagnostics on saved router data; never generates or scores code."""
from copy import deepcopy
from pathlib import Path
import csv
import fcntl
import io
import time

import numpy as np
from scipy.stats import spearmanr

from ..allocation import optimize
from ..io import atomic_json, atomic_text, environment, file_hash, fingerprint, read_json
from . import models
from .data import atomic_npz
from .policy import calibrate, probabilities


def coupling(old,new):
    """Monotone/common-uniform coupling; identical mixtures have zero switches."""
    a=np.cumsum(old,axis=1);b=np.cumsum(new,axis=1)
    al=np.c_[np.zeros(len(a)),a[:,:-1]];bl=np.c_[np.zeros(len(b)),b[:,:-1]]
    return np.maximum(0,np.minimum(a[:,:,None],b[:,None,:])-np.maximum(al[:,:,None],bl[:,None,:]))


def margins(pred,costs,policy):
    result=np.zeros(len(pred))
    for field,weight in [('low_price',policy['expensive_fraction']),('high_price',1-policy['expensive_fraction'])]:
        scores=np.sort(pred-policy[field]*costs,axis=1)
        result+=weight*(scores[:,-1]-scores[:,-2])
    return result


def diagnostics(pred,est,test,costs):
    p=np.clip(pred.astype(float),1e-9,1-1e-9)
    result={'eval_bce':float(np.mean(-test*np.log(p)-(1-test)*np.log(1-p))),
            'est_bce':float(np.mean(-est*np.log(p)-(1-est)*np.log(1-p))),
            'utility_mse_by_k':np.mean((pred-test)**2,axis=0).tolist(),'pairs':[]}
    for lo in range(len(costs)):
        for hi in range(lo+1,len(costs)):
            predicted=pred[:,hi]-pred[:,lo];observed=test[:,hi]-test[:,lo]
            groups=np.array_split(np.argsort(predicted,kind='stable'),min(5,len(pred)))
            correlation=(float(spearmanr(predicted,observed).statistic)
                         if np.ptp(predicted)>0 and np.ptp(observed)>0 else None)
            result['pairs'].append({'low_k':float(costs[lo]),'high_k':float(costs[hi]),
                'gain_mse':float(np.mean((predicted-observed)**2)),'spearman':correlation,
                'bins':[{'count':len(ix),'predicted_gain':float(predicted[ix].mean()),
                         'observed_gain':float(observed[ix].mean())} for ix in groups]})
    return result


def _csv(path,rows):
    stream=io.StringIO();writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
    writer.writeheader();writer.writerows(rows);atomic_text(path,stream.getvalue())


def run(cfg,source,output,*,allow_weight_decay=False):
    source,output=Path(source).resolve(),Path(output).resolve()
    if source==output or source in output.parents or output in source.parents:
        raise ValueError('Trajectory output must be separate from source')
    # Shared lock on existing router writer lock; source files are never changed.
    lock_path=source/'.writer.lock'
    with lock_path.open('r') as handle:
        try:fcntl.flock(handle,fcntl.LOCK_SH|fcntl.LOCK_NB)
        except BlockingIOError as exc:raise ValueError('Source router study is being written') from exc
        try:
            return _run(cfg,source,output,allow_weight_decay=allow_weight_decay)
        except BaseException as exc:
            atomic_json(output/'study.json',{'complete':False,'error':f'{type(exc).__name__}: {exc}'})
            raise


def _run(cfg,source,output,*,allow_weight_decay=False):
    r=cfg['router'];epochs=r['trajectory_epochs'];baseline=200 if 200 in epochs else epochs[0]
    if r['heads']!=['linear'] or len(r['encoders'])!=1:
        raise ValueError('Trajectory currently requires one encoder and linear heads')
    if epochs[-1]>r['epochs']:raise ValueError('Trajectory checkpoints exceed epochs')
    if not read_json(source/'study.json')['complete']:raise ValueError('Source study is incomplete')
    saved=read_json(source/'config.resolved.json')['router']
    for key in ['questions','rollouts','learning_rate','weight_decay','batch_size','min_delta']:
        if key=='weight_decay' and allow_weight_decay:continue
        if r[key]!=saved[key]:raise ValueError('Trajectory must preserve source training setting: '+key)
    encoder=r['encoders'][0]
    paths=['source.json','questions.json','dev.npz','config.resolved.json','labels/labels.npz','labels/labels.json',
           f'features/{encoder}/features.npz',f'features/{encoder}/metadata.json']
    hashes={name:file_hash(source/name) for name in paths}
    for name,digest in read_json(source/'source.json')['artifacts'].items():
        if file_hash(source/name)!=digest:raise ValueError('Corrupt source snapshot: '+name)
    if hashes['labels/labels.npz']!=read_json(source/'labels/labels.json')['sha256']:
        raise ValueError('Corrupt training labels')
    with np.load(source/'labels/labels.npz',allow_pickle=False) as f:
        outcomes=f['outcomes'];ids=f['ids'];label_costs=f['costs']
    questions=read_json(source/'questions.json')
    if ids.tolist()!=[q['example_id'] for q in questions['train']]:raise ValueError('Label ID mismatch')
    if outcomes.shape[:1]!=(r['questions'],) or outcomes.shape[2]<r['rollouts']:
        raise ValueError('Training label shape mismatch')
    seen=set()
    for part in ['train','dev','calibration']:
        current=[q['question_hash'] for q in questions[part]]
        if len(set(current))!=len(current) or seen.intersection(current):raise ValueError('Overlapping questions')
        seen.update(current)
    with np.load(source/'dev.npz',allow_pickle=False) as f:
        est,test,costs=f['est'].mean(2),f['eval'].mean(2),f['costs']
        if f['ids'].tolist()!=[q['example_id'] for q in questions['dev']]:raise ValueError('Dev ID mismatch')
    if not np.array_equal(costs,label_costs):raise ValueError('Label/dev costs differ')
    features,_=models.feature_arrays(cfg,source,encoder,r['questions'])
    if len(costs)<2:raise ValueError('Trajectory requires at least two budgets')
    overhead=int(encoder=='dlm');caps=r['primary_budgets']
    if min(caps)<min(costs)+overhead:raise ValueError('Infeasible primary budget')
    codes={str(p.relative_to(Path(__file__).parents[1])):file_hash(p)
           for p in sorted(Path(__file__).parent.glob('*.py'))}
    codes['allocation.py']=file_hash(Path(__file__).parents[1]/'allocation.py')
    recipe={'source':str(source),'source_hashes':hashes,'router':r,'code':codes,'baseline_epoch':baseline}
    identity=fingerprint(recipe)
    marker=output/'identity.json'
    if marker.exists() and read_json(marker)['identity']!=identity:
        raise ValueError('Trajectory source/config/code changed; use a new output')
    atomic_json(marker,{'identity':identity,'recipe':recipe})
    atomic_json(output/'config.resolved.json',cfg)
    atomic_json(output/'questions.json',questions)
    if not (output/'environment.json').exists():atomic_json(output/'environment.json',environment())
    atomic_json(output/'study.json',{'complete':False,'phase':'training','identity':identity})
    counts=outcomes[:,:,:r['rollouts']].sum(2).astype(np.float32)
    with np.load(source/'dev.npz',allow_pickle=False) as f:dev_counts=f['est'].sum(2);dev_trials=f['est'].shape[2]
    train_settings=deepcopy(r)
    # Fixed checkpoints are diagnostic states, never best-so-far restored weights.
    train_settings.update(epochs=epochs[-1],patience=epochs[-1]+1)
    for seed in r['seeds']:
        targets=[output/'checkpoints'/f'seed_{seed}'/f'epoch_{epoch}' for epoch in epochs]
        complete=True
        for target in targets:
            if not (target/'model.json').exists():complete=False;continue
            desc=read_json(target/'model.json')
            if desc['trajectory_identity']!=identity:raise ValueError('Checkpoint identity differs')
            for name in ['weights','predictions']:
                if file_hash(target/f'{name}.npz')!=desc[f'{name}_sha256']:raise ValueError('Corrupt checkpoint: '+name)
        if complete:
            print(f'trajectory seed {seed}: cached',flush=True);continue
        started=time.monotonic()
        spec=dict(kind='neural',encoder=encoder,head='linear',n=r['questions'],s=r['rollouts'],seed=seed,alpha=0.)
        def checkpoint(epoch,model,history):
            if epoch not in epochs:return
            target=output/'checkpoints'/f'seed_{seed}'/f'epoch_{epoch}'
            weights={k:v.detach().cpu().numpy().copy() for k,v in model.state_dict().items()}
            desc={**spec,'epoch':epoch,'outputs':len(costs),'network':{k:r[k] for k in ['hidden_size','dropout']},
                  'trajectory_identity':identity,'history':list(history),'extra_dlm_nfe':overhead,
                  'elapsed_seconds':time.monotonic()-started}
            prediction={part:models.predict(weights,desc,features[part],r['device']) for part in ['dev','calibration']}
            atomic_npz(target/'weights.npz',**weights);atomic_npz(target/'predictions.npz',**prediction)
            desc.update(weights_sha256=file_hash(target/'weights.npz'),predictions_sha256=file_hash(target/'predictions.npz'))
            atomic_json(target/'model.json',desc)
            print(f'trajectory seed {seed}: epoch {epoch}/{epochs[-1]}',flush=True)
        models.neural_fit(features['train'],counts,r['rollouts'],features['dev'],dev_counts,dev_trials,
                          spec,train_settings,checkpoint_callback=checkpoint)
    atomic_json(output/'study.json',{'complete':False,'phase':'analyzing','identity':identity})
    analyze(cfg,output,est,test,costs,overhead,baseline,identity)
    atomic_json(output/'study.json',{'complete':True,'phase':'complete','identity':identity})


def analyze(cfg,output,est,test,costs,overhead,baseline,identity):
    r=cfg['router'];caps=r['primary_budgets'];epochs=r['trajectory_epochs']
    ids=np.asarray([q['example_id'] for q in read_json(output/'questions.json')['dev']])
    n=len(test);rng=np.random.default_rng(r['bootstrap_seed'])
    boot=rng.multinomial(n,np.full(n,1/n),size=r['bootstrap'])/n
    metrics=[];transitions=[];gain_vectors={};delta_vectors={};records=[]
    for seed in r['seeds']:
        base=output/'checkpoints'/f'seed_{seed}'/f'epoch_{baseline}'
        with np.load(base/'predictions.npz',allow_pickle=False) as f:bp=f['dev'];bc=f['calibration']
        base_policies=[calibrate(bc,costs,b,overhead) for b in caps]
        base_q=[probabilities(p,bp,costs) for p in base_policies]
        for epoch in epochs:
            target=output/'checkpoints'/f'seed_{seed}'/f'epoch_{epoch}'
            with np.load(target/'predictions.npz',allow_pickle=False) as f:p=f['dev'];cal=f['calibration']
            utility=diagnostics(p,est,test,costs)
            policies=[calibrate(cal,costs,b,overhead) for b in caps]
            qs=[];gains=[];values=[];changes=[];front=[]
            for j,(cap,policy) in enumerate(zip(caps,policies)):
                q=probabilities(policy,p,costs);qs.append(q)
                budget=float(np.mean(q@costs))+overhead
                iq=optimize(est,costs,budget,'independent')
                bbudget=float(np.mean(base_q[j]@costs))+overhead
                biq=optimize(est,costs,bbudget,'independent')
                rv=np.sum(q*test,axis=1);gain=rv-np.sum(iq*test,axis=1)
                base_gain=np.sum((base_q[j]-biq)*test,axis=1)
                gains.append(gain);values.append(rv);changes.append(gain-base_gain)
                joint=coupling(base_q[j],q)
                bm=margins(bp,costs,base_policies[j]);cm=margins(p,costs,policy)
                switched=1-np.trace(joint,axis1=1,axis2=2)
                boundary=[]
                for ix in np.array_split(np.argsort(bm,kind='stable'),min(5,n)):
                    boundary.append({'questions':len(ix),'base_margin':float(bm[ix].mean()),
                        'current_margin':float(cm[ix].mean()),'switch_fraction':float(switched[ix].mean()),
                        'accuracy_change':float((rv-np.sum(base_q[j]*test,axis=1))[ix].mean())})
                for old in range(len(costs)):
                    for new in range(len(costs)):
                        mass=joint[:,old,new]
                        transitions.append(dict(seed=seed,epoch=epoch,budget_cap=cap,old_k=float(costs[old]),new_k=float(costs[new]),
                            expected_questions=float(mass.sum()),mean_nfe_change=float(np.mean(mass*(costs[new]-costs[old]))),
                            accuracy_change_pp=float(100*np.mean(mass*(test[:,new]-test[:,old])))))
                # Transition contributions must explain the raw accuracy/NFE change exactly.
                assert np.allclose(np.sum(joint*costs[None,None,:],axis=(1,2)),q@costs)
                row=dict(seed=seed,epoch=epoch,budget_cap=cap,actual_nfe=budget,calibration_nfe=policy['calibration_mean_nfe'],
                    accuracy=float(rv.mean()),independent_accuracy=float(np.sum(iq*test,axis=1).mean()),
                    gain_pp=float(100*gain.mean()),switch_fraction=float(switched.mean()),
                    eval_bce=utility['eval_bce'],est_bce=utility['est_bce'])
                for k,v in zip(costs,q.mean(0)):row[f'fraction_k{int(k)}']=float(v)
                metrics.append(row);front.append({**row,'boundary_quintiles':boundary})
            atomic_npz(target/'per_question.npz',ids=ids,budgets=np.asarray(caps),costs=costs,
                allocations=np.asarray(qs),accuracy=np.asarray(values),gain=np.asarray(gains),
                matched_gain_change_from_baseline=np.asarray(changes))
            record={'seed':seed,'epoch':epoch,'utility':utility,'frontier':front,'policies':policies}
            atomic_json(target/'diagnostics.json',record);records.append(record)
            gain_vectors[seed,epoch]=np.asarray(gains);delta_vectors[seed,epoch]=np.asarray(changes)
    summaries=[]
    for epoch in epochs:
        g=np.mean([gain_vectors[s,epoch] for s in r['seeds']],axis=0)
        d=np.mean([delta_vectors[s,epoch] for s in r['seeds']],axis=0)
        summary={'epoch':epoch,'mean_primary_gain_pp':float(100*g.mean()),
            'gain_ci_pp':(100*np.quantile(boot@g.mean(0),[.025,.975])).tolist(),
            'change_from_baseline_pp':float(100*d.mean()),
            'change_ci_pp':(100*np.quantile(boot@d.mean(0),[.025,.975])).tolist(),
            'seed_std_pp':float(np.std([100*gain_vectors[s,epoch].mean() for s in r['seeds']])),
            'budgets':[{'budget_cap':b,'gain_pp':float(100*v.mean()),
                'gain_ci_pp':(100*np.quantile(boot@v,[.025,.975])).tolist()} for b,v in zip(caps,g)]}
        summaries.append(summary)
    report={'identity':identity,'baseline_epoch':baseline,'summaries':summaries,'records':records,
        'notes':['Exploratory development diagnostics; no checkpoint selection or official test.',
                 'Fixed epoch weights, no best-so-far restoration; early stopping disabled.',
                 'Independent chosen using est, evaluated using eval at actual router NFE including DLM overhead.',
                 'Bootstrap resamples questions, conditional on trained seeds and calibration; no epoch selection correction.',
                 'Utility/gain errors and correlations use noisy eval estimates, not true probabilities.',
                 'Transitions use common-uniform monotone coupling of policies; expected counts, not sampled assignments.',
                 'Transition accuracy changes are raw, not matched-compute gains; see actual NFE and matched gain separately.']}
    atomic_json(output/'analysis.json',report);_csv(output/'metrics.csv',metrics);_csv(output/'transitions.csv',transitions)
    lines=['# Router fixed-epoch diagnostics','',*report['notes'],'',
        '| Epoch | Mean gain (pp) | Change from baseline (pp) | Conditional 95% CI of change |',
        '|---:|---:|---:|---|']
    lines += [f"| {s['epoch']} | {s['mean_primary_gain_pp']:.3f} | {s['change_from_baseline_pp']:+.3f} | {s['change_ci_pp']} |" for s in summaries]
    atomic_text(output/'report.md','\n'.join(lines)+'\n');plot(report,output/'plots')


def plot(report,directory):
    import os,tempfile
    os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'adaptive-text-mpl'))
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    directory.mkdir(parents=True,exist_ok=True)
    records=report['records'];epochs=sorted({x['epoch'] for x in records})
    def average(epoch,fn):return np.mean([fn(x) for x in records if x['epoch']==epoch],axis=0)
    def save(fig,name):fig.tight_layout();fig.savefig(directory/name,dpi=170);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for pool in ['est','eval']:
        axes[0,0].plot(epochs,[average(e,lambda x:x['utility'][pool+'_bce']) for e in epochs],'.-',label=pool)
    axes[0,0].set(ylabel='BCE',xlabel='Epoch');axes[0,0].legend()
    for j,b in enumerate(records[0]['frontier']):
        label=f"B={b['budget_cap']}"
        y=[average(e,lambda x:x['frontier'][j]['gain_pp']) for e in epochs]
        axes[0,1].plot(epochs,y,'.-',label=label)
        axes[1,0].plot(epochs,[average(e,lambda x:x['frontier'][j]['actual_nfe']) for e in epochs],'.-',label=label)
        axes[1,1].plot(epochs,[average(e,lambda x:x['frontier'][j]['switch_fraction']) for e in epochs],'.-',label=label)
    for ax in axes.flat:ax.axvline(report['baseline_epoch'],color='gray',linestyle='--');ax.set_xscale('log');ax.legend()
    axes[0,1].set(xlabel='Epoch',ylabel='Matched-compute gain (pp)')
    axes[1,0].set(xlabel='Epoch',ylabel='Actual total NFE')
    axes[1,1].set(xlabel='Epoch',ylabel='Switch probability vs baseline')
    save(fig,'trajectory.png')
    fig,axes=plt.subplots(1,3,figsize=(15,4))
    for j,pair in enumerate(records[0]['utility']['pairs']):
        label=f"{pair['low_k']:g} -> {pair['high_k']:g}"
        axes[0].plot(epochs,[average(e,lambda x:x['utility']['pairs'][j]['gain_mse']) for e in epochs],'.-',label=label)
        axes[1].plot(epochs,[average(e,lambda x:x['utility']['pairs'][j]['spearman'] or 0) for e in epochs],'.-',label=label)
        for epoch,style in [(report['baseline_epoch'],'--'),(epochs[-1],'-')]:
            vals=average(epoch,lambda x:[b['observed_gain'] for b in x['utility']['pairs'][j]['bins']])
            axes[2].plot(np.arange(len(vals))+1,100*vals,style,label=f'{label}, epoch {epoch}')
    axes[0].set(xlabel='Epoch',ylabel='Marginal-gain MSE (noisy eval)');axes[0].set_xscale('log')
    axes[1].set(xlabel='Epoch',ylabel='Marginal-gain Spearman (noisy eval)');axes[1].set_xscale('log')
    axes[2].set(xlabel='Predicted-gain quintile',ylabel='Observed gain (pp)')
    for ax in axes:ax.legend(fontsize=7)
    save(fig,'marginal_gains.png')
    m=len(records[0]['frontier']);fig,axes=plt.subplots(1,m,figsize=(5*m,4),squeeze=False)
    for j,ax in enumerate(axes[0]):
        fields=[k for k in records[0]['frontier'][j] if k.startswith('fraction_k')]
        for field in fields:ax.plot(epochs,[average(e,lambda x:x['frontier'][j][field]) for e in epochs],'.-',label=field)
        ax.set(xlabel='Epoch',ylabel='Allocation fraction',title=f"B={records[0]['frontier'][j]['budget_cap']}")
        ax.set_xscale('log');ax.legend()
    save(fig,'allocations.png')
    fig,axes=plt.subplots(1,m,figsize=(5*m,4),squeeze=False)
    for j,ax in enumerate(axes[0]):
        for epoch in epochs:
            vals=average(epoch,lambda x:[b['switch_fraction'] for b in x['frontier'][j]['boundary_quintiles']])
            ax.plot(np.arange(len(vals))+1,vals,'.-',label=f'Epoch {epoch}')
        ax.set(xlabel='Baseline decision-margin quintile (low = near boundary)',ylabel='Switch probability',title=f"B={records[0]['frontier'][j]['budget_cap']}")
        ax.legend(fontsize=7)
    save(fig,'decision_boundaries.png')
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    # K values follow the utility-vector ordering throughout the saved diagnostics.
    with np.load(directory.parent/'checkpoints'/f"seed_{records[0]['seed']}"/f"epoch_{epochs[0]}"/'per_question.npz') as f:
        costs=f['costs']
    for j,k in enumerate(costs):
        axes[0].plot(epochs,[average(e,lambda x:x['utility']['utility_mse_by_k'][j]) for e in epochs],'.-',label=f'K={k:g}')
    for j,pair in enumerate(records[0]['utility']['pairs']):
        axes[1].plot(epochs,[average(e,lambda x:x['utility']['pairs'][j]['gain_mse']) for e in epochs],'.-',label=f"{pair['low_k']:g}->{pair['high_k']:g}")
    for ax in axes:ax.set_xscale('log');ax.set_xlabel('Epoch');ax.legend()
    axes[0].set_ylabel('Utility MSE (noisy eval)');axes[1].set_ylabel('Marginal-gain MSE (noisy eval)')
    save(fig,'utility_and_gain_errors.png')
    # Expected switch counts at the last checkpoint versus the fixed baseline.
    with (directory.parent/'transitions.csv').open() as stream:rows=list(csv.DictReader(stream))
    fig,axes=plt.subplots(1,m,figsize=(5*m,4),squeeze=False)
    for j,ax in enumerate(axes[0]):
        cap=records[0]['frontier'][j]['budget_cap'];matrix=np.zeros((len(costs),len(costs)))
        for row in rows:
            if int(row['epoch'])==epochs[-1] and float(row['budget_cap'])==cap:
                lo=list(costs).index(float(row['old_k']));hi=list(costs).index(float(row['new_k']))
                matrix[lo,hi]+=float(row['expected_questions'])/len({x['seed'] for x in records})
        im=ax.imshow(matrix,cmap='Blues');fig.colorbar(im,ax=ax)
        for (lo,hi),v in np.ndenumerate(matrix):ax.text(hi,lo,f'{v:.1f}',ha='center',va='center')
        ax.set(xticks=np.arange(len(costs)),yticks=np.arange(len(costs)),xticklabels=[f'{k:g}' for k in costs],
               yticklabels=[f'{k:g}' for k in costs],xlabel=f'K at epoch {epochs[-1]}',ylabel=f'K at epoch {report["baseline_epoch"]}',
               title=f'B={cap}: expected questions, mean across seeds')
    save(fig,'switches.png')
