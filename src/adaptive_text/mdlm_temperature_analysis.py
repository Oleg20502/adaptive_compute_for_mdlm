"""Compare a legacy-only temperature pilot with existing greedy/T1 controls.

This module never loads a model or generates text. The shell launcher runs the
two independent resumable collections, then calls this saved-table analysis.
"""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .allocation import evaluate
from .config import load
from .deterministic_allocation import independent_stats
from .io import atomic_json,atomic_text,file_hash,read_json
from .mdlm_data import immutable_json
from .mdlm_stochastic_analysis import compare
from .router.data import atomic_npz
from .stochastic_mdlm_study import preparation

TEMPERATURES=(.3,.5)
RECIPE=('sampler','budgets','batch_size','length','precision','separator','p_nucleus',
        'use_float64','confidence_chunk_size')


def table(root):
    root=Path(root);folder=root/'oracle'
    if not read_json(root/'study.json')['complete']:raise ValueError('Incomplete study: '+str(root))
    meta=read_json(folder/'utility_table.json')
    if file_hash(folder/'utility_table.npz')!=meta['sha256']:raise ValueError('Corrupt utility table: '+str(root))
    with np.load(folder/'utility_table.npz',allow_pickle=False) as z:arrays={k:z[k] for k in z.files}
    return arrays,read_json(folder/'config.resolved.json'),read_json(folder/'backend.json')


def inputs(cfg,greedy_root,control_root):
    greedy_root=Path(greedy_root).resolve();control_root=Path(control_root).resolve()
    with TemporaryDirectory(prefix='mdlm-temperature-metadata-') as temporary:
        active,_,snapshot=preparation(cfg,greedy_root,Path(temporary))
    n=cfg['stochastic_mdlm']['questions'];s=cfg['sampling']['est']
    if s!=cfg['sampling']['eval'] or n>len(snapshot['cohorts']['legacy']):
        raise ValueError('Temperature selection must use balanced pools and only protected legacy questions')
    ids=np.asarray(snapshot['cohorts']['legacy'][:n])
    g,gcfg,gb=table(greedy_root);control,ccfg,cb=table(control_root)
    if read_json(control_root/'frozen_data.json')!=snapshot:raise ValueError('Control question snapshot differs')
    if ccfg['generation']['temperature']!=1 or ccfg['generation']['sampler']!='confidence_categorical':
        raise ValueError('Expected existing stochastic T1 control')
    for key in RECIPE:
        if ccfg['generation'].get(key)!=active['generation'].get(key):raise ValueError('Control recipe differs: '+key)
    for backend in [gb,cb]:
        if active['backend']['kind']!='mock':
            expected=read_json(active['backend']['checkpoint_manifest'])
            if backend['checkpoint_sha256']!=expected['sha256'] or backend['tokenizer_sha256']!=expected['tokenizer_content_hash']:
                raise ValueError('Control checkpoint/tokenizer differs')
        for key in ['checkpoint_sha256','tokenizer_sha256','upstream','torch','attention_adapter']:
            if backend.get(key)!=gb.get(key):raise ValueError('Control backend differs: '+key)
    np.testing.assert_array_equal(g['ids'][:n],ids);np.testing.assert_array_equal(control['ids'][:n],ids)
    np.testing.assert_array_equal(control['costs'],active['generation']['budgets'])
    if min(control['est'].shape[2],control['eval'].shape[2])<s:raise ValueError('Not enough T1 control rollouts')
    columns=[list(g['costs']).index(k) for k in active['generation']['budgets']]
    greedy=g['rewards'][:n,columns]
    methods={'greedy':{'est':greedy,'eval':greedy,'temperature':0.,'kind':'deterministic'},
             'T1':{'est':control['est'][:n,:,:s].mean(2),'eval':control['eval'][:n,:,:s].mean(2),
                   'temperature':1.,'kind':'stochastic'}}
    files=[greedy_root/'oracle/utility_table.npz',greedy_root/'oracle/utility_table.json',
           control_root/'oracle/utility_table.npz',control_root/'oracle/utility_table.json',
           control_root/'oracle/backend.json',control_root/'oracle/config.resolved.json']
    desc={'ids':ids.tolist(),'questions':n,'est':s,'eval':s,'temperatures':list(TEMPERATURES),
          'generation':active['generation'],'analysis_config':cfg['allocation'],
          'backend_identity':{k:gb[k] for k in ['checkpoint_sha256','tokenizer_sha256','upstream','torch','attention_adapter'] if k in gb},
          'greedy_root':str(greedy_root),'control_root':str(control_root),
          'source_hashes':{str(f):file_hash(f) for f in files},
          'note':'T1 uses the first S est/eval rollouts on the identical legacy questions; no regeneration.'}
    return ids,np.asarray(active['generation']['budgets'],float),methods,desc


def analyze(cfg,output,greedy_root,control_root,check_only=False):
    output=Path(output).resolve()
    for root in [Path(greedy_root).resolve(),Path(control_root).resolve()]:
        if output==root or output in root.parents or root in output.parents:
            raise ValueError('Keep scan output separate from existing source/control studies')
    output.mkdir(parents=True,exist_ok=True)
    ids,costs,methods,desc=inputs(cfg,greedy_root,control_root)
    immutable_json(output/'controls.json',desc)
    if check_only:
        print(f"Temperature controls ready: legacy{len(ids)}, est/eval={desc['est']}; T1/greedy reused",flush=True)
        return desc
    sources={}
    for temperature in TEMPERATURES:
        label=f'T{temperature:g}';folder=output/label
        a,acfg,backend=table(folder)
        np.testing.assert_array_equal(a['ids'],ids);np.testing.assert_array_equal(a['costs'],costs)
        for key in RECIPE:
            if acfg['generation'].get(key)!=desc['generation'].get(key):raise ValueError('Temperature recipe differs: '+key)
        if acfg['generation']['temperature']!=temperature:raise ValueError('Wrong proposal temperature in '+label)
        for key,value in desc['backend_identity'].items():
            if backend.get(key)!=value:raise ValueError('Temperature backend differs: '+key)
        if a['est'].shape!=(len(ids),len(costs),desc['est']) or a['eval'].shape!=(len(ids),len(costs),desc['eval']):
            raise ValueError('Temperature rollout counts differ')
        methods[label]={'est':a['est'].mean(2),'eval':a['eval'].mean(2),'temperature':temperature,'kind':'stochastic'}
        sources[label]=file_hash(folder/'oracle/utility_table.npz')
    # Collapse duplicate costs by selecting a global method for each K on est.
    labels=list(methods);means=np.asarray([methods[label]['est'].mean(0) for label in labels])
    selected=means.argmax(0)
    be=np.stack([methods[labels[i]]['est'][:,j] for j,i in enumerate(selected)],axis=1)
    bt=np.stack([methods[labels[i]]['eval'][:,j] for j,i in enumerate(selected)],axis=1)
    path=output/'bootstrap_counts.npz';repeats=cfg['allocation']['bootstrap'];n=len(ids)
    if path.exists():
        with np.load(path,allow_pickle=False) as z:np.testing.assert_array_equal(z['ids'],ids);counts=z['counts']
        if counts.shape!=(repeats,n) or not np.all(counts.sum(1)==n):raise ValueError('Bootstrap counts differ')
    else:
        counts=np.random.default_rng(cfg['allocation']['seed']).multinomial(n,np.full(n,1/n),size=repeats)
        atomic_npz(path,ids=ids,counts=counts.astype(np.uint16))
    weights=counts/n;caps=[b for b in cfg['allocation']['budgets'] if costs.min()<=b<=costs.max()]
    report={'questions':n,'cohort':'legacy-only','K':costs.tolist(),'est':desc['est'],'eval':desc['eval'],
        'sources':sources,'analysis_sha256':file_hash(__file__),'controls_sha256':file_hash(output/'controls.json'),
        'common_independent_actions':{str(int(k)):labels[i] for k,i in zip(costs,selected)},'methods':{},
        'notes':['No router trained. Temperature selection uses only protected legacy questions.',
            'T1 and greedy controls reused; T1 uses the same number of est/eval rollouts as the pilot.',
            'Common independent may select different samplers at different K, globally by est mean utility.',
            'Bootstrap paired by question, conditional on est-selected policies; independent rematched to bootstrap actual cost.',
            'Oracle is finite-est with independent eval; greedy retrospective binary oracle is not compared.',
            'These pilot results select a next experiment, not confirm performance on official test.']}
    _,bc,bm=independent_stats(be.mean(0),costs,np.asarray(caps))
    report['common_independent']=[{'mean_nfe':float(bc[0,j]),'accuracy':float(bt.mean(0)@bm[0,j]),'budget_cap':cap} for j,cap in enumerate(caps)]
    arrays={}
    for label,method in methods.items():
        e,t=method['est'],method['eval']
        fixed=[{'K':int(k),'mean_nfe':float(k),'accuracy':float(t[:,j].mean()),
                'accuracy_ci':np.quantile(weights@t[:,j],[.025,.975]).tolist()} for j,k in enumerate(costs)]
        arrays[label+'_est']=e;arrays[label+'_eval']=t
        info={'temperature':method['temperature'],'kind':method['kind'],'fixed':fixed}
        if label=='greedy':
            _,gc,gm=independent_stats(e.mean(0),costs,np.asarray(caps))
            info['independent']=[{'mean_nfe':float(gc[0,j]),'accuracy':float(t.mean(0)@gm[0,j])} for j in range(len(caps))]
        else:
            frontier=[];common_draws=[];own_draws=[]
            for cap in caps:
                common,q,_,draw=compare(e,t,costs,cap,weights,(be,bt,costs))
                own,_,_,odraw=compare(e,t,costs,cap,weights)
                common['own_independent_gain_pp']=100*own['accuracy_gain']
                common['own_independent_gain_ci_pp']=(100*np.asarray(own['gain_ci'])).tolist()
                frontier.append(common)
                if cap in [48,64,80]:common_draws.append(draw);own_draws.append(odraw)
            primary=[p for p in frontier if p['budget_cap'] in [48,64,80]]
            info.update(frontier=frontier,mean_common_gain_pp=100*float(np.mean([p['accuracy_gain'] for p in primary])),
                common_gain_ci_pp=(100*np.quantile(np.mean(common_draws,0),[.025,.975])).tolist(),
                mean_own_gain_pp=float(np.mean([p['own_independent_gain_pp'] for p in primary])),
                own_gain_ci_pp=(100*np.quantile(np.mean(own_draws,0),[.025,.975])).tolist())
        report['methods'][label]=info
    atomic_npz(output/'mean_utilities.npz',ids=ids,costs=costs,**arrays)
    atomic_json(output/'comparison.json',report);render(report,output)
    print('Temperature comparison complete: '+str(output/'report.md'),flush=True)
    return report


def render(report,output):
    import os,tempfile
    os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'adaptive-text-mpl'))
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    output=Path(output);folder=output/'plots';folder.mkdir(exist_ok=True)
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    for label,method in report['methods'].items():
        axes[0].plot(report['K'],[100*p['accuracy'] for p in method['fixed']],'.-',label=label)
        points=method['independent'] if label=='greedy' else method['frontier']
        axes[1].plot([p['mean_nfe'] for p in points],[100*p['accuracy'] for p in points],label='Greedy independent' if label=='greedy' else label+' finite-est oracle')
    points=report['common_independent'];axes[1].plot([p['mean_nfe'] for p in points],[100*p['accuracy'] for p in points],'--',color='black',label='Common independent')
    axes[0].set(xlabel='Fixed K',ylabel='Eval accuracy (%)',title='Fixed-budget quality')
    axes[1].set(xlabel='Actual mean NFE',ylabel='Eval accuracy (%)',title='Oracle vs stronger nonadaptive controls')
    for ax in axes:ax.legend(fontsize=8);ax.grid(alpha=.15)
    fig.tight_layout();fig.savefig(folder/'comparison.png',dpi=170);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4.5))
    for label,method in report['methods'].items():
        if label=='greedy':continue
        p=method['frontier'];x=[v['mean_nfe'] for v in p]
        ax.plot(x,[100*v['accuracy_gain'] for v in p],label=label)
        ax.fill_between(x,[100*v['gain_ci'][0] for v in p],[100*v['gain_ci'][1] for v in p],alpha=.15)
    ax.axhline(0,color='gray',lw=.7);ax.set(xlabel='Actual mean NFE',ylabel='Gain vs common independent (pp)');ax.legend()
    fig.tight_layout();fig.savefig(folder/'common_gain.png',dpi=170);plt.close(fig)
    lines=['# MDLM temperature pilot','',*report['notes'],'',f"Legacy questions: {report['questions']}; est/eval: {report['est']}/{report['eval']}.",
        f"Common independent actions: {report['common_independent_actions']}",'',
        '| Temperature | Mean gain vs own independent pp | Mean gain vs common independent pp | Common gain 95% CI pp |',
        '|---|---:|---:|---|']
    for label,m in report['methods'].items():
        if label!='greedy':lines.append(f"| {label} | {m['mean_own_gain_pp']:.3f} | {m['mean_common_gain_pp']:.3f} | {m['common_gain_ci_pp']} |")
    lines+=['','| Method | K32 accuracy | K64 accuracy | K128 accuracy |','|---|---:|---:|---:|']
    for label,m in report['methods'].items():lines.append('| '+label+' | '+' | '.join(f"{100*p['accuracy']:.2f}%" for p in m['fixed'])+' |')
    atomic_text(output/'report.md','\n'.join(lines)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='configs/text_mdlm_temperature.yaml')
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--source-root',type=Path)
    parser.add_argument('--control-root',type=Path,default=Path('outputs/text_mdlm_stochastic_oracle_k128'))
    parser.add_argument('--check-only',action='store_true')
    args=parser.parse_args();cfg=load(args.config)
    analyze(cfg,args.output,args.source_root or cfg['stochastic_mdlm']['source_root'],args.control_root,args.check_only)


if __name__=='__main__':main()
