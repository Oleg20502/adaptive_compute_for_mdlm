"""Inspect saved DUO three-grid heads; no inference or feature extraction."""
import argparse
from pathlib import Path
import os
import tempfile

import numpy as np

from adaptive_text.io import atomic_json, file_hash, fingerprint, read_json
from adaptive_text.router.policy import calibrate, probabilities
from adaptive_text.deterministic_allocation import independent_stats
from adaptive_text.stochastic_router_heads import checked, folder


GRIDS=['k8_16_32','k8_16_32_64','k16_32_64']


def inspect(root,dataset):
    root,dataset=Path(root),Path(dataset)
    state=read_json(root/'study.json');identity=read_json(root/'identity.json')
    assert state['complete'] and fingerprint(identity['recipe'])==identity['identity']==state['identity']
    assert read_json(root/'features_ready.json')['identity']==state['identity']
    for name,digest in identity['recipe']['source_hashes'].items():assert file_hash(dataset/name)==digest
    expected=read_json(dataset/'source_backend.json')
    for p in root.glob('feature_workers/rank*/backend.json'):assert read_json(p)==expected
    with np.load(dataset/'dev.npz',allow_pickle=False) as z:
        dev={k:z[k].copy() for k in z.files}
    reports={};results={};boots={};files=[]
    os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'duo-router-inspect-mpl'))
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(12,9))
    colors=['#2777b4','#dd7a22','#339756']
    for gi,g in enumerate(GRIDS):
        target=root/g;r=read_json(target/'analysis.json');reports[g]=r;selection=read_json(target/'selection.json')
        assert r['choices']==selection['choices']
        caps=r['primary_budgets'];costs=np.asarray(r['K']);cols=[list(dev['costs']).index(k) for k in costs]
        with np.load(target/'bootstrap_new.npz') as z:
            np.testing.assert_array_equal(z['ids'],dev['ids'][~dev['is_legacy']])
            counts=z['counts'].copy()
        if gi==0:common_counts=counts
        else:np.testing.assert_array_equal(counts,common_counts)
        metadata=list(target.glob('heads/*/seed_*/epoch_*/model.json'))
        for p in metadata:assert read_json(p)['identity']==state['identity']
        results[g]=dict(checkpoints=len(metadata),selected=selection['choices']['selected'],families={},legacy_seed_gains={})
        boots[g]={}
        files += [target/n for n in ['analysis.json','selection.json','bootstrap_gains.npz','bootstrap_new.npz']]
        with np.load(target/'bootstrap_gains.npz',allow_pickle=False) as z:
            for alias,c in r['choices'].items():
                key=c['group']+f"_e{c['epoch']}";summary=r['cohorts']['new']['routers'][key]
                boots[g][alias]=100*np.mean([z[f'new_{key}_B{b}'] for b in caps],axis=0)
                results[g]['families'][alias]=dict(primary_gain_pp=summary['primary_gain_pp'],ci_pp=summary['primary_gain_ci_pp'])
                seedrows=[]
                for seed in c['seeds']:
                    p=folder(target,c['group'],seed,c['epoch']);checked(p,state['identity'])
                    files.extend([p/'model.json',p/'weights.npz',p/'predictions.npz'])
                    with np.load(p/'predictions.npz') as pred:
                        legacy=pred['legacy'].copy();cal=pred['calibration'].copy()
                    est=dev['est'][dev['is_legacy']][:,cols].mean(2)
                    truth=dev['eval'][dev['is_legacy']][:,cols].mean(2)
                    gains=[]
                    for b in caps:
                        q=probabilities(calibrate(cal,costs,b,0),legacy,costs).reshape(len(est),4,len(costs)).mean(1)
                        actual=float((q@costs).mean())
                        _,_,mix=independent_stats(est.mean(0),costs,np.array([actual]))
                        gains.append(float(np.mean(np.sum(q*truth,1)-truth@mix[0,0])))
                    seedrows.append(dict(seed=seed,legacy_eval_primary_gain_pp=100*float(np.mean(gains))))
                results[g]['legacy_seed_gains'][alias]=seedrows
        results[g]['paired_family_differences']={}
        for a,b in [('ridge','mlp'),('ridge','linear'),('mlp','linear')]:
            delta=boots[g][a]-boots[g][b]
            point=results[g]['families'][a]['primary_gain_pp']-results[g]['families'][b]['primary_gain_pp']
            results[g]['paired_family_differences'][a+'-'+b]=dict(delta_pp=point,ci_pp=np.quantile(delta,[.025,.975]).tolist())
        c=r['choices']['selected'];key=c['group']+f"_e{c['epoch']}"
        points=r['cohorts']['new']['routers'][key]['frontier'];results[g]['selected_frontier']=points
        axes[0,0].plot([p['mean_nfe'] for p in points],[100*p['accuracy'] for p in points],color=colors[gi],label='/'.join(map(str,map(int,costs))))
        axes[0,1].plot([p['mean_nfe'] for p in points],[p['gain_pp'] for p in points],color=colors[gi],label='/'.join(map(str,map(int,costs))))
        for ai,alias in enumerate(['linear','mlp','ridge']):
            summary=results[g]['families'][alias];v=summary['primary_gain_pp'];lo,hi=summary['ci_pp']
            axes[1,0].errorbar(gi+(ai-1)*.18,v,yerr=[[v-lo],[hi-v]],fmt='o',capsize=3,
                color=['#2777b4','#dd7a22','#339756'][ai],label=alias if gi==0 else None)
    r=reports['k8_16_32_64'];fixed=r['cohorts']['new']['fixed']
    axes[0,0].plot([p['K'] for p in fixed],[100*p['accuracy'] for p in fixed],'--',color='gray',label='Independent (all grids here)')
    p=r['cohorts']['new']['oracle']
    axes[0,0].plot([x['mean_nfe'] for x in p],[100*x['accuracy'] for x in p],':',color='black',label='Full-grid finite-est oracle')
    # Learning curves use legacy outcomes only, with the declared seeds averaged.
    c=r['choices']['mlp'];epochs=identity['recipe']['settings']['checkpoints']
    learning=[]
    for e in epochs:
        rows=[read_json(folder(root/'k8_16_32_64',c['group'],seed,e)/'model.json') for seed in c['seeds']]
        learning.append(dict(epoch=e,**{split:float(np.mean([m['diagnostics'][split]['pair_mse'] for m in rows])) for split in ['train','legacy']}))
    for split in ['train','legacy']:axes[1,1].plot(epochs,[p[split] for p in learning],'.-',label=split)
    axes[1,1].axvline(c['epoch'],color='gray',ls=':',label='Selected epoch')
    axes[1,1].set(xlabel='Epoch',ylabel='Pairwise utility-difference MSE',xscale='log')
    axes[0,0].set(xlabel='Actual mean NFE',ylabel='New1536 accuracy (%)')
    axes[0,1].set(xlabel='Actual mean NFE',ylabel='Matched independent gain (pp)');axes[0,1].axhline(0,color='gray',lw=.5)
    axes[1,0].set(xticks=range(3),xticklabels=['8/16/32','8/16/32/64','16/32/64'],ylabel='New1536 mean gain at B20/24/28 (pp)')
    for ax in axes.flat:ax.legend(fontsize=8)
    fig.suptitle('DUO T=0.1 router sweep: preliminary utility-table proxy, not routed generations')
    fig.tight_layout();out=root/'inspection';out.mkdir(exist_ok=True)
    fig.savefig(out/'router_sweep_comparison.png',dpi=180);plt.close(fig)
    result=dict(grids=results,full_grid_mlp_learning=learning,
        note='Conditional paired question bootstrap; family comparisons exploratory, unadjusted for multiple comparisons. Each policy is matched to its own actual NFE; common caps are not exact equal-cost grid comparisons.',
        hashes={str(p):file_hash(p) for p in sorted(set(files))},script_sha256=file_hash(__file__))
    atomic_json(out/'sweep_inspection.json',result)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',default='outputs/text_duo_t01_router')
    parser.add_argument('--dataset',default='outputs/text_duo_t01_train4096_s128')
    args=parser.parse_args();inspect(args.root,args.dataset)
