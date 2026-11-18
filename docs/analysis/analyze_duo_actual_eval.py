"""Verify actual DUO routed eval and compare with marginal-utility proxies."""
import argparse
import os
from pathlib import Path
import tempfile

import numpy as np

from adaptive_text.duo_routed_study import GRIDS
from adaptive_text.io import atomic_json,file_hash,fingerprint,read_json


def inspect(root,dataset):
    root,dataset=Path(root),Path(dataset)
    identity=read_json(root/'identity.json');state=read_json(root/'study.json')
    assert state['complete'] and state['identity']==identity['identity']==fingerprint(identity['recipe'])
    source=Path('src/adaptive_text')
    for name,digest in identity['recipe']['code'].items():assert file_hash(source/name)==digest,name
    for grid,bundle in read_json(root/'bundles.json').items():
        for key in ['weights','normalization']:assert file_hash(root/'heads'/grid/(key+'.npz'))==bundle[key+'_sha256']
    expected=read_json(dataset/'source_backend.json')
    data={};hours=0.;files=[]
    for method in ['routed','independent']:
        folder=root/method;meta=read_json(folder/'results.json');pipeline=read_json(folder/'pipeline.json')
        assert meta['complete'] and pipeline['phase']=='complete' and not pipeline['errors']
        assert pipeline['backlog_outputs']==0 and pipeline['total_outputs']==2359296
        assert file_hash(folder/'results.npz')==meta['sha256']
        hours+=pipeline['elapsed_seconds']/3600
        with np.load(folder/'results.npz',allow_pickle=False) as z:data[method]={k:z[k].copy() for k in z.files}
        for rank in range(4):
            assert read_json(folder/'generators'/f'rank{rank}'/'backend.json')==expected
            smoke=read_json(folder/'generators'/f'rank{rank}'/'smoke.json');assert smoke['complete']
            for row in smoke['measurements']:
                assert row['identical_tokens'] and row['cached_forwards']==row['K']==row['uncached_forwards']
        files += [folder/n for n in ['results.npz','results.json','pipeline.json','scoring.json']]
    a,b=data['routed'],data['independent']
    for key in ['ids','streams']:np.testing.assert_array_equal(a[key],b[key])
    assert a['reward'].shape==b['reward'].shape==(9,2048,128)
    for table in [a,b]:assert np.all((table['reward']==0)|(table['reward']==1))
    with np.load(dataset/'dev.npz',allow_pickle=False) as z:
        np.testing.assert_array_equal(z['ids'],a['ids']);legacy=z['is_legacy'].copy();u=z['eval'].mean(2)
    report=read_json(root/'analysis.json');result=dict(pipeline_hours=hours,exact_cost_match=True,
        grids={},paired_grid_gain_differences={},notes=[
            'Primary mean is B20/24/28. Each gain is matched at its own actual NFE; inter-grid differences are not exact equal-cost causal action-set comparisons.',
            'Bootstrap is paired by question, conditional on saved trajectories and independent assignment. Cost totals match in original cohorts, not separately in each bootstrap draw.',
            'Proxy at actual allocations uses old independent eval128 utilities and actual K frequencies, holding head and allocation fixed. Differences do not by themselves identify initial-noise selection effects.'])
    with np.load(root/'bootstrap_new.npz',allow_pickle=False) as z:
        np.testing.assert_array_equal(z['ids'],a['ids'][~legacy]);w=z['counts']/(~legacy).sum()
    gains={};deltas={};proxies={};costdraws={}
    for m,stream in enumerate(a['streams']):
        grid,cap=stream.rsplit('_B',1);costs=GRIDS[grid]
        for table in [a,b]:assert np.isin(table['nfe'][m],costs).all()
        for name,mask in [('legacy',legacy),('new',~legacy),('combined',np.ones(len(legacy),bool))]:
            assert a['nfe'][m,mask].sum()==b['nfe'][m,mask].sum()
            point=next(p for p in report['cohorts'][name]['points'] if p['stream']==stream)
            gain=a['reward'][m,mask].mean(1)-b['reward'][m,mask].mean(1)
            np.testing.assert_allclose(100*gain.mean(),point['gain_pp'],atol=1e-10)
            np.testing.assert_allclose(a['nfe'][m,mask].mean(),point['mean_nfe'],atol=1e-10)
        qa=np.stack([(a['nfe'][m]==k).mean(1) for k in [8,16,32,64]],1)
        qb=np.stack([(b['nfe'][m]==k).mean(1) for k in [8,16,32,64]],1)
        actual=a['reward'][m].mean(1)-b['reward'][m].mean(1)
        proxy=np.sum((qa-qb)*u,1);delta=actual-proxy
        gains.setdefault(grid,[]).append(actual[~legacy]);proxies.setdefault(grid,[]).append(proxy[~legacy])
        deltas.setdefault(grid,[]).append(delta[~legacy])
        costdraws.setdefault(grid,[]).append((a['nfe'][m].mean(1)-b['nfe'][m].mean(1))[~legacy])
    for grid in GRIDS:
        gain=np.mean(gains[grid],0);proxy=np.mean(proxies[grid],0);delta=np.mean(deltas[grid],0)
        bg=w@gain
        saved=report['cohorts']['new']['summary'][grid]
        np.testing.assert_allclose(100*np.quantile(bg,[.025,.975]),saved['ci_pp'],atol=1e-10)
        result['grids'][grid]=dict(actual_new=saved,proxy_gain_at_actual_allocations_pp=100*float(proxy.mean()),
            actual_minus_proxy_pp=100*float(delta.mean()),actual_minus_proxy_ci_pp=(100*np.quantile(w@delta,[.025,.975])).tolist(),
            actual_allocation_proxy_ci_pp=(100*np.quantile(w@proxy,[.025,.975])).tolist(),
            points=[p for p in report['cohorts']['new']['points'] if p['grid']==grid])
        points=result['grids'][grid]['points']
        x=np.asarray([p['mean_nfe'] for p in points]);target=.30
        ar=np.asarray([p['accuracy'] for p in points]);ai=np.asarray([p['independent_accuracy'] for p in points])
        if np.all(np.diff(ar)>0) and np.all(np.diff(ai)>0) and max(ar.min(),ai.min())<=target<=min(ar.max(),ai.max()):
            cr=float(np.interp(target,ar,x));ci=float(np.interp(target,ai,x))
            result['grids'][grid]['descriptive_compute_at_accuracy30']=dict(router=cr,independent=ci,savings_percent=100*(1-cr/ci),nfe_ratio=ci/cr,
                note='Linear mixtures between measured points; descriptive, no interval or latency claim.')
    for left,right in [('k8_16_32_64','k8_16_32'),('k8_16_32_64','k16_32_64')]:
        d=np.mean(gains[left],0)-np.mean(gains[right],0)
        result['paired_grid_gain_differences'][left+'-'+right]=dict(delta_pp=100*float(d.mean()),ci_pp=(100*np.quantile(w@d,[.025,.975])).tolist())
    os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'duo-actual-inspect-mpl'))
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(12,9));colors=['#2777b4','#dd7a22','#339756']
    for gi,grid in enumerate(GRIDS):
        item=result['grids'][grid];p=item['points'];x=[v['mean_nfe'] for v in p]
        label='/'.join(map(str,GRIDS[grid]))
        axes[0,0].plot(x,[100*v['accuracy'] for v in p],'.-',color=colors[gi],label=label+' router')
        axes[0,0].plot(x,[100*v['independent_accuracy'] for v in p],':',color=colors[gi],alpha=.6)
        axes[0,1].errorbar(x,[v['gain_pp'] for v in p],yerr=np.asarray([[v['gain_pp']-v['gain_ci_pp'][0],v['gain_ci_pp'][1]-v['gain_pp']] for v in p]).T,
            fmt='.-',color=colors[gi],label=label,capsize=3)
        for offset,value,ci,label2 in [(-.09,item['proxy_gain_at_actual_allocations_pp'],item['actual_allocation_proxy_ci_pp'],'Old utility proxy, actual K frequencies'),
                                      (.09,item['actual_new']['mean_gain_pp'],item['actual_new']['ci_pp'],'Actual generations')]:
            axes[1,0].errorbar(gi+offset,value,yerr=[[value-ci[0]],[ci[1]-value]],fmt='o',color='gray' if offset<0 else '#2777b4',
                               label=label2 if gi==0 else None,capsize=3)
    full=result['grids']['k8_16_32_64']['points'];bottom=np.zeros(len(full))
    for k,color in zip([8,16,32,64],['#9ecae1','#6baed6','#3182bd','#e6550d']):
        height=np.array([100*p['allocation'][str(k)] for p in full])
        axes[1,1].bar(range(3),height,bottom=bottom,color=color,label=f'K{k}');bottom+=height
    axes[0,0].set(xlabel='Measured mean NFE',ylabel='New1536 accuracy (%)',title='Dotted: actual independent reference')
    axes[0,1].set(xlabel='Measured mean NFE',ylabel='Gain over measured matched independent (pp)')
    axes[1,0].set(xticks=range(3),xticklabels=['8/16/32','8/16/32/64','16/32/64'],ylabel='Mean gain at B20/24/28 (pp)')
    axes[1,1].set(xticks=range(3),xticklabels=['B20','B24','B28'],ylabel='Selected K (%)',title='Full-grid actual allocations')
    for ax in axes.flat:ax.legend(fontsize=7)
    fig.suptitle('DUO T=0.1: actual routed S128, first forward reused, exact observed NFE matching')
    fig.tight_layout();out=root/'inspection';out.mkdir(exist_ok=True)
    fig.savefig(out/'actual_eval_comparison.png',dpi=180);plt.close(fig)
    files.extend([root/n for n in ['analysis.json','identity.json','bundles.json','bootstrap_new.npz','independent_plan.json','independent_assignments.npz']])
    result['hashes']={str(p):file_hash(p) for p in files};result['script_sha256']=file_hash(__file__)
    atomic_json(out/'actual_eval_inspection.json',result)
    print({grid:v['actual_new'] for grid,v in result['grids'].items()})
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',default='outputs/text_duo_t01_routed_eval')
    p.add_argument('--dataset',default='outputs/text_duo_t01_train4096_s128')
    args=p.parse_args();inspect(args.root,args.dataset)
