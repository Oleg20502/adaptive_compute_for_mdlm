"""IDLM-style figures for legacy-selected stochastic/greedy MDLM routers.

PYTHONPATH=src python docs/analysis/build_mdlm_stochastic_router_report.py
PYTHONPATH=src python docs/analysis/build_mdlm_stochastic_router_report.py --protocol greedy
"""
import argparse
import csv
import os
from pathlib import Path
import tempfile

import numpy as np

from adaptive_text.io import atomic_json,atomic_text,file_hash,read_json
from adaptive_text.router.policy import probabilities
from adaptive_text.deterministic_allocation import independent_stats,oracle_stats
from adaptive_text.allocation import optimize,minimum_compute
from build_text_oracle_router_report import inverse

os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'adaptive-text-report-mpl'))
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt

COLORS={'independent':'#555555','oracle':'#2378b5','router':'#d97816'}
LABELS={'independent':'Independent','oracle':'Oracle (est=64)','router':'Router (MLP32, BCE, epoch 20)'}


def ordered_indices(x):
    order=np.argsort(x,kind='stable')
    return order[np.r_[True,np.diff(x[order])>1e-6]]


def baseline(estimate,truth,costs,caps):
    _,_,mixture=independent_stats(np.broadcast_to(estimate,(len(truth),len(costs))),costs,caps)
    return np.sum(mixture*truth[:,None,:],axis=2)


def build(root,cohort,protocol='stochastic',grid='k128'):
    report=read_json(root/'analysis.json');export=read_json(root/'selected_routers.json')
    settings=read_json(root/'config.resolved.json')
    greedy=protocol=='greedy'
    source=Path(settings['mdlm_router']['source_root'])/'oracle' if greedy else Path(settings['dataset_root'])
    source_file=source/('utility_table.npz' if greedy else 'dev.npz')
    digest=read_json(source/'utility_table.json')['sha256'] if greedy else read_json(source/'study.json')['artifacts']['dev.npz']
    if file_hash(source_file)!=digest:
        raise ValueError('Dev source snapshot corrupt')
    with np.load(source_file,allow_pickle=False) as z:
        ids=z['ids'];legacy=z['is_legacy'];costs=z['costs']
        y=z['rewards'].astype(float) if greedy else z['eval'].mean(2)
        est=y if greedy else z['est'].mean(2)
    if greedy:
        uid=report['aliases'][grid]['selected'];choice=report['selection']['choices'][grid]['selected']
        report['aliases']={'selected':uid};report['selection']={'selected':choice}
        export={'routers':{uid:export['grids'][grid]}}
        columns=np.flatnonzero(costs<=int(grid[1:]))
    else:columns=np.arange(len(costs))
    route_costs=costs[columns]
    labels=dict(LABELS)
    if greedy:labels.update(oracle='Oracle (perfect-information ceiling)',router=f'Router (linear MSE, epoch {choice["epoch"]})')
    mask={'new':~legacy,'combined':np.ones(len(ids),bool)}[cohort]
    truth=y[mask];estimate=est[mask];n=int(mask.sum());ind_est=est[legacy].mean(0)
    with np.load(root/f'bootstrap_{cohort}.npz',allow_pickle=False) as z:
        np.testing.assert_array_equal(z['ids'],ids[mask]);weights=z['counts']/n
    uid=report['aliases']['selected'];choice=report['selection']['selected']
    if not greedy and (choice['variant']['head']!='mlp' or choice['variant']['hidden_size']!=32 or choice['epoch']!=20):
        raise ValueError('Expected frozen legacy-selected MLP32 epoch20 winner; review labels for another study')
    with np.load(root/'selected_predictions.npz',allow_pickle=False) as z:
        np.testing.assert_array_equal(z['ids'],ids)
        predictions={k:z[k] for k in z.files if k!='ids'}
    bt=weights@truth
    caps=np.arange(32,129,dtype=float)
    _,_,mix=independent_stats(ind_est,costs,caps)
    ind_q=mix[0];ind_y=ind_q@truth.T;ind_c=np.broadcast_to(ind_q@costs,(n,len(caps))).T.copy()
    oq=np.stack([optimize(estimate[:,columns],route_costs,float(cap),'oracle') for cap in caps])
    oy=np.sum(oq*truth[None,:,columns],2);oc=oq@route_costs
    if greedy:
        # The empirical binary ceiling is refitted within every question draw.
        patterns,pattern_ids=np.unique(truth[:,columns],axis=0,return_inverse=True)
        frequencies=weights@np.eye(len(patterns))[pattern_ids]
        oracle_boot_a,oracle_boot_c,_=oracle_stats(patterns,frequencies,route_costs,caps)
    member_y=[];member_c=[];member_q=[]
    for member in export['routers'][uid]['members']:
        pred=predictions[f'{uid}_seed{member["seed"]}'][mask]
        q=np.asarray([probabilities(p,pred,route_costs) for p in member['policies']])
        member_q.append(q);member_y.append(np.sum(q*truth[None,:,columns],2));member_c.append(q@route_costs+1)
    ry=np.mean(member_y,0);rc=np.mean(member_c,0)
    methods={'independent':dict(y=ind_y,c=ind_c),'oracle':dict(y=oy,c=oc),'router':dict(y=ry,c=rc)}
    curves={}
    for name,method in methods.items():
        method['mean_c']=method['c'].mean(1);method['mean_a']=method['y'].mean(1)
        boot_a=weights@method['y'].T
        if greedy and name=='oracle':boot_a=oracle_boot_a
        if name=='router':
            # Match each deployed seed-router separately, then average metrics.
            # This reproduces the main study even near the independent K64 kink.
            bb=[];point_base=[]
            for yy,cc in zip(member_y,member_c):
                bc=weights@cc.T
                bb.append(baseline(ind_est,bt,costs,bc))
                point_base.append(baseline(ind_est,truth.mean(0)[None],costs,cc.mean(1))[0])
            boot_base=np.mean(bb,0);base=np.mean(point_base,0)
        else:
            bc=weights@method['c'].T
            if greedy and name=='oracle':bc=oracle_boot_c
            boot_base=baseline(ind_est,bt,costs,bc)
            base=baseline(ind_est,truth.mean(0)[None],costs,method['mean_c'])[0]
        gain=boot_a-boot_base
        relative=100*np.divide(gain,boot_base,out=np.full_like(gain,np.nan),where=boot_base>0)
        rows=[]
        for j in ordered_indices(method['mean_c']):
            accuracy=method['mean_a'][j];denominator=base[j]
            relative_point=100*(accuracy/denominator-1) if denominator>0 else None
            rows.append(dict(mean_nfe=float(method['mean_c'][j]),accuracy_pct=float(100*accuracy),
                accuracy_ci_pct=(100*np.quantile(boot_a[:,j],[.025,.975])).tolist(),
                independent_accuracy_pct=float(100*denominator),gain_pp=float(100*(accuracy-denominator)),
                gain_ci_pp=(100*np.quantile(gain[:,j],[.025,.975])).tolist(),
                relative_accuracy_gain_pct=None if relative_point is None else float(relative_point),
                relative_gain_ci_pct=np.nanquantile(relative[:,j],[.025,.975]).tolist()))
        curves[name]=rows
    # Frozen fixed-K fallbacks enter all inverse families, as in the IDLM report.
    # They bypass the feature computation; this is explicitly not a router-only inverse.
    upper=min(max(float(m['mean_a'].max()),float(truth.mean(0).max())) for m in methods.values())
    targets=np.linspace(float(truth.mean(0).min()),upper,201)
    inverses={}
    for name,m in methods.items():
        c=np.r_[m['mean_c'],costs];a=np.r_[m['mean_a'],truth.mean(0)]
        inv=inverse(c,a,targets)
        if not np.isfinite(inv).all():raise ValueError('Inverse has unattainable target')
        for i in np.linspace(0,len(targets)-1,5,dtype=int):
            points=[dict(mean_nfe=float(cc),accuracy=float(aa)) for cc,aa in zip(c,a)]
            np.testing.assert_allclose(inv[i],minimum_compute(points,float(targets[i])),atol=1e-7)
        inverses[name]=inv
    savings={name:dict(savings_pct=(100*(1-c/inverses['independent'])).tolist(),
                      nfe_ratio=(inverses['independent']/c).tolist())
             for name,c in inverses.items() if name!='independent'}
    tag=f'best_router_{grid}_{cohort}' if greedy else f'best_router_{cohort}'
    out=root/'plots'/tag;out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.size':11,'axes.grid':True,'grid.alpha':.2})
    title=f'MDLM greedy confidence, K≤{grid[1:]} — {cohort}{n}' if greedy else f'MDLM stochastic confidence, T=1 — {cohort}{n}'
    def save(fig,name):
        fig.tight_layout()
        for ext in ['png','pdf']:fig.savefig(out/f'{name}.{ext}',dpi=180)
        plt.close(fig)
    for field,interval,label,name in [
        ('accuracy_pct','accuracy_ci_pct','Accuracy (%)','accuracy_vs_mean_nfe'),
        ('gain_pp','gain_ci_pp','Accuracy gain over independent (pp)','accuracy_gain_pp'),
        ('relative_accuracy_gain_pct','relative_gain_ci_pct','Relative accuracy gain over independent (%)','accuracy_gain_percent')]:
        fig,ax=plt.subplots(figsize=(8,4.7))
        for method,rows in curves.items():
            x=np.array([r['mean_nfe'] for r in rows]);v=np.array([r[field] for r in rows]);ci=np.array([r[interval] for r in rows])
            ax.plot(x,v,color=COLORS[method],label=labels[method])
            if field!='accuracy_pct':ax.fill_between(x,ci[:,0],ci[:,1],color=COLORS[method],alpha=.13)
        if field=='accuracy_pct':
            visible=costs<=caps.max()
            ax.scatter(costs[visible],100*truth.mean(0)[visible],marker='s',s=25,color='black',label='Fixed K',zorder=4)
        else:ax.axhline(0,color=COLORS['independent'],lw=.7)
        ax.set(xlabel='Actual mean NFE (router includes +1 feature NFE)',ylabel=label,title=title)
        ax.legend(fontsize=9);save(fig,name)
    fig,ax=plt.subplots(figsize=(8,4.7))
    for name,curve in inverses.items():ax.plot(100*targets,curve,color=COLORS[name],label=labels[name])
    ax.set(xlabel='Target accuracy (%)',ylabel='Minimum mean NFE (convex envelope)',title=title)
    ax.legend(fontsize=9);save(fig,'compute_for_accuracy')
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    for name,values in savings.items():
        axes[0].plot(100*targets,values['savings_pct'],color=COLORS[name],label=labels[name])
        axes[1].plot(100*targets,values['nfe_ratio'],color=COLORS[name],label=labels[name])
    axes[0].axhline(0,color=COLORS['independent'],ls='--',label='Independent')
    axes[1].axhline(1,color=COLORS['independent'],ls='--',label='Independent')
    axes[0].set_ylabel('Compute savings vs independent (%)');axes[1].set_ylabel('NFE ratio: independent / method')
    for ax in axes:ax.set_xlabel('Target accuracy (%)');ax.legend(fontsize=8)
    fig.suptitle(title);save(fig,'compute_gain')
    # Separate left panel of the original combined allocation/diagnostics figure.
    if cohort=='combined':
        saved=report['cohorts']['combined']['models'][uid]['frontier']
        fractions=np.array([p['fractions'] for p in saved])
        reconstructed=np.mean(member_q,0).mean(1)
        np.testing.assert_allclose(fractions,reconstructed,atol=1e-12)
        fig,ax=plt.subplots(figsize=(8,4.7))
        ax.stackplot([p['mean_nfe'] for p in saved],fractions.T,labels=[f'K{int(k)}' for k in route_costs])
        ax.set(xlabel='Actual mean NFE (includes +1 feature NFE)',ylabel='Fraction of questions',
               ylim=(0,1),title=f'Selected MDLM greedy {grid} router — combined2048' if greedy else 'Selected MDLM T=1 router — combined2048')
        ax.legend(loc='upper left');save(fig,'combined_allocations')
    result=dict(cohort=cohort,questions=n,choice=choice,bootstrap=len(weights),
        sources={str(p):file_hash(p) for p in [source_file,root/'analysis.json',root/'selection.json',
                    root/'selected_routers.json',root/'selected_predictions.npz',root/f'bootstrap_{cohort}.npz']},
        curves=curves,targets_accuracy=targets.tolist(),inverse={k:v.tolist() for k,v in inverses.items()},compute_gain=savings,
        notes=['Model frozen by legacy selection; three separately deployed seeds averaged, not prediction ensemble.',
               'Oracle: retrospective binary perfect-information ceiling; independent estimated on legacy512. Common four-action independent for both router grids.' if greedy else 'Oracle est64/eval128; independent estimated on legacy est64.',
               'Gain intervals: paired question bootstrap conditional on trained heads/selection/calibration, independent rematched at bootstrap actual NFE.',
               'Inverse: descriptive convex envelope with shared fixed-K fallbacks bypassing router/feature NFE; point estimates only.',
               'NFE ratio is not measured latency speedup.'])
    if greedy:result['notes'].append('Oracle is refitted in every paired question bootstrap using binary joint-pattern frequencies. Router and calibration remain frozen.')
    atomic_json(out/'results.json',result)
    for name,rows in curves.items():
        with (out/f'{name}_frontier.csv').open('w') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    with (out/'inverse.csv').open('w') as stream:
        writer=csv.writer(stream);writer.writerow(['accuracy',*inverses,'oracle_savings_pct','router_savings_pct','oracle_nfe_ratio','router_nfe_ratio'])
        for i,t in enumerate(targets):writer.writerow([t,*[v[i] for v in inverses.values()],
            savings['oracle']['savings_pct'][i],savings['router']['savings_pct'][i],savings['oracle']['nfe_ratio'][i],savings['router']['nfe_ratio'][i]])
    atomic_text(out/'README.md',f'# {title}\n\n'+'\n\n'.join(result['notes'])+'\n\nGenerated by docs/analysis/build_mdlm_stochastic_router_report.py.\n')
    # Cross-check the reconstructed router curve against the stored main report.
    for j,row in enumerate(report['cohorts'][cohort]['models'][uid]['frontier']):
        np.testing.assert_allclose([methods['router']['mean_c'][j],methods['router']['mean_a'][j]],
                                   [row['mean_nfe'],row['accuracy']],atol=1e-12)
    print('Saved',out,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root')
    p.add_argument('--protocol',choices=['stochastic','greedy'],default='stochastic')
    p.add_argument('--grid',choices=['k128','k256','all'],default='all')
    p.add_argument('--cohort',choices=['new','combined','all'],default='all')
    args=p.parse_args()
    root=Path(args.root or ('outputs/text_mdlm_router_early' if args.protocol=='greedy' else 'outputs/text_mdlm_stochastic_router'))
    grids=['k128','k256'] if args.protocol=='greedy' and args.grid=='all' else [args.grid if args.grid!='all' else 'k128']
    for grid in grids:
        for cohort in ['new','combined'] if args.cohort=='all' else [args.cohort]:build(root,cohort,args.protocol,grid)


if __name__=='__main__':main()
