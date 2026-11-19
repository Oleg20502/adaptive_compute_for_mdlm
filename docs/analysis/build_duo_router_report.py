"""IDLM/MDLM-style figure series for actual DUO routed S128 measurements.

PYTHONPATH=src python docs/analysis/build_duo_router_report.py
"""
import argparse
import csv
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np

from adaptive_text.allocation import minimum_compute
from adaptive_text.deterministic_allocation import independent_stats
from adaptive_text.duo_routed_study import GRIDS
from adaptive_text.io import atomic_json,atomic_text,file_hash,read_json
from build_text_oracle_router_report import inverse

os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'duo-final-series-mpl'))
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt

COLORS={'independent':'#555555','oracle':'#2378b5','router':'#d97816','proxy':'#29945b'}
STYLES={'independent':'-','oracle':'--','router':'-','proxy':'-.'}


def build(root,proxy,dataset,asset,grid,cohort):
    report=read_json(root/'analysis.json');reference=read_json(proxy/grid/'analysis.json')
    arrays={};inputs=[root/'analysis.json',proxy/grid/'analysis.json',root/f'bootstrap_{cohort}.npz',dataset/'dev.npz']
    for method in ['routed','independent']:
        path=root/method/'results.npz'
        if file_hash(path)!=read_json(path.with_suffix('.json'))['sha256']:raise ValueError('Actual result hash differs')
        with np.load(path,allow_pickle=False) as z:arrays[method]={k:z[k].copy() for k in z.files}
        inputs.extend([path,path.with_suffix('.json')])
    a,b=arrays['routed'],arrays['independent']
    for key in ['ids','streams']:np.testing.assert_array_equal(a[key],b[key])
    if file_hash(dataset/'dev.npz')!=read_json(dataset/'study.json')['artifacts']['dev.npz']:raise ValueError('Dev hash differs')
    with np.load(dataset/'dev.npz',allow_pickle=False) as z:
        np.testing.assert_array_equal(z['ids'],a['ids']);legacy=z['is_legacy'].copy()
        cols=[[8,16,32,64].index(k) for k in GRIDS[grid]]
        est=z['est'][:,cols].mean(2);truth=z['eval'][:,cols].mean(2)
    mask=~legacy if cohort=='new' else np.ones(len(legacy),bool);n=int(mask.sum())
    with np.load(root/f'bootstrap_{cohort}.npz',allow_pickle=False) as z:
        np.testing.assert_array_equal(z['ids'],a['ids'][mask]);w=z['counts']/n
    points=sorted([p for p in report['cohorts'][cohort]['points'] if p['grid']==grid],key=lambda p:p['mean_nfe'])
    curves={'router':[],'independent':[],'oracle':[],'proxy':[]}
    for point in points:
        m=a['streams'].tolist().index(point['stream'])
        ya=a['reward'][m,mask].mean(1);yb=b['reward'][m,mask].mean(1)
        if a['nfe'][m,mask].sum()!=b['nfe'][m,mask].sum():raise ValueError('Actual NFE mismatch')
        ba=w@ya;bb=w@yb;gain=ba-bb;relative=100*gain/bb
        np.testing.assert_allclose(100*np.quantile(gain,[.025,.975]),point['gain_ci_pp'],atol=1e-10)
        for method,value,boot in [('router',float(ya.mean()),ba),('independent',float(yb.mean()),bb)]:
            curves[method].append(dict(mean_nfe=point['mean_nfe'],accuracy_pct=100*value,
                accuracy_ci_pct=(100*np.quantile(boot,[.025,.975])).tolist(),
                gain_pp=point['gain_pp'] if method=='router' else 0.,
                gain_ci_pp=point['gain_ci_pp'] if method=='router' else [0.,0.],
                relative_accuracy_gain_pct=100*(ya.mean()/yb.mean()-1) if method=='router' else 0.,
                relative_gain_ci_pct=np.quantile(relative,[.025,.975]).tolist() if method=='router' else [0.,0.]))
    for p in reference['cohorts'][cohort]['oracle']:
        curves['oracle'].append(dict(mean_nfe=p['mean_nfe'],accuracy_pct=100*p['accuracy'],
            gain_pp=100*(p['accuracy']-p['independent_accuracy']),
            relative_accuracy_gain_pct=100*(p['accuracy']/p['independent_accuracy']-1)))
    choice=reference['choices']['selected']
    uid=choice['group']+f"_e{choice['epoch']}"
    for p in reference['cohorts'][cohort]['routers'][uid]['frontier']:
        curves['proxy'].append(dict(mean_nfe=p['mean_nfe'],accuracy_pct=100*p['accuracy'],gain_pp=p['gain_pp'],
            relative_accuracy_gain_pct=100*(p['accuracy']/p['independent_accuracy']-1)))
    costs=np.asarray(GRIDS[grid],float);caps=np.arange(costs.min(),costs.max()+1)
    _,_,mix=independent_stats(est[legacy].mean(0),costs,caps)
    table_ind=dict(cost=mix[0]@costs,accuracy=mix[0]@truth[mask].mean(0))
    out=root/'plots/final_series'/grid/cohort;out.mkdir(parents=True,exist_ok=True)
    dest=asset/grid/cohort;dest.mkdir(parents=True,exist_ok=True)
    title=f'DUO T=0.1, K={"/".join(map(str,GRIDS[grid]))} — {cohort}{n}'
    note='Actual: S128, 3 caps. Proxy/oracle: separate marginal-utility table (eval128).'
    def save(fig,name):
        fig.text(.5,.008,note,ha='center',fontsize=8)
        fig.tight_layout(rect=[0,.035,1,1])
        for ext in ['png','pdf']:
            path=out/f'{name}.{ext}';fig.savefig(path,dpi=180);shutil.copyfile(path,dest/path.name)
        plt.close(fig)
    plt.rcParams.update({'font.size':11,'axes.grid':True,'grid.alpha':.2})
    labels={'router':'Router (actual, first forward reused)','independent':'Independent (actual matched)',
            'oracle':'Oracle (table, est256/eval128)',
            'proxy':'Router proxy (table; 3-seed mean)' if len(choice['seeds'])>1 else 'Router proxy (table)'}
    for field,ci,ylabel,filename in [('accuracy_pct','accuracy_ci_pct','Accuracy (%)','accuracy_vs_mean_nfe'),
        ('gain_pp','gain_ci_pp','Accuracy gain over independent (pp)','accuracy_gain_pp'),
        ('relative_accuracy_gain_pct','relative_gain_ci_pct','Relative accuracy gain over independent (%)','accuracy_gain_percent')]:
        fig,ax=plt.subplots(figsize=(8,4.8))
        for method in ['independent','oracle','proxy','router']:
            rows=curves[method];x=[p['mean_nfe'] for p in rows];y=[p[field] for p in rows]
            if method in ['oracle','proxy']:ax.plot(x,y,STYLES[method],color=COLORS[method],label=labels[method])
            else:
                intervals=np.asarray([p[ci] for p in rows]);value=np.asarray(y)
                ax.errorbar(x,y,yerr=np.maximum(np.stack([value-intervals[:,0],intervals[:,1]-value]),0),
                    fmt='o-',capsize=3,color=COLORS[method],label=labels[method])
        if field=='accuracy_pct':
            ax.plot(table_ind['cost'],100*table_ind['accuracy'],':',color='gray',alpha=.7,label='Independent (table)')
            ax.scatter(costs,100*truth[mask].mean(0),marker='s',color='black',s=20,label='Fixed K (table)')
        else:ax.axhline(0,color='gray',lw=.5)
        ax.set(xlabel='Actual mean NFE (first forward included in K)',ylabel=ylabel,title=title)
        ax.legend(fontsize=8);save(fig,filename)
    # No fixed-K fallback is silently added to actual families. Restrict target
    # range to overlap of the measured router/independent three-point curves.
    low=max(min(p['accuracy_pct'] for p in curves[k]) for k in curves)/100
    high=min(max(p['accuracy_pct'] for p in curves[k]) for k in curves)/100
    if low>=high:raise ValueError('No common measured accuracy range')
    targets=np.linspace(low,high,201);inverses={}
    for name,rows in curves.items():
        c=np.asarray([p['mean_nfe'] for p in rows]);y=np.asarray([p['accuracy_pct']/100 for p in rows])
        inv=inverse(c,y,targets)
        if not np.isfinite(inv).all():raise ValueError('Inverse extrapolation')
        for i in [0,100,200]:
            check=minimum_compute([dict(mean_nfe=float(cc),accuracy=float(yy)) for cc,yy in zip(c,y)],targets[i])
            np.testing.assert_allclose(inv[i],check,atol=1e-7)
        inverses[name]=inv
    fig,ax=plt.subplots(figsize=(8,4.8))
    for name,inv in inverses.items():ax.plot(100*targets,inv,STYLES[name],color=COLORS[name],label=labels[name])
    ax.set(xlabel='Target accuracy (%)',ylabel='Minimum mean NFE (descriptive mixtures)',title=title)
    ax.legend(fontsize=8);save(fig,'compute_for_accuracy')
    fig,axes=plt.subplots(1,2,figsize=(12,4.6));savings={}
    for name in ['oracle','proxy','router']:
        ratio=inverses['independent']/inverses[name];saving=100*(1-1/ratio)
        savings[name]=dict(savings_percent=saving.tolist(),nfe_ratio=ratio.tolist())
        axes[0].plot(100*targets,saving,STYLES[name],color=COLORS[name],label=labels[name])
        axes[1].plot(100*targets,ratio,STYLES[name],color=COLORS[name],label=labels[name])
    for ax,value in zip(axes,[0,1]):
        ax.axhline(value,color=COLORS['independent'],ls=':',label='Independent');ax.set_xlabel('Target accuracy (%)');ax.legend(fontsize=7)
    axes[0].set_ylabel('NFE savings vs actual independent (%)');axes[1].set_ylabel('NFE ratio: independent / method')
    fig.suptitle(title);save(fig,'compute_gain')
    fig,ax=plt.subplots(figsize=(8,4.8));bottom=np.zeros(len(points))
    allocation_colors={8:'#9ecae1',16:'#6baed6',32:'#3182bd',64:'#e6550d'}
    for k in GRIDS[grid]:
        color=allocation_colors[k]
        fraction=np.asarray([p['allocation'][str(k)] for p in points])
        ax.bar(np.arange(len(points)),fraction,bottom=bottom,color=color,label=f'K{k}');bottom+=fraction
    ax.set(xticks=np.arange(len(points)),xticklabels=[f"B{p['budget_cap']}\n{p['mean_nfe']:.2f} NFE" for p in points],
        xlabel='Nominal cap and measured mean NFE',ylabel='Fraction of actual generations',ylim=(0,1),title=title)
    ax.legend();save(fig,f'{cohort}_allocations')
    notes=[note,'Oracle/proxy gains use table-independent; actual router gains use newly generated matched independent.',
        'Proxy uses frozen legacy-selected router decisions on four feature draws, but scores them with prompt-marginal utility, not success conditional on the concrete suffix.',
        f'Proxy averages {len(choice["seeds"])} separately deployed seed heads; actual MLP uses seed7101. Ridge is deterministic.',
        'Three measured actual points per curve; connecting lines do not add measurements.',
        'Gain CIs: saved paired question bootstrap, conditional on heads/rollouts/assignment; no NFE rematching inside each draw.',
        'Combined independent is matched separately in legacy/new, hence cohort-stratified.',
        'Inverse: descriptive convex mixtures of the three actual points, no added fixed-K fallbacks or extrapolation; oracle/proxy are separate table references. No inverse CI.',
        'NFE ratio is not measured latency acceleration. MLP uses fixed seed7101, ridge has no SGD seed.']
    result=dict(grid=grid,cohort=cohort,questions=n,curves=curves,target_accuracy=targets.tolist(),
        inverse={k:v.tolist() for k,v in inverses.items()},compute_gain=savings,notes=notes,
        sources={str(p):file_hash(p) for p in inputs},script_sha256=file_hash(__file__))
    atomic_json(out/'results.json',result);atomic_text(out/'README.md','\n\n'.join(notes)+'\n')
    for name,rows in curves.items():
        with (out/f'{name}_frontier.csv').open('w') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    with (out/'inverse.csv').open('w') as stream:
        writer=csv.writer(stream);writer.writerow(['accuracy',*inverses,*[f'{k}_{metric}' for k in savings for metric in ['savings_pct','nfe_ratio']]])
        for i,t in enumerate(targets):writer.writerow([t,*[v[i] for v in inverses.values()],*[v[metric][i] for v in savings.values() for metric in ['savings_percent','nfe_ratio']]])
    print('Saved',dest,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',default='outputs/text_duo_t01_routed_eval');p.add_argument('--proxy',default='outputs/text_duo_t01_router')
    p.add_argument('--dataset',default='outputs/text_duo_t01_train4096_s128');p.add_argument('--asset',default='docs/assets/text_duo_t01_figures')
    args=p.parse_args()
    for grid in GRIDS:
        for cohort in ['new','combined']:build(Path(args.root),Path(args.proxy),Path(args.dataset),Path(args.asset),grid,cohort)
