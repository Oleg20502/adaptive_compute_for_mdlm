"""Rebuild the November text oracle/router figures from frozen saved predictions.

Run from repository root: PYTHONPATH=src python docs/analysis/build_text_oracle_router_report.py
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
from adaptive_text.allocation import optimize, minimum_compute
from adaptive_text.router.policy import calibrate, probabilities

os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'adaptive-text-report-mpl'))
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt


def lower_hull(cost, accuracy):
    """Minimum-compute convex envelope; mixtures of frozen policies allowed."""
    points=sorted(zip(np.asarray(accuracy,float),np.asarray(cost,float)))
    # Scan from highest accuracy: discard strictly dominated points first.
    kept=[];best=np.inf
    for a,c in reversed(points):
        if c<best-1e-9:kept.append((a,c));best=c
    hull=[]
    for p in reversed(kept):
        while len(hull)>1:
            a,b=hull[-2:]
            cross=(b[0]-a[0])*(p[1]-b[1])-(b[1]-a[1])*(p[0]-b[0])
            if cross>1e-12:break
            hull.pop()
        hull.append(p)
    return np.asarray(hull)


def inverse(cost, accuracy, targets):
    h=lower_hull(cost,accuracy)
    return np.interp(targets,h[:,0],h[:,1],left=h[0,1],right=np.nan)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--bootstrap',type=int,default=2000);parser.add_argument('--seed',type=int,default=9143)
    args=parser.parse_args();asset=Path('docs/assets/text_oracle_router_report');asset.mkdir(parents=True,exist_ok=True)
    raw=Path('outputs/text_oracle_router_report');raw.mkdir(parents=True,exist_ok=True)
    src=Path('outputs/text_router_study');trajectory=Path('outputs/text_factorial_epochs')
    selection=json.loads((trajectory/'selection.json').read_text());epoch=selection['epoch']
    with np.load(src/'dev.npz',allow_pickle=False) as f:est=f['est'].mean(2);y=f['eval'].mean(2);costs=f['costs'];ids=f['ids']
    n=len(y);caps=np.arange(32,129,dtype=float)
    indep=np.stack([optimize(est,costs,b,'independent').mean(0) for b in caps])
    # Verify that the frozen independent family is the piecewise K32/K64/K128 mix.
    # All bootstrap matched baselines interpolate this family without refitting est.
    oracle_q=np.stack([optimize(est,costs,b,'oracle') for b in caps])
    oq_y=np.einsum('bnk,nk->bn',oracle_q,y);oq_c=oracle_q@costs
    router_y=[];router_c=[];paths=[src/'dev.npz',trajectory/'selection.json']
    for seed in [7101,7102,7103]:
        folder=trajectory/'checkpoints'/f'seed_{seed}'/f'epoch_{epoch}'
        desc=json.loads((folder/'model.json').read_text());predpath=folder/'predictions.npz';paths.extend([predpath,folder/'model.json'])
        assert hashlib.sha256(predpath.read_bytes()).hexdigest()==desc['predictions_sha256']
        with np.load(predpath,allow_pickle=False) as f:p=f['legacy'];cal=f['calibration']
        yy=[];cc=[]
        for b in np.arange(33,130,dtype=float):
            policy=calibrate(cal,costs,b,1);q=probabilities(policy,p,costs)
            yy.append(np.sum(q*y,axis=1));cc.append(q@costs+1)
        router_y.append(yy);router_c.append(cc)
    ry=np.mean(router_y,axis=0);rc=np.mean(router_c,axis=0)
    methods={
        'independent':{'y':indep@y.T,'c':np.broadcast_to(indep@costs,(n,len(caps))).T.copy()},
        'oracle':{'y':oq_y,'c':oq_c},'router':{'y':ry,'c':rc}}
    rng=np.random.default_rng(args.seed);boot=rng.multinomial(n,np.full(n,1/n),size=args.bootstrap)/n
    # Freeze the matched independent mixture at the observed full-cohort cost.
    # Bootstrap resamples questions, never refits or recalibrates these policies.
    def baseline_at(budgets,utility):
        q=np.stack([np.interp(budgets,caps,indep[:,j]) for j in range(len(costs))],axis=-1)
        return np.sum(q*utility,axis=-1)
    boot_fixed=boot@y
    def ordered_indices(x):
        order=np.argsort(x,kind='stable');return order[np.r_[True,np.diff(x[order])>1e-6]]
    curves={};colors={'independent':'#555555','oracle':'#2378b5','router':'#d97816'}
    labels={'independent':'Independent','oracle':'Oracle (est=256)','router':f'Router (N4096 S128, epoch {epoch})'}
    for name,m in methods.items():
        m['mean_c']=m['c'].mean(1);m['mean_a']=m['y'].mean(1);m['boot_c']=boot@m['c'].T;m['boot_a']=boot@m['y'].T
        ix=ordered_indices(m['mean_c']);m['ix']=ix
        rows=[]
        for j in ix:
            b=m['mean_c'][j];a=m['mean_a'][j];base=baseline_at(b,y.mean(0));ba=baseline_at(b,boot_fixed)
            delta=m['boot_a'][:,j]-ba;relative=100*delta/ba
            row=dict(mean_nfe=float(b),accuracy_pct=float(100*a),accuracy_ci_pct=(100*np.quantile(m['boot_a'][:,j],[.025,.975])).tolist(),
                gain_pp=float(100*(a-base)),gain_ci_pp=(100*np.quantile(delta,[.025,.975])).tolist(),
                relative_accuracy_gain_pct=float(100*(a/base-1)),relative_gain_ci_pct=np.quantile(relative,[.025,.975]).tolist())
            rows.append(row)
        curves[name]=rows
    references=[]
    for budget in [48.,64.,80.]:
        item={'mean_nfe':budget,'independent_accuracy_pct':float(100*baseline_at(budget,y.mean(0)))}
        point_vectors={}
        for name in ['oracle','router']:
            m=methods[name];ix=m['ix'];xs=m['mean_c'][ix]
            hi=int(np.searchsorted(xs,budget));hi=min(max(hi,1),len(xs)-1);lo=hi-1
            weight=(budget-xs[lo])/(xs[hi]-xs[lo]);left,right=ix[lo],ix[hi]
            yy=(1-weight)*m['y'][left]+weight*m['y'][right]
            cc=(1-weight)*m['c'][left]+weight*m['c'][right]
            ba=baseline_at(budget,boot_fixed);delta=boot@yy-ba
            gain=100*(yy.mean()-item['independent_accuracy_pct']/100)
            item[name]={'accuracy_pct':float(100*yy.mean()),'gain_pp':float(gain),
                'gain_ci_pp':(100*np.quantile(delta,[.025,.975])).tolist(),
                'relative_accuracy_gain_pct':float(gain/item['independent_accuracy_pct']*100)}
            point_vectors[name]=yy
        difference=boot@(point_vectors['oracle']-point_vectors['router'])
        item['oracle_minus_router_pp']=float(100*(point_vectors['oracle']-point_vectors['router']).mean())
        item['oracle_minus_router_ci_pp']=(100*np.quantile(difference,[.025,.975])).tolist()
        references.append(item)
    # Shared fixed-K anchors are explicitly available without running a router.
    # They enter inverse envelopes for all methods, matching earlier oracle reports.
    targets=np.linspace(.145,.22,151);inverse_results={};inverse_draws={}
    for name,m in methods.items():
        mean_cost=np.r_[m['mean_c'],costs];mean_acc=np.r_[m['mean_a'],y.mean(0)]
        v=inverse(mean_cost,mean_acc,targets)
        draws=np.stack([inverse(np.r_[m['boot_c'][i],costs],np.r_[m['boot_a'][i],boot_fixed[i]],targets) for i in range(args.bootstrap)])
        inverse_draws[name]=draws;inverse_results[name]={'mean_nfe':v.tolist(),'ci':[],'coverage':np.isfinite(draws).mean(0).tolist()}
        for j in range(len(targets)):
            finite=draws[:,j][np.isfinite(draws[:,j])]
            inverse_results[name]['ci'].append(np.quantile(finite,[.025,.975]).tolist() if len(finite)>=.975*args.bootstrap else [None,None])
        # Validate analytical hull against the existing general-purpose LP.
        points=[{'mean_nfe':float(c),'accuracy':float(a)} for c,a in zip(mean_cost,mean_acc)]
        for t in [.15,.18,.20,.21]:np.testing.assert_allclose(inverse(mean_cost,mean_acc,[t])[0],minimum_compute(points,t),atol=1e-7)
    savings={}
    base=np.asarray(inverse_results['independent']['mean_nfe'])
    for name in ['oracle','router']:
        c=np.asarray(inverse_results[name]['mean_nfe']);d=inverse_draws[name];bd=inverse_draws['independent']
        valid=np.isfinite(d)&np.isfinite(bd);coverage=valid.mean(0);draw_s=100*(1-d/bd);draw_r=bd/d
        result={'savings_pct':(100*(1-c/base)).tolist(),'speedup':(base/c).tolist(),'coverage':coverage.tolist(),'savings_ci':[],'speedup_ci':[]}
        for j in range(len(targets)):
            for field,values in [('savings_ci',draw_s),('speedup_ci',draw_r)]:
                result[field].append(np.quantile(values[valid[:,j],j],[.025,.975]).tolist() if coverage[j]>=.975 else [None,None])
        savings[name]=result
    plt.rcParams.update({'font.size':10,'axes.grid':True,'grid.alpha':.2})
    def save(fig,name):fig.tight_layout();fig.savefig(asset/f'{name}.png',dpi=180);plt.close(fig)
    for field,ci,ylabel,filename in [('accuracy_pct','accuracy_ci_pct','Accuracy (%)','accuracy_vs_mean_nfe'),('gain_pp','gain_ci_pp','Accuracy gain over independent (pp)','accuracy_gain_pp'),('relative_accuracy_gain_pct','relative_gain_ci_pct','Relative accuracy gain over independent (%)','accuracy_gain_percent')]:
        fig,ax=plt.subplots(figsize=(8,4.7))
        for name,rows in curves.items():
            x=np.array([v['mean_nfe'] for v in rows]);z=np.array([v[field] for v in rows]);bounds=np.array([v[ci] for v in rows])
            ax.plot(x,z,color=colors[name],label=labels[name]);ax.fill_between(x,bounds[:,0],bounds[:,1],color=colors[name],alpha=.13)
        if field=='accuracy_pct':ax.scatter(costs,100*y.mean(0),marker='s',s=25,color='black',zorder=4,label='Shared fixed-K references')
        ax.set(xlabel='Actual mean NFE (router includes +1 feature NFE)',ylabel=ylabel);ax.legend(fontsize=9);save(fig,filename)
    fig,ax=plt.subplots(figsize=(8,4.7))
    for name,result in inverse_results.items():
        bounds=np.array([[np.nan if v is None else v for v in row] for row in result['ci']]);ax.plot(100*targets,result['mean_nfe'],color=colors[name],label=labels[name]);ax.fill_between(100*targets,bounds[:,0],bounds[:,1],color=colors[name],alpha=.13)
    ax.set(xlabel='Target accuracy (%)',ylabel='Minimum mean NFE (convex envelope)');ax.legend(fontsize=9);save(fig,'compute_for_accuracy')
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    for name,result in savings.items():
        for ax,field,ci in zip(axes,['savings_pct','speedup'],['savings_ci','speedup_ci']):
            bounds=np.array([[np.nan if v is None else v for v in row] for row in result[ci]])
            ax.plot(100*targets,result[field],color=colors[name],label=labels[name]);ax.fill_between(100*targets,bounds[:,0],bounds[:,1],color=colors[name],alpha=.15)
    axes[0].axhline(0,color=colors['independent'],ls='--',label='Independent');axes[1].axhline(1,color=colors['independent'],ls='--',label='Independent')
    axes[0].set(ylabel='Compute savings vs independent (%)');axes[1].set(ylabel='NFE ratio: independent / method')
    for ax in axes:ax.set_xlabel('Target accuracy (%)');ax.legend(fontsize=8)
    save(fig,'compute_gain')
    summary={'cohort':'legacy GSM8K dev512','bootstrap':args.bootstrap,'seed':args.seed,'selected_router_epoch':epoch,'matched_reference':references,
             'sources':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},'curves':curves,'targets_accuracy':targets.tolist(),'inverse':inverse_results,'compute_gain':savings}
    (asset/'results.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    np.savez_compressed(raw/'per_question.npz',ids=ids,costs=costs,est=est,eval=y,oracle_accuracy=oq_y,oracle_cost=oq_c,router_accuracy=ry,router_cost=rc,independent_q=indep)
    for name,rows in curves.items():
        with (asset/f'{name}_frontier.csv').open('w') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print('Matched frontier reference points:')
    for name in ['oracle','router']:
        for cap in [48,64,80]:
            j=cap-32 if name=='oracle' else cap-33
            print(name,cap,'actual',methods[name]['mean_c'][j],'accuracy',100*methods[name]['mean_a'][j], 'gain',100*(methods[name]['mean_a'][j]-baseline_at(methods[name]['mean_c'][j],y.mean(0))))
    print('Inverse reference points:')
    for a in [.18,.19,.20,.21]:
        j=np.argmin(np.abs(targets-a));print(a,{name:res['mean_nfe'][j] for name,res in inverse_results.items()},'savings',{name:res['savings_pct'][j] for name,res in savings.items()})
    print('Saved figures and results:',asset)


if __name__=='__main__':main()
