"""Frozen-choice evaluation of greedy routers, with matched total inference cost."""
from pathlib import Path

import numpy as np

from .allocation import minimum_compute
from .deterministic_allocation import independent_stats, oracle_stats
from .io import atomic_json, atomic_text, file_hash, read_json
from .mdlm_router_data import load_evaluation
from .mdlm_router_heads import GRIDS, diagnostics, members
from .router import models
from .router.data import atomic_npz
from .router.policy import calibrate, probabilities


def evaluate(cfg,data,output,selection):
    output=Path(output);r=cfg['router']
    if not (output/'selection.json').exists():raise RuntimeError('Freeze selection before reading new outcomes')
    y,ids,is_legacy=load_evaluation(data)
    costs=data['costs'];overhead=data['overhead'];caps=np.asarray(r['budgets'],float)
    caps=caps[caps>=costs.min()+overhead]
    if not set(r['primary_budgets']).issubset(caps):raise ValueError('Primary router caps are infeasible')
    primary=[list(caps).index(b) for b in r['primary_budgets']]
    chosen={};aliases={};prediction_arrays={};exports={}
    # Only old-selected configurations receive predictions on the new cohort.
    for grid,choices in selection['choices'].items():
        aliases[grid]={}
        for name,choice in choices.items():
            uid=grid+'_'+choice['group']+f"_e{choice['epoch']}"
            aliases[grid][name]=uid
            if uid in chosen:continue
            mm=members(output,grid,choice,r['seeds']);columns=GRIDS[grid]
            records=[]
            for member in mm:
                desc=member['description']
                with np.load(member['folder']/'weights.npz',allow_pickle=False) as f:weights={k:f[k] for k in f.files}
                new=models.predict(weights,desc,data['arrays']['new'],r['device'])
                pred=np.concatenate([member['scores']['legacy'],new])
                policies=[calibrate(member['scores']['calibration'],costs[columns],float(b),overhead) for b in caps]
                if any(p is None for p in policies):raise RuntimeError('Infeasible selected policy')
                q=np.asarray([probabilities(p,pred,costs[columns]) for p in policies])
                total=q@costs[columns]+overhead
                accuracy=np.sum(q*y[:,columns][None,:,:],axis=2)
                prediction_arrays[uid+f"_seed{member['seed']}"]=pred
                records.append({'seed':member['seed'],'folder':str(member['folder'].relative_to(output)),
                    'policies':policies,'q':q,'cost':total,'accuracy':accuracy,'predictions':pred})
            chosen[uid]={'grid':grid,'choice':choice,'columns':columns,'members':records}
        winner=chosen[aliases[grid]['selected']]
        exports[grid]={'K':costs[GRIDS[grid]].astype(int).tolist(),'choice':choices['selected'],
            'default_seed':r['runtime_seed'],'extra_dlm_nfe':overhead,
            'members':[{'seed':m['seed'],'folder':m['folder'],'policies':m['policies'],
                        'weights_sha256':file_hash(output/m['folder']/'weights.npz')}
                       for m in winner['members']]}
    atomic_npz(output/'selected_predictions.npz',ids=ids,is_legacy=is_legacy,**prediction_arrays)
    atomic_json(output/'selected_routers.json',{'grids':exports,'budgets':caps.tolist(),
        'feature_cache':str(data['cache']/f"features/{data['kind']}"),'feature_sha256':data['feature_sha256'],
        'feature_recipe':'question-only-final-hidden-l2','checkpoint':data['source']['manifest']['identity']['backend'],
        'seed_protocol':'Reported results average independent seed routers; default_seed is a predeclared single router, not a validation-selected seed.',
        'selection_sha256':file_hash(output/'selection.json')})
    selected_policies={uid:[{'seed':m['seed'],'policies':m['policies']} for m in v['members']] for uid,v in chosen.items()}
    atomic_json(output/'selected_policies.json',selected_policies)
    report={'protocol':'greedy-confidence-router','source_oracle':str(data['source']['source']),
        'train_questions':len(data['targets']),'rollouts':1,'extra_dlm_nfe':overhead,
        'selection':selection,'aliases':aliases,'budgets':caps.tolist(),'cohorts':{},
        'notes':[
            'One shared four-K training table and frozen MDLM feature cache; independent heads for three/four actions.',
            'All choices use legacy only; new1536 is not used to select hyperparameters, checkpoints or seeds.',
            'Common four-action independent is fit on legacy and matched to actual total NFE of every method.',
            'Calibration uses only predictions on separate questions, never calibration gold.',
            'Bootstrap is paired by question, conditional on trained seeds/selection/calibration; independent is rematched at each bootstrap actual cost.',
            'Seeds are averaged as independent routers, not ensembled or counted as additional questions.',
            'Dev already informed Phase0; these are development results, not official-test confirmation.',
            'Oracle is a retrospective binary-outcome ceiling, with no feature overhead; router includes frozen encoder cost.',
            'Inverse envelopes use eval outcomes descriptively and contain point estimates; NFE savings are not latency speedups.'
        ]}
    arrays={};legacy_mean=data['legacy'].mean(0)
    for offset,(cohort,mask) in enumerate([('legacy',is_legacy),('new',~is_legacy),('combined',np.ones(len(y),bool))]):
        n=int(mask.sum());truth=y[mask]
        if not n:continue
        bootpath=output/f'bootstrap_{cohort}.npz'
        if bootpath.exists():
            with np.load(bootpath,allow_pickle=False) as f:
                counts=f['counts'];np.testing.assert_array_equal(f['ids'],ids[mask])
                if counts.shape!=(r['bootstrap'],n) or not np.all(counts.sum(1)==n):
                    raise ValueError('Incompatible cached bootstrap counts')
        else:
            counts=np.random.default_rng(r['bootstrap_seed']+offset).multinomial(n,np.full(n,1/n),size=r['bootstrap'])
            atomic_npz(bootpath,counts=counts.astype(np.uint16),ids=ids[mask])
        weights=counts/n
        boot_truth=weights@truth
        curve={};boot_gain={};mean_vectors={};diagnostic={}
        for uid,item in chosen.items():
            columns=item['columns'];mm=item['members'];s=len(mm);b=len(caps)
            # One matrix multiply per selected group, not one per seed/budget.
            ac=np.stack([m['accuracy'][:,mask] for m in mm])
            co=np.stack([m['cost'][:,mask] for m in mm])
            bootstrap_accuracy=(weights@ac.reshape(s*b,n).T).reshape(r['bootstrap'],s,b)
            bootstrap_cost=(weights@co.reshape(s*b,n).T).reshape(r['bootstrap'],s,b)
            _,_,mix=independent_stats(np.broadcast_to(legacy_mean,(r['bootstrap'],4)),costs,
                                     bootstrap_cost.reshape(r['bootstrap'],s*b))
            baseline_boot=np.sum(mix*boot_truth[:,None,:],axis=2).reshape(r['bootstrap'],s,b)
            draws=(bootstrap_accuracy-baseline_boot).mean(1)
            boot_gain[uid]=draws
            points=[];point_gain=[];oracle_gain=[];seed_primary=[]
            for j,cap in enumerate(caps):
                gains=[];oracles=[];mixtures=[]
                for i,m in enumerate(mm):
                    actual=float(co[i,j].mean())
                    _,_,ind=independent_stats(legacy_mean,costs,np.array([actual]))
                    baseline=truth@ind[0,0]
                    gains.append(ac[i,j]-baseline)
                    oa,_,_=oracle_stats(truth[:,columns],np.full(n,1/n),costs[columns],np.array([actual]))
                    oracles.append(float(oa[0,0])-float(baseline.mean()))
                    mixtures.append(ind[0,0])
                gain=np.mean(gains,axis=0)
                point_gain.append(gain);oracle_gain.append(float(np.mean(oracles)))
                allocation=np.mean([m['q'][j,mask].mean(0) for m in mm],axis=0)
                points.append({'budget_cap':float(cap),'mean_nfe':float(co[:,j].mean()),
                    'accuracy':float(ac[:,j].mean()),'gain_pp':100*float(gain.mean()),
                    'gain_ci_pp':(100*np.quantile(draws[:,j],[.025,.975])).tolist(),
                    'accuracy_ci':np.quantile(bootstrap_accuracy[:,:,j].mean(1),[.025,.975]).tolist(),
                    'mean_nfe_ci':np.quantile(bootstrap_cost[:,:,j].mean(1),[.025,.975]).tolist(),
                    'fractions':allocation.tolist(),'oracle_gain_pp':100*float(np.mean(oracles)),
                    'seed_mean_nfe':[float(co[i,j].mean()) for i in range(s)]})
            point_gain=np.asarray(point_gain)
            primary_mean=float(point_gain[primary].mean())
            primary_draws=draws[:,primary].mean(1)
            numerator=primary_mean;denominator=float(np.mean(np.asarray(oracle_gain)[primary]))
            for i,m in enumerate(mm):
                values=[]
                for j in primary:
                    actual=float(co[i,j].mean());_,_,ind=independent_stats(legacy_mean,costs,np.array([actual]))
                    values.append(float((ac[i,j]-truth@ind[0,0]).mean()))
                seed_primary.append(100*float(np.mean(values)))
            curve[uid]={'grid':item['grid'],'choice':item['choice'],'mean_gain_pp':100*primary_mean,
                'gain_ci_pp':(100*np.quantile(primary_draws,[.025,.975])).tolist(),
                'seed_gains_pp':seed_primary,'seed_std_pp':float(np.std(seed_primary)),
                'oracle_recovery_point':numerator/denominator if denominator>1e-12 else None,
                'frontier':points}
            mean_vectors[uid]=point_gain[primary].mean(0)
            arrays[cohort+'_'+uid+'_gain']=point_gain
            arrays[cohort+'_'+uid+'_accuracy']=ac.mean(0)
            arrays[cohort+'_'+uid+'_cost']=co.mean(0)
            diagnostic[uid]=[{'seed':m['seed'],**diagnostics(m['predictions'][mask],truth[:,columns],
                                                        item['choice']['loss']!='gain')} for m in mm]
        contrast_specs=[('k128_selected_vs_linear_bce',aliases['k128']['selected'],aliases['k128']['linear_bce']),
                        ('k256_selected_vs_linear_bce',aliases['k256']['selected'],aliases['k256']['linear_bce']),
                        ('selected_k256_vs_k128',aliases['k256']['selected'],aliases['k128']['selected'])]
        contrasts=[];cdraws=[];centers=[]
        for name,a,b in contrast_specs:
            difference=(boot_gain[a][:,primary]-boot_gain[b][:,primary]).mean(1)*100
            point=curve[a]['mean_gain_pp']-curve[b]['mean_gain_pp']
            cdraws.append(difference);centers.append(point)
            contrasts.append({'name':name,'change_gain_pp':float(point),
                              'ci_pp':np.quantile(difference,[.025,.975]).tolist()})
        critical=float(np.quantile(np.max(np.abs(np.column_stack(cdraws)-np.asarray(centers)),axis=1),.95))
        for item,center in zip(contrasts,centers):item['simultaneous_ci_pp']=[float(center-critical),float(center+critical)]
        _,_,baseline_mix=independent_stats(legacy_mean,costs,caps)
        baseline=[{'mean_nfe':float(baseline_mix[0,j]@costs),
                   'accuracy':float(truth.mean(0)@baseline_mix[0,j])} for j in range(len(caps))]
        oracle={}
        for grid,columns in GRIDS.items():
            oa,oc,_=oracle_stats(truth[:,columns],np.full(n,1/n),costs[columns],caps)
            oracle[grid]=[{'mean_nfe':float(oc[0,j]),'accuracy':float(oa[0,j])} for j in range(len(caps))]
        inverse=[]
        fixed={grid:[{'mean_nfe':float(costs[j]),'accuracy':float(truth[:,j].mean())} for j in columns]
               for grid,columns in GRIDS.items()}
        selected_points={grid:curve[aliases[grid]['selected']]['frontier']+fixed[grid] for grid in GRIDS}
        baseline_points=baseline+fixed['k256']
        upper=min(max(p['accuracy'] for p in baseline_points),
                  *[max(p['accuracy'] for p in points) for points in selected_points.values()])
        for target in np.linspace(min(p['accuracy'] for p in fixed['k256']),upper,101):
            ind=minimum_compute(baseline_points,target)
            values={grid:minimum_compute(points,target) for grid,points in selected_points.items()}
            if ind is None or any(v is None for v in values.values()):continue
            inverse.append({'accuracy':float(target),'independent_nfe':ind,
                **{grid+'_nfe':v for grid,v in values.items()},
                **{grid+'_savings':1-v/ind for grid,v in values.items()}})
        report['cohorts'][cohort]={'questions':n,'models':curve,'contrasts':contrasts,'diagnostics':diagnostic,
            'independent':baseline,'oracle':oracle,'fixed':fixed,'compute_for_accuracy':inverse,
            'bootstrap_seed':r['bootstrap_seed']+offset,'bootstrap_counts_sha256':file_hash(bootpath)}
        print(f'MDLM router evaluation {cohort}: N={n}',flush=True)
    atomic_npz(output/'per_question.npz',ids=ids,is_legacy=is_legacy,**arrays)
    atomic_json(output/'analysis.json',report)
    render(report,output)
    return report


def render(report,output):
    from .mdlm_router_plots import plot
    output=Path(output);plot(report,output/'plots')
    lines=['# Greedy MDLM router study','',*report['notes'],'',
           '| Grid | Selected head/loss | Hidden | Dropout | Decay | Epoch |',
           '|---|---|---:|---:|---:|---:|']
    for grid,choices in report['selection']['choices'].items():
        v=choices['selected'];lines.append(f"| {grid} | {v['head']}/{v['loss']} | {v['hidden_size']} | {v['dropout']} | {v['weight_decay']} | {v['epoch']} |")
    lines+=['','| Cohort | Grid | Head | Gain pp | 95% CI pp | Oracle recovery point |',
            '|---|---|---|---:|---|---:|']
    for cohort,data in report['cohorts'].items():
        for grid in GRIDS:
            for label in ['linear_control','linear_bce','linear','mlp','selected']:
                row=data['models'][report['aliases'][grid][label]]
                recovery=row['oracle_recovery_point']
                lines.append(f"| {cohort} | {grid} | {label} | {row['mean_gain_pp']:.3f} | {row['gain_ci_pp']} | {recovery if recovery is not None else ''} |")
    lines+=['','Calibration caps hold on calibration questions; dev actual NFE may drift. '
        'Every comparison rematches independent at actual total NFE. Contrast of gains is not a raw-accuracy fixed-NFE contrast. '
        'Selected weights, predictions and prices are in selected_routers.json / selected_predictions.npz / selected_policies.json.', '']
    atomic_text(output/'report.md','\n'.join(lines))
