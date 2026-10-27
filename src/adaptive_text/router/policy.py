"""Calibrate a reusable compute price from predictions, never from eval labels."""
from pathlib import Path
import numpy as np

from ..io import atomic_json, file_hash, read_json


def actions(predictions,costs,price):
    # K/costs are increasing; numpy's first argmax resolves ties cheaply.
    return np.argmax(np.asarray(predictions,dtype=float)-price*np.asarray(costs),axis=1)


def probabilities(policy,predictions,costs):
    n,m=predictions.shape
    result=np.zeros((n,m),dtype=float)
    for field,weight in [('low_price',policy['expensive_fraction']),('high_price',1-policy['expensive_fraction'])]:
        result[np.arange(n),actions(predictions,costs,policy[field])]+=weight
    return result


def calibrate(predictions,costs,budget,overhead=0):
    costs=np.asarray(costs,float)
    cap=budget-overhead
    if cap<costs.min()-1e-9:return None
    def mean(price):return float(costs[actions(predictions,costs,price)].mean())
    if mean(0)<=cap+1e-9:
        policy={'low_price':0.,'high_price':0.,'expensive_fraction':1.}
    else:
        low,high=0.,1.
        while mean(high)>cap+1e-9:high*=2
        for _ in range(80):
            middle=(low+high)/2
            if middle in (low,high):break
            if mean(middle)>cap:low=middle
            else:high=middle
        expensive,cheap=mean(low),mean(high)
        fraction=(cap-cheap)/(expensive-cheap) if expensive>cheap else 0.
        policy={'low_price':low,'high_price':high,'expensive_fraction':float(np.clip(fraction,0,1))}
    q=probabilities(policy,predictions,costs)
    actual=float(np.mean(q@costs))+overhead
    if actual>budget+1e-6:raise RuntimeError('Calibration exceeded compute cap')
    policy.update(budget_cap=budget,calibration_mean_nfe=actual,extra_dlm_nfe=overhead)
    return policy


def calibrate_models(cfg,output):
    output=Path(output)
    with np.load(output/'dev.npz',allow_pickle=False) as f:costs=f['costs']
    for row in read_json(output/'train_index.json'):
        target=output/'models'/row['run_id']
        desc=read_json(target/'model.json')
        if desc['predictions_sha256']!=file_hash(target/'predictions.npz'):
            raise ValueError('Corrupt predictions before calibration')
        with np.load(target/'predictions.npz',allow_pickle=False) as f:p=f['calibration']
        policies={str(b):calibrate(p,costs,b,desc['extra_dlm_nfe']) for b in cfg['router']['budgets']}
        atomic_json(target/'policies.json',{'run_id':row['run_id'],'model_sha256':file_hash(target/'model.json'),
                    'predictions_sha256':desc['predictions_sha256'],'policies':policies})
