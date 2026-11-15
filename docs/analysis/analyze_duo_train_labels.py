"""CPU integrity and split-half diagnostics for DUO train labels."""
import argparse
from pathlib import Path

import numpy as np

from adaptive_text.io import atomic_json, file_hash, read_json
from adaptive_text.mdlm_data import validate_parts


def analyze(root, reference):
    root, reference = Path(root), Path(reference)
    state = read_json(root/'study.json')
    assert state['complete']
    for name, digest in state['artifacts'].items():
        assert file_hash(root/name) == digest, name
    snapshot = read_json(root/'frozen_data.json')
    validate_parts(snapshot['parts'], snapshot['cohorts'])
    with np.load(root/'train.npz', allow_pickle=False) as z:
        rewards, ids, costs = [z[k].copy() for k in ['rewards','ids','costs']]
    assert rewards.shape == (4096,4,128) and costs.tolist() == [8,16,32,64]
    assert np.all((rewards == 0) | (rewards == 1))
    assert ids.tolist() == [q['example_id'] for q in snapshot['parts']['train']]
    with np.load(root/'dev.npz', allow_pickle=False) as z:
        dev = {k:z[k].copy() for k in z.files}
    with np.load(reference, allow_pickle=False) as z:
        assert set(z.files) == set(dev)
        for k in z.files:
            np.testing.assert_array_equal(z[k], dev[k])
    assert not set(ids) & set(dev['ids'])
    pipeline = read_json(root/'train_collection/pipeline.json')
    labels = read_json(root/'train_collection/labels.json')
    assert pipeline['phase'] == 'complete' and not pipeline['errors']
    assert pipeline['backlog_outputs'] == 0 and labels['flags']['prefix_changed'] == 0
    result = dict(questions=len(ids), S=128, costs=costs.tolist(),
        pipeline_hours=pipeline['elapsed_seconds']/3600, dev_preserved=True,
        fixed=[], transitions=[], statuses=labels['statuses'],
        note='Split-half correlations measure label reproducibility, not predictability from features. Negative estimated differences are not proof of true nonmonotonicity.',
        hashes={str(p):file_hash(p) for p in [root/'train.npz',root/'dev.npz',reference,Path(__file__)]})
    for j,k in enumerate(costs):
        noise=rewards[:,j].var(1,ddof=1)/128
        result['fixed'].append(dict(K=float(k),train_accuracy=float(rewards[:,j].mean()),
            dev_accuracy=float(dev['eval'][:,j].mean()), rms_label_se=float(np.sqrt(noise.mean()))))
    for j in range(3):
        a=rewards[:,j+1,:64].mean(1)-rewards[:,j,:64].mean(1)
        b=rewards[:,j+1,64:].mean(1)-rewards[:,j,64:].mean(1)
        delta=rewards[:,j+1].mean(1)-rewards[:,j].mean(1)
        noise=(rewards[:,j+1].var(1,ddof=1)+rewards[:,j].var(1,ddof=1))/128
        result['transitions'].append(dict(K_from=float(costs[j]),K_to=float(costs[j+1]),
            mean_gain=float(delta.mean()),half64_correlation=float(np.corrcoef(a,b)[0,1]),
            rms_label_se=float(np.sqrt(noise.mean())),fraction_negative=float(np.mean(delta<0))))
    atomic_json(root/'inspection/label_diagnostics.json',result)
    return result


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',default='outputs/text_duo_t01_train4096_s128')
    parser.add_argument('--reference',default='outputs/text_duo_t01_oracle_est256/oracle/utility_table.npz')
    args=parser.parse_args()
    print(analyze(args.root,args.reference))
