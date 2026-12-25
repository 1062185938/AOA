"""Extend the frozen S6D protocol without rerunning validation or the original seeds."""

from pathlib import Path

import numpy as np

from train_s6d import Experiment,read_json,read_npz,write_json

plan=read_json('run01/locked_plan.json')
assert np.isclose(plan['beta'],.04) and plan['gamma']==1 and plan['floor_q']==.2
exp=Experiment('config_expand.json')
assert exp.cfg['gamma']==plan['gamma'] and exp.cfg['lambda_h']==plan['direction_loss_weight']
prior=read_json('run01/training_complete.json')
assert len(prior['rows'])==18 and {r['seed'] for r in prior['rows']}=={10,11,12}
for key,value in read_npz('run01/split_indices.npz').items():
    np.testing.assert_array_equal(value,read_npz(exp.root/'split_indices.npz')[key])
write_json(exp.root/'locked_plan.json',plan)
exp.formal(plan['floor_q'])
fresh=read_json(exp.root/'training_complete.json')
for key,value in read_npz('run01/pair_weights.npz').items():
    np.testing.assert_array_equal(value,read_npz(exp.root/'pair_weights.npz')[key])
assert len(fresh['rows'])==42 and {r['seed'] for r in fresh['rows']}==set(range(13,20))
write_json(exp.root/'combined_manifest.json',dict(rows=prior['rows']+fresh['rows'],
           archived=18,new_training=42,validation_rerun=False))
