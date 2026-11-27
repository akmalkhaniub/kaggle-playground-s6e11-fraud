from pathlib import Path
import json, numpy as np
root=Path.cwd()
rows=[]
for folder,sub in [('kaggle_representation_stack','output_v2'),('kaggle_interaction_stack','output')]:
    report=json.loads((root/folder/sub/'experiment_report.json').read_text())
    rows.append({'experiment':folder,'baseline_confirmation_mean':float(np.mean(report['confirmation_auc']['baseline_rank'])),'candidate':report['candidate'],'candidate_confirmation_mean':float(np.mean(report['confirmation_auc'][report['candidate']])),'eligible':report['eligible_for_submission']})
(root/'score_improvement_results_2026-11-24.json').write_text(json.dumps(rows,indent=2))
p=root/'README.md'
s=p.read_text(encoding='utf-8')
s+='\nThe nonlinear experiment also completed (kernel version 1): fixed linear/nonlinear blend confirmation mean 0.9510827675 versus baseline 0.9510937955. It failed both confirmation splits and was not submitted. Both score-improvement experiments are rejected; no leaderboard increase is claimed. See `score_improvement_results_2026-11-24.json`.\n'
p.write_text(s,encoding='utf-8')
for folder in ('kaggle_representation_stack','kaggle_interaction_stack'):
    p=root/folder/'experiment.py';s=p.read_text();s=s.replace("    a=np.array([0.01,0.2,0.8,0.99])","    margins=np.array([-4.,-1.,2.,7.])\n    assert np.array_equal(native_scores(margins),margins)\n    try: native_scores(np.array([float('inf')]))\n    except ValueError: pass\n    else: raise AssertionError('Nonfinite native score accepted')\n    a=np.array([0.01,0.2,0.8,0.99])");p.write_text(s)
print(json.dumps(rows,indent=2))
