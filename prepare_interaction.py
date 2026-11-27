from pathlib import Path
import json
src=Path('kaggle_representation_stack');dst=Path('kaggle_interaction_stack');dst.mkdir(exist_ok=True)
s=(src/'experiment.py').read_text()
s=s.replace("return {'baseline_rank':(rank,rank_test),'native_score':(prob,prob_test),'rank_plus_native':(np.column_stack([rank,prob]),np.column_stack([rank_test,prob_test]))}","return {'baseline_rank':(rank,rank_test),'nonlinear':(rank,rank_test),'linear_nonlinear_blend':(rank,rank_test)}")
s=s.replace("('native_score','rank_plus_native')","('nonlinear','linear_nonlinear_blend')")
s=s.replace("    views=representations(raw,FROZEN_NAMES)","    views=representations(raw,FROZEN_NAMES)\n    from sklearn.ensemble import HistGradientBoostingClassifier\n    def estimator(name):\n        return HistGradientBoostingClassifier(max_iter=250,max_leaf_nodes=7,max_depth=3,learning_rate=0.04,l2_regularization=100,min_samples_leaf=200,early_stopping=False,random_state=42)")
s=s.replace("m=make_pipeline(StandardScaler(),_logit_model(0.2,200,1e-5))\n            m.fit(z[tr],y[tr]); o[va]=m.decision_function(z[va])","m=estimator(name)\n            m.fit(z[tr],y[tr]); score=m.decision_function(z[va])\n            if name=='linear_nonlinear_blend':\n                linear=_logit_model(0.2,200,1e-5).fit(z[tr],y[tr])\n                score=0.9*linear.decision_function(z[va])+0.1*score\n            o[va]=score")
s=s.replace("model=make_pipeline(StandardScaler(),_logit_model(0.2,250,1e-5))\n            model.fit(views[name][0],y)\n            prediction=rankdata(model.decision_function(views[name][1]))/len(test)","model=estimator(name).fit(views[name][0],y)\n            score=model.decision_function(views[name][1])\n            if name=='linear_nonlinear_blend':\n                linear=_logit_model(0.2,250,1e-5).fit(views[name][0],y)\n                score=0.9*linear.decision_function(views[name][1])+0.1*score\n            prediction=rankdata(score)/len(test)")
s=s.replace("views['rank_plus_native'][0].shape==(4,2)","views['linear_nonlinear_blend'][0].shape==(4,1)")
(dst/'experiment.py').write_text(s)
m=json.loads((src/'kernel-metadata.json').read_text());m.update(id='akmalshahbaz/s6e11-controlled-interaction-stack',title='S6E11 Controlled Interaction Stack');(dst/'kernel-metadata.json').write_text(json.dumps(m,indent=2))
import ast;ast.parse(s)
