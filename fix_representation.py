from pathlib import Path
p=Path('kaggle_representation_stack/experiment.py')
s=p.read_text()
s=s.replace('probability_logits(raw[n][0])','native_scores(raw[n][0])').replace('probability_logits(raw[n][1])','native_scores(raw[n][1])')
anchor='def representations(raw,names):'
s=s.replace(anchor,"def native_scores(values):\n    values=np.asarray(values,dtype=float)\n    if not np.isfinite(values).all(): raise ValueError('Nonfinite native scores')\n    return values\n\n\n"+anchor)
s=s.replace("'probability'","'native_score'").replace("'rank_plus_probability'","'rank_plus_native'")
s=s.replace("    views=representations(raw,FROZEN_NAMES)","    views=representations(raw,FROZEN_NAMES)\n    from sklearn.pipeline import make_pipeline\n    from sklearn.preprocessing import StandardScaler\n    def evaluate(name,seed):\n        if name=='baseline_rank': return cv_auc(views[name][0],y,0.2,seed,200,1e-5)\n        z=views[name][0]; o=np.zeros(len(y))\n        for tr,va in StratifiedKFold(5,shuffle=True,random_state=seed).split(z,y):\n            m=make_pipeline(StandardScaler(),_logit_model(0.2,200,1e-5))\n            m.fit(z[tr],y[tr]); o[va]=m.decision_function(z[va])\n        score=float(roc_auc_score(y,o)); print(name,seed,score); return score")
s=s.replace('cv_auc(z,y,0.2,17,200,1e-5)','evaluate(name,17)').replace('cv_auc(views[name][0],y,0.2,seed,200,1e-5) for seed','evaluate(name,seed) for seed')
s=s.replace('prediction=fit_test(*views[name],y,0.2)',"if name=='baseline_rank': prediction=fit_test(*views[name],y,0.2)\n        else:\n            model=make_pipeline(StandardScaler(),_logit_model(0.2,250,1e-5))\n            model.fit(views[name][0],y)\n            prediction=rankdata(model.decision_function(views[name][1]))/len(test)")
p.write_text(s)
import ast
ast.parse(s)
