"""Reproducible synthetic fraud risk classification demonstration."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (confusion_matrix, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score)

FEATURES = ['log_amount','distance_km','attempts_24h','new_device','night']

def generate(n=6000, seed=42):
    rng = np.random.default_rng(seed)
    x = pd.DataFrame({'log_amount':rng.normal(4.5,1.1,n), 'distance_km':rng.exponential(35,n), 'attempts_24h':rng.poisson(2,n), 'new_device':rng.binomial(1,.15,n), 'night':rng.binomial(1,.22,n)})
    logit = -6 + .65*(x.log_amount-4.5) + .018*x.distance_km + .42*x.attempts_24h + 1.5*x.new_device + .8*x.night
    x['fraud'] = rng.binomial(1,1/(1+np.exp(-logit)))
    return x

def train(data):
    xtr,xte,ytr,yte = train_test_split(data[FEATURES],data.fraud,test_size=.25,random_state=42,stratify=data.fraud)
    model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000))
    model.fit(xtr,ytr)
    scores=model.predict_proba(xte)[:,1]
    return model,yte,scores

def evaluate(y,scores,threshold=.20):
    pred=(scores>=threshold).astype(int)
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return {'threshold':threshold,'test_records':len(y),'fraud_cases':int(sum(y)), 'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp),'precision':precision_score(y,pred,zero_division=0),'recall':recall_score(y,pred,zero_division=0),'f1':f1_score(y,pred,zero_division=0),'roc_auc':roc_auc_score(y,scores),'average_precision':average_precision_score(y,scores)}

def main():
    root=Path(__file__).resolve().parent
    data=generate()
    data.to_csv(root/'transactions.csv',index=False)
    _,y,scores=train(data)
    result=evaluate(y,scores)
    result['threshold_comparison']=[evaluate(y,scores,t) for t in [.1,.2,.5]]
    (root/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__': main()
