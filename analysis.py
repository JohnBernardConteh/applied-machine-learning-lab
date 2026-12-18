"""Reproducible experiments for the three coursework tasks. Run from any directory."""
from pathlib import Path
import json
import warnings
import numpy as np
import pandas as pd
import joblib
import sklearn
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.dummy import DummyRegressor, DummyClassifier
from sklearn.linear_model import LinearRegression, Ridge, LogisticRegression
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import (GroupShuffleSplit, GroupKFold, StratifiedGroupKFold,
                                     GridSearchCV, cross_val_predict)
from sklearn.metrics import (mean_absolute_error, root_mean_squared_error, r2_score,
    accuracy_score, balanced_accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, brier_score_loss, confusion_matrix,
    silhouette_score, davies_bouldin_score, adjusted_rand_score)
from sklearn.cluster import KMeans, AgglomerativeClustering, MeanShift, estimate_bandwidth
from sklearn.decomposition import PCA
from sklearn.inspection import permutation_importance
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
DATA, OUT = ROOT / 'data', ROOT / 'artifacts'
SEED = 42
OUT.mkdir(exist_ok=True)

def save(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=2, allow_nan=False, default=lambda x: x.item()), encoding='utf-8')

def load(name, target=None):
    raw = pd.read_csv(DATA / name)
    audit = {'raw_rows': len(raw), 'duplicate_rows': int(raw.duplicated().sum()), 'missing': raw.isna().sum().to_dict()}
    d = raw.drop_duplicates().reset_index(drop=True)
    if target and d[target].isna().any():
        raise ValueError('Missing targets must be resolved before training')
    audit['rows'] = len(d)
    return d, audit

def reg_metrics(y, pred):
    return {'MAE': mean_absolute_error(y, pred), 'RMSE': root_mean_squared_error(y, pred), 'R2': r2_score(y, pred)}

def regression():
    d, audit = load('houseprice_data.csv', 'price')
    X, y = d.drop(columns='price'), d.price
    groups = pd.util.hash_pandas_object(X, index=False)
    dev, test = next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=SEED).split(X,y,groups))
    tr0, cal0 = next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=SEED+1).split(X.iloc[dev],y.iloc[dev],groups.iloc[dev]))
    train, cal = dev[tr0], dev[cal0]
    assert not set(groups.iloc[train]) & set(groups.iloc[test])
    assert not set(groups.iloc[cal]) & set(groups.iloc[test])
    cv = GroupKFold(5)
    base = ['sqft_living']
    two = base + ['grade']
    full = [c for c in X if c != 'sqft_above'] # living = above + basement; avoid exact redundancy
    def linear(cols, ridge=False):
        cat = ['zipcode'] if 'zipcode' in cols else []
        num = [c for c in cols if c not in cat]
        pre = ColumnTransformer([('numeric', StandardScaler(),num), ('zip',OneHotEncoder(handle_unknown='ignore',sparse_output=False),cat)])
        return Pipeline([('pre',pre),('model',Ridge() if ridge else LinearRegression())])
    tree = Pipeline([('pre',ColumnTransformer([('numeric','passthrough',[c for c in full if c!='zipcode']),('zip',OneHotEncoder(handle_unknown='ignore',sparse_output=False),['zipcode'])])),('model',HistGradientBoostingRegressor(random_state=SEED,max_iter=180))])
    specs = [
        ('Median baseline',DummyRegressor(strategy='median'),{}),
        ('Linear: living area',linear(base),{}),
        ('Linear: area + grade',linear(two),{}),
        ('Linear: extended',linear(full),{}),
        ('Ridge: extended',linear(full,True),{'model__alpha':[.1,1,10,100]}),
        ('Gradient boosting',tree,{'model__max_leaf_nodes':[15,31], 'model__l2_regularization':[1,10]})]
    rows=[]; fitted={}
    for name, model, params in specs:
        grid=GridSearchCV(model,params,cv=cv,scoring='neg_mean_absolute_error',n_jobs=1)
        grid.fit(X.iloc[train],y.iloc[train],groups=groups.iloc[train])
        fitted[name]=grid.best_estimator_
        pred=grid.predict(X.iloc[test])
        rows.append({'model':name,'CV MAE':-grid.best_score_,'CV MAE SD':grid.cv_results_['std_test_score'][grid.best_index_],**reg_metrics(y.iloc[test],pred),'parameters':grid.best_params_})
        print(name, rows[-1],flush=True)
    best=min(rows,key=lambda r:r['CV MAE'])['model']; model=fitted[best]
    # Split conformal: fit on train only; calibrate on separate held-out rows.
    errors=np.abs(y.iloc[cal].to_numpy()-model.predict(X.iloc[cal]))
    q=float(np.sort(errors)[min(len(errors)-1,int(np.ceil((len(errors)+1)*.9))-1)])
    pred=model.predict(X.iloc[test]); truth=y.iloc[test].to_numpy()
    lower=np.maximum(0,pred-q); upper=pred+q
    bands=pd.qcut(truth,4,duplicates='drop')
    residual=pd.DataFrame({'actual':truth,'prediction':pred,'error':pred-truth,'price_band':bands.astype(str),'covered':(truth>=lower)&(truth<=upper)})
    by_band=residual.groupby('price_band',observed=True).agg(n=('error','size'),MAE=('error',lambda v: abs(v).mean()),bias=('error','mean'),coverage=('covered','mean')).reset_index()
    perm=permutation_importance(model,X.iloc[test],y.iloc[test],scoring='neg_mean_absolute_error',n_repeats=3,random_state=SEED,n_jobs=1)
    importances=pd.DataFrame({'feature':X.columns,'MAE increase':perm.importances_mean,'SD':perm.importances_std}).sort_values('MAE increase',ascending=False)
    audit.update(train=len(train),calibration=len(cal),test=len(test))
    save('regression.json',{'audit':audit,'models':rows,'selected':best,'interval_half_width':q,'test_coverage':float(residual.covered.mean()),'bands':by_band.to_dict('records'),'importance':importances.to_dict('records'),'defaults':X.iloc[train].median().to_dict(),'ranges':{c:[float(X.iloc[train][c].min()),float(X.iloc[train][c].max())] for c in X},'zipcodes':sorted(X.iloc[train].zipcode.unique().tolist())})
    residual.sample(min(900,len(residual)),random_state=SEED).drop(columns='price_band').to_csv(OUT/'regression_predictions.csv',index=False)
    joblib.dump(model,OUT/'regression.joblib',compress=3)

def clustering():
    d,audit=load('country_data.csv'); X=d.drop(columns='country')
    if X.isna().any().any(): raise ValueError('Unexpected missing country indicators')
    def transform(frame,log=True):
        a=frame.copy()
        if log:
            for c in ['income','gdpp']:
                if c in a: a[c]=np.log1p(a[c])
        return StandardScaler().fit_transform(a)
    Z=transform(X)
    def measure(z,labels):
        k=len(np.unique(labels))
        return {'k':k,'silhouette':float(silhouette_score(z,labels)) if 1<k<len(z) else None,
                'DB index':float(davies_bouldin_score(z,labels)) if 1<k<len(z) else None,
                'smallest cluster':int(pd.Series(labels).value_counts().min())}
    rows=[]; labelsets={}
    for k in range(2,7):
        for name, model in [('K-means',KMeans(n_clusters=k,n_init=30,random_state=SEED)),('Ward',AgglomerativeClustering(n_clusters=k))]:
            labels=model.fit_predict(Z); key=f'{name} k={k}'; labelsets[key]=labels
            # Compare refitted subset labels with full clustering on shared countries.
            scores=[]
            for i in range(20):
                idx=np.random.default_rng(SEED+i).choice(len(Z),int(.8*len(Z)),replace=False)
                sub=clone(model).fit_predict(transform(X.iloc[idx]))
                scores.append(adjusted_rand_score(labels[idx],sub))
            rows.append({'model':key,**measure(Z,labels),'stability ARI':float(np.mean(scores)),'stability SD':float(np.std(scores))})
    bw=estimate_bandwidth(Z,quantile=.25)
    labels=MeanShift(bandwidth=bw).fit_predict(Z)
    rows.append({'model':'Mean shift (comparison)',**measure(Z,labels),'stability ARI':None,'stability SD':None})
    # Predeclared eligibility: at least 5 countries per cluster; choose highest silhouette among K-means/Ward.
    selected=max((r for r in rows[:-1] if r['smallest cluster']>=5),key=lambda r:r['silhouette'])
    k=selected['k']; lab=labelsets[selected['model']]
    # Stable presentation IDs sorted by median child mortality, high to low.
    order=d.assign(cluster=lab).groupby('cluster').child_mort.median().sort_values(ascending=False).index
    mapping={old:f'Group {i+1}' for i,old in enumerate(order)}
    d['group']=[mapping[x] for x in lab]
    profiles=d.groupby('group')[list(X.columns)].median(); profiles.insert(0,'countries',d.groupby('group').size())
    reduced=transform(X[['gdpp','income','exports']])
    raw=transform(X,False)
    def fit_at_k(z):
        m=KMeans(n_clusters=k,n_init=30,random_state=SEED) if selected['model'].startswith('K-means') else AgglomerativeClustering(n_clusters=k)
        return m.fit_predict(z)
    sensitivity=[{'representation':'All indicators, log income/GDP','ARI vs selected':1.0}, {'representation':'Economy only (3 indicators)','ARI vs selected':adjusted_rand_score(lab,fit_at_k(reduced))},{'representation':'All indicators, no log','ARI vs selected':adjusted_rand_score(lab,fit_at_k(raw))}]
    pca=PCA(n_components=2); coords=pca.fit_transform(Z); d['PC1']=coords[:,0];d['PC2']=coords[:,1]
    d.to_csv(OUT/'country_clusters.csv',index=False)
    save('clustering.json',{'audit':audit,'models':rows,'selected':selected['model'],'profiles':profiles.reset_index().to_dict('records'),'PCA explained variance':pca.explained_variance_ratio_.tolist(),'sensitivity':sensitivity})

def cls_metrics(y,p,t=.5):
    pred=(p>=t).astype(int)
    return {'accuracy':accuracy_score(y,pred),'balanced accuracy':balanced_accuracy_score(y,pred),'precision':precision_score(y,pred,zero_division=0),'recall':recall_score(y,pred,zero_division=0),'F1':f1_score(y,pred,zero_division=0),'ROC AUC':roc_auc_score(y,p),'AP':average_precision_score(y,p),'Brier':brier_score_loss(y,p)}

def classification():
    d,audit=load('nba_rookie_data.csv','TARGET_5Yrs')
    assert set(d.TARGET_5Yrs)=={0,1}
    X=d.drop(columns=['Name','TARGET_5Yrs']); y=d.TARGET_5Yrs
    groups=d.Name.str.strip().str.casefold()
    split=StratifiedGroupKFold(5,shuffle=True,random_state=SEED)
    train,test=next(split.split(X,y,groups))
    assert not set(groups.iloc[train]) & set(groups.iloc[test])
    cv=StratifiedGroupKFold(5,shuffle=True,random_state=SEED+1)
    sets={'Scoring':['Points Per Game','Field Goal Percent','3 Point Percent','Free Throw Percent'],
          'Balanced':['Games Played','Minutes Played','Points Per Game','Assists','Turnovers','Rebounds','Steals','Blocks','Field Goal Percent','3 Point Percent','Free Throw Percent'],
          'All':list(X.columns)}
    def pipe(model,cols):
        return Pipeline([('pre',ColumnTransformer([('stats',Pipeline([('impute',SimpleImputer(strategy='median',add_indicator=True)),('scale',StandardScaler())]),cols)])),('model',model)])
    specs=[('Logistic regression',LogisticRegression(max_iter=2000,random_state=SEED),{'model__C':[.01,.1,1,10]}),
           ('Gaussian naive Bayes',GaussianNB(),{'model__var_smoothing':[1e-9,1e-4,.01,.1]}),
           ('Neural network',MLPClassifier(random_state=SEED,max_iter=500,early_stopping=True,n_iter_no_change=20,validation_fraction=.15),{'model__hidden_layer_sizes':[(16,),(32,16)],'model__alpha':[.001,.1]})]
    rows=[]; fit={}; cv_rows=[]
    baseline=DummyClassifier(strategy='prior').fit(X.iloc[train],y.iloc[train])
    bp=baseline.predict_proba(X.iloc[test])[:,1]
    rows.append({'model':'Prior baseline','features':'None','CV ROC AUC':.5,'CV ROC AUC SD':0.,**cls_metrics(y.iloc[test],bp)})
    predictions=pd.DataFrame({'actual':y.iloc[test].to_numpy(),'Prior baseline':bp})
    for name,model,params in specs:
        family=[]
        for feat,cols in sets.items():
            grid=GridSearchCV(pipe(clone(model),cols),params,cv=cv,scoring='roc_auc',n_jobs=1)
            grid.fit(X.iloc[train],y.iloc[train],groups=groups.iloc[train])
            row={'model':name,'features':feat,'CV ROC AUC':grid.best_score_,'CV ROC AUC SD':grid.cv_results_['std_test_score'][grid.best_index_],'parameters':grid.best_params_}
            cv_rows.append(row); family.append((row,grid.best_estimator_))
        row,est=max(family,key=lambda t:t[0]['CV ROC AUC'])
        fit[name]=est
        p=est.predict_proba(X.iloc[test])[:,1]; predictions[name]=p
        rows.append({**row,**cls_metrics(y.iloc[test],p)})
        print(rows[-1],flush=True)
    best=max(rows[1:],key=lambda r:r['CV ROC AUC'])['model']; model=fit[best]
    # OOF probabilities with already selected hyperparameters; threshold choice is development-only.
    oof=cross_val_predict(model,X.iloc[train],y.iloc[train],groups=groups.iloc[train],cv=cv,method='predict_proba')[:,1]
    thresholds=np.arange(.1,.91,.02)
    threshold=float(max(thresholds,key=lambda t:balanced_accuracy_score(y.iloc[train],oof>=t)))
    p=predictions[best].to_numpy(); truth=y.iloc[test].to_numpy()
    # Cluster bootstrap by player name for descriptive test uncertainty.
    testgroups=groups.iloc[test].to_numpy(); unique=np.unique(testgroups); ix={g:np.flatnonzero(testgroups==g) for g in unique}
    rng=np.random.default_rng(SEED); aucs=[]
    for _ in range(1000):
        ind=np.concatenate([ix[g] for g in rng.choice(unique,len(unique),replace=True)])
        if len(np.unique(truth[ind]))==2: aucs.append(roc_auc_score(truth[ind],p[ind]))
    perm=permutation_importance(model,X.iloc[test],y.iloc[test],scoring='roc_auc',n_repeats=5,random_state=SEED)
    importance=pd.DataFrame({'feature':X.columns,'AUC decrease':perm.importances_mean,'SD':perm.importances_std}).sort_values('AUC decrease',ascending=False)
    corr=X.assign(target=y).corr(method='spearman').target.drop('target').sort_values(key=abs,ascending=False)
    audit.update(train=len(train),test=len(test),positive_rate=float(y.mean()),test_positive_rate=float(y.iloc[test].mean()),unique_names=int(groups.nunique()))
    save('classification.json',{'audit':audit,'models':rows,'cv_features':cv_rows,'selected':best,'threshold':threshold,'threshold_metrics':cls_metrics(truth,p,threshold),'auc_ci':np.quantile(aucs,[.025,.975]).tolist(),'importance':importance.to_dict('records'),'correlation':corr.to_dict(),'defaults':X.iloc[train].median().to_dict(),'ranges':{c:[float(X.iloc[train][c].min()),float(X.iloc[train][c].max())] for c in X}})
    predictions.to_csv(OUT/'classification_predictions.csv',index=False)
    joblib.dump(model,OUT/'classification.joblib',compress=3)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('task',nargs='?',choices=['regression','clustering','classification','all'],default='all')
    args=parser.parse_args()
    with threadpool_limits(limits=2):
        for task in ['regression','clustering','classification']:
            if args.task in ('all',task): globals()[task]()
    save('versions.json',{'scikit-learn':sklearn.__version__,'numpy':np.__version__,'pandas':pd.__version__,'seed':SEED})
