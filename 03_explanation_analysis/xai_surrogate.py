import numpy as np, pandas as pd, warnings
from sklearn.tree import DecisionTreeRegressor, export_text
warnings.filterwarnings('ignore')
P=pd.read_parquet('xai_vehicle_pairs.parquet'); P['day']=P.sid.str.rsplit('_',n=1).str[0]
days=sorted(P.day.unique()); y=P.dco2.values; dd=P.day.values
def cv(feat,depth,leaf=2000):
    X=P[feat].values; pred=np.empty(len(P)); bp=np.empty(len(P))
    for d in days:
        te=dd==d; m=DecisionTreeRegressor(max_depth=depth,min_samples_leaf=leaf,random_state=0).fit(X[~te],y[~te]); pred[te]=m.predict(X[te]); bp[te]=y[~te].mean()
    r2=1-((y-pred)**2).sum()/((y-bp)**2).sum()
    dec=pd.qcut(pd.Series(pred).rank(method='first'),10,labels=False)
    top=y[dec==0].sum()/y.sum(); return r2,top
for feat in (['b_timeloss'],['b_stop'],['b_timeloss','b_stop'],['b_timeloss','b_stop','b_stopped_s','b_speed']):
    for dep in (2,3,4):
        r2,top=cv(feat,dep); print(feat,dep,round(r2,4),round(top,3))
X=P[['b_timeloss','b_stop']].values; m=DecisionTreeRegressor(max_depth=3,min_samples_leaf=2000,random_state=0).fit(X,y)
print(export_text(m,feature_names=['b_timeloss','b_stop']))
# noise ceiling
w=P.pivot_table(index=['sid','vid','test'],columns='cell_seed',values='dco2'); c=w.corr(); print(c.round(3))
