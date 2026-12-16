"""Analysis fixed in protocol_xai_v1.md (sha256 in protocol_xai_v1.sha256)."""
import json, warnings
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
import shap
warnings.filterwarnings('ignore')
rng0 = np.random.default_rng(0)
C = pd.read_csv('xai_cells.csv'); F = pd.read_csv('xai_features_A.csv'); B = pd.read_csv('xai_behaviour_cells.csv')
F['day'] = F.sid.str.rsplit('_', n=1).str[0]
Fh = F[F.sid.isin(C.sid.unique())].reset_index(drop=True)
X = pd.get_dummies(Fh.drop(columns=['sid', 'day']), columns=['city'], dtype=float)
feat = list(X.columns); groups = Fh.day.values
T = {m: C.groupby('sid')[m].mean().reindex(Fh.sid).values for m in ['co2', 'nox', 'delay']}
for t in ['T1', 'T2', 'T3', 'T4']:
    for m in ['co2', 'nox', 'delay']:
        T[f'{m}_{t}'] = C[C.test == t].groupby('sid')[m].mean().reindex(Fh.sid).values
out = {}

def holm(p):
    p = np.asarray(p); o = np.argsort(p); adj = np.empty_like(p); run = 0.0
    for i, j in enumerate(o):
        run = max(run, (len(p)-i)*p[j]); adj[j] = min(1, run)
    return adj
# 1 Spearman
rows = []
for m in ['co2', 'nox', 'delay']:
    for f in feat:
        r, p = spearmanr(X[f], T[m]); rows.append({'target': m, 'feature': f, 'rho': r, 'p': p})
S = pd.DataFrame(rows); S['p_holm'] = holm(S.p.values); S.to_csv('xai_spearman.csv', index=False)
print(S.sort_values('p').head(12).round(4).to_string())

# 2 predictability, leave-one-day-out
def models():
    return {'ridge': make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
            'rf': RandomForestRegressor(500, min_samples_leaf=3, random_state=0, n_jobs=1),
            'gbm': GradientBoostingRegressor(n_estimators=200, max_depth=2, learning_rate=0.05, random_state=0)}
def lodo(model, y, Xv):
    pred = np.empty(len(y))
    for g in np.unique(groups):
        te = groups == g; model.fit(Xv[~te], y[~te]); pred[te] = model.predict(Xv[te])
        pred[te] = pred[te]
    base = np.empty(len(y))
    for g in np.unique(groups):
        te = groups == g; base[te] = y[~te].mean()
    return 1 - ((y-pred)**2).sum()/((y-base)**2).sum()
Xv = X.values.astype(float); res = []
for m in ['co2', 'nox', 'delay']:
    y = T[m]
    for name in ['ridge', 'rf', 'gbm']:
        r2 = lodo(models()[name], y, Xv)
        if name == 'rf':
            from joblib import Parallel, delayed
            ys = [rng0.permutation(y) for _ in range(200)]
            perm = Parallel(n_jobs=4)(delayed(lodo)(models()['rf'], yy, Xv) for yy in ys)  # 200 perms, see deviations file
            p = (1+np.sum(np.array(perm) >= r2))/(1+len(perm))
        else: p = np.nan
        res.append({'target': m, 'model': name, 'r2_lodo': r2, 'perm_p': p}); print(res[-1])
pd.DataFrame(res).to_csv('xai_predictability.csv', index=False)

R = pd.DataFrame(res)
# 3 explanation (only for targets where RF R2>0 and permutation p<0.05) + behaviour mechanism check (feature set B), reported for all
expl = {}
for m in ['co2', 'nox', 'delay']:
    row = R[(R.target == m) & (R.model == 'rf')].iloc[0]
    ok = (row.r2_lodo > 0) and (row.perm_p < 0.05)
    y = T[m]; rf = models()['rf'].set_params(n_jobs=4).fit(Xv, y)
    sv = np.abs(shap.TreeExplainer(rf).shap_values(Xv)).mean(0)
    rank = pd.Series(sv, index=feat).sort_values(ascending=False)
    top3 = np.zeros(len(feat)); nb = 200
    for b in range(nb):
        i = rng0.integers(0, len(y), len(y)); rb = models()['rf'].set_params(n_estimators=200, n_jobs=4).fit(Xv[i], y[i])
        sb = np.abs(shap.TreeExplainer(rb).shap_values(Xv)).mean(0); top3[np.argsort(-sb)[:3]] += 1
    expl[m] = {'predictable': bool(ok), 'shap': rank.round(4).to_dict(), 'top3_share': dict(zip(feat, (top3/nb).round(3)))}
    print(m, 'predictable', ok, rank.head(4).round(3).to_dict())
json.dump(expl, open('xai_shap.json', 'w'), indent=1)
# 4 rules
Rr = []
for lab, y in [('co2_gain', (T['co2'] < 0).astype(int)), ('delay_ok', (T['delay'] <= 10).astype(int))]:
    pred = np.empty(len(y)); maj = np.empty(len(y))
    for g in np.unique(groups):
        te = groups == g; clf = DecisionTreeClassifier(max_depth=2, min_samples_leaf=3, random_state=0).fit(Xv[~te], y[~te])
        pred[te] = clf.predict(Xv[te]); maj[te] = round(y[~te].mean())
    full = DecisionTreeClassifier(max_depth=2, min_samples_leaf=3, random_state=0).fit(Xv, y)
    from sklearn.tree import export_text
    Rr.append({'target': lab, 'share_positive': y.mean(), 'acc_tree_lodo': (pred == y).mean(), 'acc_majority_lodo': (maj == y).mean()})
    print(Rr[-1]); print(export_text(full, feature_names=feat))
pd.DataFrame(Rr).to_csv('xai_rules.csv', index=False)
# 5 mechanism check
Bm = B.groupby('sid')[['override_share', 'visible_veh', 'pred_gain', 'hold_len']].mean().reindex(Fh.sid)
rows = []
for m in ['co2', 'nox', 'delay']:
    for f in Bm.columns:
        ok = Bm[f].notna().values; r, p = spearmanr(Bm[f][ok], T[m][ok]); rows.append({'target': m, 'feature': f, 'rho': r, 'p': p, 'n': int(ok.sum())})
Mb = pd.DataFrame(rows); Mb['p_holm'] = holm(Mb.p.values); Mb.to_csv('xai_mechanism.csv', index=False); print(Mb.round(4).to_string())
# descriptive spread of the outcome across recordings
D = pd.DataFrame({m: T[m] for m in ['co2', 'nox', 'delay']}); print(D.describe().round(2))
D.assign(sid=Fh.sid.values).to_csv('xai_outcomes_by_recording.csv', index=False)
print('DONE')
