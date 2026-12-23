"""Reproduce the original notebook and audit temporal/geographic generalization.
Usage: python scripts/review_validation.py data/yield_df.csv
"""
from median_reference import predict_median
import argparse, ast, json
from pathlib import Path
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split, GroupShuffleSplit, GroupKFold
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.tree import DecisionTreeRegressor

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('csv', type=Path, help='Original Kaggle yield_df.csv')
parser.add_argument("--country-folds", type=Path, help="Run five country folds and write CSV outputs to this directory")
args = parser.parse_args()
n=json.loads((ROOT / 'notebooks/1_EDA_Problem_Tanimi.ipynb').read_text(encoding='utf-8'))
for c in n['cells']:
    if c['cell_type']=='code' and 'country_to_continent = {' in ''.join(c['source']):
        for s in ast.parse(''.join(c['source'])).body:
            if isinstance(s,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='country_to_continent' for t in s.targets):
                country_mapping=ast.literal_eval(s.value)

raw=pd.read_csv(args.csv).drop(columns=['Unnamed: 0'], errors='ignore')
df=raw.drop_duplicates().reset_index(drop=True)
df['Continent']=df.Area.map(country_mapping).fillna('Other')
df['Rain_Temp_Ratio']=df.average_rain_fall_mm_per_year/df.avg_temp
df['Temp_Category']=np.select([df.avg_temp<15,df.avg_temp<=25],['Cool','Mild'],default='Hot')
print('RAW',raw.shape,'duplicates',raw.duplicated().sum(),'cleaned',df.shape,'mean yield',raw['hg/ha_yield'].mean(),'countries',df.Area.nunique(),'years',df.Year.min(),df.Year.max(),flush=True)
print('continent_counts',df.Continent.value_counts().to_dict(),'unique country/crop/year groups',df.groupby(['Area','Item','Year']).ngroups,flush=True)
X=pd.get_dummies(df.drop(columns=['Area','Year','hg/ha_yield']),columns=['Item','Continent','Temp_Category'],drop_first=True).astype(float)
y=df['hg/ha_yield']
def validate_country_folds(output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    memberships = []
    out_of_fold = pd.DataFrame(index=df.index, columns=["median", "xgb"], dtype=float)
    visits = np.zeros(len(df), dtype=int)
    splits = GroupKFold(n_splits=5).split(X, y, groups=df.Area)
    for fold, (train_idx, test_idx) in enumerate(splits, start=1):
        train = df.iloc[train_idx]
        test = df.iloc[test_idx]
        countries = sorted(test.Area.unique())
        assert set(train.Area).isdisjoint(countries)
        visits[test_idx] += 1
        memberships.extend({"fold": fold, "country": country} for country in countries)
        median, fallback = predict_median(train, test[["Item", "Continent"]])
        model = xgb.XGBRegressor(n_estimators=1000, learning_rate=.05,
                                 max_depth=7, random_state=42, n_jobs=4)
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        xgb_pred = model.predict(X.iloc[test_idx])
        out_of_fold.loc[test.index, "median"] = median
        out_of_fold.loc[test.index, "xgb"] = xgb_pred
        rows.append({
            "fold": fold, "countries": len(countries), "rows": len(test),
            "median_mae_kg_da": mean_absolute_error(y.iloc[test_idx], median) / 100,
            "xgb_mae_kg_da": mean_absolute_error(y.iloc[test_idx], xgb_pred) / 100,
            "median_fallback": fallback,
        })
        print(rows[-1], flush=True)

    assert np.all(visits == 1) and not out_of_fold.isna().any().any()
    assert len(memberships) == df.Area.nunique()
    errors = out_of_fold.sub(y, axis=0).abs().div(100)
    print("Pooled row MAE", errors.mean().to_dict(), flush=True)
    print("Equal-country MAE", errors.groupby(df.Area).mean().mean().to_dict(), flush=True)
    pd.DataFrame(rows).to_csv(output_dir / "country_cv_scores.csv", index=False, float_format="%.4f")
    pd.DataFrame(memberships).to_csv(output_dir / "country_cv_membership.csv", index=False)


if args.country_folds:
    validate_country_folds(args.country_folds)
    raise SystemExit(0)

train,test=train_test_split(np.arange(len(df)),test_size=.2,random_state=42)
m=xgb.XGBRegressor();m.load_model(ROOT / 'models/xgb_agriculture_model.json')
assert list(X.columns)==m.get_booster().feature_names
def scores(y,p):return {'MAE_hg_ha':round(mean_absolute_error(y,p),2),'MAE_kg_da':round(mean_absolute_error(y,p)/100,2),'R2':round(r2_score(y,p),4)}
def compare(a, b, prediction):
    reference, fallback = predict_median(df.iloc[a], df.iloc[b][["Item", "Continent"]])
    truth = y.iloc[b]
    assert reference.index.equals(truth.index)
    base = mean_absolute_error(truth, reference)
    gain = 100 * (1 - mean_absolute_error(truth, prediction) / base)
    print("Median", scores(truth, reference), "fallback", fallback, "MAE reduction %", round(gain, 2))
    errors = df.iloc[b][["Item"]].copy()
    errors["median"] = (truth - reference).abs() / 100
    errors["xgb"] = (truth - prediction).abs() / 100
    print(errors.groupby("Item").mean().round(2))

compare(train, test, m.predict(X.iloc[test]))
print('saved model random test',scores(y.iloc[test],m.predict(X.iloc[test])),flush=True)
g=['Area','Item','Year']
gtrain=pd.MultiIndex.from_frame(df.iloc[train][g])
gtest=pd.MultiIndex.from_frame(df.iloc[test][g])
print('test rows within same country/crop/year as train',int(gtest.isin(gtrain).sum()),'of',len(test),flush=True)
splits={'time 1990-2008 vs 2009-2013':(np.where(df.Year<=2008)[0],np.where(df.Year>2008)[0]),'held-out countries':next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=42).split(X,y,groups=df.Area))}
for label,(a,b) in splits.items():
    print('SPLIT',label,'n',len(a),len(b), 'countries',df.iloc[a].Area.nunique(),df.iloc[b].Area.nunique(),flush=True)
    for name,model in [('Decision Tree',DecisionTreeRegressor(random_state=42)),('XGBoost',xgb.XGBRegressor(n_estimators=1000,learning_rate=.05,max_depth=7,random_state=42,n_jobs=4))]:
        model.fit(X.iloc[a],y.iloc[a])
        print(name,scores(y.iloc[b],model.predict(X.iloc[b])),flush=True)
        if name == "XGBoost":
            compare(a, b, model.predict(X.iloc[b]))
