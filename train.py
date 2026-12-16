import pandas as pd, numpy as np, joblib, json
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import recall_score, precision_score, f1_score, roc_auc_score
from sklearn.inspection import permutation_importance
from imblearn.over_sampling import SMOTE

# 1. Load + clean
df = pd.read_csv("cs-training.csv", index_col=0)
df["MonthlyIncome"] = df["MonthlyIncome"].fillna(df["MonthlyIncome"].median())
df["NumberOfDependents"] = df["NumberOfDependents"].fillna(0)
print("Rows:", len(df))
print("Default rate %:", round(df["SeriousDlqin2yrs"].mean() * 100, 2))

X = df.drop("SeriousDlqin2yrs", axis=1)
y = df["SeriousDlqin2yrs"]

# 2. Split BEFORE any resampling (SMOTE only touches training data)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

results = []
def report(name, model):
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    r = {"model": name,
         "recall": round(recall_score(y_test, pred), 3),
         "precision": round(precision_score(y_test, pred), 3),
         "f1": round(f1_score(y_test, pred), 3),
         "roc_auc": round(roc_auc_score(y_test, proba), 3)}
    print(r)
    results.append(r)

# 3. Baseline
lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
lr.fit(X_train, y_train)
report("LogReg baseline", lr)

# 4. Random Forest: no resampling vs SMOTE vs class weights
rf_args = dict(n_estimators=100, max_depth=12, min_samples_leaf=5, n_jobs=-1, random_state=42)
rf_plain = RandomForestClassifier(**rf_args).fit(X_train, y_train)
report("RF no resampling", rf_plain)

X_res, y_res = SMOTE(random_state=42).fit_resample(X_train, y_train)
rf_smote = RandomForestClassifier(**rf_args).fit(X_res, y_res)
report("RF + SMOTE", rf_smote)

rf_cw = RandomForestClassifier(class_weight="balanced", **rf_args).fit(X_train, y_train)
report("RF + class weights", rf_cw)

# 5. Gradient boosting (same family as XGBoost/LightGBM) - this is the deployed model
gb = HistGradientBoostingClassifier(class_weight="balanced", random_state=42).fit(X_train, y_train)
report("GradBoost + class weights", gb)

# 6. Cost-based threshold: assume missed default = 5x cost of a false alarm.
# Threshold is chosen on a validation split, NOT the test set.
X_tr, X_val, y_tr, y_val = train_test_split(
    X_train, y_train, test_size=0.2, random_state=1, stratify=y_train)
gb_val = HistGradientBoostingClassifier(class_weight="balanced", random_state=42).fit(X_tr, y_tr)

def cost(y_true, proba, t, fn_cost=5, fp_cost=1):
    pred = (proba >= t).astype(int)
    fn = int(((pred == 0) & (y_true == 1)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    return fn * fn_cost + fp * fp_cost

p_val = gb_val.predict_proba(X_val)[:, 1]
best_t = float(min(np.arange(0.05, 0.96, 0.05), key=lambda t: cost(y_val, p_val, t)))
p_test = gb.predict_proba(X_test)[:, 1]
cost_05 = cost(y_test, p_test, 0.5)
cost_best = cost(y_test, p_test, best_t)
print("Best threshold:", round(best_t, 2))
print("Test cost at 0.5:", cost_05, "| at best threshold:", cost_best)
print("Cost reduction %:", round((cost_05 - cost_best) / cost_05 * 100, 1))

# 7. Feature importance (permutation, works for any model)
pi = permutation_importance(gb, X_test.sample(10000, random_state=0),
                            y_test.loc[X_test.sample(10000, random_state=0).index],
                            scoring="roc_auc", n_repeats=3, random_state=0, n_jobs=-1)
importances = dict(zip(X.columns, pi.importances_mean.round(4).tolist()))
print("Top features:", sorted(importances.items(), key=lambda kv: -kv[1])[:3])

# 8. Save
joblib.dump(gb, "model.joblib", compress=3)
json.dump({"results": results, "features": list(X.columns),
           "importances": importances, "threshold": best_t,
           "cost_at_0.5": cost_05, "cost_at_best": cost_best},
          open("results.json", "w"), indent=2)
print("Saved.")