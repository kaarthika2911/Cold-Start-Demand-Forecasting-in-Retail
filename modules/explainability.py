import shap

def explain_model(model, X_train, X_future, features):
    explainer = shap.Explainer(model, X_train, feature_names=features)
    shap_values = explainer(X_future, check_additivity=False)
    return shap_values

def interpret_shap(shap_values, X_sample, features, prediction, top_n=5):
    shap_dict = dict(zip(features, shap_values.values[0]))
    contrib_pct = {f: (val / prediction) * 100 for f, val in shap_dict.items()}
    top_feats = sorted(contrib_pct.items(), key=lambda x: abs(x[1]), reverse=True)[:top_n]
    driver_summary = ", ".join([f"{f} {'↑' if v>0 else '↓'}{abs(v):.1f}%" for f, v in top_feats])
    explanation = f"For week {X_sample['week_start'].iloc[0].date()}, forecast is {prediction:.2f} units. "
    explanation += "Drivers: " + "; ".join([f"{f} {'increased' if v>0 else 'decreased'} demand by {abs(v):.1f}%" for f, v in top_feats])
    return driver_summary, explanation
