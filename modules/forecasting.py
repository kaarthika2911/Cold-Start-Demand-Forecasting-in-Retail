import numpy as np

def predict_future(model, X_future):
    return model.predict(X_future)

def predict_intervals(model, X, X_train, y_train, alpha=0.05):
    preds = model.predict(X)
    residuals = np.abs(y_train - model.predict(X_train))
    error = np.quantile(residuals, 1 - alpha)
    lower = preds - error
    upper = preds + error
    return lower, upper
