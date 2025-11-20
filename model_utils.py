import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
try:
    from xgboost import XGBClassifier
    _HAS_XGB = True
except:
    XGBClassifier = None
    _HAS_XGB = False

from sklearn.metrics import f1_score, classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE
from sklearn.pipeline import Pipeline

def train_and_evaluate(X, y, preprocessor, random_state=42, use_smote=False):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, stratify=y, test_size=0.2, random_state=random_state)

    if use_smote:
        sm = SMOTE(random_state=random_state)
        X_train, y_train = sm.fit_resample(X_train, y_train)

    results = {}

    models = {
        'logreg': LogisticRegression(max_iter=1000, class_weight='balanced'),
        'rf': RandomForestClassifier(n_estimators=200, class_weight='balanced')
    }

    if _HAS_XGB:
        models['xgb'] = XGBClassifier(eval_metric="logloss")

    for name, clf in models.items():
        pipe = Pipeline([
            ('pre', preprocessor),
            ('clf', clf)
        ])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        f1 = f1_score(y_test, preds)

        results[name] = {
            'pipeline': pipe,
            'f1': f1,
            'report': classification_report(y_test, preds),
            'confusion_matrix': confusion_matrix(y_test, preds).tolist()
        }

    best = max(results, key=lambda m: results[m]['f1'])
    return best, results[best], results

def save_model(model, path):
    joblib.dump(model, path)
