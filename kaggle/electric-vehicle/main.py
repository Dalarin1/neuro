import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
import catboost as cat
import optuna

# нет Null нигде 
df = pd.read_csv("train.csv")
df = df.drop("id", axis=1)  # useless column

X = df.drop("Will_Buy_EV", axis=1)
y = df["Will_Buy_EV"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.1, random_state=42
)

cat_features = [
    "Gender",
    "City_Type",
    "Current_Car_Type",
    "Home_Charging_Possible",
    "Subsidy_Available",
    "Range_Anxiety_Level",
]

train_pool = cat.Pool(X_train, y_train, cat_features=cat_features)
val_pool = cat.Pool(X_test, y_test, cat_features=cat_features)

def objective(trial):
    params = {
        "iterations": trial.suggest_int("iterations", 500, 3000),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
        "depth": trial.suggest_int("depth", 4, 10),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1, 10, log=True),
        "bagging_temperature": trial.suggest_float("bagging_temperature", 0, 1),
        "random_strength": trial.suggest_float("random_strength", 0, 10),
        "border_count": trial.suggest_int("border_count", 32, 255),
        "random_state": 42,
        "verbose": 0,
        "early_stopping_rounds": 50,
    }
    model = cat.CatBoostClassifier(**params)
    model.fit(train_pool, eval_set=val_pool, use_best_model=True)
    preds = model.predict_proba(X_test)[:, 1]
    return float(roc_auc_score(y_test, preds))

study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=50, show_progress_bar=True)

kwarg = study.best_params

classifier = cat.CatBoostClassifier(**kwarg, verbose=100)
classifier.fit(X_train, y_train, cat_features=cat_features, eval_set=(X_test, y_test))


test_df = pd.read_csv("test.csv")
test_ids = test_df["id"]
test_df = test_df.drop("id", axis=1)
test_preds = classifier.predict_proba(test_df)[:, 1]
submission = pd.DataFrame({"id": test_ids, "Will_Buy_EV": test_preds})
submission.to_csv("submission.csv", index=False)
