import pandas as pd
from model_pipeline import load_model, prepare_data, FEATURES

bundle = load_model("model.joblib")
Xtr, _, train, _, _ = prepare_data("diabetic_data.csv", scaler=bundle["scaler"])
train = train.copy()
train["cluster"] = bundle["kmeans"].predict(Xtr)

pd.set_option("display.width", 200)
print(train["cluster"].value_counts().sort_index())
cols = FEATURES + ["time_in_hospital"]
print(train.groupby("cluster")[cols].mean().round(2).T)
