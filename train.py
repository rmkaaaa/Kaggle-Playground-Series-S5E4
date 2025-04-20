import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

DATA = Path("data")
SEED = 42




def read(name):
    return pd.read_csv(DATA / f"{name}.csv")


def unique(ids):
    if ids.empty or ids.isna().any() or not ids.is_unique:
        raise ValueError("Expected unique nonempty keys")


def finite(values):
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite result")


LENGTH = "Episode_Length_minutes"
TARGET = "Listening_Time_minutes"


def features(df):
    x = df.drop(columns=["id", TARGET], errors="ignore").copy()
    x["episode"] = x.pop("Episode_Title").str.extract(r"(\d+)", expand=False).astype(float)
    for col in ["Guest_Popularity_percentage", "Host_Popularity_percentage"]:
        x[col] = x[col].where(x[col].between(0, 100))
    x["unknown_guest"] = x.Guest_Popularity_percentage.isna().astype(int)
    x["ad_rate"] = 60 * x.Number_of_Ads / x[LENGTH].clip(lower=1)
    return x


def encode(x, z):
    cats = list(x.select_dtypes("object"))
    for col in cats:
        levels = x[col].dropna().unique()
        for frame in [x, z]:
            codes = pd.Categorical(frame[col], categories=levels).codes
            frame[col] = np.where(codes < 0, np.nan, codes)
    return cats


def boost(x, y, z, cats, leaves):
    model = HistGradientBoostingRegressor(categorical_features=cats, max_leaf_nodes=leaves,
                                          max_iter=100, random_state=SEED)
    return model.fit(x, y).predict(z)


def candidates(train, future):
    y = train[TARGET]
    yield "mean", np.full(len(future), y.mean())
    fill = train[LENGTH].median()
    model = LinearRegression().fit(train[[LENGTH]].fillna(fill), y)
    yield "length", model.predict(future[[LENGTH]].fillna(fill))
    x, z = features(train), features(future)
    cats = encode(x, z)
    yield "numeric", boost(x.drop(columns=cats), y, z.drop(columns=cats), [], 12)
    yield "full", boost(x, y, z, cats, 12)
    yield "wide", boost(x, y, z, cats, 31)


def score(y, p):
    finite(p)
    return dict(rmse=np.sqrt(np.mean((y - p)**2)), mae=np.mean(np.abs(y - p)))


def submit(test, pred):
    sample = read("sample_submission")
    if not sample.id.equals(test.id):
        raise ValueError("Order mismatch")
    finite(pred)
    sample[TARGET] = pred
    sample.to_csv("submission.csv", index=False)


def main():
    df, test = read("train"), read("test")
    unique(df.id)
    unique(test.id)
    train, valid = train_test_split(df, test_size=.2, random_state=SEED)
    results = {k: score(valid[TARGET], p) for k, p in candidates(train, valid)}
    scores = pd.DataFrame(results).T
    print(scores, flush=True)
    scores.to_csv("scores.csv")
    best = scores.rmse.idxmin()
    submit(test, next(p for k, p in candidates(df, test) if k == best))


if __name__ == "__main__":
    main()
