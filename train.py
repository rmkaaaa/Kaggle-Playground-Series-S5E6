import numpy as np
import pandas as pd
from pathlib import Path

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
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split

from sklearn.dummy import DummyClassifier
from sklearn.tree import DecisionTreeClassifier

TARGET = 'Fertilizer Name'
METRIC = 'map3'


def inputs():
    train, test, sample = map(read, ["train", "test", "sample_submission"])
    for frame in (train, test, sample):
        unique(frame.id)
    if not test.id.equals(sample.id) or train.id.isin(test.id).any():
        raise ValueError("ID mismatch")
    return train, test, sample


def split_target(train, test):
    y = train.pop(TARGET)
    if y.isna().any() or not train.columns.equals(test.columns):
        raise ValueError("Unexpected schema")
    return train.drop(columns="id"), y, test.drop(columns="id")


def encode(x, other):
    x, other = x.copy(), other.copy()
    for col in x.select_dtypes(include="object"):
        levels = sorted(x[col].dropna().unique())
        for frame in (x, other):
            frame[col] = pd.Categorical(frame[col], categories=levels).codes
    return x, other


def enrich(x):
    return x.assign(total=x.Nitrogen + x.Potassium + x.Phosphorous, gap=x.Nitrogen - x.Potassium)


def reference():
    return DummyClassifier(strategy='prior')


def tree():
    cls = DecisionTreeClassifier
    return cls(max_depth=5, min_samples_leaf=25, random_state=SEED)


def boost():
    cls = HistGradientBoostingClassifier
    return cls(max_iter=70, max_leaf_nodes=23, l2_regularization=1, random_state=SEED, early_stopping=False)

MODELS = {"constant": reference, "tree": tree, "boost": boost, "extended": boost}


def top_three(model, x):
    order = np.argsort(-model.predict_proba(x), axis=1, kind="stable")
    return model.classes_[order[:, :3]]


def map3(y, candidates):
    hits = np.asarray(y)[:, None] == candidates
    return (hits / np.arange(1, 4)).sum(axis=1).mean()


def predict(name, x, y, other):
    if name == 'extended':
        x, other = (enrich(x), enrich(other))
    x, other = encode(x, other)
    model = MODELS[name]()
    model.fit(x, y)
    return top_three(model, other)


def score(y, p):
    return map3(y, p)


def evaluate(x, y):
    a, b, c, d = train_test_split(x, y, test_size=0.2, random_state=SEED, stratify=y)
    values = {name: score(d, predict(name, a, c, b)) for name in MODELS}
    return pd.Series(values, name=METRIC)


def select(scores):
    finite(scores)
    return scores.idxmax()


def export(sample, p):
    sample[TARGET] = [' '.join(row) for row in p]
    if sample[TARGET].isna().any():
        raise ValueError('Incomplete predictions')
    sample.to_csv('submission.csv', index=False)


def main():
    train, test, sample = inputs()
    x, y, other = split_target(train, test)
    scores = evaluate(x, y)
    scores.to_csv("scores.csv")
    export(sample, predict(select(scores), x, y, other))


if __name__ == "__main__":
    main()
