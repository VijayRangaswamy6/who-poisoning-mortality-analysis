"""Offline analysis of the WHO SDGPOISON 2023 country extract."""
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.cluster.hierarchy import linkage, cut_tree
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold, StratifiedGroupKFold
from sklearn.metrics import silhouette_score, accuracy_score, balanced_accuracy_score, f1_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
FEATURES = ["Male_rate", "Female_rate"]


def load():
    df = pd.read_csv(ROOT / "countries.csv", index_col="Country_code").sort_index()
    assert df.index.is_unique and df.index.str.fullmatch("[A-Z]{3}").all()
    assert not df.isna().any().any() and df.WHO_region.nunique() == 6
    assert np.isfinite(df[FEATURES]).all().all() and df[FEATURES].ge(0).all().all()
    return df


def clusters(df):
    x = StandardScaler().fit_transform(df[FEATURES])
    tree = linkage(x, method="ward", optimal_ordering=True)
    groups = {k: cut_tree(tree, n_clusters=k).ravel() for k in range(2, 7)}
    scores = {k: silhouette_score(x, g) for k, g in groups.items()}
    g = groups[max(scores, key=scores.get)]
    order = df[FEATURES].mean(axis=1).groupby(g).mean().sort_values().index
    return df.assign(Cluster=[list(order).index(v)+1 for v in g]), scores


def evaluate(df):
    x, y = df[FEATURES], df.WHO_region
    splits = [train_test_split(np.arange(len(y)), test_size=.25, random_state=42, stratify=y)]
    splits.extend(StratifiedKFold(5, shuffle=True, random_state=42).split(x, y))
    pairs = x.groupby(FEATURES).ngroup()
    grouped = StratifiedGroupKFold(5, shuffle=True, random_state=42)
    splits.extend(grouped.split(x, y, pairs))
    rows = []
    for fold, (train, test) in enumerate(splits):
        assert not set(train).intersection(test)
        if fold > 5:
            assert set(pairs.iloc[train]).isdisjoint(pairs.iloc[test])
        models = {"Forest": RandomForestClassifier(n_estimators=300, max_depth=5,
                  min_samples_leaf=3, max_features="sqrt", class_weight="balanced_subsample",
                  random_state=42, n_jobs=1), "Majority": DummyClassifier(strategy="most_frequent")}
        for name, model in models.items():
            predicted = model.fit(x.iloc[train], y.iloc[train]).predict(x.iloc[test])
            actual = y.iloc[test]
            rows.append(dict(split="holdout" if not fold else (f"fold-{fold}" if fold <= 5 else f"grouped-{fold-5}"), model=name,
                             n=len(test), correct=int((actual == predicted).sum()),
                             accuracy=accuracy_score(actual, predicted),
                             balanced=balanced_accuracy_score(actual, predicted),
                             macro_f1=f1_score(actual, predicted, average="macro", labels=sorted(y.unique()), zero_division=0)))
    return pd.DataFrame(rows)


def figure(df):
    with plt.rc_context({"text.color":"#eef4ff","font.size":11,"axes.labelcolor":"#b9c7d9",
                         "xtick.color":"#b9c7d9","ytick.color":"#b9c7d9","axes.edgecolor":"#51617a"}):
        fig, ax = plt.subplots(figsize=(10,5), layout="constrained", facecolor="#222d40")
        ax.set_facecolor("#222d40")
        for k, d in df.groupby("Cluster"):
            ax.scatter(d.Female_rate,d.Male_rate,s=50,alpha=.78,marker="o" if k==1 else "^",
                       color=["#39e4ff","#ffac45"][k-1],label=f"Group {k}  ·  {len(d)} countries")
        ax.set(xlabel="Female deaths per 100,000", ylabel="Male deaths per 100,000")
        ax.set_title("Unintentional poisoning mortality across 185 countries · 2023", loc="left", pad=14)
        ax.legend(frameon=False,loc="upper left")
        ax.grid(alpha=.12)
        fig.savefig(ROOT/"profiles.png",dpi=150)
        plt.close(fig)


def main():
    df, scores = clusters(load())
    metrics = evaluate(df)
    metrics.to_csv(ROOT/"evaluation.csv", index=False)
    df.to_csv(ROOT/"profiles.csv")
    pd.Series(scores, name="silhouette").to_csv(ROOT/"silhouette.csv",index_label="groups")
    figure(df)
    template = (ROOT/"template.html").read_text(encoding="utf8")
    payload = df.reset_index().to_json(orient="records").replace("<", r"\u003c")
    html = template.replace("__ROWS__", payload).replace("__METRICS__",metrics.to_json(orient="records"))
    (ROOT/"dashboard.html").write_text(html, encoding="utf8")
    print(scores, df.Cluster.value_counts())
    print(metrics.head(2), metrics.iloc[2:].groupby([metrics.split.str.split("-").str[0], "model"]).mean(numeric_only=True))


if __name__ == "__main__":
    main()

