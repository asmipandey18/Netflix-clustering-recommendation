"""Netflix show clustering and recommendation: everything in one file."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

pd.set_option("display.max_colwidth", None)

CSV = "netflix_titles.csv"
N_GENRES = 15      # number of top genres to use
K = 8              # final number of clusters (change after looking at the elbow/silhouette)

RATING_MAP = {
    "G": "Kids", "TV-Y": "Kids", "TV-G": "Kids", "TV-Y7": "Kids", "TV-Y7-FV": "Kids",
    "PG": "Teens", "TV-PG": "Teens", "PG-13": "Teens", "TV-14": "Teens",
    "R": "Adults", "TV-MA": "Adults", "NC-17": "Adults",
}


# ---------------- Steps 1-3: load, clean, features ----------------
def load_and_clean(path=CSV):
    df = pd.read_csv(path)
    print("Original shape:", df.shape)

    # 3 rows have the duration typed into the rating column
    bad = df["rating"].str.contains("min", na=False)
    print("Rows with duration stored in rating:", bad.sum())
    df.loc[bad, "duration"] = df.loc[bad, "rating"]
    df.loc[bad, "rating"] = pd.NA

    for col in ["director", "cast", "country", "date_added"]:
        df[col] = df[col].fillna("Unknown")

    print("Duplicate show_id:", df["show_id"].duplicated().sum())
    print("Duplicate title+type:", df.duplicated(subset=["title", "type"]).sum())
    return df


def add_duration_features(df):
    df["duration_num"] = df["duration"].str.extract(r"(\d+)", expand=False).astype(float)
    df["duration_num"] = df.groupby("type")["duration_num"].transform(
        lambda s: s.fillna(s.median())
    )
    # standardise within each type so minutes and seasons are not mixed
    df["duration_z"] = df.groupby("type")["duration_num"].transform(
        lambda s: (s - s.mean()) / s.std()
    )
    return df


def add_rating_group(df):
    df["rating_group"] = df["rating"].map(RATING_MAP).fillna("Other")
    return df


def build_features(df, n_genres=N_GENRES):
    mlb = MultiLabelBinarizer()
    genres = pd.DataFrame(
        mlb.fit_transform(df["listed_in"].str.split(", ")),
        columns=mlb.classes_, index=df.index,
    )
    genres = genres[genres.sum().sort_values(ascending=False).head(n_genres).index]

    rating_dummies = pd.get_dummies(df["rating_group"], prefix="rating").astype(int)
    is_movie = (df["type"] == "Movie").astype(int).rename("is_movie")

    features = pd.concat([df[["duration_z"]], is_movie, rating_dummies, genres], axis=1)
    return features, genres


# ---------------- Step 4: choose K ----------------
def find_best_k(X, k_min=2, k_max=11):
    ks = list(range(k_min, k_max + 1))
    inertia, sil = [], []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
        inertia.append(km.inertia_)
        sil.append(silhouette_score(X, km.labels_))
        print(f"k={k:2d}  inertia={inertia[-1]:9.1f}  silhouette={sil[-1]:.3f}")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(ks, inertia, marker="o"); ax[0].set_title("Elbow (inertia)"); ax[0].set_xlabel("K")
    ax[1].plot(ks, sil, marker="o"); ax[1].set_title("Silhouette"); ax[1].set_xlabel("K")
    plt.tight_layout()
    plt.savefig("elbow_silhouette.png", dpi=120)
    plt.close()
    print("Saved elbow_silhouette.png")


# ---------------- Step 5: final clusters and profiles ----------------
def fit_and_profile(df, genres, X, k=K):
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
    df["cluster"] = km.labels_

    print("\n=== Cluster sizes ===")
    print(df["cluster"].value_counts().sort_index())

    print("\n=== Share of movies per cluster ===")
    print((df["type"] == "Movie").groupby(df["cluster"]).mean().round(2))

    print("\n=== Average duration (raw) per cluster ===")
    print(df.groupby("cluster")["duration_num"].mean().round(1))

    print("\n=== Rating group mix per cluster ===")
    print(pd.crosstab(df["cluster"], df["rating_group"], normalize="index").round(2))

    print("\n=== Top 3 genres per cluster ===")
    top = genres.groupby(df["cluster"]).mean().apply(lambda r: r.nlargest(3).index.tolist(), axis=1)
    print(top.to_string())

    plt.figure(figsize=(9, 6))
    sns.scatterplot(x=X[:, 0], y=X[:, 1], hue=df["cluster"], palette="tab10", s=10)
    plt.title(f"Netflix shows, K-Means K={k} (PCA view)")
    plt.xlabel("PC1"); plt.ylabel("PC2")
    plt.tight_layout()
    plt.savefig("clusters_scatter.png", dpi=120)
    plt.close()
    print("Saved clusters_scatter.png")
    return df


# ---------------- Step 6: simple recommender ----------------
def recommend(df, X, title, n=5):
    matches = df.index[df["title"].str.lower() == title.lower()]
    if len(matches) == 0:
        return f"'{title}' not found"
    idx = matches[0]
    same = df.index[df["cluster"] == df.loc[idx, "cluster"]]
    same = same[same != idx]                       # remove the searched show itself
    d = np.linalg.norm(X[same] - X[idx], axis=1)
    nearest = same[np.argsort(d)[:n]]
    return df.loc[nearest, ["title", "type", "listed_in"]]


if __name__ == "__main__":
    df = load_and_clean()
    df = add_duration_features(df)
    df = add_rating_group(df)
    features, genres = build_features(df)
    print("Features ready:", features.shape)

    pca = PCA(n_components=10, random_state=42)
    X = pca.fit_transform(features)
    print("Variance kept:", round(pca.explained_variance_ratio_.sum(), 3))

    find_best_k(X)
    df = fit_and_profile(df, genres, X, k=K)

    for t in ["Narcos", "Kung Fu Panda", "Dave Chappelle"]:   # try your own titles
        res = recommend(df, X, t)
        print(f"\n=== Recommendations for: {t} ===")
        print(res if isinstance(res, str) else res.to_string())