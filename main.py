## load and clean
import pandas as pd

df = pd.read_csv("netflix_titles.csv")
print("Original dataset shape:", df.shape)

print("\nMissing values before cleaning:")
print(df.isnull().sum())

text_columns = ["director", "cast", "country", "date_added", "rating", "duration"]
for column in text_columns:
    df[column] = df[column].fillna("Unknown")

print("\nMissing values after cleaning:")
print(df.isnull().sum())
print("Duplicates:", df["show_id"].duplicated().sum())
print("\nContent type counts:")
print(df["type"].value_counts())
df.head()

## duration and rating features
# "Unknown" back to missing, then pull the number out of "90 min" / "2 Seasons"
df["duration"] = df["duration"].replace("Unknown", pd.NA)
df["duration_num"] = df["duration"].str.extract(r"(\d+)", expand=False).astype(float)

# Fill missing durations with the median of the same type (Movie or TV Show)
df["duration_num"] = df.groupby("type")["duration_num"].transform(lambda s: s.fillna(s.median()))

# Group the many rating labels into audience groups
rating_map = {
    "G": "Kids", "TV-Y": "Kids", "TV-G": "Kids", "TV-Y7": "Kids", "TV-Y7-FV": "Kids",
    "PG": "Teens", "TV-PG": "Teens", "PG-13": "Teens", "TV-14": "Teens",
    "R": "Adults", "TV-MA": "Adults", "NC-17": "Adults",
}
df["rating_group"] = df["rating"].map(rating_map).fillna("Other")

print(df["rating_group"].value_counts())
print(df.groupby("type")["duration_num"].describe().round(1)) 

## genre features and the feature table
from sklearn.preprocessing import MultiLabelBinarizer

genre_lists = df["listed_in"].str.split(", ")
mlb = MultiLabelBinarizer()
genres = pd.DataFrame(mlb.fit_transform(genre_lists), columns=mlb.classes_, index=df.index)

top_genres = genres.sum().sort_values(ascending=False).head(15).index
genres = genres[top_genres]
print(genres.sum().sort_values(ascending=False))

rating_dummies = pd.get_dummies(df["rating_group"], prefix="rating")
type_dummy = (df["type"] == "Movie").astype(int).rename("is_movie")

features = pd.concat([df[["duration_num"]], type_dummy, rating_dummies, genres], axis=1)
print(features.shape)

"""Steps 1-3: load, clean, and build the feature table for Netflix clustering."""
import pandas as pd

CSV = "netflix_titles.csv"
N_GENRES = 15          # try 10, 15, 20 and compare clusters later

RATING_MAP = {
    "G": "Kids", "TV-Y": "Kids", "TV-G": "Kids", "TV-Y7": "Kids", "TV-Y7-FV": "Kids",
    "PG": "Teens", "TV-PG": "Teens", "PG-13": "Teens", "TV-14": "Teens",
    "R": "Adults", "TV-MA": "Adults", "NC-17": "Adults",
}


def load_and_clean(path=CSV):
    df = pd.read_csv(path)
    print("Original shape:", df.shape)

    # 1. Fix rows where the duration was typed into the rating column
    bad = df["rating"].str.contains("min", na=False)
    print("Rows with duration stored in rating:", bad.sum())
    df.loc[bad, "duration"] = df.loc[bad, "rating"]
    df.loc[bad, "rating"] = pd.NA

    # 2. Only fill columns we don't use for modelling with "Unknown".
    #    Keep rating/duration as real missing values until we handle them properly.
    for col in ["director", "cast", "country", "date_added"]:
        df[col] = df[col].fillna("Unknown")

    # 3. Duplicates
    print("Duplicate show_id:", df["show_id"].duplicated().sum())
    print("Duplicate title+type:", df.duplicated(subset=["title", "type"]).sum())
    return df


# Features for clustering: duration, type, rating group, and genres
def add_duration_features(df):
    df["duration_num"] = df["duration"].str.extract(r"(\d+)", expand=False).astype(float)

    # fill missing with the median of the same type
    df["duration_num"] = df.groupby("type")["duration_num"].transform(
        lambda s: s.fillna(s.median())
    )

    # standardise WITHIN each type, so "long movie" and "many-season show"
    # are both measured on the same scale (minutes and seasons are not mixed)
    df["duration_z"] = df.groupby("type")["duration_num"].transform(
        lambda s: (s - s.mean()) / s.std()
    )
    return df


def add_rating_group(df):
    df["rating_group"] = df["rating"].map(RATING_MAP).fillna("Other")
    return df


def build_features(df, n_genres=N_GENRES):
    from sklearn.preprocessing import MultiLabelBinarizer

    genre_lists = df["listed_in"].str.split(", ")
    mlb = MultiLabelBinarizer()
    genres = pd.DataFrame(mlb.fit_transform(genre_lists), columns=mlb.classes_, index=df.index)
    genres = genres[genres.sum().sort_values(ascending=False).head(n_genres).index]

    rating_dummies = pd.get_dummies(df["rating_group"], prefix="rating").astype(int)
    is_movie = (df["type"] == "Movie").astype(int).rename("is_movie")

    features = pd.concat([df[["duration_z"]], is_movie, rating_dummies, genres], axis=1)
    return features, genres


if __name__ == "__main__":
    df = load_and_clean()
    df = add_duration_features(df)
    df = add_rating_group(df)
    features, genres = build_features(df)

    print("\nRating groups:\n", df["rating_group"].value_counts())
    print("\nDuration by type:\n", df.groupby("type")["duration_num"].describe().round(1))
    print("\nGenre counts:\n", genres.sum().sort_values(ascending=False))
    print("\nFeature table shape:", features.shape)
    print("Any missing values left:", features.isna().sum().sum())
    print(features.head())

import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from netflix_features import load_and_clean, add_duration_features, add_rating_group, build_features

df = load_and_clean()
df = add_duration_features(df)
df = add_rating_group(df)
features, genres = build_features(df)
print("Features ready:", features.shape)