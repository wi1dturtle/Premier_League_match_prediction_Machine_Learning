import pandas as pd

df = pd.read_csv("final_matches.csv")

print("Dataset shape:", df.shape)
df.head()

match_keys = [
    "date", "time", "comp", "round", "day",
    "referee", "season"
]

home = df[df["venue"] == "Home"].copy()
away = df[df["venue"] == "Away"].copy()

def prefix_columns(df, prefix):
    return df.rename(
        columns={
            col: f"{prefix}{col}"
            for col in df.columns
            if col not in match_keys
        }
    )

home = prefix_columns(home, "home_")
away = prefix_columns(away, "away_")

matches = pd.merge(
    home,
    away,
    on=match_keys,
    how="inner"
)


print(matches)

matches.to_csv("updated.csv",index=False)