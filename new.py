import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix

import matplotlib.pyplot as plt
import seaborn as sns


#Feature Engineering

def add_target_and_points(df):

    df['home_win'] = (df['home_gf'] > df['home_ga']).astype(int)

    df['home_points'] = np.where(
        df['home_gf'] > df['home_ga'], 3,
        np.where(df['home_gf'] == df['home_ga'], 1, 0)
    )

    df['away_points'] = np.where(
        df['away_gf'] > df['away_ga'], 3,
        np.where(df['away_gf'] == df['away_ga'], 1, 0)
    )

    return df


def rolling_mean(df, team_col, value_col, window):

    return (
        df.groupby(team_col)[value_col]
          .shift(1)  # to not count current match
          .rolling(window=window, min_periods=1)
          .mean()
    )


def cumulative_mean_excl_current(df, team_col, value_col):

    # Cumulative sum and count including current row
    cumsum_inc = df.groupby(team_col)[value_col].cumsum()

    # Exclude current match
    cumsum_excl = cumsum_inc - df[value_col]

    cumcount_excl = df.groupby(team_col).cumcount()

    # in case of division by zero NaN will be returned which will be filled with 0 later
    win_ratio = cumsum_excl / cumcount_excl
    return win_ratio


def build_team_match_history(df):

    home = df[['date', 'home_team', 'home_points', 'home_poss']].copy()
    home.columns = ['date', 'team', 'points', 'possession']

    away = df[['date', 'away_team', 'away_points', 'away_poss']].copy()
    away.columns = ['date', 'team', 'points', 'possession']

    team_df = pd.concat([home, away], axis=0)
    team_df = team_df.sort_values('date').reset_index(drop=True)

    return team_df

def compute_team_rolling_features(team_df, form_window=5, poss_window=10):

    team_df['recent_form_overall'] = (
        team_df.groupby('team')['points']
               .shift(1)
               .rolling(window=form_window, min_periods=1)
               .mean()
               .fillna(0)
    )

    team_df['avg_possession_overall_10'] = (
        team_df.groupby('team')['possession']
               .shift(1)
               .rolling(window=poss_window, min_periods=1)
               .mean()
               .fillna(0)
    )

    return team_df


def add_performance_features(df):

    # home team average points in last 5 home matches
    df['home_recent_form'] = rolling_mean(df, 'home_team', 'home_points', 5).fillna(0)
    # away team average points in last 5 away matches
    df['away_recent_form'] = rolling_mean(df, 'away_team', 'away_points', 5).fillna(0)

    df['away_win'] = (df['away_gf'] > df['away_ga']).astype(int)

    #home team win in home games ratio in history before this match
    df['home_win_ratio'] = cumulative_mean_excl_current(df, 'home_team', 'home_win').fillna(0)
    #away team win in away games ratio in history before this match
    df['away_win_ratio'] = cumulative_mean_excl_current(df, 'away_team', 'away_win').fillna(0)

    #home team average goals scored in home games in history before this match
    df['home_avg_goals_home'] = cumulative_mean_excl_current(df, 'home_team', 'home_gf').fillna(0)
    #away team average goals scored in away games in history before this match
    df['away_avg_goals_away'] = cumulative_mean_excl_current(df, 'away_team', 'away_gf').fillna(0)

    #home team average shots/shots on target scored in home games in last 10 matches
    df['home_avg_shots'] = rolling_mean(df, 'home_team', 'home_sh', 10).fillna(0)
    df['home_avg_sot'] = rolling_mean(df, 'home_team', 'home_sot', 10).fillna(0)

    #away team average shots/shots on target scored in away games in last 10 matches
    df['away_avg_shots'] = rolling_mean(df, 'away_team', 'away_sh', 10).fillna(0)
    df['away_avg_sot'] = rolling_mean(df, 'away_team', 'away_sot', 10).fillna(0)


    #home/away average points in last 5 matches (not specifically home or away)
    #home/away average ball possesions in last 10 matches (not specifically home or away)

    team_df = build_team_match_history(df)
    team_df = compute_team_rolling_features(team_df)

    # Home team merge
    df = df.merge(
        team_df[['date', 'team',
                 'recent_form_overall',
                 'avg_possession_overall_10']],
        left_on=['date', 'home_team'],
        right_on=['date', 'team'],
        how='left'
    ).rename(columns={
        'recent_form_overall': 'home_recent_form_overall',
        'avg_possession_overall_10': 'home_avg_possession_overall_10'
    }).drop(columns=['team'])

    # Away team merge
    df = df.merge(
        team_df[['date', 'team',
                 'recent_form_overall',
                 'avg_possession_overall_10']],
        left_on=['date', 'away_team'],
        right_on=['date', 'team'],
        how='left'
    ).rename(columns={
        'recent_form_overall': 'away_recent_form_overall',
        'avg_possession_overall_10': 'away_avg_possession_overall_10'
    }).drop(columns=['team'])

    df[['home_recent_form_overall',
        'away_recent_form_overall',
        'home_avg_possession_overall_10',
        'away_avg_possession_overall_10']] = df[
        ['home_recent_form_overall',
         'away_recent_form_overall',
         'home_avg_possession_overall_10',
         'away_avg_possession_overall_10']
    ].fillna(0)

    df['possession_diff_10'] = (
            df['home_avg_possession_overall_10']
            - df['away_avg_possession_overall_10']
    )

    return df


def handle_attendance(df):
    #attendance had Nan values so we dropped it to use it than in ML
    df = df.dropna(subset=['home_attendance']).copy()
    df['attendance'] = df['home_attendance']
    return df


def preprocess_data(df):
    #sort matches by date
    df["date"] = pd.to_datetime(df["date"])

    df = df.sort_values("date").reset_index(drop=True)

    df = add_target_and_points(df)
    df = add_performance_features(df)
    df = handle_attendance(df)

    return df


FEATURES = [
    'home_recent_form', 'away_recent_form',
    'home_recent_form_overall',
    'away_recent_form_overall',
    'possession_diff_10',
    'home_win_ratio', 'away_win_ratio',
    'home_avg_goals_home', 'away_avg_goals_away',
    'home_avg_shots', 'home_avg_sot',
    'away_avg_shots', 'away_avg_sot',
    'attendance'
]


# train/test split with 25%

def split_train_test_last(df, test_pct=0.25):

    n_total = len(df)
    n_test = int(n_total * test_pct)
    n_train = n_total - n_test

    if n_test == 0:
        raise ValueError("Test set size is zero. Check data size.")

    train_df = df.iloc[:n_train]
    test_df = df.iloc[n_train:]

    X_train = train_df[FEATURES]
    y_train = train_df['home_win']

    X_test = test_df[FEATURES]
    y_test = test_df['home_win']

    # Safety check
    assert not X_train.isna().any().any(), "NaNs found in X_train!"
    assert not X_test.isna().any().any(), "NaNs found in X_test!"

    return X_train, X_test, y_train, y_test


# models

def train_and_evaluate(X_train, X_test, y_train, y_test):

    # ---- Logistic Regression (scaled) ----
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X_train_scaled, y_train)
    y_pred_lr = lr.predict(X_test_scaled)

    print("\nLOGISTIC REGRESSION")
    print("Accuracy:", accuracy_score(y_test, y_pred_lr))
    print("Precision:", precision_score(y_test, y_pred_lr))
    print("Recall:", recall_score(y_test, y_pred_lr))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_lr))

    # ---- Decision Tree ----
    dt = DecisionTreeClassifier(
        max_depth=15,
        min_samples_leaf=30,
        random_state=42
    )
    dt.fit(X_train, y_train)
    y_pred_dt = dt.predict(X_test)

    print("\nDECISION TREE")
    print("Accuracy:", accuracy_score(y_test, y_pred_dt))
    print("Precision:", precision_score(y_test, y_pred_dt))
    print("Recall:", recall_score(y_test, y_pred_dt))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_dt))


# diagrams

def plot_correlation(df):
    plt.figure(figsize=(12, 8))
    corr = df[FEATURES].corr()
    sns.heatmap(corr, cmap='coolwarm', annot=False)
    plt.title("Feature Correlation Heatmap")
    plt.show()

def additional_eda(df):
    # 1. Distribution of home wins (bar plot)
    plt.figure(figsize=(6, 4))
    print("==============================")
    print((df['home_result'] == 'W').sum(),(df['home_result'] == 'L').sum(),(df['home_result'] == 'D').sum())
    ax=df['home_result'].value_counts().plot(kind='bar', color=['red', 'green', 'blue'])
    plt.title('Distribution of Home Wins')
    ax.set_xticklabels(['Win', 'Loss', 'Draw'], rotation=0)
    plt.show()

    # 2. Box plot: Goals scored by home vs away
    plt.figure(figsize=(8, 5))
    sns.boxplot(data=df[['home_gf', 'away_gf']])
    plt.title('Goals Scored: Home vs Away')
    plt.show()

    # 3. Scatter plot: Possession vs Goals
    plt.figure(figsize=(8, 5))
    plt.scatter(df['home_poss'], df['home_gf'], alpha=0.5)
    plt.xlabel('Home Possession %')
    plt.ylabel('Home Goals')
    plt.title('Possession vs Goals Scored (Home)')
    plt.show()

    # 4. Histogram: Attendance distribution
    plt.figure(figsize=(8, 5))
    plt.hist(df['attendance'], bins=30, edgecolor='black')
    plt.title('Attendance Distribution')
    plt.xlabel('Attendance')
    plt.ylabel('Frequency')
    plt.show()

    # 5.   expected goals vs real number of goals
    plt.figure(figsize=(10, 8))

    # Home team
    sns.scatterplot(
        data=df, x='home_xg', y='home_gf',
        alpha=0.6, label='Home: xG vs Goals', color='red'
    )
    # Away team
    sns.scatterplot(
        data=df, x='away_xg', y='away_gf',
        alpha=0.6, label='Away: xG vs Goals', color='blue'
    )

    # Add diagonal reference line (perfect prediction)
    max_val = max(df[['home_xg', 'home_gf', 'away_xg', 'away_gf']].max())
    plt.plot([0, max_val], [0, max_val], 'k--', linewidth=1, label='Perfect Prediction')

    plt.xlabel('Expected Goals (xG)')
    plt.ylabel('Actual Goals Scored')
    plt.title('Expected Goals (xG) vs Actual Goals — Home & Away Teams')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.show()

    # 6.
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Total Shots vs Goals home+away
    axes[0].scatter(df['home_sh'], df['home_gf'], alpha=0.5, color='red', label='Home')
    axes[0].scatter(df['away_sh'], df['away_gf'], alpha=0.5, color='blue', label='Away')
    axes[0].set_xlabel('Total Shots')
    axes[0].set_ylabel('Goals Scored')
    axes[0].set_title('Total Shots vs Goals')
    axes[0].legend()
    axes[0].grid(True, linestyle='--', alpha=0.5)

    # Shots on Target vs Goals home+away
    axes[1].scatter(df['home_sot'], df['home_gf'], alpha=0.5, color='red', label='Home')
    axes[1].scatter(df['away_sot'], df['away_gf'], alpha=0.5, color='blue', label='Away')
    axes[1].set_xlabel('Shots on Target (SoT)')
    axes[1].set_ylabel('Goals Scored')
    axes[1].set_title('Shots on Target vs Goals')
    axes[1].legend()
    axes[1].grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()
    plt.show()

    # 7. Plot number of Manchester City wins by calendar month.


    # matches where Man City is the home team
    city_df = df[(df['home_team'] == 'Manchester City') | (df['away_team'] == 'Manchester City')].copy()

    # Extract month
    city_df['month'] = city_df['date'].dt.month

    # Count wins per month
    wins_by_month = (
        city_df[city_df['home_win'] == 1]
        .groupby('month')
        .size()
        .reindex(range(1, 13), fill_value=0)
    )

    # Plot
    plt.figure(figsize=(10, 5))
    wins_by_month.plot(kind='bar', edgecolor='black')
    plt.title('Manchester City Home Wins by Month')
    plt.xlabel('Month')
    plt.ylabel('Number of Wins')
    plt.xticks(range(0, 12),
               ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'],
               rotation=0)
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.show()


#Main

df = pd.read_csv("updated.csv")

print("Missing Values")
print(df.isnull().sum().sort_values(ascending=False))

df = preprocess_data(df)

print("Processed Data Shape")
print(f"Rows after: {len(df)}")

relevant_cols = FEATURES + ['home_win']
df_stats = df[relevant_cols].select_dtypes(include=[np.number])

print("Descriptive Statistics for Relevant Features")
with pd.option_context('display.max_columns', None):
    print(df_stats.describe())

additional_eda(df)

X_train, X_test, y_train, y_test = split_train_test_last(df, test_pct=0.25)

print(f"Total matches after preprocessing: {len(df)}")
print(f"Number of training games (75%): {len(X_train)}")
print(f"Number of testing games (25%): {len(X_test)}")

plot_correlation(df)
train_and_evaluate(X_train, X_test, y_train, y_test)
