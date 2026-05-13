import pandas as pd
import os

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "games.csv")


def add_last_10_form(df):
    df = df.sort_values("date").reset_index(drop=True)
    df["away_last10_winpct"] = 0.5
    df["home_last10_winpct"] = 0.5

    team_results = {}

    for idx, row in df.iterrows():
        away, home = row["away_team"], row["home_team"]

        for team, col in [(away, "away_last10_winpct"), (home, "home_last10_winpct")]:
            if team in team_results and len(team_results[team]) >= 3:
                last10 = team_results[team][-10:]
                df.at[idx, col] = sum(last10) / len(last10)

        home_won = row["home_win"]
        team_results.setdefault(home, []).append(home_won)
        team_results.setdefault(away, []).append(1 - home_won)

    df["form_diff"] = df["home_last10_winpct"] - df["away_last10_winpct"]
    return df


if __name__ == "__main__":
    df = pd.read_csv(DATA_PATH)
    print(f"Loaded {len(df)} games.")

    df = add_last_10_form(df)
    df.to_csv(DATA_PATH, index=False)
    print("Form data added and saved.")
