import pandas as pd
import numpy as np
import statsapi
import os
import time
import json

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "games.csv")
STARTER_CACHE_PATH = os.path.join(os.path.dirname(__file__), "data", "starter_cache.json")

FIP_CONSTANT = 3.15


def get_team_map():
    teams = statsapi.get("teams", {"sportId": 1, "season": 2025})["teams"]
    id_to_abbr = {t["id"]: t["abbreviation"] for t in teams}
    name_to_abbr = {t["name"]: t["abbreviation"] for t in teams}
    name_to_abbr["Athletics"] = "OAK"
    return id_to_abbr, name_to_abbr


def calc_fip(k, bb, hbp, hr, ip):
    if ip == 0:
        return np.nan
    return ((13 * hr) + (3 * (bb + hbp)) - (2 * k)) / ip + FIP_CONSTANT


def get_pitcher_stats(season):
    print(f"  Fetching pitcher stats for {season}...")
    all_splits = []
    offset = 0

    while True:
        resp = statsapi.get("stats", {
            "stats": "season",
            "group": "pitching",
            "season": season,
            "sportId": 1,
            "gameType": "R",
            "playerPool": "ALL",
            "limit": 500,
            "offset": offset,
        })
        splits = resp["stats"][0].get("splits", [])
        if not splits:
            break
        all_splits.extend(splits)
        if len(splits) < 500:
            break
        offset += 500
        time.sleep(0.3)

    rows = []
    for s in all_splits:
        st = s["stat"]
        gs = int(st.get("gamesStarted", 0))
        if gs < 1:
            continue

        ip_str = str(st.get("inningsPitched", "0"))
        parts = ip_str.split(".")
        ip = int(parts[0]) + (int(parts[1]) / 3 if len(parts) > 1 and parts[1] else 0)

        k   = int(st.get("strikeOuts", 0))
        bb  = int(st.get("baseOnBalls", 0))
        hbp = int(st.get("hitBatsmen", 0))
        hr  = int(st.get("homeRuns", 0))
        bf  = int(st.get("battersFaced", 1))

        era_str = st.get("era", "0.00")
        era = float(era_str) if era_str not in ("-.--", "INF", "") else np.nan
        fip = calc_fip(k, bb, hbp, hr, ip)

        rows.append({
            "player_id":    s["player"]["id"],
            "name":         s["player"]["fullName"],
            "team_id":      s.get("team", {}).get("id", 0),
            "era":          era,
            "fip":          fip,
            "era_fip_gap":  (era - fip) if pd.notna(era) and pd.notna(fip) else 0,
            "k_pct":        k / bf if bf > 0 else 0,
            "gs":           gs,
            "ip":           ip,
        })

    df = pd.DataFrame(rows)
    print(f"    {len(df)} starters found.")
    return df


def get_team_batting_stats(season, team_ids):
    print(f"  Fetching team batting stats for {season}...")
    rows = []

    for tid in team_ids:
        resp = statsapi.get("stats", {
            "stats": "season",
            "group": "hitting",
            "season": season,
            "sportId": 1,
            "gameType": "R",
            "teamId": tid,
            "playerPool": "ALL",
            "limit": 500,
        })
        splits = resp["stats"][0].get("splits", [])
        if not splits:
            continue

        k   = sum(int(s["stat"].get("strikeOuts", 0))     for s in splits)
        pa  = sum(int(s["stat"].get("plateAppearances", 0)) for s in splits)
        h   = sum(int(s["stat"].get("hits", 0))            for s in splits)
        ab  = sum(int(s["stat"].get("atBats", 1))          for s in splits)
        tb  = sum(int(s["stat"].get("totalBases", 0))      for s in splits)
        bb  = sum(int(s["stat"].get("baseOnBalls", 0))     for s in splits)
        hbp = sum(int(s["stat"].get("hitByPitch", 0))      for s in splits)
        sf  = sum(int(s["stat"].get("sacFlies", 0))        for s in splits)

        denom = ab + bb + hbp + sf
        obp = (h + bb + hbp) / denom if denom > 0 else 0
        slg = tb / ab if ab > 0 else 0

        rows.append({
            "team_id":     tid,
            "ops":         round(obp + slg, 3),
            "team_k_pct":  round(k / pa, 3) if pa > 0 else 0,
        })
        time.sleep(0.1)

    df = pd.DataFrame(rows)
    print(f"    {len(df)} teams found.")
    return df


def load_starter_cache():
    if os.path.exists(STARTER_CACHE_PATH):
        with open(STARTER_CACHE_PATH) as f:
            return json.load(f)
    return {}


def save_starter_cache(cache):
    with open(STARTER_CACHE_PATH, "w") as f:
        json.dump(cache, f)


def get_starters_from_boxscore(game_pk, cache):
    key = str(game_pk)
    if key in cache:
        return cache[key]["away"], cache[key]["home"]
    try:
        box = statsapi.boxscore_data(game_pk)
        away_id = box["awayPitchers"][1]["personId"] if len(box["awayPitchers"]) > 1 else None
        home_id = box["homePitchers"][1]["personId"] if len(box["homePitchers"]) > 1 else None
        cache[key] = {"away": away_id, "home": home_id}
        time.sleep(0.15)
        return away_id, home_id
    except Exception:
        cache[key] = {"away": None, "home": None}
        return None, None


def get_schedule_and_results(season, name_to_abbr):
    print(f"  Fetching schedule for {season}...")
    schedule = statsapi.schedule(
        start_date=f"{season}-03-01",
        end_date=f"{season}-11-30"
    )
    games = [
        {
            "game_pk":  g["game_id"],
            "date":     g["game_date"],
            "away_team": name_to_abbr.get(g["away_name"], g["away_name"]),
            "home_team": name_to_abbr.get(g["home_name"], g["home_name"]),
            "home_win": 1 if g["home_score"] > g["away_score"] else 0,
        }
        for g in schedule
        if g["status"] == "Final" and g["game_type"] == "R"
    ]
    df = pd.DataFrame(games)
    print(f"    {len(df)} completed games.")
    return df


def find_pitcher_by_id(player_id, pitcher_df):
    if player_id is None:
        return None
    matches = pitcher_df[pitcher_df["player_id"] == player_id]
    return matches.iloc[0] if not matches.empty else None


def build_dataset(seasons):
    id_to_abbr, name_to_abbr = get_team_map()
    abbr_to_id = {v: k for k, v in id_to_abbr.items()}
    all_team_ids = list(id_to_abbr.keys())
    all_games = []
    starter_cache = load_starter_cache()

    for season in seasons:
        print(f"\nProcessing {season}...")
        pitchers    = get_pitcher_stats(season)
        team_batting = get_team_batting_stats(season, all_team_ids)
        schedule    = get_schedule_and_results(season, name_to_abbr)

        if schedule.empty:
            continue

        total = len(schedule)
        print(f"  Resolving starters from boxscores ({total} games)...")
        matched = skipped = 0

        for i, (_, game) in enumerate(schedule.iterrows()):
            if (i + 1) % 100 == 0:
                print(f"    {i + 1}/{total}...")
                save_starter_cache(starter_cache)

            away_abbr = game["away_team"]
            home_abbr = game["home_team"]

            away_pid, home_pid = get_starters_from_boxscore(game["game_pk"], starter_cache)
            away_p = find_pitcher_by_id(away_pid, pitchers)
            home_p = find_pitcher_by_id(home_pid, pitchers)

            away_bat = team_batting[team_batting["team_id"] == abbr_to_id.get(away_abbr)]
            home_bat = team_batting[team_batting["team_id"] == abbr_to_id.get(home_abbr)]

            if away_p is None or home_p is None or away_bat.empty or home_bat.empty:
                skipped += 1
                continue

            away_bat = away_bat.iloc[0]
            home_bat = home_bat.iloc[0]

            all_games.append({
                "season":                   season,
                "date":                     game["date"],
                "away_team":                away_abbr,
                "home_team":                home_abbr,
                "away_era":                 away_p["era"],
                "away_fip":                 away_p["fip"],
                "away_era_fip_gap":         away_p["era_fip_gap"],
                "away_k_pct":               away_p["k_pct"],
                "away_gs":                  away_p["gs"],
                "home_era":                 home_p["era"],
                "home_fip":                 home_p["fip"],
                "home_era_fip_gap":         home_p["era_fip_gap"],
                "home_k_pct":               home_p["k_pct"],
                "home_gs":                  home_p["gs"],
                "era_diff":                 home_p["era"] - away_p["era"],
                "fip_diff":                 home_p["fip"] - away_p["fip"],
                "k_pct_diff":               home_p["k_pct"] - away_p["k_pct"],
                "away_ops":                 away_bat["ops"],
                "home_ops":                 home_bat["ops"],
                "ops_diff":                 home_bat["ops"] - away_bat["ops"],
                "away_team_k_pct":          away_bat["team_k_pct"],
                "home_team_k_pct":          home_bat["team_k_pct"],
                "away_p_vs_home_lineup_k":  away_p["k_pct"] - home_bat["team_k_pct"],
                "home_p_vs_away_lineup_k":  home_p["k_pct"] - away_bat["team_k_pct"],
                "home_win":                 game["home_win"],
            })
            matched += 1

        save_starter_cache(starter_cache)
        print(f"  Matched: {matched}  |  Skipped: {skipped}")

    return pd.DataFrame(all_games)


if __name__ == "__main__":
    print("Fetching training data...\n")
    df = build_dataset(seasons=[2025, 2026])

    if df.empty:
        print("No data returned. Check your connection.")
    else:
        df.to_csv(DATA_PATH, index=False)
        print(f"\nSaved {len(df)} games to {DATA_PATH}")
