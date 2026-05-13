"""
Step 4 — Predict today's games automatically.
Fetches today's schedule, pulls current stats, runs predictions.
Run this any day during the season.
"""

import pandas as pd
import numpy as np
import pickle
import os
import warnings
from datetime import date
import statsapi
import time
import pybaseball

warnings.filterwarnings("ignore")
pybaseball.cache.enable()

MODEL_PATH = os.path.join(os.path.dirname(__file__), "model", "predictor.pkl")
CURRENT_SEASON = 2026
FIP_CONSTANT = 3.15


def load_model():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


def calc_fip(k, bb, hbp, hr, ip):
    if ip == 0:
        return np.nan
    return ((13 * hr) + (3 * (bb + hbp)) - (2 * k)) / ip + FIP_CONSTANT


def get_current_pitcher_stats():
    print("Fetching current pitcher stats from MLB API...")
    all_splits = []
    offset = 0
    while True:
        resp = statsapi.get("stats", {
            "stats": "season",
            "group": "pitching",
            "season": CURRENT_SEASON,
            "sportId": 1,
            "gameType": "R",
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
        if int(st.get("gamesStarted", 0)) < 2:
            continue
        ip_str = str(st.get("inningsPitched", "0"))
        parts = ip_str.split(".")
        ip = int(parts[0]) + (int(parts[1]) / 3 if len(parts) > 1 and parts[1] else 0)
        k = int(st.get("strikeOuts", 0))
        bb = int(st.get("baseOnBalls", 0))
        hbp = int(st.get("hitBatsmen", 0))
        hr = int(st.get("homeRuns", 0))
        bf = int(st.get("battersFaced", 1))
        era_str = st.get("era", "0.00")
        era = float(era_str) if era_str not in ("-.--", "INF", "") else np.nan
        fip = calc_fip(k, bb, hbp, hr, ip)
        rows.append({
            "name": s["player"]["fullName"],
            "era": era,
            "fip": fip,
            "era_fip_gap": (era - fip) if pd.notna(era) and pd.notna(fip) else 0,
            "k_pct": k / bf if bf > 0 else 0,
            "gs": int(st.get("gamesStarted", 0)),
        })
    return pd.DataFrame(rows)


def get_current_team_batting():
    print("Fetching current team batting stats from MLB API...")
    teams = statsapi.get("teams", {"sportId": 1, "season": CURRENT_SEASON})["teams"]
    rows = []
    for team in teams:
        tid = team["id"]
        abbr = team["abbreviation"]
        resp = statsapi.get("stats", {
            "stats": "season",
            "group": "hitting",
            "season": CURRENT_SEASON,
            "sportId": 1,
            "gameType": "R",
            "teamId": tid,
            "playerPool": "ALL",
            "limit": 500,
        })
        splits = resp["stats"][0].get("splits", [])
        if not splits:
            continue
        total_k = sum(int(s["stat"].get("strikeOuts", 0)) for s in splits)
        total_pa = sum(int(s["stat"].get("plateAppearances", 0)) for s in splits)
        total_h = sum(int(s["stat"].get("hits", 0)) for s in splits)
        total_ab = sum(int(s["stat"].get("atBats", 1)) for s in splits)
        total_tb = sum(int(s["stat"].get("totalBases", 0)) for s in splits)
        total_bb = sum(int(s["stat"].get("baseOnBalls", 0)) for s in splits)
        total_hbp = sum(int(s["stat"].get("hitByPitch", 0)) for s in splits)
        total_sf = sum(int(s["stat"].get("sacFlies", 0)) for s in splits)
        denom = total_ab + total_bb + total_hbp + total_sf
        obp = (total_h + total_bb + total_hbp) / denom if denom > 0 else 0
        slg = total_tb / total_ab if total_ab > 0 else 0
        rows.append({
            "team": abbr,
            "ops": round(obp + slg, 3),
            "team_k_pct": round(total_k / total_pa, 3) if total_pa > 0 else 0,
        })
        time.sleep(0.1)
    return pd.DataFrame(rows)


def get_team_form():
    """Calculate last-10 win% for each team from current season schedule."""
    print("Calculating team form from current season results...")
    today = date.today().strftime("%Y-%m-%d")
    schedule = statsapi.schedule(
        start_date=f"{CURRENT_SEASON}-03-01",
        end_date=today
    )
    results = [g for g in schedule if g["status"] == "Final" and g["game_type"] == "R"]
    results.sort(key=lambda g: g["game_date"])

    team_results = {}
    for g in results:
        home = normalize_team_name(g["home_name"])
        away = normalize_team_name(g["away_name"])
        home_won = 1 if g["home_score"] > g["away_score"] else 0
        team_results.setdefault(home, []).append(home_won)
        team_results.setdefault(away, []).append(1 - home_won)

    form = {}
    for team, record in team_results.items():
        last10 = record[-10:]
        form[team] = sum(last10) / len(last10) if last10 else 0.5
    return form


def normalize_team_name(name):
    mapping = {
        "Arizona Diamondbacks": "ARI", "Atlanta Braves": "ATL",
        "Baltimore Orioles": "BAL", "Boston Red Sox": "BOS",
        "Chicago Cubs": "CHC", "Chicago White Sox": "CWS",
        "Cincinnati Reds": "CIN", "Cleveland Guardians": "CLE",
        "Colorado Rockies": "COL", "Detroit Tigers": "DET",
        "Houston Astros": "HOU", "Kansas City Royals": "KC",
        "Los Angeles Angels": "LAA", "Los Angeles Dodgers": "LAD",
        "Miami Marlins": "MIA", "Milwaukee Brewers": "MIL",
        "Minnesota Twins": "MIN", "New York Mets": "NYM",
        "New York Yankees": "NYY", "Oakland Athletics": "OAK",
        "Philadelphia Phillies": "PHI", "Pittsburgh Pirates": "PIT",
        "San Diego Padres": "SD", "San Francisco Giants": "SF",
        "Seattle Mariners": "SEA", "St. Louis Cardinals": "STL",
        "Tampa Bay Rays": "TB", "Texas Rangers": "TEX",
        "Toronto Blue Jays": "TOR", "Washington Nationals": "WSH",
        "Athletics": "OAK",
    }
    for full, abbr in mapping.items():
        if full in name or abbr == name:
            return abbr
    return name


def find_pitcher(name, pitcher_df):
    """Fuzzy name match against FanGraphs pitcher data."""
    if not name or name.strip() == "":
        return None
    last = name.split()[-1] if " " in name else name
    matches = pitcher_df[pitcher_df["name"].str.contains(last, case=False, na=False)]
    return matches.iloc[0] if not matches.empty else None


def confidence_label(prob):
    if prob >= 0.65 or prob <= 0.35:
        return "High"
    elif prob >= 0.58 or prob <= 0.42:
        return "Medium"
    else:
        return "Low"


def build_rationale(row, home_team, away_team, home_win_prob):
    parts = []

    # Pitcher edge
    fip_diff = row["home_fip"] - row["away_fip"]
    if abs(fip_diff) >= 0.75:
        better = home_team if fip_diff < 0 else away_team
        parts.append(f"Clear pitcher edge to {better} (FIP gap: {abs(fip_diff):.2f})")
    elif abs(fip_diff) >= 0.35:
        better = home_team if fip_diff < 0 else away_team
        parts.append(f"Slight pitcher edge to {better} (FIP gap: {abs(fip_diff):.2f})")

    # ERA vs FIP reliability check
    for team, gap in [(away_team, row["away_era_fip_gap"]), (home_team, row["home_era_fip_gap"])]:
        if abs(gap) >= 0.5:
            direction = "overperforming" if gap < 0 else "underperforming"
            parts.append(f"{team} starter {direction} ERA vs FIP (gap: {gap:+.2f})")

    # Lineup edge
    ops_diff = row["home_ops"] - row["away_ops"]
    if abs(ops_diff) >= 0.030:
        better = home_team if ops_diff > 0 else away_team
        parts.append(f"Lineup edge to {better} (OPS gap: {abs(ops_diff):.3f})")

    # Form
    form_diff = row["home_last10_winpct"] - row["away_last10_winpct"]
    if abs(form_diff) >= 0.3:
        hotter = home_team if form_diff > 0 else away_team
        parts.append(f"{hotter} significantly hotter in last 10 games")

    if not parts:
        parts.append("Signals are mixed — low-edge game")

    return ". ".join(parts) + "."


def predict_today():
    bundle = load_model()
    model = bundle["model"]
    scaler = bundle["scaler"]
    features = bundle["features"]

    pitcher_stats = get_current_pitcher_stats()
    team_batting = get_current_team_batting()
    team_form = get_team_form()

    today = date.today().strftime("%Y-%m-%d")
    print(f"\nFetching today's schedule ({today})...")

    # Hydrated call to get probable pitchers the default endpoint misses
    raw = statsapi.get("schedule", {
        "sportId": 1,
        "date": today,
        "hydrate": "probablePitcher",
        "gameType": "R",
    })
    games = []
    for date_entry in raw.get("dates", []):
        for g in date_entry.get("games", []):
            away = g.get("teams", {}).get("away", {})
            home = g.get("teams", {}).get("home", {})
            away_pitcher = away.get("probablePitcher", {}).get("fullName", "")
            home_pitcher = home.get("probablePitcher", {}).get("fullName", "")
            games.append({
                "game_id": g["gamePk"],
                "game_type": g.get("gameType", "R"),
                "away_name": away.get("team", {}).get("name", ""),
                "home_name": home.get("team", {}).get("name", ""),
                "away_probable_pitcher": away_pitcher,
                "home_probable_pitcher": home_pitcher,
                "status": g.get("status", {}).get("detailedState", ""),
            })
    games = [g for g in games if g["game_type"] == "R"]

    if not games:
        print("No games scheduled today.")
        return

    print(f"Found {len(games)} games. Running predictions...\n")
    print("=" * 70)

    predicted = 0
    skipped = 0

    for game in games:
        away_name = game["away_name"]
        home_name = game["home_name"]
        away_abbr = normalize_team_name(away_name)
        home_abbr = normalize_team_name(home_name)
        away_starter_name = game.get("away_probable_pitcher", "")
        home_starter_name = game.get("home_probable_pitcher", "")

        away_p = find_pitcher(away_starter_name, pitcher_stats)
        home_p = find_pitcher(home_starter_name, pitcher_stats)

        # Manual fallback for any still-missing starters
        if away_p is None or home_p is None:
            print(f"\n{away_name} @ {home_name}  —  starter(s) not found automatically.")
            if away_p is None:
                name = input(f"  Enter away starter name for {away_name} (or press Enter to skip): ").strip()
                if name:
                    away_p = find_pitcher(name, pitcher_stats)
                    if away_p is None:
                        print(f"  '{name}' not found in pitcher stats. Skipping game.")
            if home_p is None:
                name = input(f"  Enter home starter name for {home_name} (or press Enter to skip): ").strip()
                if name:
                    home_p = find_pitcher(name, pitcher_stats)
                    if home_p is None:
                        print(f"  '{name}' not found in pitcher stats. Skipping game.")

        if away_p is None or home_p is None:
            print(f"{away_name} @ {home_name}  —  SKIPPED")
            skipped += 1
            continue

        away_bat = team_batting[team_batting["team"] == away_abbr]
        home_bat = team_batting[team_batting["team"] == home_abbr]

        if away_bat.empty or home_bat.empty:
            print(f"{away_name} @ {home_name}  —  SKIPPED (team batting data missing)")
            skipped += 1
            continue

        away_bat = away_bat.iloc[0]
        home_bat = home_bat.iloc[0]


        away_form = team_form.get(away_abbr, 0.5)
        home_form = team_form.get(home_abbr, 0.5)

        row = {
            "away_era": away_p["era"],
            "away_fip": away_p["fip"],
            "away_era_fip_gap": away_p["era_fip_gap"],
            "away_k_pct": away_p["k_pct"],
            "away_gs": away_p["gs"],
            "home_era": home_p["era"],
            "home_fip": home_p["fip"],
            "home_era_fip_gap": home_p["era_fip_gap"],
            "home_k_pct": home_p["k_pct"],
            "home_gs": home_p["gs"],
            "era_diff": home_p["era"] - away_p["era"],
            "fip_diff": home_p["fip"] - away_p["fip"],
            "k_pct_diff": home_p["k_pct"] - away_p["k_pct"],
            "away_ops": away_bat["ops"],
            "home_ops": home_bat["ops"],
            "ops_diff": home_bat["ops"] - away_bat["ops"],
            "away_team_k_pct": away_bat["team_k_pct"],
            "home_team_k_pct": home_bat["team_k_pct"],
            "away_p_vs_home_lineup_k": away_p["k_pct"] - home_bat["team_k_pct"],
            "home_p_vs_away_lineup_k": home_p["k_pct"] - away_bat["team_k_pct"],
            "away_last10_winpct": away_form,
            "home_last10_winpct": home_form,
            "form_diff": home_form - away_form,
        }

        X = pd.DataFrame([row])[features]
        X_scaled = scaler.transform(X)
        home_win_prob = model.predict_proba(X_scaled)[0][1]
        away_win_prob = 1 - home_win_prob

        predicted_winner = home_name if home_win_prob >= 0.5 else away_name
        confidence = confidence_label(home_win_prob)
        rationale = build_rationale(row, home_name, away_name, home_win_prob)

        print(f"Game:     {away_name} @ {home_name}")
        print(f"Starters: {away_starter_name} (away)  vs  {home_starter_name} (home)")
        print(f"Pitcher stats: Away ERA {away_p['era']:.2f} / FIP {away_p['fip']:.2f} | "
              f"Home ERA {home_p['era']:.2f} / FIP {home_p['fip']:.2f}")
        print(f"Lineup:   Away OPS {away_bat['ops']:.3f} | Home OPS {home_bat['ops']:.3f}")
        print(f"Form:     Away last-10: {away_form:.0%} | Home last-10: {home_form:.0%}")
        print(f"Prediction: {predicted_winner}  ({home_win_prob:.0%} home / {away_win_prob:.0%} away)")
        print(f"Confidence: {confidence}")
        print(f"Rationale:  {rationale}")
        print("-" * 70)
        predicted += 1

    print(f"\nPredicted: {predicted} games  |  Skipped (TBD starters): {skipped} games")


if __name__ == "__main__":
    predict_today()
