# MLB Machine Learning Game Predictor

A machine learning model that predicts the outcome of MLB games using pitching and lineup data pulled directly from the MLB Stats API.

## How It Works

The model is trained on completed game results from the 2025 and 2026 MLB seasons. For each game it learns the relationship between the following inputs and the win/loss outcome:

**Pitching**
- ERA, FIP, and ERA-FIP gap (used to identify pitchers over/underperforming their true talent)
- Strikeout rate (K%)
- K% matchup — how a pitcher's strikeout rate compares against the opposing lineup's contact tendencies

**Lineup**
- Team OPS
- Team strikeout rate

**Form**
- Each team's win percentage over their last 10 games

The model outputs a win probability for the home team. Predictions are labeled High, Medium, or Low confidence based on how far the probability sits from 50/50.

**Accuracy: ~61.5%** on held-out games (Vegas lines typically sit around 58%)

## Quickstart

**Install dependencies:**
```bash
pip install -r requirements.txt
```

**First-time setup** (takes ~10 minutes, fetches all historical game data):
```bash
python 01_fetch_training_data.py
python 02_add_form.py
python 03_train_model.py
```

**Predict today's games:**
```bash
python 04_predict_today.py
```

**Weekly update** (run this to keep the model current):
```bash
python update_and_retrain.py
```

## Project Structure

```
├── 01_fetch_training_data.py   # Pulls game results and pitcher/lineup stats from MLB API
├── 02_add_form.py              # Calculates rolling last-10 win% for each team
├── 03_train_model.py           # Trains and saves the prediction model
├── 04_predict_today.py         # Fetches today's starters and outputs predictions
├── update_and_retrain.py       # Runs all three update steps in sequence
├── data/
│   └── games.csv               # Training dataset (auto-generated)
└── model/
    └── predictor.pkl           # Saved model (auto-generated)
```

## Data Source

All data is pulled from the [MLB Stats API](https://statsapi.mlb.com) — no scraping or third-party dependencies required. FIP is calculated from raw counting stats using the standard formula.

## Notes

- Starters are pulled using the hydrated `probablePitcher` endpoint, which typically has full slates available by mid-morning on game day
- The model uses a chronological train/test split — it is always evaluated on games it hasn't seen
- Re-run `update_and_retrain.py` weekly during the season to keep the training data current
