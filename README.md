# NFL Game Winner Prediction
A short hands-on project to build experience with data engineering and machine learning, applied to NFL game prediction.
This binary classifier predicts NFL game winners (home vs away) using historical team stats, betting lines, and game context. Trained on 2010–2022, tested on 2023–2024.

## Results

| Model | Test Accuracy |
|---|---|
| Logistic Regression | ~67% |
| Random Forest | ~68% |
| XGBoost | ~65% |

## How It Compares to Vegas

| Predictor | Accuracy |
|---|---|
| Coin flip | ~50% |
| **These models** | **~65–68%** |
| Vegas opening line | ~63–65% |
| Vegas closing line | ~67% |

These models uses only free, publicly available historical data with no real-time information. The fact that it's competitive with Vegas opening lines suggests the features are capturing real signal. The remaining gap is largely explained by features these models don't have — verified injury reports, confirmed starters, and sharp bettor movement that closing lines incorporate.

## Why All Three Models Score Similarly

All models converge to the same accuracy ceiling. This means the bottleneck is **data richness, not model complexity**. The features only contain so much predictive signal — a better algorithm won't help once that ceiling is hit.

## What Would Close the Gap

- **Verified injury reports** — who is actually playing that week
- **Individual player quality** — QB EPA, starter ratings by position
- **Coaching data** — win %, tenure, scheme tendencies
- **Elo ratings** — dynamic rolling team strength scores
- **Real-time weather** — confirmed conditions at kickoff

Vegas closing lines factor in all of the above minutes before kickoff. A model with verified pre-game injury status alone is estimated to close 2–4% of the accuracy gap.

## Features Used

- Previous season win %, points scored/allowed, point differential
- Current season rolling stats (last 4 games)
- Vegas spread, over/under, moneyline
- Days rest, roof type, surface, temperature, wind
- Team identity one-hot encoded (the model will know the Patriots are historically good or Jets historically bad)
- Snap count deviation (injury proxy)

## Models

**Logistic Regression** — the baseline. Simple, fast, and interpretable. If a more complex model can't beat this, something is wrong with the data or pipeline.

**Random Forest** — builds hundreds of decision trees and averages their predictions. Handles non-linear relationships well and is robust to noisy or irrelevant features.

**XGBoost** — builds trees sequentially, each one correcting the errors of the last. Generally the strongest performer on structured tabular data like this, and includes a ROC curve and confidence analysis to better understand where the model is and isn't sure.

All three are trained on the same data so their results can be directly compared.

## Data Source

[`nfl_data_py`](https://github.com/nflverse/nfl_data_py) — covers NFL 2010–2024.

## Setup

```bash
conda create -n nflbinary python=3.10 -y
conda activate nflbinary
pip install nfl_data_py xgboost scikit-learn pandas numpy matplotlib seaborn joblib jupyter pyarrow
python run_pipeline.py
```

Then open any of the three model notebooks to train and evaluate.
