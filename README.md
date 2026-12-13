# F1 Lap Time Predictor

Predicts a Formula 1 driver's lap time on each tyre compound (Soft, Medium, Hard) and recommends the fastest option, using a linear regression model trained on driver, car and track features.

```
Lap Time Predictions for Different Tire Types:
Soft: 1:37.326
Medium: 1:42.870
Hard: 1:22.082

Best tire type based on predictions: Hard
```

## How it works

1. Loads four track datasets (`formula_one_data_A.csv` to `formula_one_data_D.csv`) and merges them.
2. One-hot encodes categorical features: tyre type, track, and weather.
3. Trains a scikit-learn `LinearRegression` on driver awareness, driver pace, engine power, fuel efficiency, fuel load, car weight and the encoded categories.
4. For a chosen driver and track, predicts the lap time on each tyre compound and picks the fastest.

## Run it

```bash
pip install -r requirements.txt
python model.py
```

You'll be asked for a driver ID (1–5), the current tyre type and the track (`Track A`–`Track D`).

## Data and limitations

- The dataset is **small and synthetic**: 20 hand-made rows across 4 tracks. The project demonstrates the modelling pipeline; the predictions are not real F1 lap times.
- With 4 test rows, the printed error is only a sanity check.
- Linear regression can't capture tyre degradation over a stint or interactions such as weather × tyre.

## Next steps

- Train on real timing data with [FastF1](https://github.com/theOehrly/Fast-F1) (real lap and tyre data from F1 sessions).
- Add stint length and tyre age as features, and compare against a gradient-boosted model.
- Evaluate with cross-validation per track.
