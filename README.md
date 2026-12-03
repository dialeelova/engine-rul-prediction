# Predicting Jet Engine Failure with Machine Learning

Estimating how many flight cycles a turbofan engine has left before it fails (Remaining Useful Life, or RUL) from its sensor data, using NASA's C-MAPSS simulation dataset. I compare five approaches, from a naive guess to a deep learning model, and then test how the predictions would work as a real maintenance policy.

## Summary

- **Task:** predict an engine's remaining life in cycles from 14 informative sensors and 3 operating settings
- **Best model:** LSTM with an error of about 20 cycles (MAE), compared with about 41 for a naive "always predict the average" baseline
- **Most useful finding:** smoothed (rolling-average) sensor features carried most of the predictive signal for XGBoost
- **Practical angle:** simulated a "schedule maintenance when predicted RUL drops below X" policy and measured missed failures vs false alarms

## Why this matters

Unplanned engine failures are dangerous and expensive, but replacing parts too early wastes money. Predictive maintenance tries to find the right moment, which is a major topic in industry (Industry 4.0). This project looks at both sides: how accurate the predictions are, and what happens when you act on them.

## Dataset

NASA C-MAPSS, subset **FD001**: 100 training engines run until failure, 100 test engines stopped before failure, with 21 sensors and 3 operating settings recorded every cycle. True RUL values for the test engines are provided separately.

## Approach

| Step | What I did | Script |
|---|---|---|
| 1. Data preparation | Loaded raw logs, fixed a column-count mismatch (the documentation says 26 sensors, the data has 21), computed RUL labels for training engines | `load_data.py` |
| 2. Exploration | Plotted sensor behaviour over engine lifetimes and found 7 of 21 sensors that never change (removed) | `explore_data.py` |
| 3. Baselines | Naive average prediction and linear regression | `baseline_model.py` |
| 4. Advanced models | Added rolling-average features, trained Random Forest and XGBoost, analysed feature importance | `advanced_model.py` |
| 5. Deep learning | LSTM over 30-cycle sliding windows of sensor history | `lstm_model.py` |
| 6. Error analysis | Studied the largest errors and simulated a maintenance policy | `insights.py` |

## Results

| Model | MAE (cycles) |
|---|---|
| Naive baseline (predict the average) | 40.88 |
| Linear Regression | 25.59 |
| Random Forest | 24.72 |
| XGBoost | 23.17 |
| LSTM | 20.20* |

MAE = mean absolute error on the 100 test engines, lower is better.

*\*The LSTM was evaluated with RUL capped at 125 cycles (common practice for this dataset), while the other models were scored against uncapped RUL. The cap favours the LSTM slightly, so the models are not perfectly comparable. See Limitations.*

## What I found

**1. Some sensors carry no information.** Seven sensors were constant for every engine and were dropped. Compare a constant sensor (left) with one that drifts upward as the engine degrades (right):

![Constant vs informative sensor](notebooks/useless_vs_useful_sensor.png)

**2. Engines degrade at very different speeds.** The overall trend is the same, but failure timing varies a lot between engines, so the model has to learn the pattern of degradation, not a fixed lifespan:

![Sensor 2 across five engines](notebooks/sensor2_multiple_engines.png)

**3. Smoothed features mattered most for XGBoost.** All of its 10 most important features were rolling averages, and `sensor_4`'s rolling average alone accounted for about 36% of total importance.

**4. A neural network can fail without any error message.** My first LSTM scored 67.91 MAE, worse than the naive baseline, because the inputs were scaled to 0-1 but the targets were not. Scaling the target fixed it.

**5. The worst errors were overestimates.** All 10 of XGBoost's largest errors predicted more remaining life than the engine really had, up to about 126 cycles too high. This is the dangerous direction for maintenance planning.

![Prediction error vs true RUL](notebooks/error_vs_true_rul.png)

## Maintenance policy simulation

Using XGBoost's predictions, I flagged an engine for maintenance when its predicted RUL fell below a threshold, then counted how many truly critical engines (real RUL below the same threshold) were caught.

| Threshold | Critical engines caught | Missed | False alarms |
|---|---|---|---|
| 30 cycles | 17 of 25 (68%) | 8 | 1 |
| 45 cycles | 22 of 28 (79%) | 6 | 4 |
| 60 cycles | 34 of 39 (87%) | 5 | 3 |

A higher threshold catches more critical engines, and false alarms stayed low in this test. Even so, some failures are still missed, so a real deployment would need a safety margin and a sensible threshold chosen with cost in mind.

## Limitations and next steps

- The LSTM and the other models were not scored under identical conditions (see the note under Results). Next step: re-evaluate every model with the same RUL cap.
- Only the FD001 subset (single operating condition) was used. FD002-FD004 are harder.
- No separate validation set or hyperparameter tuning, and each model was trained once. Results on 100 test engines can vary.
- Never tested XGBoost without the rolling features, so their exact contribution is not isolated.
- Ideas: LSTM with early stopping, uncertainty estimates for predictions, and a small interactive demo app.

## Project structure

```
data/raw/               Original NASA C-MAPSS files
data/processed/         Cleaned datasets and list of constant sensors
notebooks/              Saved plots
src/load_data.py        Data loading and RUL calculation
src/explore_data.py     Exploratory analysis and plots
src/baseline_model.py   Naive baseline and linear regression
src/advanced_model.py   Random Forest, XGBoost, feature importance
src/lstm_model.py       LSTM model
src/insights.py         Error analysis and maintenance policy simulation
```

## How to run

Run from the project root, in this order:

```bash
pip install pandas numpy scikit-learn xgboost torch matplotlib seaborn
python src/load_data.py
python src/explore_data.py
python src/baseline_model.py
python src/advanced_model.py
python src/lstm_model.py
python src/insights.py
```
