# NFL Big Data Bowl 2026 - Prediction (CENG 313 Project)

## 1. Team Members
| Name | Student ID | GitHub Username |
|------|------------|-----------------|
| Eray Akpınar | 24118080067 | @erayakpnr |

---

## 2. Chosen Kaggle Competition
* **Competition:** [NFL Big Data Bowl 2026 - Prediction](https://www.kaggle.com/competitions/nfl-big-data-bowl-2026-prediction/)
* **Goal:** Predict the future $(x, y)$ field coordinates of targeted offensive and defensive NFL players while the football is in the air during pass plays.
* **Evaluation Metric:** Root Mean Squared Error (RMSE) of 2D Euclidean distance between predicted and actual $(x, y)$ coordinates.

---

## 3. Dataset Description
The dataset uses NFL Next Gen Stats player tracking data (10 Hz, 1 frame = 0.1 s):
* **`input_2023_w[01-18].csv`:** Pre-pass tracking frames (`x`, `y`, speed `s`, acceleration `a`, orientation `o`, motion angle `dir`, player roles/positions, `ball_land_x`/`ball_land_y`).
* **`output_2023_w[01-18].csv`:** Ground-truth $(x, y)$ coordinates while the ball is in flight for designated target players (`player_to_predict == True`).
* **`test_input.csv` & `test.csv`:** Test input sequences and target frame templates.

---

## 4. Approach

### Assignment 1: EDA & Baselines
* **EDA:** Inspected speed/acceleration/angle distributions, position-based speed differences, and 2D NFL field trajectories (`src/utils.py`).
* **Baseline Models (`src/models.py`):**
  1. **Stationary Hold:** Keeps each player at the last observed pre-pass coordinate.
  2. **Physics Kinematic:** Constant-velocity linear extrapolation with deceleration damping (`0.85`).
  3. **Ridge Regression:** Predicts $(\Delta x, \Delta y)$ from last-frame kinematics, time horizon ($\Delta t$), and ball-landing distance vectors.

### Assignment 2: Proposed Solution (`LightGBM + XGBoost Ensemble`)
* **Advanced Feature Engineering (`src/data.py` — 61 features):**
  * **Play-Direction Normalization:** Rotates plays going `left` by 180° so all offenses attack left-to-right, and inverts predicted coordinates back to original field space.
  * **Temporal Lag Dynamics:** Estimates acceleration vectors $(a_x, a_y)$ from consecutive frames, plus 3- and 5-frame speed/direction changes (`ds_last3`, `ddir_last3`, `s_mean_last5`, `s_std_last5`).
  * **Ball-Pursuit Geometry:** Dot-product alignment and perpendicular velocity relative to the ball landing spot, orientation alignment, and required speed to arrive on time.
  * **Multi-Player Spatial Context:** Distance and offset to the nearest opponent and teammate, local opponent crowd density (`n_opp_within_3y`, `n_opp_within_5y`), and closest opponent distance to the ball landing spot (`def_advantage`).
  * **Time Horizon Interactions:** Normalized `flight_progress` ($\Delta t / T_{\text{total}}$) and kinematic-to-ball interpolated displacement blends.
* **Model Architecture (`src/models.py`):**
  * Trains separate LightGBM and histogram-based XGBoost regressors for normalized $(\Delta x_{\text{norm}}, \Delta y_{\text{norm}})$ displacement using early stopping on out-of-sample Weeks 7–8.
  * Combines both models via a **Weighted Ensemble** whose weights are tuned to minimize 2D Euclidean RMSE on the validation set.

---

## 5. Results Comparison (Out-of-Sample Validation: Weeks 7–8)

| Model | Validation RMSE (Yards) | Improvement vs Best Baseline (%) |
|-------|-------------------------|----------------------------------|
| Baseline 1: Stationary Hold | 5.728847 | -210.81% |
| Baseline 2: Physics Kinematic | 2.362527 | -28.18% |
| Baseline 3: Ridge Regression | 1.843180 | 0.00% (Best Baseline) |
| Proposed A: LightGBM (Adv. Features) | 0.924003 | +49.87% |
| Proposed B: XGBoost (Adv. Features) | 0.936279 | +49.20% |
| **Proposed Final: Weighted Ensemble (LGB 0.675 / XGB 0.325)** | **0.920630** | **+50.05%** |

* **Key Takeaway:** Adding play-direction normalization, lag dynamics, ball-pursuit geometry, and multi-player spatial context with gradient boosted trees cuts validation RMSE from **1.8432 yards** (best Assignment 1 baseline) down to **0.9206 yards** (**50.05% error reduction**). Blending LightGBM (`w_lgb = 0.675`) and XGBoost (`w_xgb = 0.325`) further improves over both individual models (`0.9240` and `0.9363`).

---

## 6. Repository Structure & How to Run
```text
├── README.md
├── requirements.txt
├── .gitignore
├── assignment1_eda_baseline.ipynb
├── assignment2_solution.ipynb
├── data/
│   └── README.md
├── submissions/
│   └── README.md
└── src/
    ├── data.py      # Multi-week loader, baseline & advanced feature engineering
    ├── models.py    # Baseline models, LightGBM, XGBoost & Weighted Ensemble
    └── utils.py     # EDA, error analysis & trajectory comparison visualizations
```
1. Open `assignment1_eda_baseline.ipynb` or `assignment2_solution.ipynb` in **Google Colab**.
2. Upload your `kaggle.json` API token to `/content/kaggle.json`.
3. Update the repository clone URL in Cell 2 if needed, then run all cells sequentially.

---

## 7. Progress Logs
* **2026-10-15:** Selected competition topic and initialized repository structure.
* **2026-11-05:** Implemented data loader and kinematic preprocessing pipeline (`src/data.py`).
* **2026-11-09:** Created EDA distribution plots and 2D field trajectory visualizer (`src/utils.py`).
* **2026-11-12:** Completed Assignment 1 baselines (`src/models.py`), `assignment1_eda_baseline.ipynb`, and repository hygiene files (`requirements.txt`, `.gitignore`, `data/`, `submissions/`).
* **2026-12-28:** Added multi-week loader, direction normalization, lag dynamics, ball-pursuit geometry, and spatial interaction features in `src/data.py`.
* **2026-12-28:** Added model comparison, error-by-horizon, error-by-position, feature importance, and trajectory comparison plots in `src/utils.py`.
* **2026-12-28:** Implemented LightGBM, XGBoost, and Weighted Ensemble models in `src/models.py` and executed `assignment2_solution.ipynb`.

---

## 8. Kaggle Submission History
| Date | Submission File | Model Description | Public / Private Score (RMSE) |
|------|-----------------|-------------------|-------------------------------|
| 2026-11-12 | `submission_baseline.csv` | Kinematic / Ridge Baseline (Assignment 1) | 2.044564 |
| 2026-12-28 | `submission_final.parquet` | LightGBM + XGBoost Ensemble (Assignment 2) | Public: 0.00000 (post-deadline) / Private: **0.68431** |

*Note: Post-deadline late submissions display `0.00000` on the Public Score column; `Private score` reflects the actual evaluated score. Local validation reports 2D Euclidean RMSE (`sqrt(MSE_x + MSE_y)`), whereas Kaggle's leaderboard scale is likely smaller by a factor of `sqrt(2)` (e.g., `0.68431 × √2 ≈ 0.9678` yards, consistent with the `0.9206` local ensemble CV).*
