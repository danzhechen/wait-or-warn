# Evaluation inputs

## Screw-Leg

Each development or fresh NPZ contains per-window integer attempt and family IDs, fold, forecast time in seconds, binary completion label, slow-progress flag and arrays of Current and History completion probabilities. Probability rows correspond to seeds 7, 8 and 9. IDs are local to each cohort. The matching attempts CSV contains an inventory including attempts with no eligible forecast. The slow-success flag for warnings applies to whole attempts. Forecast subgroup membership applies to individual windows.

The window archives contain float32 arrays named X with shape (forecasts, 40, 176). Time advances by 0.1 seconds between observations. The final features include elapsed time, time remaining, waypoint age and count, retraction state and goal error. A slow forecast is eligible at 8, 12, 16 or 20 seconds with no net waypoint gain in the window, waypoint age at least 3.9 seconds and a reduction in goal error of at most 0.005. The development inventory also includes four-second forecasts. Each source window was checked against its archival identity during preparation.

The fold configuration contains training indices, sample weights, and normalization means and standard deviations. Frozen parameters are stored in a NumPy archive under arm, fold, seed and parameter name. Sets of cutoff values are keyed by arm, seed and fold. These artifacts come from the matched development comparison and the subsequent fixed 64-layout feasibility draw. One incomplete pair was excluded from the fresh pilot.

## PushT

The PushT comparison uses cached evaluation episodes from the study by Agia and colleagues. The CSV contains project-computed episode errors and evaluation labels. [Source study](https://proceedings.mlr.press/v270/agia25a.html)

Each CSV row is one development episode. Source cell and episode identify it. The table includes the outcome, number of eligible windows, time-only Brier error, and per-episode errors from the four matched geometry/command arms. Episode means give equal weight to each episode, including shorter ones. The time prior came from the fitting split.

Screw-Leg simulations used the [Play2Perfect assembly controller](https://github.com/kushal2000/play2perfect). The completion observers in this repository were trained separately. The included arrays are numerical windows and model outputs from the observer studies.


Play2Perfect was developed by Tyler Ga Wei Lum, Kushal Kedia, C. Karen Liu and Jeannette Bohg. The upstream code and simulator assets are distributed by their maintainers. This release contains project-generated simulated observations, separately trained completion-observer parameters, and computed evaluation outputs. The recorded policy actions are numerical outputs from simulated runs. [Upstream source at the project revision](https://github.com/kushal2000/play2perfect/tree/f67ef457e0929c3d0a87f597fbdf8ce583b9432b) · [Tyler Lum’s fork](https://github.com/tylerlum/play2perfect) · [Upstream controller checkpoints](https://huggingface.co/Kushal20/play2perfect-checkpoints) · [Upstream MIT notice](../notices/Play2Perfect-LICENSE)
