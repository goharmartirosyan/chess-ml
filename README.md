# Predicting Human Exploitation of Chess Mistakes Using Machine Learning

> To what extent can machine learning predict whether a human chess player will capitalize on an opponent’s serious mistake, both immediately and over subsequent moves?

This project studies human play after Stockfish identifies a serious mistake: a loss of more than 20 winning-chance percentage points, with the pre-mistake winning chance between 10% and 90%. Immediate exploitation is measured by whether the actual opponent reply preserves at least 75% of that damage. Longer-term persistence is measured by the change in damage after 2, 4, 6 and 10 plies (half-moves), from the original mistake-maker’s perspective.

## Main models and results

The final evaluation was **completed once on 21 November 2026**, using a separate March 2025 sample after models, features and thresholds were frozen. The [execution record](final_evaluation/run_provenance.json) documents completion; status flags in `freeze/` describe the historical pre-test stage.

| Model or comparison | What it predicts | Final-test result |
| --- | --- | --- |
| **Primary LightGBM regressors** — five development archives | Change in damage at 2, 4, 6 and 10 plies, using engine, rating, clock, position and MultiPV features | MAE reductions over no-change: **0.21%, 0.93%, 1.54% and 2.36%**, respectively. Spearman correlations: **0.096–0.140**. Training-mean is also reported as a baseline. |
| **Raw Maia-2 probability** — externally pretrained human-move policy | Probability that the immediate reply preserves at least 75% of initial damage, with a fixed 0.5 classification cutoff | **73.69% accuracy**, versus **55.07%** for the training-majority baseline; **72.87% balanced accuracy**, **0.8102 ROC-AUC**, **0.179704 Brier score**. |
| **Immediate-reply LightGBM, with and without Maia-2** — four development archives | The same immediate event, using initial damage and opponent Elo, then adding only the Maia-2 probability | Accuracy increased from **56.70% to 73.39%**; Brier score improved from **0.243971 to 0.176765**. |
| **10-ply LightGBM, with and without Maia-2** — four development archives | Change in damage at 10 plies, using the same 24 baseline features, then adding only Maia-2 | MAE decreased from **24.0661 to 23.6892** percentage points; Spearman increased from **0.0784 to 0.1464**. |

Immediate replies are meaningfully predictable, while longer-term damage changes remain weakly predictable. Primary improvements at 2 and 4 plies have confidence intervals containing zero; improvements at 6 and 10 plies are positive but small. These are predictive associations, not causal explanations. UltraBullet results are a small-sample limitation, not a finding. Complete metrics, paired game-cluster confidence intervals and limitations are in the [final report](final_evaluation/REPORT.md).

The following descriptive shares use all **3,380 test mistakes from 955 games**, including the existing terminal-result horizon targets. Define the unclipped retention ratio as `R_h = remaining_damage_h / initial_damage`.

| Subsequent plies | Mostly recovered: R <0.25 | Partially persistent: 0.25 <=R <0.75 | Strongly persistent: 0.75 <=R <=1.25 | Worsened: R >1.25 |
| --- | ---: | ---: | ---: | ---: |
| 2 | 18.25% | 9.64% | 59.94% | 12.16% |
| 4 | 24.17% | 9.32% | 49.85% | 16.66% |
| 6 | 26.86% | 9.14% | 43.49% | 20.50% |
| 10 | 30.38% | 7.66% | 38.20% | 23.76% |

The upper category boundary was revised from **1.0 to 1.25 on 5 December 2026**, after final testing, for descriptive reporting in the paper. The revised strongly persistent bin permits up to 25% additional damage. This reporting change leaves the numeric regression targets, the immediate retention threshold of 0.75, the probability cutoff of 0.5, all fitted models and performance results unchanged. The historical freeze and original category tables retain their 1.0 boundary. See [METHODOLOGY.md](METHODOLOGY.md) for both definitions and their scope.

## Two results notebooks

- [chess_development_results.ipynb](chess_development_results.ipynb): development validation, baseline and feature comparisons, and exploratory analyses. Validation groups mistakes by game; player-disjoint checks are reported separately.
- [chess_final_results.ipynb](chess_final_results.ipynb): the completed March 2025 test results, development-versus-test comparisons, metrics, confidence intervals, ROC and calibration plots. Both results notebooks contain embedded tables and can run without external datasets. The final notebook does not rerun model predictions.

## Datasets

The **five development archives** are April, June and July 2017, February 2018 and February 2019. The **four earlier archives** exclude February 2019 and are used for the local Maia-2 comparisons. Raw Maia-2 itself was not trained on these local CSVs.

Dataset CSVs are kept locally rather than published in this repository. Their paths and roles are listed below; the results notebooks run without these files.

| CSV | Rows / games | Used for |
| --- | ---: | --- |
| `dataset_exports/train_primary_five_archives.csv` | 23,167 / 6,512 | All four primary LightGBM regressors and their no-change/training-mean baseline reference cohort. |
| `dataset_exports/train_ten_ply_four_archives.csv` | 15,953 / 4,485 | Matched 10-ply LightGBM comparison, with and without the Maia-2 probability. |
| `dataset_exports/train_immediate_reply_four_archives.csv` | 15,851 / 4,472 | Immediate-reply LightGBM comparison, with and without Maia-2, and the majority/prevalence reference. Excludes 102 missing development replies. |
| `dataset_exports/test_features.csv` | 3,380 / 955 | Frozen March 2025 inputs for all final comparisons. |
| `dataset_exports/test_labels.csv` | 3,380 / 955 | Separate observed horizon targets and immediate labels, aligned to features by `row_id`; labels are never predictors. |

Immediate test evaluation excludes 24 mistakes with missing actual replies, leaving **3,356 mistakes from 951 games**. The 955-game denominator applies to the full test cohort and regression analyses. In the five-archive development cohort, 23,023 actual replies are valid and 144 are missing; the four-archive immediate comparison uses the smaller cohort listed above.

Training CSVs contain identifiers, approved predictors and targets. The [frozen model configuration](freeze/approved_models.json) specifies the predictors; target and identifier columns are not model inputs.

Overlapping development processing ranges produced 510 repeated entries in intermediate CSVs: 23,677 entries became 23,167 unique mistake observations after retaining the first `(source_pgn, game_index, ply)` entry. This was an extraction/merge overlap in our processing, not a finding that the original Lichess source contained 510 duplicate observations. Independent mistakes sharing the same FEN were retained. Games are identified by verified `site` and kept separate across training and validation partitions.

## Scope and limitations

- The test data are a supplied **partial March 2025 extract**, not the full monthly archive. Original PGN sampling ranges, extraction command and core engine binary identity were not independently recorded. New reply and MultiPV analyses use the pinned Stockfish 19 depth-18 procedure.
- The time-control mix differs: Rapid accounts for **3.79% of development versus 15.68% of test mistakes**, and Classical for **13.70% versus 0.06%**. Test UltraBullet contains only **40 mistakes / 9 games**. These cohort differences and small groups limit generalization.
- Development includes **69 correspondence mistakes / 21 games**: 46 mistakes in 2017, five in February 2018 and 18 in February 2019. Both clock fields, initial time and increment are missing on these rows; they account for all development missing clock values. Regression preprocessing uses training-fitted median imputation and missing indicators, rather than treating day-based clocks as seconds. The four-archive subset includes 51 correspondence mistakes / 14 games; test contains none.
- Maia-2 is an external pretrained policy with no live-clock input. Its individual training membership is not independently audited. Engine evaluations are finite-search estimates; PGN results used for post-end horizon targets cannot distinguish abandonment or disconnection. Bootstrap intervals condition on fitted predictions and are unadjusted for repeated comparisons.

## Code and execution records

Final training and evaluation commands are documented in [notebook_runs/COMMANDS.md](notebook_runs/COMMANDS.md).

- [scripts/frozen_chess_evaluation.py](scripts/frozen_chess_evaluation.py): fits the eight final LightGBM pipelines and evaluates the four frozen comparisons.
- [scripts/build_final_results_notebook.py](scripts/build_final_results_notebook.py): builds the final notebook from local saved-run artifacts; those reporting inputs are not included in a fresh clone.

[Model settings](freeze/approved_models.json), [dependency versions](freeze/requirements-modeling.txt) and [important SHA-256 hashes](freeze/final_hashes.json) identify the final implementation and artifacts. The hash record contains no fitted weights. Trained `.joblib` pipelines, Maia checkpoints, raw predictions and caches remain local; their hashes identify the exact artifacts used. Historical freeze records retain their pre-test status and paths, while `final_evaluation/run_provenance.json` records the completed evaluation. [METHODOLOGY.md](METHODOLOGY.md) describes the methods; the results notebooks contain the development and final-test evidence.
