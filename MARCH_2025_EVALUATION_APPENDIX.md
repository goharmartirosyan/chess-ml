# March 2025 evaluation — technical appendix

Updated 2026-12-06. The authorized one-time final evaluation **completed on 21 November 2026**. Source/configuration freeze commit: `bbe496325c83b8695a52cb1b93896ed4e8a34768`; execution commit: `729c8abd011c9dd2868c2fea2cc514f69823a474`. The [execution record](final_evaluation/run_provenance.json) documents authorization, the completed run and verification; the [final report](final_evaluation/REPORT.md) gives its results. The supplied-extract input recipe and its legacy provenance limitations remain unchanged.

The [one-page plan](MARCH_2025_EVALUATION_PLAN.md) and original freeze records are historical pre-test documents; their pending-authorization wording and status flags describe that earlier stage. This appendix distinguishes those records from completed execution and from the descriptive category revision dated 5 December 2026. No frozen model, training target, evaluator, original metric or hash record is rewritten by this documentation update.

## A. Development cohorts

| Training cohort | Archives | Existing development sample |
| --- | --- | --- |
| Primary | 2017-04, 2017-06, 2017-07, 2018-02, 2019-02 | 23,167 mistakes / 6,512 games |
| Matched ten-ply secondary | First four months above, excluding 2019-02 | 15,953 mistakes / 4,485 games |
| Immediate-reply secondary | Same four earlier months, valid actual replies only | 15,851 replies / 4,472 games; 102 missing replies excluded |

Canonical table: `development_with_multipv.csv`, recorded SHA-256 `aca96c1cdcd20ea654dbca181acf69aa5d9396a89fc2bbb95532ee88189653e6`. Overlapping extraction/merge ranges in our development processing introduced **510 repeated entries into an intermediate 23,677-row CSV**. Keeping the first `(source_pgn, game_index, ply)` entry produced 23,167 unique mistake observations. The 510 entries are a processing-overlap issue, not evidence that 510 original Lichess source observations were duplicates. Independent mistakes with the same FEN were retained; this was not FEN-based deduplication. The intermediate table is not a training input.

Mistake key: `(source_pgn, game_index, ply)`; verified game key: `site`. Duplicate resolution and cross-cohort game-identity checks were completed before final evaluation; no final-test game entered development training. Missing actual replies remain eligible for feature generation/later horizons where existing target rules permit and are excluded from immediate-reply scoring. All models within a comparison share the same eligible rows.

The March 2025 test cohort has **3,380 mistakes /955 games**. Immediate scoring excludes 24 missing replies, leaving **3,356 mistakes /951 games**. For the full five-archive development summary, 23,023 replies are valid and 144 are missing; the immediate model comparison instead uses the four-archive sample above. Cohort distributions are mistake-weighted and describe selected mistakes, not the entire monthly PGN populations.

### Correspondence games and missing clocks

| Development archives | Correspondence mistakes | Games |
| --- | ---: | ---: |
| April, June and July 2017 | 46 | 12 |
| February 2018 | 5 | 2 |
| February 2019 | 18 | 7 |
| All five | 69 | 21 |
| Four earlier archives | 51 | 14 |

These rows have `time_control = "-"`, with both pre-move clock fields, initial time and increment missing. They account for every missing value in each development clock field: 69 /23,167 (0.298%), of which 46 /12,040 (0.382%) occur in the 2017 archives. The non-correspondence development rows and all March test rows have observed clock values. Test contains no correspondence games. Correspondence rows remained in training; regression preprocessing uses training-fitted median imputation and missing indicators. Their day-based clocks were not converted into real-time seconds. Maia routes them to Rapid without live-clock inputs. This small subgroup limits interpretation of the clock features as real-time playing constraints.

## C. Targets, engines and feature timing

```text
win(cp) = 100 / (1 + exp(-0.00368208 * cp))
initial_damage = win_before - win_after
remaining_damage_h = win_before - win_after_h
change_in_damage_h = win_after - win_after_h
persistence_ratio_h = 1 + change_in_damage_h / initial_damage
```

Selection: `10 <= win_before <= 90 AND initial_damage >20` percentage points. The >25 and >30 checks use subsets of fixed >20 predictions, without refitting. All scores retain the original mistake-maker perspective; ratios are unclipped.

**Revised descriptive categories for paper reporting, dated 5 December 2026:**

| Category | Unclipped retention ratio R_h |
| --- | --- |
| Mostly recovered | R_h <0.25 |
| Partially persistent | 0.25 <=R_h <0.75 |
| Strongly persistent | 0.75 <=R_h <=1.25 |
| Worsened | R_h >1.25 |

The original pre-test freeze and saved source category columns used strongly persistent `0.75 <=R_h <=1.0` and worsened `R_h >1.0`. They remain preserved as historical records. The 1.25 boundary is a **post-test descriptive reporting revision**, not a changed training target, predictive threshold or model. It transfers only `(1,1.25]` rows into the strongly persistent bin, which now permits up to 25% additional damage. The numeric regression targets, immediate positive event `R1 >=0.75`, later recovered/persistent split at 0.75, classifier cutoff 0.5, fitted pipelines and original performance results are unchanged. The revised descriptive tables evaluate `R_h =1 + saved change_in_damage_h / initial_damage` without clipping; exactly zero-change rows stay at R_h =1.

The declared core extraction depth is 18; all new reply/feature analyses enforce depth 18. Their engine is Stockfish 19, one thread, 64 MiB hash; binary SHA-256 `8eed61129d1493c5d1f2fd9323f0c54c47ac49319911fbde18c6b9c87e8b13c5`. See [engine identity](freeze/engine_identity.json) and the enrichment protocol. Original core-target binary identities and actual extraction command lines are unrecorded. The frozen test contract reuses the supplied core evaluations without recomputing them, so an engine-version match with historical targets cannot be independently certified.

Core/reply mate conversion is ±1000 cp. The existing historical MultiPV extractor uses ±100000 cp: preserve/version that feature contract for the existing model; never silently change its interpretation. Any proposed correction requires explicit development-side resolution and a new freeze before test preprocessing.

MultiPV: up to five opponent replies, depth 18, after the mistake and before the actual reply. `multipv_good_reply_count_10pp` counts lines within 10 winning-chance points of the opponent's best line. `multipv_best_second_gap_pp` is the best–second gap; one legal reply means missing, not zero. Keep `multipv_lines_returned` as metadata. The canonical development table has 76 valid missing gaps.

The separate `reasonable_candidate_moves` feature describes the **pre-mistake** position and the original mistake-maker's options. It counts returned MultiPV moves within the configured centipawn margin of the best; extractor defaults are 50 cp and up to three candidates. Those defaults are not an independently logged command for every historical CSV. `eval_gap_best_second_cp` is also pre-mistake and measured in centipawns. Neither feature is the same as post-mistake replies within 10 winning-chance points, or the 75% damage-preservation event. Test has 13 valid one-legal-reply missing post-mistake gaps.

`game_phase` uses pre-mistake total non-pawn material across both colours: `M =3*(knights + bishops) +5*rooks +9*queens`. Opening is M >=42, middlegame is 20 <=M <42, and endgame is M <20. Pawns, kings and move number do not determine this label. The clock features use each player's last available earlier PGN clock annotation, so a stored value does not certify annotation of every intervening move.

Preserve the implemented terminal-target rules in `prepare_chess_modeling.py`: applicable outcomes construct post-end horizon targets; unresolved targets have recorded exclusions. Horizon/terminal flags are target metadata, not predictors. PGN result alone does not identify abandonment/disconnection. Do not use PGN outcomes to invent a missing actual reply. FEN-only candidate analysis cannot restore prior repetition history.

Generate known-at-mistake features for every eligible position before joining labels. Predictor matrices exclude actual replies, later moves/evaluations, results, targets, future-mistake flags and completion flags. Identifier/FEN/UCI fields are reconstruction metadata, not learned-model predictors.

## D. Exact final-model recipes

### D1. Original persistence LightGBM and matched ten-ply pair

The following ordered 24-feature list (`F24`) is used for the primary model and the four-archive ten-ply reference:

```text
eval_before_cp
initial_damage
player_elo
opponent_elo
move_number
player_clock_before_move
opponent_clock_before_move
initial_time_seconds
increment_seconds
material_balance_cp
number_of_pieces
hanging_pieces
opponent_hanging_pieces
king_attackers
opponent_king_attackers
reasonable_candidate_moves
eval_gap_best_second_cp
in_check
gives_check
is_capture
is_promotion
game_phase
multipv_good_reply_count_10pp
multipv_best_second_gap_pp
```

The four-archive ten-ply augmented model uses exactly `F24 + [maia_preserving_reply_probability]`. Both ten-ply arms use identical four-archive training rows. Adding Maia must not simultaneously change the training cohort, preprocessing or hyperparameters. Do not add four-archive Maia regressors at 2/4/6 plies to the final evaluation.

Fixed regression settings:

```json
{
  "objective": "regression_l1",
  "n_estimators": 240,
  "learning_rate": 0.04,
  "num_leaves": 11,
  "min_child_samples": 90,
  "reg_lambda": 7,
  "verbosity": -1
}
```

Use `random_state=1701`, `n_jobs=2`, LightGBM 4.6.0. Fit numeric median imputation with missing indicators and phase one-hot encoding on development training rows; ignore unknown phase categories as in the saved pipeline. Save the final ordered schema. At test time, transform and predict only.

Primary baselines: no-change predicts 0; mean predicts the per-horizon mean target from all five development archives. Neither uses test labels. No other regression baseline or estimator is an evaluation arm in this revision.

### D2. Immediate-reply models

The label is preserving if `(win_before - W_after_actual_reply) / initial_damage >=0.75`. This exploratory project-specific event is separate from later persistence and does not measure human awareness.

- Raw Maia: the bounded probability in Section E, preserving if `p >=0.5`.
- Majority/prevalence baseline: preserving probability from valid labeled replies in the four development archives, with its class decision at 0.5. Use this probability, not the hard majority decision, for Brier and ROC-AUC.
- Control LightGBM: exactly `initial_damage`, `opponent_elo` (reply-maker rating).
- Augmented control: those same two inputs plus `maia_preserving_reply_probability`.

Both classifiers use the fixed LightGBM settings above with `objective="binary"`, `random_state=1701`, `n_jobs=2`; no class weighting, recalibration, search or feature selection. Fit median imputation/missing indicators on the same valid four-archive development rows. Both decisions use `p >=0.5`. No logistic-regression sensitivity arm is included.

## E. Frozen Maia-2 policy and integration settings

Maia-2 **0.11.0**, Torch **2.8.0**, CPU, `eval()` and inference mode, seed **1701**, four Torch threads were used. Policy inputs are post-mistake FEN, opponent/reply-maker Elo as `elo_self`, and original mistake-maker Elo as `elo_oppo`. Raw integer ratings enter preprocessing and become 11 discrete bin indices: <1100, 1100–1199, ..., 1900–1999 and >=2000. Missing ratings have a 1500 fallback with a metadata flag; the summarized development and test cohorts contain no missing ratings. Live clocks are not Maia inputs.

| Checkpoint | Recorded SHA-256 |
| --- | --- |
| `blitz_model.pt` | `5090d5d0d49dc29787c08d13febbed5b2da81a18c2ddcd8a90070cd3b43c44b2` |
| `rapid_model.pt` | `65aae8465eed5e65df66a24ea7370715579f9e5435098d06fe18bdb1e267e997` |

Both local checkpoint hashes and the five installed package-file hashes were verified. Replaying the original 32-position nonpilot development batch for each policy reproduced all 64 saved legal-move probability vectors exactly. Freeze inference batch size at **32**; changing batch shape can introduce floating-point differences. The saved 15,953 midpoint features also passed bound/width checks. See [validation evidence](freeze/validation_summary.json).

Routing preserves the ordered existing implementation: Event Blitz → Blitz; Rapid → Rapid; Bullet/UltraBullet → Blitz; Classical/Correspondence → Rapid. Otherwise use Blitz when `initial_time_seconds + 40*increment_seconds <480`, Rapid otherwise; missing time settings default to effective 600 seconds. Retain domain flags and original speed labels.

Full-precision legal-move masked softmax is used without temperature fitting or move sampling. Descending probability and UCI-ascending tie-breaking select the smallest prefix reaching **97.5%** policy mass for depth-18 scoring. The four-archive development run selected 127,694 branches /15,953 positions: **8.0044 candidates per position**. This counts selected replies, including cached scores and terminal outcomes, rather than new engine calls; scoring need not execute in probability order. A hypothetical reply qualifies when `(win_before - W_candidate_reply) / initial_damage >=0.75`. If `L` is the qualifying scored mass and `R` the unscored mass, the feature is **`L + R/2`**, with numerical bounds `[L, L+R]`. Selected mass is not renormalized, residual mass is not treated as bad, actual replies do not select candidates, and cached branches outside the prefix are not added. Terminal candidate boards use exact 0/50/100 chances. These bounds concern numerical integration, not human-behavior or engine uncertainty.

The [official Maia-2 training documentation](https://github.com/CSSLab/maia2#training) and [legacy training configuration](https://github.com/CSSLab/maia2/blob/main/maia2/configs/maia2-training.yaml), checked 2026-11-21, specify 2018-05 through 2023-11. March 2025 is later than this documented range; the four earlier development archives precede it. This date comparison is not an independent game/player-membership audit. Keep the recorded checkpoints; do not switch to a newer model. Treat UltraBullet as a sparse, out-of-domain limitation, with no subgroup-specific cutoff.

## F. Evaluation, metrics and required reporting

Fit each listed model/preprocessor once on its full declared development cohort, then serialize and hash it before test access. The final run is temporal held-out evaluation, not another outer CV fold. Development selection used game-grouped folds and separate player-purged validation; no preprocessing or tuning uses test rows. Retain the existing development player-disjoint evidence separately. A prespecified unseen-local-player reporting slice may use fixed models and a predefined membership rule; it must not retrain on test-player identities or imply disjointness from Maia's external training players.

For each of the four approved comparisons, report every result and label the training archive set, target, eligible rows/games, exclusions, feature/model version and cutoff. Primary regression reports MAE and Spearman at 2/4/6/10, with no-change MAE minus model MAE in absolute pp and `100 * gain / no_change_MAE`; percentage gain is undefined when the comparator MAE is zero. Ten-ply secondary reports both arms' MAE/Spearman and paired MAE reduction. Immediate comparisons report accuracy, balanced accuracy, ROC-AUC, Brier, both class recalls and confusion counts; the two-control increment's primary probability contrast is control Brier minus augmented Brier.

ROC-AUC always uses continuous scores. For required regression-derived recovery diagnostics, actual/predicted ratio <0.75 defines recovered and negative predicted ratio supplies the ranking score; it is not a calibrated probability. Report accuracy, majority-baseline accuracy, balanced accuracy, ROC-AUC and recovery precision/recall without introducing a separate classifier or tuning thresholds. Recovered-only MAE is diagnostic. Undefined precision, single-class ROC-AUC and baseline Spearman remain missing with explanations.

Use 2,000 paired percentile game-cluster bootstrap resamples, seed 1701, retaining every mistake in each sampled game and identical draws for compared models. Resample fixed final-test predictions; no bootstrap refitting. Recompute relative gains within each draw and report 95% intervals/valid-draw counts. They condition on fitted models and are unadjusted across repeated comparisons.

Report >25/>30 robustness using fixed primary-selection predictions. Retain rating (<1600 / 1600–<2000 / >=2000), recorded time-control/speed and prepared game-phase summaries, with row/game counts and missing categories. Name the rating perspective; immediate analyses use reply-maker Elo. After freezing and within the authorized final run/reporting, show test rating/time-control distributions beside development distributions; do not use them for model redesign. UltraBullet is a small-sample limitation. Associations/SHAP do not establish causality.

## G. Code identity, validation and completed evaluation

Base training-artifact source reference: `e5de7253ceb6777b4bcec23a876b3dbcd2108178`. The 14 historical source/protocol hashes below retain their original freeze values; the table is not a claim about every current working-tree file. The evaluator and validation implementation are identified by [exact source hashes](freeze/code_manifest.json). The source/configuration freeze was committed as `bbe496325c83b8695a52cb1b93896ed4e8a34768`; the authorized one-time run completed at execution commit `729c8abd011c9dd2868c2fea2cc514f69823a474`. Preparation had been separately authorized. Current completion is established by the [execution record](final_evaluation/run_provenance.json), rather than historical pending flags.

### Fitted artifacts

The eight final pipelines were fitted once on their full declared development cohorts, without tuning. The local bundle is `frozen_artifacts/development_20261121_v2/`; its manifest SHA-256 is `81934a77bf1d2889b6e6a026dde3894db4b6780ce748e70e615cc25960a2c51f`. [The fitted-model record](freeze/fitted_models.json) includes every estimator hash, exact input/transformed schema, learned medians, phase categories, missing indicators, training membership hashes and baseline constants. Preserve this bundle outside Git; its directory is ignored by default.

| Pipelines | Training archives | Fitted rows / games per pipeline |
| --- | --- | ---: |
| Primary 2/4/6/10-ply LightGBM | All five | 23,167 / 6,512 |
| Ten-ply control and Maia-augmented LightGBM | Four earlier | 15,953 / 4,485 |
| Immediate control and Maia-augmented LightGBM | Four earlier, valid replies | 15,851 / 4,472 |

Training-mean baselines at 2/4/6/10 plies are respectively −6.263533757820715, −8.005349413829395, −9.250294115309382 and −10.734169225797375 pp. Four-archive valid-reply prevalence is 0.5581351334300675. These constants never use test labels.

### Evaluator and validation

[The evaluator](scripts/frozen_chess_evaluation.py) separates feature prediction from label scoring, checks artifact/configuration/environment integrity, rejects extra predictor columns, verifies target equations and game overlap, and writes predictions before opening the separate label table. Its public final entry point requires explicit authorization and a complete frozen input protocol. An exclusive bundle marker prevents a second final run, including to another output directory. Existing development-only guards are retained.

Before final evaluation, [validation](freeze/validation_summary.json) passed 15 synthetic tests covering leakage, imputation, continuous-score ROC-AUC, cutoff ties, missing labels, terminal perspective, model roster, bootstrap arithmetic and access guards. Refitting the original game outer fold 1 reproduced all eight saved model outputs within 1.43 × 10⁻¹⁴, with 15,538 training and 7,629 held-out primary rows and zero shared games. The development validation reporter completed 2,000 game-cluster draws, robustness subsets and subgroup outputs. This was an implementation reproduction check, not an independent model-selection result. Serialization round trips preserved predictions. That validation stage did not create a final evaluation marker; the subsequently authorized one-time run did.

### Exact environments

Modeling: Python **3.9.6**, NumPy **2.0.2**, pandas **2.3.3**, SciPy **1.13.1**, scikit-learn **1.6.1**, LightGBM **4.6.0**, chess **1.11.2**, Darwin arm64. [Modeling environment](freeze/environment-modeling.json) and [12-package lock](freeze/requirements-modeling.txt) record the installed dependency closure; the fitted manifest also pins the native LightGBM binary hash.

Policy: Python **3.12.12**, Maia-2 **0.11.0**, Torch **2.8.0**, NumPy **2.5.5**, pandas **2.3.3**, SciPy **1.18.1**, scikit-learn **1.6.1**, chess **1.11.2**, Darwin arm64. [Policy environment](freeze/environment-policy.json) and [36-package lock](freeze/requirements-policy.txt) record its separate installed dependency closure. Reproduction commands and prepared-table schemas are in [the freeze guide](freeze/README.md).

### Frozen supplied-extract input contract

[The input protocol](freeze/final_input_protocol.json) freezes reuse of the supplied March extracts and their prepared tables, rather than new extraction from a full PGN. The user explicitly authorized preparation and confirmed unchanged extractor filters. The extractor implements no rating/time-control filter; source defaults and the scope of confirmation are retained in the local-only `freeze/extraction_source_reference.json`. Original search flags, binary identity, partial-PGN sampling and upstream selection were not independently logged and remain provenance limitations. These unknowns are not silently replaced with current settings. Fixed CSV hashes, mistake-identity duplicate handling and the >20 selection define the test cohort. The development processing overlaps described in Section A do not establish duplication in either original monthly archive.

Source filenames, merge history and the original preparation protocol are retained in the local provenance records, excluded from Git. The public freeze identifies the prepared artifacts by checksum. The partial-PGN name is explicitly mapped to the evaluator's archive identifier; this mapping does not certify whole-archive provenance or representativeness.

The combined base table has 11,494 unique rows; 3,380 rows / 955 games pass the fixed preparation rules. Pre-reply inputs and later-play labels are separate. Original sources were preserved, and nine synthetic base-preparation tests passed. The user then explicitly authorized the existing MultiPV/Maia feature-generation routines for test preparation. [The enrichment protocol](freeze/test_enrichment_protocol.json) pins the unchanged depth-18 MultiPV-5 routine, legacy mate convention, Maia checkpoints/environment, original inference batches of 32, fixed 97.5% policy mass and midpoint, and exact-FEN read-only cache reuse. No test-dependent budget or threshold selection occurs.

[The separate preparation driver](scripts/enrich_sealed_test_features.py) retained the development guards and saved the feature snapshot before reconstructing observed replies for separate labels. All 3,380 MultiPV and Maia feature rows completed, with missing actual replies preserved in the separate labels. The 13 missing best–second gaps represent one legal reply, not incomplete enrichment. Completed MultiPV worker processes required shutdown cleanup after every result was checkpointed; no position was rerun. Twelve synthetic enrichment/export/completion tests passed. The local-only `freeze/test_enrichment_status.json` identifies the separate tables and combined convenience CSV; prepared artifact checksums are also recorded in the public [input protocol](freeze/final_input_protocol.json).

[The readiness audit](freeze/test_readiness_audit.json) checked schemas, row identity/order, target equations, exact legal-reply coverage, missing-gap semantics, probability bounds/midpoints, missing reply labels, game separation, frozen artifact hashes and the scoring environment. The isolated workspace runtime passed 25 synthetic evaluator/audit tests. The pre-test audit read Git contents to distinguish artifact readiness from the then-pending user-created freeze commit; the audit itself did not stage, commit or evaluate models. Its recorded flags remain historical.

After the source/configuration freeze and explicit authorization, the evaluator executed the four approved comparisons once on 21 November 2026, returned exit code zero and created the exclusive final-run marker. It saved predictions before reading labels for scoring. The [recorded invocation](freeze/final_evaluation_invocation.json) remains the pre-test command contract; the actual executed arguments, commit hashes, output checksums and verification are in [run provenance](final_evaluation/run_provenance.json). The final report includes rating/time-control distributions, all prescribed metrics and paired 2,000-draw game-cluster intervals. Report verification reproduced 54 metric rows and 72 interval rows from saved results without another model-inference run. No retraining or predictive cutoff/model selection used the test results.

The self-contained [development notebook](chess_development_results.ipynb) and [final-results notebook](chess_final_results.ipynb) cover different stages. The December 5 revision changes only descriptive category reporting. Historical plan, validation, readiness, command and model records are preserved; the current appendix does not authorize another final evaluation.

### Historical source identities

| Approved-comparison source/configuration | SHA-256 recorded at the original freeze |
| --- | --- |
| [scripts/extract_bad_moves.py](scripts/extract_bad_moves.py) | `71988820f1bed93fd8438e839f3a68bc0175afae780cccbb5f227ae1be20b5f7` |
| [prepare_chess_modeling.py](prepare_chess_modeling.py) | `332d2d4cdae2bdef9c357d445e0a336e19690078c0845e72c5068538fe8a0436` |
| [extract_post_mistake_multipv.py](extract_post_mistake_multipv.py) | `029d83064252f9dae80d1819d0f83e735db098c758cb2c0ded3b65b1d1c58c17` |
| [scripts/extract_opponent_reply_targets.py](scripts/extract_opponent_reply_targets.py) | `09afc7b273dbebf5449f28712ffd64635edb193f8e76a4ed2f4b2a48167190d6` |
| [tune_chess.py](tune_chess.py) | `0844c653976f14e780265b75a99f699971ef86a33a4e323692ef6e7dac3ec769` |
| [scripts/human_reply_policy.py](scripts/human_reply_policy.py) | `e3930acf4c91030581a9812b2f538c06c06f0874f46a038be774d4449b6fd9f6` |
| [scripts/scale_bounded_maia_feature.py](scripts/scale_bounded_maia_feature.py) | `709c0c85dc3905d09d0ca91bfc32f3382881002339bc3b7d20ab92e3405dd503` |
| [scripts/test_bounded_maia_regression.py](scripts/test_bounded_maia_regression.py) | `4e24bde301707c02dfbf5bddd6a31ebbd753ae9f455895ea0e84f62d1fe8b13a` |
| [scripts/compare_simple_reply_baseline.py](scripts/compare_simple_reply_baseline.py) | `0dfab9cabcda34a224dc9089e1faf43109e5d570f74a83b9916db93a03ca9ebc` |
| [notebook_runs/final_optuna_development_20261117_v1/protocol.json](notebook_runs/final_optuna_development_20261117_v1/protocol.json) | `91b61e96726dfc4872678de894132b62ec2039de9443f9ef6c037d48e2200a11` |
| [notebook_runs/maia_bounded_four_archive_20261117_v1/protocol.json](notebook_runs/maia_bounded_four_archive_20261117_v1/protocol.json) | `135fff0b5c7564f1adc738071dcbd1d96ce6053f079eb2e9d073ba45f797d10a` |
| [notebook_runs/maia_bounded_four_archive_20261117_v1/regression_protocol.json](notebook_runs/maia_bounded_four_archive_20261117_v1/regression_protocol.json) | `fd3023b69146df10ce9d46ac4d6061a88580366016fb9ee1fb3c42452c1407da` |
| [notebook_runs/simple_reply_baseline_development_20261118_v1/protocol.json](notebook_runs/simple_reply_baseline_development_20261118_v1/protocol.json) | `fbbdbcd011a75d2627f48a103d28387f5af711e4583a1ecf9454e484d46fcc3b` |
| [notebook_runs/human_reply_policy_development_20261117_v1/protocol.json](notebook_runs/human_reply_policy_development_20261117_v1/protocol.json) | `4f4ece4c1e7be87b5dfd6ad07b14e3311724bd41f029f912515464d6a7ca7bae` |
