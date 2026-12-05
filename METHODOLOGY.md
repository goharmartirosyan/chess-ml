# Methodology and execution record

Updated 6 December 2026. The one-time March 2025 evaluation completed on
**21 November 2026**, after the model, feature and evaluation freeze. The
[execution record](final_evaluation/run_provenance.json) documents authorization
and completion. The original files in `freeze/` retain their historical pre-test
status. The descriptive category revision dated 5 December is identified below
separately from the frozen model and scoring definitions.

Source/configuration freeze commit: `bbe496325c83b8695a52cb1b93896ed4e8a34768`. Execution commit: `729c8abd011c9dd2868c2fea2cc514f69823a474`. Training-artifact source reference: `e5de7253ceb6777b4bcec23a876b3dbcd2108178`.

## Cohorts, targets and reporting categories

The five development archives are 2017-04, 2017-06, 2017-07, 2018-02 and
2019-02: **23,167 mistakes / 6,512 games**. The four-archive secondary cohort
excludes February 2019: **15,953 mistakes / 4,485 games**, or **15,851 valid
immediate replies / 4,472 games** after excluding 102 missing replies. The March
2025 temporal test contains **3,380 mistakes / 955 games**; immediate scoring
uses **3,356 replies / 951 games**, excluding 24 missing replies.

Overlapping extraction/merge ranges in our development processing introduced
510 repeated entries into the intermediate 23,677-row CSV. Retaining the first
`(source_pgn, game_index, ply)` entry produced the canonical 23,167-row table.
This does not assert duplication in the original Lichess archives. Repeated
FENs across independent mistake observations were not deduplicated; verified
`site` identifies games for validation and overlap checks.

All winning chances are on a 0–100 scale from the original mistake-maker's
perspective. Selection is `10 <= win_before <=90` and `D0 >20` percentage points.

```text
win(cp) = 100 / (1 + exp(-0.00368208 * cp))
D0 = win_before - win_after
D_h = win_before - win_after_h
change_in_damage_h = D_h - D0 = win_after - win_after_h
R_h = D_h / D0 = 1 + change_in_damage_h / D0
```

The primary regression target is the numeric `change_in_damage_h`, not a
persistence category. The immediate positive event remains `R1 >=0.75`, where
`R1 = (win_before - win_after_actual_reply) / D0`; its decision cutoff is
probability >=0.5. Later recovery diagnostics use `R_h <0.75`.

| Descriptive category | Paper reporting, revised 5 December 2026 | Original freeze / saved source categories |
| --- | --- | --- |
| Mostly recovered | R_h <0.25 | R_h <0.25 |
| Partially persistent | 0.25 <=R_h <0.75 | 0.25 <=R_h <0.75 |
| Strongly persistent | 0.75 <=R_h <=1.25 | 0.75 <=R_h <=1.0 |
| Worsened | R_h >1.25 | R_h >1.0 |

Ratios are unclipped, so mostly recovered includes negative remaining damage.
The 1.25 boundary is a **post-test descriptive reporting revision**, not a
precommitted evaluation threshold. Only rows with `1 <R_h <=1.25` move from
worsened to strongly persistent. Regression targets, original category columns,
binary labels, model fits, performance metrics and confidence intervals are
unchanged. Reporting evaluates the ratio as `1 + saved change_in_damage_h / D0`;
this reproduces the original development categories at the 1.0 boundary and
keeps exactly zero-change targets at R_h =1.

Normalized immediate-reply regret is a separate descriptive measure:
`G1 = (win_after_actual_reply - win_after_best_reply) / D0`. It is not a predictor
or the immediate classification label. Both reply evaluations use the original
mistake-maker perspective. Large G1 indicates advantage forfeited relative to
the engine's best reply; values remain signed and unclipped. R1 and G1 do not
form complementary labels.

## Inputs and model recipes

F24 is the following ordered input list. Actual replies, later evaluations,
outcomes and horizon targets are absent from the predictor table.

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

Primary regressors use F24 at 2, 4, 6 and 10 plies and are fitted on all
five development archives. The matched ten-ply comparison uses F24 with and
without the Maia midpoint, with both arms fitted on the four earlier archives.
The immediate control uses initial damage and reply-maker Elo; its augmented
version adds only that same midpoint. Those two classifiers use the four-archive
valid-reply cohort. Raw Maia is an external frozen policy, not a locally fitted
classifier.

### Feature definitions and timing

| Input | Definition and position |
| --- | --- |
| `initial_damage` | Winning-chance loss D0 from the actual mistake, in percentage points. |
| `player_elo`, `opponent_elo` | Original mistake-maker and reply-maker ratings, respectively. |
| Clock inputs | Each player's last available earlier PGN clock annotation before the mistake; initial time and increment are separate numeric inputs. |
| `reasonable_candidate_moves` | Before the mistake: count of returned MultiPV moves within the configured centipawn margin of the best. Extractor defaults are 50 cp and up to three candidates; historical extraction invocations are not independently logged. |
| `eval_gap_best_second_cp` | Before the mistake: best–second engine-score gap in centipawns, from the side-to-move perspective. |
| `multipv_good_reply_count_10pp` | After the mistake, before the actual reply: count among up to five depth-18 replies within 10 winning-chance percentage points of the opponent's best reply. It is not a count of replies satisfying the 75% retention event. |
| `multipv_best_second_gap_pp` | Same post-mistake analysis: best–second gap in the opponent's winning chance; missing if only one legal reply exists. |
| `game_phase` | Pre-mistake non-pawn material across both colours: M =3(N+B)+5R+9Q. Opening if M >=42; middlegame if 20 <=M <42; endgame if M <20. Pawns and kings do not enter M. |

The pre-mistake reasonable-move count and post-mistake reply count use different
positions, players and score units. The post-mistake MultiPV analysis has no
access to the opponent's actual reply. The one-legal-reply gap convention leaves
76 missing gaps in development and 13 in test; line counts remain quality metadata.

Every regression LightGBM uses:

```json
{
  "objective": "regression_l1",
  "n_estimators": 240,
  "learning_rate": 0.04,
  "num_leaves": 11,
  "min_child_samples": 90,
  "reg_lambda": 7,
  "verbosity": -1,
  "random_state": 1701,
  "n_jobs": 2
}
```

The immediate classifiers use the same numerical settings with objective
`binary`, no class weighting and no recalibration. Numeric median imputation and
missing indicators, plus regression phase one-hot encoding, were learned on
development training rows and serialized in each pipeline. No preprocessing was
fitted on test rows. During development cross-validation, medians, indicators
and encoders are fitted within each training fold. Final pipelines use their
full permitted development cohort. The [fitted-model record](freeze/fitted_models.json)
records the learned medians, transformed schemas and effective estimator parameters.

### Correspondence clocks

Development contains 69 correspondence mistakes from 21 games: 46 mistakes from
12 games in the 2017 archives, 5 from 2 games in February 2018, and 18 from 7
games in February 2019. The four earlier archives contain 51 mistakes from 14
games; March 2025 test contains none.
Their recorded `time_control` is `-`, and both clock features, initial time and
increment are missing. These rows account for all 69 missing entries in each
development clock field; there are no missing clock values among the other
development rows or in test. They remain in the fitted cohorts. The regression
pipelines use training-fitted median imputation and missing indicators; daily
clock values are not passed as seconds. Maia routes correspondence to Rapid
and does not receive live clock values. Correspondence is therefore a distinct,
small development subgroup, not an independently validated real-time clock setting.

Primary no-change predicts zero. Per-horizon training-mean constants and the
four-archive immediate prevalence are saved in the model bundle:

```json
{
  "primary_mean": {
    "2": -6.263533757820715,
    "4": -8.005349413829395,
    "6": -9.250294115309382,
    "10": -10.734169225797375
  },
  "primary_recovered_majority": {
    "2": false,
    "4": false,
    "6": false,
    "10": false
  },
  "ten_recovered_majority": false,
  "reply_prevalence": 0.5581351334300675
}
```

These are prediction constants, not test MAEs. The training-mean baseline's
March 2025 MAEs at 2/4/6/10 plies are 15.2092, 19.5465, 22.6039 and 26.4267 pp.
The final evaluation contains no training-median regression arm.

## Frozen Maia and engine preparation

Maia-2 0.11.0 / Torch 2.8.0 used the recorded Blitz/Rapid checkpoints on CPU,
four Torch threads, seed 1701 and batches of 32. Inputs are the post-mistake
position and the two ratings. Blitz is used for UltraBullet, Bullet and Blitz;
Rapid for Rapid, Classical and Correspondence. For unclassified events, the
fallback uses Blitz when initial time +40*increment <480 seconds, Rapid
otherwise; unknown time settings give an effective 600 seconds. Raw integer
ratings enter preprocessing, which maps them to 11 rating-bin indices: <1100,
1100–1199, ..., 1900–1999 and >=2000. `elo_self` is the reply-maker and
`elo_oppo` the mistake-maker. Missing ratings have a 1500 fallback, although
the summarized development and test cohorts contain no missing Elo values.
Full-precision legal-move probabilities were
sorted by probability descending and UCI ascending; the smallest prefix reaching
97.5% mass was scored. The saved feature is the midpoint between qualified
scored mass and that mass plus residual unscored probability. Unselected scores
were not used and selected probabilities were not renormalized. Numerical bound
width is at most 0.025, independently of actual reply identity. Across the
four-archive development feature cohort, 127,694 selected reply branches /
15,953 positions gives 8.0044 candidates per position. This includes cached
scores and terminal outcomes; it is not a count of new engine calls. Selection
uses the probability order, while scoring can use cached results or batches.

The pinned Stockfish 19 depth-18 procedure supplied new MultiPV-5 and candidate/
actual-reply scores with one engine thread and 64 MiB hash. Candidate/reply mate
conversion is ±1000 cp; legacy MultiPV conversion stays ±100000 cp. Exact-FEN
read-only reuse and within-batch transposition-table behavior are retained in the
preparation protocol. Original supplied core/horizon evaluations were reused
unchanged, with the original binary/search provenance limitations disclosed in
the main report.

## One-time execution and report scope

Eight serialized estimators and frozen training-only baselines were used. The
recorded evaluator was invoked once on 21 November 2026, returned exit code
zero and left the exclusive final-run marker in the bundle. It wrote predictions before reading
labels for performance scoring. All >25/>30 and subgroup reports use those same
saved predictions. No predictive model, probability cutoff or primary severity
threshold was selected from test outcomes. The later 1.25 descriptive category
boundary is disclosed above as a reporting revision.

The original files in `freeze/` are pre-test snapshots. Their pre-test execution
or authorization flags were not retroactively edited. Explicit session
authorization and actual completion are recorded in the public
[execution record](final_evaluation/run_provenance.json) and local run completion
record. The final-results notebook builder reads saved predictions and results
without loading or calling an estimator. The separate development SHAP inspection
uses frozen regressors to explain development predictions only; it is not a
repeated test evaluation or evidence of causal effects.

The unadjusted 95% intervals use 2,000 paired whole-game percentile bootstrap
draws, seed 1701, without refitting. They quantify uncertainty conditional on the
fitted models. Spearman measures ranking of the numeric change target; immediate
ROC-AUC uses continuous preserving probabilities. The recovery diagnostic uses
the strict ratio <0.75 and negative predicted ratio as its continuous score.

## Records and limitations

The public [model configuration](freeze/approved_models.json),
[fitted-model record](freeze/fitted_models.json), [input protocol](freeze/final_input_protocol.json)
and [execution record](final_evaluation/run_provenance.json) identify the frozen
implementation and completed evaluation. Unchanged archival copies of the
configuration, fitted manifest, input protocol, evaluation plan and recorded
invocation are retained locally under `final_evaluation/march_2025_once_v1/`;
their filenames contain `_snapshot` or are `frozen_model_config.json`. Those
local archival copies and fitted weights are not required to run the embedded
results notebooks and are not all published in Git.

The March 2025 cohort is a supplied partial extract. The original extraction
binary, full-PGN ranges and upstream sampling are not independently certified;
this limits archive-wide representativeness and cross-version engine claims.
New candidate/reply and MultiPV scoring uses the pinned engine procedure above.
Later targets retain the approved outcome-based construction when games end
before a horizon; PGN results cannot identify abandonment/disconnection. Time
controls differ between development and test, correspondence is present only
in development, and UltraBullet test results cover just 40 mistakes /nine games.
External Maia training membership is not independently audited. The revised
descriptive categories do not alter these limitations or the original final-test
performance results. See the [technical appendix](MARCH_2025_EVALUATION_APPENDIX.md).
