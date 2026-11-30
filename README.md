# Code pack: "Can we skip validation? A cross-family, cost-aware study of generalization measures for model selection"

Code, per-model results, analyses and the released benchmark for the paper
by N. Nikolaou: over 100 statistical and deep-learning generalization measures across nine classification and seven
regression families, 89 datasets and over 102,000 trained models (five training seeds), scored by the model each
selects and by its compute cost, against cross-validation, cheap resampling and multi-fidelity search.

## Supplementary Material
The Supplementary Material of the paper (further results and proofs) is
[`supplementary_material.pdf`](supplementary_material.pdf), licensed under CC BY 4.0.

## Getting the data
The repository contains the code, the frozen external-test artefacts (`analysis/prereg/`)
and the benchmark tables (`benchmark/*.csv.gz`), which are enough to score a new measure:
`python benchmark/score.py --scores my_scores.csv`.
The full per-model results, all analysis outputs and the per-seed scheme runs (about 0.5 GB) are archived on Zenodo as
GenMeasures-Bench (https://doi.org/10.5281/zenodo.24476828). Run `./fetch_benchmark.sh` to download them into the repository
root; every table and figure of the paper can then be regenerated. Raw datasets are fetched by `fetch_data.sh`.

## Licence and citation
Code: MIT (`LICENSE`). Data (GenMeasures-Bench): CC BY 4.0. Archived code: https://doi.org/10.5281/zenodo.24477177.
Please cite the article (see `CITATION.cff`).

## Release 1.0.0: every measure in every comparison

This pack accompanies the paper "Can we skip validation? A cross-family, cost-aware study of
generalization measures for model selection" (sole author: N. Nikolaou).

Every analysis uses every measure defined in its setting (five training seeds; stochastic families per seed,
deterministic families from seed 0). Scripts added for this (all in `gm/`, outputs in `analysis_5seed/allm/`):

| Script | What it produces |
| --- | --- |
| `heatmap_all.py`, `fig_heatmap_all.py` | Figure 1 (every measure, every family) |
| `fig_pareto_all.py` | Figure 2 (cost vs ranking quality; frontier over measures defined for >= 5 families) |
| `family_stats_all.py`, `supp_rq1_all.py`, `cd_all.py`, `probe_all.py` | RQ1 tables, bootstrap CIs, critical-difference tables, loss probes |
| `master_table.py` | Supp. master table: every measure in every setting |
| `robust_all.py`, `supp_regimes_all.py`, `coll_stats_all.py`, `rank_signs_all.py` | Noise, shift, large-candidate, resplit, CNN, regime and sign analyses |
| `meta_extra_all.py`, `supp_meta_tex.py` | Simple combinations, depth-3 tree, SHAP, partial correlations, cascades |
| `combo_schemes_tex.py`, `supp_schemes_tex.py` | Further combination schemes on every measure (`sandbox/f{S}_{free,all}/analysis`) |
| `poison_meta_all.py`, `poison_detect_all.py` | Poisoning: meta-models on every measure, detection AUROC |
| `prereg_all.py` | External test re-evaluated with every measure (Table 4, second rows) |

Environment flags: `GM_FEATLIST`/`GM_FULLFEAT` (feature set of a sandbox), `GM_NOREFIT_FULLMEAS` (no-refit regime scores
the full-data model), `GM_POISON_ALL` (stacking under poisoning with every measure). `runnorefit.sh` runs the no-refit
schemes. Trained zoo networks (`results_zoo_t3/*.pt`) are omitted for size; `results_zoo_t3/*.csv` keep every score.
Raw datasets are fetched by `fetch_data.sh`.

## Contents
| Path | What it is |
| --- | --- |
| `gm/data.py` | All datasets (original collection of 16 synthetic + 9 real, PMLB, the 18 external datasets with their selection rule, regression; standardised train/test splits) |
| `gm/classical.py` | Logistic regression, RBF SVM, k-NN, kernel ridge, tree, random forest, LightGBM, with family-specific measures |
| `gm/nn.py` | MLP/CNN training and deep-learning measures (norms, margins, PAC-Bayes flatness, sharpness, Hessian, Laplace, TIC, GSNR, heavy-tail alpha, Fisher-Rao, DBI, Jacobian, SoTL) |
| `gm/generic.py` | Model-agnostic measures (training error/NLL, margins, AIC/AICc/BIC, flip rate, input sensitivity, random-label fit, k-fold CV) |
| `gm/run.py` | Runs datasets x families x configurations; one CSV per task in `results/`; resumable |
| `gm/meta.py` | Training-data meta-features -> `data_meta.csv` |
| `gm/analyze.py`, `gm/analyze_extra.py` | RQ1 (correlation, regret), RQ2 (family-controlled conditions, regimes, bootstrap CIs), simple combinations |
| `gm/nn_interpolating.py` | Deep-learning measures on interpolating networks only |
| `gm/metamodel*.py` | RQ3 meta-models (ridge / tree / boosted trees on all non-resampling measures), summaries, conditions, interpretation |
| `results/` | Raw per-model measurements and test errors of the original collection (one CSV per dataset x family) |
| `analysis/` | Analysis tables of the seed-0 runs; the five-seed averages used by the paper are in `analysis_5seed/` |
| `paper/` | `make_figures.py`, `make_tables.py`: generate the figures (`paper/figures/`) and data-driven LaTeX table fragments (`paper/tables/`) of the paper; the `gm/*_tex.py` and `gm/*_all.py` scripts write further table fragments to `mlj/tb/` and `mlj/tables/` |
| `gm/decomposition.py` | Test error = training error + gap decomposition and the hold-out regime detector |
| `gm/v2_analysis.py` | Further analyses: cost, cheap baselines, seeds, interventions, shift, transfer, enlarged LODO, cascades, PMLB replication |
| `results_pmlb/`, `results_addon/`, `results_seed1/`, `results_seed2/`, `results_noise/`, `results_fixedloss/` | Raw results of the PMLB collection, add-on measures, extra seeds and interventions (24 PMLB datasets; add-on measures for the original models; extra seeds; label-noise and fixed-loss interventions) |
| `benchmark/` | `genmeasures_bench.csv.gz` (one row per trained model, all runs), `build_benchmark.py`, `score.py` (score a new measure) |
| `gm/fidelity_analysis.py` | v3 ext. 1: measures and shortlist cascades vs successive halving / learning-curve extrapolation, full cost accounting (`results_fidelity/`) |
| `gm/theory.py` | v3 ext. 2: nested-OLS closed form, share > 1/2 rule in simulation (OLS, k-NN), debiased hold-out regime detector |
| `gm/simple_rule.py` | v3 ext. 3: one-line rules and a printable 3-feature depth-3 tree (`SMALL_TREE=1 python -m gm.simple_rule`) |
| `gm/large_analysis.py` | v3 ext. 4: 40 candidates per task (`GM_NCFG=40`, `results_large/`), subsample precision, environment-wise robust evaluation |
| `gm/regression.py` | v3 ext. 5: 22 regression datasets x 7 families with AIC/AICc/BIC/Cp, GDF, LOO/GCV, evidence, OOB (`results_reg/`) |
| `gm/v3_analysis.py` | v3 ext. 5-6 analyses: regression summaries/decomposition; extrapolation shift along the first principal component (`results_hardshift/`) |
| `gm/shap_analysis.py`, `gm/partial_check.py` | v4: SHAP attribution (TreeSHAP / linear SHAP on held-out rows), group ablations, interactions and partial correlations given training error for the meta-models |
| `gm/probe.py`, `gm/v4_probe_analysis.py` | v4: classifiers re-evaluated by log-loss, Brier score and AUROC with matched-loss CV (`--mode probe`, `results_probe/`), comparison with regression |
| `gm/zoo.py` | v5: model zoo (66 pretrained extractors, 7 targets), transferability estimators (LogME, LEEP, NCE, H-score) vs this paper's measures, checkpoint selection |
| `gm/detector_free.py` | v5: validation-free regime detector, debiased/LCB hold-out detector, general-threshold check |
| `gm/stats_v5.py` | v5: Friedman/Nemenyi critical differences, dataset bootstrap, test-noise ceiling, repeated outer splits (`results_resplit/`) |
| `gm/v5_cnn.py`, `gm/hpo_analysis.py` | v5: CPU-scale CNN tasks (`results_cnn/`); random search / successive halving / Hyperband on 40-candidate tasks (`results_fidelity_large/`) |
| `benchmark/README.md`, `benchmark/croissant.json`, `benchmark/leaderboard.py` | Datasheet, Croissant metadata, leaderboard of every measure |
| `gm/prereg.py`, `analysis/prereg/` | v6: pre-registered external validation (frozen rule, meta-models and detector with SHA-256 hashes; `PREREGISTRATION.md`); evaluation on 18 unseen PMLB datasets (`results_external/`) |
| `gm/theory_rank.py` | v6: rank-correlation version of the threshold (Proposition 3) and the finite-sample detector (Theorem 1) |
| `gm/search_measures.py` | v6: measures inside search -- LogME/LOO shortlists for the model zoo; successive halving with measure-augmented promotion (`results_fidelity2/`) |
| `fetch_data.sh`, `run_all.sh`, `runv2.sh`, `runv3.sh`, `runv4.sh`, `runv5c.sh`, `runv6.sh`, `requirements.txt` | Data download, full reproduction, second- to sixth-round queues, dependencies |

Every measure is oriented so that LOWER = predicted better generalization.

## Reproduce
```
pip install -r requirements.txt            # tested: torch 2.14, scikit-learn 1.9, lightgbm 4.7, pandas 3.0
./run_all.sh                               # ~2.5 CPU-hours on 2 cores
```
Second round (PMLB data are downloaded automatically from GitHub's LFS host):
```
./runv2.sh 0 2 & ./runv2.sh 1 2 & wait      # ~8 CPU-hours on 2 cores
python -m gm.decomposition && python -m gm.v2_analysis && python benchmark/build_benchmark.py
```
Third round (extensions 1-6):
```
./runv3.sh 0 2 & ./runv3.sh 1 2 & wait      # ~6 CPU-hours on 2 cores
python -m gm.fidelity_analysis && python -m gm.theory && python -m gm.simple_rule && SMALL_TREE=1 python -m gm.simple_rule
python -m gm.large_analysis && python -m gm.v3_analysis
```
Fourth round (SHAP; probabilistic and ranking targets):
```
./runv4.sh 0 2 & ./runv4.sh 1 2 & wait      # ~1.5 CPU-hours on 2 cores
python -m gm.shap_analysis && python -m gm.partial_check && python -m gm.v4_probe_analysis
```
Fifth round (model zoo, detectors, statistics, CNNs, budget-matched search):
```
./runv5c.sh 0 2 & ./runv5c.sh 1 2 & wait    # ~6 CPU-hours on 2 cores
python -m gm.zoo && python -m gm.detector_free && python -m gm.stats_v5 && python -m gm.v5_cnn && python -m gm.hpo_analysis
python benchmark/build_benchmark.py && python benchmark/leaderboard.py
```
Sixth round (external validation, rank theory, measures inside search, CNN fixed-loss protocol):
```
python -m gm.prereg freeze                  # BEFORE training on the external datasets (already done; artefacts hashed)
./runv6.sh 0 2 & ./runv6.sh 1 2 & wait      # ~8 CPU-hours on 2 cores
python -m gm.prereg evaluate && python -m gm.theory_rank && python -m gm.search_measures
```
Score your own measure: `python benchmark/score.py --scores my_scores.csv` (columns dataset,family,config_id,seed,score; lower = better).

To regenerate the figures and data-driven tables of the paper from the shipped results/analysis:
```
python paper/make_figures.py && python paper/make_tables.py   # writes paper/figures/ and paper/tables/
```
Figures and tables are generated from the analysis outputs, so the numbers in the paper cannot drift from them.
The LaTeX sources of the paper are not part of this repository.

## Notes
- v13 validator + measures (`gm.stack_analysis`): LightGBM stacker on measure ranks + validator (rank, relative value, noise features) with a no-measures control, near-tie breaking, and the same on poisoned data; outputs `analysis/stack_*.csv`, Section "Can measures improve CV or a hold-out?".
- v12 poisoning (`runpoison.sh` -> `results_poison/`, `gm/poison.py`, `gm.poison_analysis`): 12 PMLB datasets x 8 families trained on clean, boundary-flip (10%), class-flip (30%) and backdoor (5%) versions of the training set; target = clean test error; reference = clean validation set of 0.2n; attack success rate, detection AUROCs; outputs `analysis/poison_*.csv`, Section "Poisoned training data".
- v12 combinations (`gm.v10_analysis`, uses `results_v9/` and the main runs): capacity-path knee features, abstain-or-validate with a bootstrap meta-model ensemble, group-DRO and similarity-weighted meta-models, spectral meta-learner; outputs `analysis/v10_*.csv`, Section "Four more ways to combine measures" and its appendix.
- v9 (`runv9.sh` -> `results_v9/`: every candidate trained once on the 80% hold-out split, with generic measures and hold-out error; `gm.v9_analysis`): learning-to-rank meta-models, regime-gated experts and measure-guided hold-out (empirical-Bayes shrinkage, rank blends), in refit and no-refit regimes; outputs `analysis/v9_*.csv`, Appendix "Gated, ranking and measure-guided combinations".
- v8 (`runv8.sh`, `gm/v8_measures.py`, `gm.v8_analysis`, `gm.v8_tuning_compare`): test error of what CV / hold-out deploy without a refit (80% hold-out model, single fold model, fold ensemble) and hyperparameter grids for measures (IC penalty, margin percentile, flip-rate noise, input-sensitivity step, GDF / random-label fractions, G-LMC ridge); results in `results_v8/`, summaries in `analysis/v8_*.csv`, Section "Refit or not, and tuned measures" of the paper.
- `gm.run --replay results` re-trains the exact configurations of the shipped run (verified to reproduce test and CV errors); without it, configurations are sampled with a deterministic seed.
- Five training seeds for every experiment. Stochastic families (rf, gbm, mlp, cnn and their fixed-loss variants; rf/gbm/mlp regressors; the model zoo; the double-descent sweep) were retrained with seeds 1-4 (`runseeds.sh` -> `results_seeds/`; `runseeds2.sh`, `runseeds3.sh` -> `results_seeds2/<experiment>_s<seed>/`, `results_zoo/zoo_s<seed>.csv`, `results_dd/`); deterministic families are reused. `python -m gm.seed_sandbox build S` assembles the seed-S results into `sandbox/sS/` and `python -m gm.seed_sandbox run S` repeats the whole analysis pipeline there; `python -m gm.seed_average` averages every analysis CSV over the five seeds (p-values: median) into `analysis_5seed/` (between-seed SDs in `analysis_5seed/_sd/`); `bash gm/seed_avg_paper.sh` regenerates all paper tables and figures from it, and `python -m gm.mlj_tx` the two compact tables of the manuscript. `analysis/` holds the seed-0 analysis. CPU-scale networks only. See the limitations in the paper.
- v15 (measures from the earlier comprehensive studies): gm/v15_measures.py (.632/.632+ bootstrap, f-CMI with training-set supersample, WAIC/PSIS-LOO, mixup/augmentation, hidden-layer margins, latent-graph label variation, Gi/Pal, SNIP/GraSP/SynFlow/NASWOT/gradient norm, NTK condition number), runv15.sh -> results_v15/, results_v15_cnn/, results_seeds2/v15*_s<seed>/; gm/v15_analysis.py; paper/make_tables_v15.py.
