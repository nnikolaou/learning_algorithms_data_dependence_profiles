"""ddprof: empirical data-dependency profiles of learning algorithms (CPU-only).

Modules
-------
data        dataset loading, splitting, stratified sampling, synthetic long-tail task
algorithms  registry of learners (incl. an output-perturbation DP logistic regression)
measures    tier-1 and tier-2 estimators of low-sample-dependency notions
profiles    headline measures, within-dataset ranks, rank vectors, radar scores
"""
__version__ = "1.1.0"
