# Data-dependency profiles of learning algorithms

Code, results and LaTeX sources for the paper

> **Data-dependency profiles of learning algorithms and two ways to forget your training set**  
> Nikolaos Nikolaou (University College London)  
> Preprint: arXiv link to be added

Learning theory has many notions of an algorithm "not depending much on its training sample": stability,
replicability, differential privacy (DP), conditional mutual information (CMI), compression, memorisation,
robustness to dropping data and the cost of unlearning an example. This repository measures all of them side by side,
with one CPU-cheap proxy per notion, for 21 classification learners on 22 binary and 4 multi-class tabular tasks and
20 regression learners on 13 tasks, plus a check with a small convolutional network on CIFAR-10. Each learner is
summarised by a *data-dependency profile*. The main finding is that there are **two routes to low data dependency**:
reducing capacity lowers dependency and makes learning saturate sooner, whereas injecting noise lowers dependency but
slows learning, in proportion to the noise-to-signal ratio of training.

Everything runs on CPUs. Every number, table and figure in the paper is generated from the result files in this
repository.

## Repository layout

| Path | Contents |
|---|---|
| `ddprof/` | Library: data loaders, learners (incl. DP and noisy learners), tier-1 and tier-2 proxies, profiles, bounds, regression and CIFAR-10 code |
| `scripts/` | Experiment runners (`run_*.py`, `run_*.sh`) and analysis scripts that turn results into figures, tables and LaTeX macros |
| `tests/` | Unit tests, including a guard that every number used in the paper is finite |
| `results*/` | All result files (CSV/JSON summaries and raw supersample predictions) |
| `figures/` | All figures (PDF) |
| `paper/` | LaTeX sources of the paper and the supplementary material; `paper/generated/` holds the generated tables and macros |

## Installation

Python 3.11 or later (tested with Python 3.13):

```bash
pip install -r requirements.txt
```

PyTorch is needed only for the CIFAR-10 check (`make cifar`). Building the paper needs a LaTeX distribution with
`pdflatex` and `bibtex`.

## Reproducing the results

| Command | What it does | Time (2 CPU cores) |
|---|---|---|
| `make test` | Unit tests | seconds |
| `make figures` | Regenerates every figure, table and number from the stored results | ~5 min |
| `make paper` | Formats the tables and builds `paper/paper.pdf` and `paper/supplementary.pdf` | ~1 min |
| `make arxiv` | Builds one combined document (paper followed by the supplementary) in `build/arxiv/`, as posted on arXiv | ~1 min |
| `make quick` | Smoke test of the full pipeline on two small datasets | ~2 min |
| `make all` | Re-runs the classification experiments from scratch | about a day |
| `make v13 v14 v15 v16 v11seeds` | Unlearning cost, neural dials, regression study, real regression streams, robustness to the data split | ~9 h in total |
| `make cifar` | CIFAR-10 check (small CNN; width, weight-decay, dropout and DP-SGD dials) | ~9 h |

Each `make` target in the `Makefile` is annotated with what it runs and its approximate cost; the run scripts in
`scripts/` document each stage. All settings live in `ddprof/config.py`.

## Data

Datasets are not redistributed in this repository.

* **Downloaded automatically** on first use into `data_cache/`: the PMLB benchmark tasks and the scikit-multiflow
  stream datasets.
* **To be placed manually** in `data_cache/real_streams/` (only needed for the real regression streams, `make v16`):
  * UCI Bike Sharing Dataset, hourly data (`hour.csv`);
  * UCI Beijing PM2.5 Data (`PRSA_data_2010.1.1-2014.12.31.csv`);
  * Elec2 electricity data (`electricity-normalized.csv`);
  * House Sales in King County, USA (`kc_house_data.csv`), from
    <https://www.kaggle.com/datasets/harlfoxem/housesalesprediction>.

  `ddprof/real_streams.py` lists the accepted file names.
* **CIFAR-10** (only for `make cifar`): place `cifar-10-python.tar.gz` (the Python version of CIFAR-10) in
  `data_cache/cifar10/`.

The stored result files are enough to regenerate all figures, tables and numbers (`make figures paper`) without any
of the manually placed data.

## Citation

If you use this code, please cite the paper:

```bibtex
@article{nikolaou2026dataprofiles,
  author  = {Nikolaou, Nikolaos},
  title   = {Data-dependency profiles of learning algorithms and two ways to forget your training set},
  journal = {arXiv preprint},
  year    = {2026},
  note    = {arXiv identifier to be added}
}
```

## Licence

The code is released under the MIT licence (see `LICENSE`). The datasets keep their own licences.
