PY ?= python3
.PHONY: all test tier1 tier2 v02 v03 v04 v05 v06 v07 v08 v09 v10 figures paper v13 v14 v15 v16 v11seeds cifar quick clean arxiv

all: test tier1 v02 v03 v04 v05 v06 v07 v08 v09 v10 figures paper

test:
	$(PY) -m pytest -q tests

tier1:
	$(PY) scripts/run_experiments.py --tier 1

tier2:
	$(PY) scripts/run_experiments.py --tier 2

figures:
	$(PY) scripts/make_figures.py
	$(PY) scripts/make_figures_v2.py
	$(PY) scripts/make_figures_v3.py
	$(PY) scripts/make_figures_v4.py
	$(PY) scripts/make_figures_v5.py
	$(PY) scripts/make_figures_v6.py
	$(PY) scripts/make_figures_v8.py
	$(PY) scripts/make_figures_v9.py
	$(PY) scripts/make_figures_v10.py
	$(PY) scripts/lower_bound_check.py
	$(PY) scripts/make_figures_v11.py
	$(PY) scripts/make_figures_v13.py
	$(PY) scripts/make_figures_v14.py
	$(PY) scripts/lower_bound_check_reg.py
	$(PY) scripts/make_figures_reg.py
	$(PY) scripts/seed_robustness.py
	$(PY) scripts/make_figures_cifar.py
	$(PY) scripts/svm_support_check.py

v02:            # tuned scenario, default tier 2 (K=128, LiRA), f-CMI scaling; ~1.7 h
	sh scripts/run_v02.sh

v03:            # DP-SGD learners, 4 datasets, data conditions, reliability supersamples; ~40 min
	sh scripts/run_v03.sh

v04:            # stream datasets + temporal drift, tuned/scaling runs for the 0.3 learners; ~30 min
	sh scripts/run_v04.sh

v05:            # covtype, recent-window drift, budgeted random search (results_rs/), multi-class (results_mc/); ~50 min
	sh scripts/run_v05.sh

v06:            # dependency of tuned learners (results_rs/), streaming comparison, multi-class DP-SGD; ~65 min
	sh scripts/run_v06.sh

v07:            # multi-class one-vs-rest DP-LR; multi-class tier 2 with permutation-corrected f-CMI; ~12 min
	sh scripts/run_v07.sh

v08:            # DP-RF, RR-LR, Noisy-MLP, 6 new datasets, synthetic drift streams, dials, n0=1000; ~4 h
	sh scripts/run_v08.sh

v09:            # sample-size sweep (n0 up to 2000), noise-scale dial + noise-to-signal ratios, multi-class e-CMI; ~4 h
	sh scripts/run_v09.sh
	$(PY) scripts/measure_nsr.py

v10:            # 12 drift streams x 3 retraining windows, tuning on 8 datasets (+ tier 2), NSR analogues; ~5 h
	sh scripts/run_v10.sh
	DDPROF_N0=1024 $(PY) scripts/measure_nsr.py

v13:            # unlearning-cost axis for all learners and the three dials; ~15 min
	sh scripts/run_v13.sh

v14:            # neural dials: MLP width (with/without weight decay) and dropout, 8 datasets; ~1.5 h
	sh scripts/run_v14.sh

v15:            # regression version of the whole study (results_reg*/); ~4 h
	sh scripts/run_v15.sh
	$(PY) scripts/measure_nsr_reg.py

v16:            # regression drift on the four real streams in data_cache/real_streams/; ~15 min
	bash scripts/run_v16_real_streams.sh

v11seeds:       # robustness to the data split: two further master seeds, 8+8 datasets; ~2.5 h
	bash scripts/run_v11_seeds.sh

cifar:          # CIFAR-10 check (small CNN; width, weight-decay, dropout and DP-SGD dials); ~9 h on two CPU cores
	$(PY) scripts/run_cifar.py
	$(PY) scripts/cifar_seed_baseline.py
	$(PY) scripts/make_figures_cifar.py
	$(PY) scripts/svm_support_check.py

paper:          # bold best values in tables, running-example numbers, then build paper/paper.pdf and paper/supplementary.pdf
	if [ -d build/generated ]; then $(PY) scripts/format_tables.py; fi   # paper/generated is committed; refreshed after make figures
	$(PY) scripts/running_example.py
	cd paper && for i in 1 2 3; do pdflatex -interaction=nonstopmode supplementary.tex >/dev/null; bibtex supplementary >/dev/null; pdflatex -interaction=nonstopmode paper.tex >/dev/null; bibtex paper >/dev/null; done; pdflatex -interaction=nonstopmode supplementary.tex >/dev/null; pdflatex -interaction=nonstopmode paper.tex >/dev/null

quick:          # smoke test of the whole pipeline on two small datasets (~2 min)
	DDPROF_QUICK=1 $(PY) scripts/run_experiments.py --tier 1 --datasets wdbc longtail
	DDPROF_QUICK=1 $(PY) scripts/run_experiments.py --tier 2 --datasets wdbc
	DDPROF_QUICK=1 $(PY) scripts/make_figures.py

clean:
	rm -rf results_quick figures_quick generated_quick build
	cd paper && rm -f *.aux *.log *.bbl *.blg *.out *.toc

arxiv:          # one combined document (paper + supplementary) for arXiv in build/arxiv/: paper.tex, paper.bbl, figures, tables
	rm -rf build/arxiv && mkdir -p build/arxiv/figures
	$(PY) scripts/make_combined.py paper build/arxiv/paper.tex
	cp -r paper/generated paper/macros_example.tex paper/refs.bib build/arxiv/
	sed -i 's#\\graphicspath{{../figures/}}#\\graphicspath{{figures/}}#' build/arxiv/paper.tex
	cp figures/*.pdf build/arxiv/figures/
	cd build/arxiv && pdflatex -interaction=nonstopmode paper >/dev/null; bibtex paper >/dev/null; for i in 1 2 3; do pdflatex -interaction=nonstopmode paper >/dev/null; done
