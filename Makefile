all: results report paper
results: ; python src/run_experiments.py
report: ; python src/make_report.py
test: ; python -m pytest -q tests
paper: ; cd paper && tectonic main.tex
