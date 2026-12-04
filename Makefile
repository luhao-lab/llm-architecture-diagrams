PYTHON ?= python3
CLI = $(PYTHON) -m llm_architecture_diagrams.cli

.PHONY: test site verify serve benchmark runtime

test: site
	$(PYTHON) -m unittest discover -s tests -v
site:
	$(CLI) build-site --incremental
verify:
	$(CLI) verify
serve:
	$(PYTHON) -m http.server 8000 --directory dist
benchmark:
	$(CLI) benchmark --suite all
runtime:
	$(CLI) benchmark --suite runtime
