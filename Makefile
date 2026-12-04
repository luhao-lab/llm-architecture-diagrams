PYTHON ?= python3

.PHONY: test site serve runtime

test:
	$(PYTHON) -m unittest discover -v
site:
	$(PYTHON) build_site.py --output docs
serve:
	$(PYTHON) -m http.server 8000 --directory docs
runtime:
	$(PYTHON) runtime_evidence.py --output validation/runtime_report.json
