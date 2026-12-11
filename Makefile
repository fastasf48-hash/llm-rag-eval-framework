.PHONY: install install-ui test unit eval eval-live report drift seed ui clean

install:
	pip install -e .

install-ui:
	pip install -e '.[ui]'

unit:
	pytest tests/unit -m unit

eval:            ## offline: heuristic judge + extractive bot, no API key needed
	EVAL_MODE=offline pytest tests/eval

eval-live:       ## live: Claude answers, Claude judges (needs ANTHROPIC_API_KEY or `ant auth login`)
	EVAL_MODE=live pytest tests/eval

test: unit eval

report:
	aijudge report --output reports/eval-report.md

drift:
	aijudge drift --fail-on-regression

seed:            ## build a local offline history for the dashboard
	aijudge seed --runs 6

ui:              ## launch the Streamlit dashboard
	aijudge ui

clean:
	rm -rf eval_results.db reports/*.md reports/*.xml .deepeval
