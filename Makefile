.PHONY: install install-ui test unit eval eval-live report drift seed ui demo clean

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

seed:            ## build a demo history in ./aijudge_demo.db (never touches $$DATABASE_URL)
	aijudge seed --runs 6

ui:              ## launch the Streamlit dashboard on your results
	aijudge ui

demo:            ## seed the demo database and open it in the dashboard
	aijudge seed --runs 6
	aijudge ui --demo

clean:
	rm -rf eval_results.db aijudge_demo.db reports/*.md reports/*.xml .deepeval
