.PHONY: install test unit eval eval-live report drift clean

install:
	pip install -e .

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

clean:
	rm -rf eval_results.db reports/*.md reports/*.xml .deepeval
