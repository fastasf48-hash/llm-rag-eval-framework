import os

# Keep DeepEval quiet and local: no telemetry, no Confident AI login prompts.
os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
os.environ.setdefault("DEEPEVAL_UPDATE_WARNING_OPT_OUT", "YES")
os.environ.setdefault("ERROR_REPORTING", "NO")


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    lines = getattr(config, "_aijudge_summary", None)
    if lines:
        terminalreporter.section("aijudge: metric drift vs baseline")
        for line in lines:
            terminalreporter.write_line(line)
