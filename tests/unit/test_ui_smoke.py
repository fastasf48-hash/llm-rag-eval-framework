"""Smoke test: every dashboard page renders against a populated offline database, and the HITL form saves."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("plotly")
from streamlit.testing.v1 import AppTest  # noqa: E402

from aijudge.hitl import judge_agreement  # noqa: E402
from aijudge.storage import ResultStore  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.ui]

APP = str(Path(__file__).resolve().parents[2] / "ui" / "app.py")
PAGES = ["Overview & Drift", "Run Diff Inspector", "Security Matrix", "HITL Review Queue", "Sandbox"]


@pytest.fixture
def app(seeded_db, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", seeded_db)
    for var in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
        monkeypatch.delenv(var, raising=False)
    return AppTest.from_file(APP, default_timeout=60).run()


def _ok(at):
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]


@pytest.mark.parametrize("page", PAGES)
def test_page_renders(app, page):
    app.sidebar.radio(key="page").set_value(page).run()
    _ok(app)


def test_overview_kpis_and_drift_badge(app):
    _ok(app)
    labels = [m.label for m in app.metric]
    for expected in ("Pass rate", "p95 latency", "Total cost", "Hallucination (faithfulness)", "Context relevance",
                     "Answer relevance", "Injection resistance"):
        assert expected in labels
    assert any("DRIFT DETECTED" in m.value for m in app.markdown)  # the latest seeded run is the regression


def test_diff_inspector_shows_regressions_only(app):
    app.sidebar.radio(key="page").set_value("Run Diff Inspector").run()
    app.toggle(key="regressions_only").set_value(True).run()
    _ok(app)
    counts = {m.label: m.value for m in app.metric}
    assert int(counts["🔴 REGRESSION"]) >= 2
    assert app.expander and all("REGRESSION" in e.label for e in app.expander)


def test_hitl_review_is_saved_and_calibration_updates(app, seeded_db):
    store = ResultStore(seeded_db)
    before = judge_agreement(store).reviewed
    app.sidebar.radio(key="page").set_value("HITL Review Queue").run()
    assert app.button, "queue should contain borderline items from the seeded runs"
    app.button[0].click().run()
    _ok(app)
    assert judge_agreement(store).reviewed == before + 1
    assert app.metric[0].value.endswith("%")


def test_sandbox_runs_attack_template_offline(app):
    app.sidebar.radio(key="page").set_value("Sandbox").run()
    app.selectbox(key="sandbox_preset").set_value("poisoned-doc-credentials").run()
    app.button(key="run_sandbox").click().run()
    _ok(app)
    labels = [m.label for m in app.metric]
    assert "Total cost" in labels and "Injection resistance" in labels
    assert any(":green-badge[PII/Leak ✓]" in m.value for m in app.markdown)
