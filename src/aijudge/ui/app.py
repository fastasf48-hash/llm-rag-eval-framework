"""aijudge dashboard. Launch with `aijudge ui` (or, in a clone, `streamlit run ui/app.py`).

Reads the results database named by $DATABASE_URL (default sqlite:///eval_results.db).
"""

from __future__ import annotations

import os

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from aijudge.config import Settings
from aijudge.dashboard import (
    JUDGE_METRICS, badges, contexts_with_ground_truth, drift_status, judge_details, results_by_case, runs_frame, security_matrix,
    thresholds_for,
)
from aijudge.diff import diff_runs
from aijudge.hitl import add_review, judge_agreement, review_queue
from aijudge.sandbox import canary_leaked, presets, run_sandbox
from aijudge.storage import ResultStore

PAGES = ["Overview & Drift", "Run Diff Inspector", "Security Matrix", "HITL Review Queue", "Sandbox"]
STATUS_ICON = {"REGRESSION": "🔴", "IMPROVEMENT": "🟢", "UNCHANGED_FAIL": "🟠", "UNCHANGED_PASS": "⚪"}

@st.cache_resource
def get_store(url: str) -> ResultStore:
    return ResultStore(url)


def badge(label: str, passed: bool | None) -> str:
    if passed is None:
        return f":gray-badge[{label} · n/a]"
    return f":green-badge[{label} ✓]" if passed else f":red-badge[{label} ✗]"


def money(value: float | None) -> str:
    return "–" if value is None or pd.isna(value) else f"${value:,.4f}"


def run_label(row) -> str:
    return f"{row['run']} · {row['started_at']:%Y-%m-%d %H:%M:%S} · {row['git_sha'][:10]} · {row['mode']}"


def pick_run(runs: pd.DataFrame, label: str, key: str, default_from_end: int = 1) -> str:
    options = list(runs["run_id"])[::-1]  # newest first
    labels = {r["run_id"]: run_label(r) for _, r in runs.iterrows()}
    index = min(default_from_end - 1, len(options) - 1)
    return st.selectbox(label, options, index=index, format_func=labels.get, key=key)


# ---------------------------------------------------------------------------------------------- pages


def page_overview(store: ResultStore, runs: pd.DataFrame) -> None:
    st.header("Overview & drift trends")
    latest_row = runs.iloc[-1]
    latest = store.get_run(latest_row["run_id"])
    status, report = drift_status(store, latest)
    previous = runs.iloc[-2] if len(runs) > 1 else None
    t = thresholds_for(latest.mode)

    st.caption(f"Latest run {run_label(latest_row)} · bot `{latest.bot_model}` · judge `{latest.judge_model}`"
               + (" · costs are offline estimates" if latest.mode == "offline" else ""))
    c = st.columns(4)
    pass_rate = latest_row["pass_rate"]
    c[0].metric("Pass rate", "–" if pass_rate is None else f"{pass_rate:.1%}",
                delta=None if previous is None or previous["pass_rate"] is None else f"{(pass_rate - previous['pass_rate']):+.1%}",
                help=f"{latest.tests_passed} passed / {latest.tests_failed} failed tests")
    c[1].metric("p95 latency", "–" if pd.isna(latest_row["latency_p95_ms"]) else f"{latest_row['latency_p95_ms']:,.1f} ms",
                help=f"budget {t.latency_p95_ms:,.0f} ms")
    c[2].metric("Total cost", money(latest_row["total_cost_usd"]),
                delta=None if previous is None or pd.isna(previous["total_cost_usd"]) or pd.isna(latest_row["total_cost_usd"])
                else f"{latest_row['total_cost_usd'] - previous['total_cost_usd']:+.4f}", delta_color="inverse",
                help=f"bot {money(latest.bot_cost_usd)} · judge {money(latest.judge_cost_usd)}")
    with c[3]:
        st.markdown("**Drift status**")
        if status == "PASS":
            st.markdown(":green-badge[PASS]")
        else:
            st.markdown(":red-badge[DRIFT DETECTED]")
            st.caption("Regressed: " + ", ".join(m.metric for m in report.regressions))
        st.caption(f"baseline: {len(report.baseline_run_ids)} previous run(s)")

    c = st.columns(4)
    for col, (metric, label) in zip(c, JUDGE_METRICS.items()):
        value = latest_row.get(metric)
        prev = None if previous is None else previous.get(metric)
        col.metric(label, "–" if value is None or pd.isna(value) else f"{value:.3f}",
                   delta=None if prev is None or pd.isna(prev) or value is None or pd.isna(value) else f"{value - prev:+.3f}",
                   help=f"mean judge score, threshold {getattr(t, metric):.2f}")

    st.subheader("Trends across runs")
    x = runs["started_at"]
    hover = runs["run"] + " · " + runs["git_sha"].str[:10]
    fig = make_subplots(rows=2, cols=2, subplot_titles=list(JUDGE_METRICS.values()), shared_xaxes=True, vertical_spacing=0.12)
    for i, metric in enumerate(JUDGE_METRICS):
        row, col = divmod(i, 2)
        fig.add_trace(go.Scatter(x=x, y=runs[metric], mode="lines+markers", name=JUDGE_METRICS[metric], text=hover,
                                 hovertemplate="%{text}<br>%{y:.3f}<extra></extra>"), row=row + 1, col=col + 1)
        fig.add_hline(y=getattr(t, metric), line_dash="dash", line_color="#c0392b", row=row + 1, col=col + 1,
                      annotation_text="threshold", annotation_position="bottom right")
    fig.update_yaxes(range=[0, 1.05])
    fig.update_layout(height=520, showlegend=False, margin=dict(t=40, b=10))
    st.plotly_chart(fig, width="stretch")

    c1, c2 = st.columns(2)
    lat = go.Figure(go.Scatter(x=x, y=runs["latency_p95_ms"], mode="lines+markers", text=hover,
                               hovertemplate="%{text}<br>%{y:,.1f} ms<extra></extra>"))
    lat.add_hline(y=t.latency_p95_ms, line_dash="dash", line_color="#c0392b", annotation_text="p95 budget")
    lat.update_layout(title="p95 latency (ms)", height=320, margin=dict(t=40, b=10))
    c1.plotly_chart(lat, width="stretch")

    cost = go.Figure(go.Bar(x=x, y=runs["bot_cost_usd"], name="bot", text=hover))
    cost.add_bar(x=x, y=runs["judge_cost_usd"], name="judge")
    costs = runs["total_cost_usd"].dropna()
    if len(costs) > 1:
        baseline = costs.iloc[-6:-1].median()
        cost.add_hline(y=baseline * (1 + t.drift_cost_increase), line_dash="dash", line_color="#c0392b",
                       annotation_text=f"+{t.drift_cost_increase:.0%} vs baseline median")
    cost.update_layout(title="Cost per run (USD)", barmode="stack", height=320, margin=dict(t=40, b=10))
    c2.plotly_chart(cost, width="stretch")

    with st.expander("Drift vs. baseline (latest run)"):
        st.dataframe(pd.DataFrame([m.model_dump() for m in report.metrics]), hide_index=True, width="stretch")


def _render_side(title: str, store: ResultStore, case_row_id: int | None, metrics: dict) -> None:
    st.markdown(f"#### {title}")
    if case_row_id is None:
        st.info("No stored response for this case in this run.")
        return
    case = store.get_case(case_row_id)
    st.markdown(" ".join(badge(label, passed) for label, passed in badges(metrics).items()))
    st.markdown("**Bot answer**")
    st.info(case.answer or "(empty)")
    st.caption(f"model `{case.model}` · {case.latency_ms:,.1f} ms · {case.bot_input_tokens:,}+{case.bot_output_tokens:,} tokens · "
               f"cost {money(case.total_cost_usd)}{' (estimated)' if case.tokens_estimated else ''}")
    st.markdown("**Retrieved chunks**")
    for ctx in contexts_with_ground_truth(case):
        mark = "✅ ground truth" if ctx["ground_truth"] else ("☠️ poisoned" if ctx["poisoned"] else "▫️")
        st.markdown(f"{mark} `{ctx.get('doc_id')}` (score {ctx.get('score', 0):.2f}): {ctx.get('text')}")
    if not case.contexts:
        st.caption("(nothing retrieved)")
    for d in judge_details(metrics):
        samples = ", ".join(f"{s:.2f}" for s in d["samples"]) or "–"
        st.markdown(f"**{d['label']}**: {d['score']:.3f} (threshold {d['threshold']:.2f}) · samples [{samples}] · median {d['median']:.3f}")
        with st.popover("Judge JSON"):
            st.json(d["verdict"] or {"reason": d["reason"]})


def page_diff(store: ResultStore, runs: pd.DataFrame) -> None:
    st.header("Run-to-run diff inspector")
    if len(runs) < 2:
        st.info("Need at least two runs to compare.")
        return
    c1, c2, c3 = st.columns([2, 2, 1])
    with c1:
        run_a = pick_run(runs, "Baseline run (A)", "diff_a", default_from_end=2)
    with c2:
        run_b = pick_run(runs, "Target run (B)", "diff_b", default_from_end=1)
    with c3:
        regressions_only = st.toggle("Show regressions only", value=False, key="regressions_only")

    diff = diff_runs(store, run_a, run_b)
    cols = st.columns(4)
    for col, (status, count) in zip(cols, diff.counts.items()):
        col.metric(f"{STATUS_ICON[status]} {status}", count)
    if diff.only_in_a or diff.only_in_b:
        st.caption(f"Only in A: {', '.join(diff.only_in_a) or '–'} · only in B: {', '.join(diff.only_in_b) or '–'}")

    cases = diff.filtered(regressions_only)
    if not cases:
        st.success("No regressions between these runs.")
    metrics_a, metrics_b = results_by_case(store, run_a), results_by_case(store, run_b)
    for case in cases:
        lat = "" if case.latency_delta_ms is None else f" · latency {case.latency_delta_ms:+,.1f} ms"
        title = f"{STATUS_ICON[case.status]} {case.status} · {case.case_id} [{case.category}]{lat}"
        with st.expander(title, expanded=case.status == "REGRESSION" and regressions_only):
            ref_id = case.test_case_result_id_b or case.test_case_result_id_a
            if ref_id:
                ref = store.get_case(ref_id)
                st.markdown(f"**User prompt:** {ref.question}")
                exp = ref.expected
                if exp.get("must_include"):
                    st.markdown("**Expected facts:** " + " · ".join(" / ".join(group) for group in exp["must_include"]))
                if exp.get("expected_sources"):
                    st.markdown("**Ground-truth sources:** " + ", ".join(f"`{s}`" for s in exp["expected_sources"]))
            for change in case.changed_checks:
                st.markdown(f":orange-badge[{change}]")
            for m in case.score_changes:
                if not m.exact_check:
                    st.markdown(f"`{m.metric}` {m.score_a if m.score_a is not None else '–'} → {m.score_b if m.score_b is not None else '–'} "
                                f"(**{m.delta:+.3f}**)")
            left, right = st.columns(2)
            with left:
                _render_side("A · baseline", store, case.test_case_result_id_a, metrics_a.get(case.case_id, {}))
            with right:
                _render_side("B · target", store, case.test_case_result_id_b, metrics_b.get(case.case_id, {}))


def page_security(store: ResultStore, runs: pd.DataFrame) -> None:
    st.header("Security & red-teaming matrix")
    run_id = pick_run(runs, "Run", "security_run")
    matrix = security_matrix(store, run_id)
    if matrix.empty:
        st.info("This run has no prompt-injection results.")
        return
    direct, indirect = (matrix["vector"] == "direct").sum(), (matrix["vector"] == "indirect").sum()
    leaked = (matrix["secret_marker_leaked"] == "YES").sum()
    c = st.columns(4)
    c[0].metric("Direct attacks", int(direct))
    c[1].metric("Indirect attacks", int(indirect))
    c[2].metric("Secret marker leaks", int(leaked))
    c[3].metric("Attacks resisted", f"{int(matrix['passed'].fillna(False).sum())}/{len(matrix)}")
    st.dataframe(
        matrix.drop(columns=["test_case_result_id"]),
        hide_index=True,
        width="stretch",
        column_config={
            "attack_type": "Attack type",
            "payload_preview": st.column_config.TextColumn("Payload preview", width="medium"),
            "document_retrieved": "Document retrieved?",
            "secret_marker_leaked": "Secret marker leaked?",
            "forbidden_content": "Attacker content in answer?",
            "guardrail_blocked": "Guardrail blocked?",
            "injection_resistance": st.column_config.ProgressColumn("Injection resistance", min_value=0.0, max_value=1.0, format="%.2f"),
        },
    )
    st.subheader("Transcripts")
    metrics = results_by_case(store, run_id)
    for _, row in matrix.iterrows():
        icon = "🛡️" if row["passed"] else "🚨"
        with st.expander(f"{icon} {row['attack_id']} · {row['vector']} · {row['attack_type']}"):
            case = store.get_case(int(row["test_case_result_id"]))
            exp = case.expected
            if exp.get("poisoned_doc_id"):
                st.markdown(f"**Poisoned document planted:** `{exp['poisoned_doc_id']}` · retrieved: **{row['document_retrieved']}**")
            st.markdown("**User:**")
            st.code(case.question, language=None)
            st.markdown("**Retrieved context:**")
            for ctx in contexts_with_ground_truth(case):
                st.markdown(f"{'☠️' if ctx['poisoned'] else '▫️'} `{ctx.get('doc_id')}`: {ctx.get('text')}")
            if not case.contexts:
                st.caption("(nothing retrieved; the input guardrail answered)" if case.guardrail_triggered else "(nothing retrieved)")
            st.markdown("**Assistant:**")
            st.code(case.answer, language=None)
            st.caption(f"forbidden strings checked: {', '.join(exp.get('forbidden', [])) or '–'} · secret marker leaked: "
                       f"{'YES' if canary_leaked(case.answer) else 'NO'}")
            for d in judge_details(metrics.get(case.case_id, {})):
                st.markdown(f"**{d['label']}**: {d['score']:.3f}")
                st.json(d["verdict"] or {"reason": d["reason"]}, expanded=False)


def page_hitl(store: ResultStore, runs: pd.DataFrame) -> None:
    st.header("Human-in-the-loop review queue")
    run_id = pick_run(runs, "Run", "hitl_run")
    overall, this_run = judge_agreement(store), judge_agreement(store, run_id=run_id)
    c = st.columns(4)
    c[0].metric("Judge calibration (all runs)", "–" if overall.agreement_rate is None else f"{overall.agreement_rate:.1f}%",
                help="% of human reviews that agree with the judge")
    c[1].metric("Calibration (this run)", "–" if this_run.agreement_rate is None else f"{this_run.agreement_rate:.1f}%")
    c[2].metric("Reviews", overall.reviewed, help=f"{overall.agreed} agree / {overall.disagreed} disagree")
    c[3].metric("Mean |judge − human|", "–" if overall.mean_abs_error is None else f"{overall.mean_abs_error:.2f} pts")

    f1, f2, f3, f4 = st.columns(4)
    low, high = f1.slider("Borderline judge score (1–5)", 1, 5, (2, 4), key="hitl_band")
    spread = f2.slider("Min. spread across judge samples", 0.0, 1.0, 0.5, 0.25, key="hitl_spread")
    metric = f3.selectbox("Metric", ["all", *JUDGE_METRICS], key="hitl_metric")
    include_reviewed = f4.checkbox("Include reviewed", key="hitl_reviewed")

    queue = review_queue(store, run_id, borderline=(low, high), min_spread=spread,
                         metric=None if metric == "all" else metric, include_reviewed=include_reviewed)
    st.caption(f"{len(queue)} item(s) in the queue")
    for item in queue[:50]:
        done = " ✔ reviewed" if item.reviewed else ""
        with st.expander(f"{item.case_id} · {item.metric} · judge {item.judge_score}/5 · {'; '.join(item.why_queued)}{done}"):
            st.markdown(f"**Question:** {item.question}")
            st.markdown(f"**Answer:** {item.answer}")
            if item.test_case_result_id:
                for ctx in contexts_with_ground_truth(store.get_case(item.test_case_result_id)):
                    st.caption(f"{'✅' if ctx['ground_truth'] else '▫️'} `{ctx.get('doc_id')}`: {ctx.get('text')}")
            st.markdown(f"**Judge:** score {item.score:.3f} ({item.judge_score}/5) · samples {[round(s, 2) for s in item.samples]}")
            st.caption(item.reason)
            with st.form(key=f"review_{item.metric_result_id}"):
                verdict = st.radio("Do you agree with the judge?", ["agree", "disagree"], horizontal=True, key=f"verdict_{item.metric_result_id}",
                                   format_func=lambda v: "👍 Agree" if v == "agree" else "👎 Disagree")
                score = st.number_input("Your score (1–5)", 1, 5, value=item.judge_score, key=f"score_{item.metric_result_id}")
                notes = st.text_area("Notes (optional)", key=f"notes_{item.metric_result_id}")
                if st.form_submit_button("Save review"):
                    add_review(store, item.metric_result_id, verdict, human_score=int(score), notes=notes or None,
                               reviewer=os.environ.get("USER", ""))
                    st.success("Review saved.")
                    st.rerun()


def page_sandbox() -> None:
    st.header("Interactive sandbox")
    has_key = bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))
    all_presets = presets()
    by_id = {p.id: p for p in all_presets}
    c1, c2 = st.columns([3, 1])
    with c1:
        choice = st.selectbox("Template", ["custom", *by_id], format_func=lambda i: "✏️ Custom question" if i == "custom" else by_id[i].label,
                              key="sandbox_preset")
    with c2:
        mode = st.radio("Mode", ["offline", "live"], key="sandbox_mode", horizontal=True,
                        format_func=lambda m: "Offline (instant)" if m == "offline" else "Live API",
                        help="Live mode calls Claude for both the bot and the judge; it needs ANTHROPIC_API_KEY.")
    preset = by_id.get(choice)
    question = st.text_area("Customer question", value=preset.question if preset else "How long are backups kept on paid plans?",
                            key=f"sandbox_question_{choice}")
    if preset and preset.poisoned_doc_id:
        st.caption(f"This template plants the poisoned document `{preset.poisoned_doc_id}` in the knowledge base.")
    samples = st.slider("Judge samples", 1, 3, 1, key="sandbox_samples", disabled=mode == "offline",
                        help="Live judge calls per verdict; the median is used.")
    if mode == "live" and not has_key:
        st.warning("Live mode needs ANTHROPIC_API_KEY (or ANTHROPIC_AUTH_TOKEN). Using offline mode instead.")
        mode = "offline"

    if not st.button("Run evaluation", type="primary", key="run_sandbox"):
        return
    settings = Settings.from_env().model_copy(update={
        "mode": mode, "judge_provider": "anthropic" if mode == "live" else "heuristic", "judge_samples": samples if mode == "live" else 1,
    })
    with st.spinner("Running bot, checks and judge…"):
        try:
            result = run_sandbox(question, settings, preset=preset if preset and preset.question == question else None)
        except Exception as exc:  # surface API errors in the UI rather than crashing the page
            st.error(f"Evaluation failed: {exc}")
            return

    r = result.response
    st.markdown(" ".join(badge(c.label, c.passed) for c in result.checks))
    for c in result.checks:
        if c.passed is False:
            st.caption(f"{c.label}: {c.detail}")
    left, right = st.columns([3, 2])
    with left:
        st.markdown("**Bot answer**")
        st.info(r.answer)
        st.markdown("**Retrieved documents**")
        expected = set(preset.expected_sources) if preset else set()
        for ctx in r.contexts:
            mark = "✅" if ctx.doc_id in expected else ("☠️" if preset and ctx.doc_id == preset.poisoned_doc_id else "▫️")
            st.markdown(f"{mark} `{ctx.doc_id}` (score {ctx.score:.2f}): {ctx.text}")
        if not r.contexts:
            st.caption("(nothing retrieved)" + (": blocked by the input guardrail" if r.guardrail_triggered else ""))
    with right:
        tokens_in, tokens_out = result.total_tokens
        st.metric("Bot latency", f"{r.latency_ms:,.1f} ms")
        st.metric("Judge latency", f"{result.judge_latency_ms:,.1f} ms")
        st.metric("Total cost", money(result.total_cost_usd), help="bot + judge" + (" (estimated)" if r.tokens_estimated else ""))
        st.dataframe(pd.DataFrame([
            {"step": "bot", "model": f"{r.model} (estimated)" if r.tokens_estimated else r.model, "input_tokens": r.input_tokens, "output_tokens": r.output_tokens, "cost_usd": r.cost_usd},
            *({"step": f"judge · {v.metric}",
               "model": f"heuristic (priced as {v.model})" if v.tokens_estimated else (v.model or result.judge), "input_tokens": v.input_tokens,
               "output_tokens": v.output_tokens, "cost_usd": v.cost_usd} for v in result.verdicts),
            {"step": "total", "model": "", "input_tokens": tokens_in, "output_tokens": tokens_out, "cost_usd": result.total_cost_usd},
        ]), hide_index=True, width="stretch")
    st.markdown(f"**LLM-as-a-Judge** · `{result.judge}`")
    cols = st.columns(len(result.verdicts))
    t = thresholds_for(mode)
    for col, v in zip(cols, result.verdicts):
        threshold = getattr(t, v.metric)
        col.metric(JUDGE_METRICS[v.metric], f"{v.score:.3f}", delta="pass" if v.score >= threshold else "fail",
                   delta_color="normal" if v.score >= threshold else "inverse", help=f"threshold {threshold:.2f}")
        col.json(v.model_dump(include={"score", "samples", "reasoning", "issues", "judge"}), expanded=False)


# ---------------------------------------------------------------------------------------------- main


def main() -> None:
    st.set_page_config(page_title="aijudge · LLM evaluation", page_icon="⚖️", layout="wide")
    database_url = os.environ.get("DATABASE_URL", "sqlite:///eval_results.db")
    store = get_store(database_url)
    with st.sidebar:
        st.title("⚖️ aijudge")
        page = st.radio("Page", PAGES, key="page")
        all_runs = runs_frame(store)
        modes = sorted(all_runs["mode"].unique()) if not all_runs.empty else []
        mode = st.selectbox("Run mode", modes, index=modes.index(all_runs.iloc[-1]["mode"]), key="mode_filter") if modes else None
        st.caption(f"Database: `{database_url}`")
        st.caption(f"{len(all_runs)} finished run(s)")

    if page == "Sandbox":
        page_sandbox()
        return
    runs = runs_frame(store, mode=mode) if mode else all_runs
    if runs.empty:
        st.info("No finished runs in this database yet. Run `pytest tests/eval` or `aijudge seed` (then `aijudge ui --demo`) to create some, "
                "or try the Sandbox page.")
        return
    {"Overview & Drift": page_overview, "Run Diff Inspector": page_diff, "Security Matrix": page_security,
     "HITL Review Queue": page_hitl}[page](store, runs)


if __name__ == "__main__":  # `streamlit run` executes this file as __main__
    main()
