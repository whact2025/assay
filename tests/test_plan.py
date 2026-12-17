# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Unit tests for ``assay.primitives.plan``.

Drives the Critic/Judge debate loop with a programmable stub backend
that returns scripted responses per call. No live LLM is invoked.
"""

from __future__ import annotations

import dataclasses
import copy
import hashlib
import itertools
import json
import math
import re
import sys
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

from assay import (
    AssertionCriterion,
    BlastRadiusConstraint,
    BudgetExhausted,
    ContentRejected,
    Evidence,
    ExecutionCompleteness,
    ExternalCancellation,
    Finding,
    IncompleteEvidence,
    Invocation,
    InvocationResult,
    LifecycleEvent,
    MaxTurnsExceeded,
    Message,
    PlanPolicy,
    ProjectContext,
    ReadOnlySourceReference,
    Rubric,
    ReviewCoverage,
    ReviewDecision,
    Spec,
    StaleConversation,
    TierDAG,
    TransportError,
    Usage,
    UsagePricingEvidence,
    UsagePricingSegment,
    Verdict,
)
from assay.corpus.store import Corpus
from assay.canonical import hash_record, parse, serialize
from assay.corpus.codec import decode_dataclass
from assay.primitives.plan import (
    _PLANNER_SYSTEM_PROMPT,
    _QUOTE_CLASS_CHARS,
    _active_finding_frontier,
    _active_planner_feedback,
    _canonicalize_scope_path,
    _candidate_repair_allowed_fields,
    _candidate_repair_changed_fields,
    _candidate_repair_delta_finding,
    _code_span_markup,
    _compute_weighted_severity,
    _empty_scope_findings,
    _finding_semantic_key,
    _parse_tier_dag,
    _persistence_veto,
    _planner_user_message,
    _requirement_ref_source_findings,
    _root_requirement_sources,
    _serialize_tier_dag,
    _tier_dag_response_schema,
    _update_persistence,
    _validated_project_root,
    markup_only_requirement_repair,
    plan,
    quote_class_requirement_repair,
)
from assay.primitives.review import review as assay_review


# ----------------------------------------------------------------------
# Fixtures
# ----------------------------------------------------------------------


def _make_spec(intent: str = "do the thing") -> Spec:
    return Spec(
        version=0,
        parent=None,
        root=None,
        schema_version=1,
        project_context=ProjectContext(
            project="demo",
            repo_url="https://example.invalid/demo.git",
            base_commit="0" * 40,
            branch=None,
            submodule_path=None,
            runners={},
        ),
        execution=None,
        intent=intent,
        constraints=(),
        done_criteria=(),
        plan_policy=None,
        depends_on=(),
        tier_dag=None,
        implementation_refs=(),
        verdict_refs=(),
        measurement_refs=(),
        lifecycle_event_refs=(),
    )


def _rubric(name: str, *, severity_floor: str = "Medium") -> Rubric:
    return Rubric(
        name=name,
        system_prompt="Be terse.",
        user_template="Review: {artifact}",
        severity_floor=severity_floor,
    )


_DAG_OK = {
    "tiers": [
        {
            "tier_id": "t0",
            "depends_on": [],
            "slices": [
                {
                    "id": "s0",
                    "directive": {
                        "slice_id": "s0",
                        "intent": "implement the thing",
                        "requirement_refs": ["do the thing"],
                        "files_in_scope": ["src/thing.py"],
                        "creates_paths": [],
                        "verify_mode": "tests",
                        "blast_radius": {
                            "max_files": 1,
                            "languages": [],
                        },
                    },
                }
            ],
        }
    ]
}


def _review_response(decision: str, findings: list[dict] | None = None) -> str:
    body = {
        "schema_version": "assay.review.v2",
        "decision": decision,
        "reasoning": "ok" if decision == "pass" else "needs work",
        "coverage": {
            "complete": True,
            "sources_reviewed": ["artifact"],
            "omissions": [],
        },
        "findings": findings or [],
    }
    return f"```json\n{json.dumps(body)}\n```"


def _review_finding(
    fid: str,
    *,
    severity: str = "High",
    disposition: str = "confirmed",
    location: str | None = None,
    targets: tuple[str, ...] = (),
) -> dict:
    return {
        "id": fid,
        "criterion_id": "plan.clarity",
        "severity": severity,
        "confidence": 0.9,
        "disposition": disposition,
        "category": "clarity",
        "targets": list(targets),
        "evidence": [{
            "source_id": "artifact",
            "kind": "dag_excerpt",
            "location": location or fid,
            "excerpt": "tiers",
        }],
        "proposal": {"action": "be more specific", "replacement": None},
        "attack_spec": None,
    }


_VERDICT_PASS = _review_response("pass")
_VERDICT_FAIL = _review_response("revise", [_review_finding("f1")])
_INVALID_REVIEW = "not a review_v2 JSON object"


def _blast_radius_directive_path_finding(path: str) -> Finding:
    return Finding(
        id=f"out_of_blast_radius_s0_{path}",
        severity="High",
        category="blast_radius",
        evidence=(
            Evidence(
                kind="directive_path",
                location="tier_dag[t0].slices[s0]",
                excerpt=path,
            ),
            Evidence(
                kind="constraint",
                location="spec.constraints.blast_radius",
                excerpt="('src',)",
            ),
        ),
        suggested_action=(
            f"remove {path!r} from the slice's scope because the root "
            "constraint is immutable"
        ),
        source="deterministic",
    )


def _deletion_intent_finding() -> Finding:
    return Finding(
        id="delete_outside_radius_s0_outside/generated.py",
        severity="Critical",
        category="deletion",
        evidence=(
            Evidence(
                kind="intent_excerpt",
                location="tier_dag[t0].slices[s0].directive.intent",
                excerpt="delete outside/generated.py",
            ),
            Evidence(
                kind="constraint",
                location="spec.constraints.blast_radius",
                excerpt="('src',)",
            ),
        ),
        suggested_action=(
            "remove the deletion from intent because the root blast radius "
            "constraint is immutable"
        ),
        source="deterministic",
    )


def _parallel_tier_shared_path_finding(path: str) -> Finding:
    return Finding(
        id=f"parallel_conflict_t0_{path}",
        severity="High",
        category="parallel_tier_conflict",
        evidence=(
            Evidence(
                kind="shared_path",
                location="tier_dag[t0]",
                excerpt=f"{path} claimed by slices ['s0', 's1']",
            ),
        ),
        suggested_action=(
            "move conflicting slices to different tiers via depends_on, or "
            "narrow their declared write scopes"
        ),
        source="deterministic",
    )


def _verdict_fail_with_ids(*ids: str) -> str:
    """Build a JSON-fenced critic verdict whose findings carry the given ids."""
    return _review_response("revise", [_review_finding(fid) for fid in ids])


class ScriptedBackend:
    """Backend stub that returns canned responses in order."""

    name = "stub"
    model = "stub-model-v1"

    def __init__(self, responses: list[str | dict]):
        # Each entry: a final_message string, or a dict with
        # {"final": ..., "error": ...}
        self._responses = list(responses)
        self.invocations: list[Invocation] = []

    def invoke(self, invocation: Invocation) -> InvocationResult:
        self.invocations.append(invocation)
        if not self._responses:
            raise AssertionError(
                "ScriptedBackend exhausted: more invocations than scripted "
                f"responses (call {len(self.invocations)})"
            )
        entry = self._responses.pop(0)
        if isinstance(entry, str):
            final, error = entry, None
            usage = Usage(input_tokens=1, output_tokens=2, cost_usd=0.01)
            completeness = ExecutionCompleteness()
            pricing_evidence = None
        else:
            final = entry.get("final", "")
            error = entry.get("error")
            cost = float(entry.get("cost", 0.01))
            usage = entry.get(
                "usage",
                Usage(input_tokens=1, output_tokens=2, cost_usd=cost),
            )
            completeness = entry.get(
                "completeness",
                ExecutionCompleteness(),
            )
            pricing_evidence = entry.get("pricing_evidence")
        return InvocationResult(
            final_message=final,
            transcript=(
                Message(role="user", content=invocation.user),
                Message(role="assistant", content=final),
            ),
            usage=usage,
            stop_reason="end_turn",
            error=error,
            completeness=completeness,
            pricing_evidence=pricing_evidence,
        )


_COMPLETE_ACCOUNTING = ExecutionCompleteness(
    token_usage_complete=True,
    cost_complete=True,
    terminal_complete=True,
    trace_complete=False,
)


def _priced_entry(
    final: str,
    *segments: UsagePricingSegment,
) -> dict[str, object]:
    evidence = UsagePricingEvidence(segments=segments, complete=True)
    return {
        "final": final,
        "usage": evidence.usage,
        "completeness": _COMPLETE_ACCOUNTING,
        "pricing_evidence": evidence,
    }


def _plan_with_scripts(
    spec: Spec,
    corpus: Corpus,
    *,
    planner: list[str | dict],
    critic: list[str | dict],
    judge: list[str | dict] | None = None,
    policy: PlanPolicy,
    candidate_transform=None,
    candidate_validator=None,
    candidate_context_provider=None,
    max_candidate_validation_repairs: int = 0,
    budget_usd: float | None = None,
    review_fn=assay_review,
):
    planner_backend = ScriptedBackend(planner)
    critic_backend = ScriptedBackend(critic)
    judge_backend = ScriptedBackend(judge or []) if judge is not None else None
    outcome = plan(
        spec,
        planner_backend=planner_backend,
        critic_backend=critic_backend,
        judge_backend=judge_backend,
        corpus=corpus,
        critic_rubric=_rubric("critic"),
        judge_rubric=_rubric("judge") if judge is not None else None,
        policy=policy,
        candidate_transform=candidate_transform,
        candidate_validator=candidate_validator,
        candidate_context_provider=candidate_context_provider,
        max_candidate_validation_repairs=max_candidate_validation_repairs,
        budget_usd=budget_usd,
        review_fn=review_fn,
    )
    return outcome, planner_backend, critic_backend, judge_backend


def _scripted_typed_review(
    script: list[tuple[ReviewDecision, tuple[Finding, ...]]],
):
    calls: list[str] = []

    def review_fn(artifact, rubric, *, corpus, kind, **kwargs):
        del kwargs
        if not script:
            raise AssertionError("typed review script exhausted")
        decision, findings = script.pop(0)
        calls.append(kind)
        artifact_ref = corpus.put_artifact(
            artifact,
            kind="reviewed_artifacts",
        )
        return Verdict(
            rubric=rubric.name,
            decision=decision,
            findings=findings,
            artifact_ref=artifact_ref,
            artifact_commit=None,
            reasoning="scripted typed review",
            coverage=ReviewCoverage(
                complete=True,
                sources_reviewed=("artifact",),
                omissions=(),
                artifact_chars_total=len(artifact),
                artifact_chars_reviewed=len(artifact),
            ),
            backend_name="scripted",
            transcript_ref=None,
            cost_usd=0.01,
            execution=None,
            kind=kind,
        )

    return calls, review_fn


def _fixed_candidate() -> TierDAG:
    candidate = _parse_tier_dag(_DAG_OK)
    assert candidate is not None
    return candidate


def test_fixed_candidate_accepts_without_planner_and_forces_judge(tmp_path):
    corpus = Corpus(tmp_path / "corpus")
    spec = _make_spec()
    calls, review_fn = _scripted_typed_review(
        [
            ("pass", ()),
            ("pass", ()),
        ]
    )
    critic_backend = object()
    judge_backend = object()

    outcome = plan(
        spec,
        planner_backend=None,
        candidate_dag=_fixed_candidate(),
        critic_backend=critic_backend,
        judge_backend=judge_backend,
        corpus=corpus,
        critic_rubric=_rubric("critic"),
        judge_rubric=_rubric("judge"),
        policy=PlanPolicy(max_critique_rounds=9, judge_required=False),
        review_fn=review_fn,
    )

    assert calls == ["critic", "judge"]
    assert outcome.accepted
    assert outcome.rounds_used == 1
    assert outcome.final_critic_decision == "pass"
    assert outcome.final_judge_decision == "pass"
    assert outcome.spec.tier_dag == outcome.candidate_dag
    assert outcome.candidate_ref is not None


def test_fixed_candidate_revision_is_one_shot_and_non_executable(tmp_path):
    corpus = Corpus(tmp_path / "corpus")
    calls, review_fn = _scripted_typed_review(
        [
            (
                "revise",
                (
                    Finding(
                        id="candidate_needs_work",
                        severity="High",
                        category="clarity",
                        evidence=(),
                        suggested_action="submit corrected candidate bytes",
                        source="llm",
                    ),
                ),
            ),
            ("pass", ()),
        ]
    )

    outcome = plan(
        _make_spec(),
        candidate_dag=_fixed_candidate(),
        critic_backend=object(),
        judge_backend=object(),
        corpus=corpus,
        critic_rubric=_rubric("critic"),
        judge_rubric=_rubric("judge"),
        policy=PlanPolicy(max_critique_rounds=20),
        review_fn=review_fn,
    )

    assert calls == ["critic", "judge"]
    assert outcome.decision == "rejected"
    assert outcome.status == "candidate_revision_required"
    assert outcome.rounds_used == 1
    assert outcome.spec.tier_dag is None
    assert outcome.candidate_dag is not None
    assert outcome.candidate_ref is not None


def test_fixed_candidate_nonacceptance_preserves_prior_executable_dag(tmp_path):
    prior_payload = copy.deepcopy(_DAG_OK)
    prior_payload["tiers"][0]["slices"][0]["directive"]["files_in_scope"] = [
        "src/prior.py"
    ]
    prior_dag = _parse_tier_dag(prior_payload)
    assert prior_dag is not None
    candidate = _fixed_candidate()
    assert candidate != prior_dag
    calls, review_fn = _scripted_typed_review(
        [
            (
                "revise",
                (
                    Finding(
                        id="candidate_needs_work",
                        severity="High",
                        category="clarity",
                        evidence=(),
                        suggested_action="submit corrected candidate bytes",
                        source="llm",
                    ),
                ),
            ),
            ("pass", ()),
        ]
    )

    outcome = plan(
        dataclasses.replace(_make_spec(), tier_dag=prior_dag),
        candidate_dag=candidate,
        critic_backend=object(),
        judge_backend=object(),
        corpus=Corpus(tmp_path / "corpus"),
        critic_rubric=_rubric("critic"),
        judge_rubric=_rubric("judge"),
        review_fn=review_fn,
    )

    assert calls == ["critic", "judge"]
    assert outcome.decision == "rejected"
    assert outcome.spec.tier_dag == prior_dag
    assert outcome.spec.tier_dag != candidate
    assert outcome.candidate_dag == candidate


@pytest.mark.parametrize(
    "decisions",
    [
        ("inconclusive", "pass"),
        ("pass", "inconclusive"),
    ],
)
def test_fixed_candidate_runs_both_roles_before_failure_breakers(
    tmp_path,
    decisions,
):
    corpus = Corpus(tmp_path / "corpus")
    calls, review_fn = _scripted_typed_review(
        [
            (decisions[0], ()),
            (decisions[1], ()),
        ]
    )

    outcome = plan(
        _make_spec(),
        candidate_dag=_fixed_candidate(),
        critic_backend=object(),
        judge_backend=object(),
        corpus=corpus,
        critic_rubric=_rubric("critic"),
        judge_rubric=_rubric("judge"),
        policy=PlanPolicy(
            max_critic_failures=1,
            max_judge_failures=1,
        ),
        review_fn=review_fn,
    )

    assert calls == ["critic", "judge"]
    assert outcome.decision == "inconclusive"
    assert outcome.status == "candidate_review_inconclusive"
    assert outcome.spec.tier_dag is None


@pytest.mark.parametrize(
    "decisions",
    [
        ("reject", "inconclusive"),
        ("inconclusive", "reject"),
    ],
)
def test_fixed_candidate_reject_dominates_inconclusive_role_order(
    tmp_path,
    decisions,
):
    calls, review_fn = _scripted_typed_review(
        [
            (decisions[0], ()),
            (decisions[1], ()),
        ]
    )

    outcome = plan(
        _make_spec(),
        candidate_dag=_fixed_candidate(),
        critic_backend=object(),
        judge_backend=object(),
        corpus=Corpus(tmp_path / "corpus"),
        critic_rubric=_rubric("critic"),
        judge_rubric=_rubric("judge"),
        review_fn=review_fn,
    )

    assert calls == ["critic", "judge"]
    assert outcome.decision == "rejected"
    assert outcome.status == "candidate_rejected"
    assert outcome.spec.tier_dag is None


def test_fixed_candidate_deterministic_rejection_precedes_review(tmp_path):
    corpus = Corpus(tmp_path / "corpus")
    calls, review_fn = _scripted_typed_review([])
    finding = Finding(
        id="fixed_candidate_blocker",
        severity="High",
        category="scope",
        evidence=(),
        suggested_action="correct the candidate",
        source="deterministic",
    )

    outcome = plan(
        _make_spec(),
        candidate_dag=_fixed_candidate(),
        critic_backend=object(),
        judge_backend=object(),
        corpus=corpus,
        critic_rubric=_rubric("critic"),
        judge_rubric=_rubric("judge"),
        candidate_validator=lambda _candidate: (finding,),
        review_fn=review_fn,
    )

    assert calls == []
    assert outcome.decision == "rejected"
    assert outcome.status == "candidate_validation_rejected"
    assert outcome.spec.tier_dag is None
    assert outcome.candidate_dag is not None
    assert outcome.candidate_ref is not None


def test_fixed_candidate_builtin_gates_are_terminal_before_review(tmp_path):
    oversized = _parse_tier_dag(_dag_with_slice_count(17))
    conflicting = _parse_tier_dag(_DAG_CONFLICT)
    empty_payload = copy.deepcopy(_DAG_OK)
    empty_payload["tiers"][0]["slices"][0]["directive"]["files_in_scope"] = []
    empty_scope = _parse_tier_dag(empty_payload)
    bad_ref_payload = copy.deepcopy(_DAG_OK)
    bad_ref_payload["tiers"][0]["slices"][0]["directive"][
        "requirement_refs"
    ] = ["not copied from root authority"]
    bad_requirement_ref = _parse_tier_dag(bad_ref_payload)

    cases = (
        (oversized, PlanPolicy(max_total_slices=16)),
        (conflicting, PlanPolicy()),
        (
            empty_scope,
            PlanPolicy(max_verification_only_empty_scope_slices=0),
        ),
        (bad_requirement_ref, PlanPolicy()),
    )
    for index, (candidate, policy) in enumerate(cases):
        assert candidate is not None
        calls, review_fn = _scripted_typed_review([])
        outcome = plan(
            _make_spec(),
            candidate_dag=candidate,
            critic_backend=object(),
            judge_backend=object(),
            corpus=Corpus(tmp_path / f"corpus-{index}"),
            critic_rubric=_rubric("critic"),
            judge_rubric=_rubric("judge"),
            policy=policy,
            review_fn=review_fn,
        )

        assert calls == []
        assert outcome.status == "candidate_validation_rejected"
        assert outcome.spec.tier_dag is None


def test_fixed_candidate_transform_is_reviewed_and_returned(tmp_path):
    transformed_payload = copy.deepcopy(_DAG_OK)
    transformed_payload["tiers"][0]["slices"][0]["directive"][
        "files_in_scope"
    ] = ["src/transformed.py"]
    transformed = _parse_tier_dag(transformed_payload)
    assert transformed is not None
    calls, review_fn = _scripted_typed_review([
        ("pass", ()),
        ("pass", ()),
    ])

    outcome = plan(
        _make_spec(),
        candidate_dag=_fixed_candidate(),
        critic_backend=object(),
        judge_backend=object(),
        corpus=Corpus(tmp_path / "corpus"),
        critic_rubric=_rubric("critic"),
        judge_rubric=_rubric("judge"),
        candidate_transform=lambda _candidate: transformed,
        review_fn=review_fn,
    )

    assert calls == ["critic", "judge"]
    assert outcome.accepted
    assert outcome.candidate_dag == transformed
    assert outcome.spec.tier_dag == transformed


def test_fixed_candidate_transform_failure_precedes_review(tmp_path):
    calls, review_fn = _scripted_typed_review([])

    def _fail_transform(_candidate):
        raise RuntimeError("transform failed")

    outcome = plan(
        _make_spec(),
        candidate_dag=_fixed_candidate(),
        critic_backend=object(),
        judge_backend=object(),
        corpus=Corpus(tmp_path / "corpus"),
        critic_rubric=_rubric("critic"),
        judge_rubric=_rubric("judge"),
        candidate_transform=_fail_transform,
        review_fn=review_fn,
    )

    assert calls == []
    assert outcome.status == "candidate_transform_failed"
    assert outcome.spec.tier_dag is None


def test_fixed_candidate_requires_exactly_one_candidate_source(tmp_path):
    corpus = Corpus(tmp_path / "corpus")
    spec = _make_spec()

    with pytest.raises(
        ValueError,
        match="exactly one of planner_backend and candidate_dag",
    ):
        plan(
            spec,
            critic_backend=object(),
            judge_backend=object(),
            corpus=corpus,
            critic_rubric=_rubric("critic"),
            judge_rubric=_rubric("judge"),
        )

    with pytest.raises(
        ValueError,
        match="exactly one of planner_backend and candidate_dag",
    ):
        plan(
            spec,
            planner_backend=object(),
            candidate_dag=_fixed_candidate(),
            critic_backend=object(),
            judge_backend=object(),
            corpus=corpus,
            critic_rubric=_rubric("critic"),
            judge_rubric=_rubric("judge"),
        )


def test_fixed_candidate_rejects_planner_repair_and_tool_authority(tmp_path):
    corpus = Corpus(tmp_path / "corpus")
    kwargs = {
        "spec": _make_spec(),
        "candidate_dag": _fixed_candidate(),
        "critic_backend": object(),
        "judge_backend": object(),
        "corpus": corpus,
        "critic_rubric": _rubric("critic"),
        "judge_rubric": _rubric("judge"),
    }

    with pytest.raises(ValueError, match="does not permit candidate validation"):
        plan(**kwargs, max_candidate_validation_repairs=1)
    with pytest.raises(ValueError, match="does not permit Planner tools"):
        plan(**kwargs, allowed_tools=("Read",))
    with pytest.raises(ValueError, match="does not permit a Planner ToolSet"):
        plan(**kwargs, prompt_toolset=object())


def test_fixed_candidate_requires_independent_judge_even_when_policy_disables_it(
    tmp_path,
):
    with pytest.raises(ValueError, match="independently routed judge_backend"):
        plan(
            _make_spec(),
            candidate_dag=_fixed_candidate(),
            critic_backend=object(),
            judge_backend=None,
            corpus=Corpus(tmp_path / "corpus"),
            critic_rubric=_rubric("critic"),
            judge_rubric=None,
            policy=PlanPolicy(judge_required=False),
        )


# ----------------------------------------------------------------------
# _parse_tier_dag
# ----------------------------------------------------------------------


def test_parse_tier_dag_happy():
    dag = _parse_tier_dag(_DAG_OK)
    assert dag is not None
    assert len(dag.tiers) == 1
    assert dag.tiers[0].slices[0].directive.intent == "implement the thing"


def test_parse_tier_dag_rejects_non_list_tiers():
    assert _parse_tier_dag({"tiers": "oops"}) is None


def test_parse_tier_dag_returns_none_on_missing_tier_id():
    bad = {
        "tiers": [{"slices": [{"id": "s0", "directive": {"verify_mode": "tests"}}]}]
    }
    assert _parse_tier_dag(bad) is None


def test_parse_tier_dag_handles_minimal_slice():
    minimal = {
        "tiers": [
            {
                "tier_id": "t0",
                "depends_on": [],
                "slices": [{"id": "s0", "directive": {}}],
            }
        ]
    }
    dag = _parse_tier_dag(minimal)
    assert dag is not None
    assert dag.tiers[0].slices[0].directive.verify_mode == "tests"  # default


_WRONG_SHAPE_MUTATIONS = (
    "payload_is_a_list",
    "slices_is_a_string",
    "slices_is_an_object",
    "slice_is_a_string",
    "directive_is_prose",
    "directive_is_a_list",
    "blast_radius_is_a_string",
    "blast_radius_is_a_list",
    "blast_radius_is_a_pair_list",
    "files_in_scope_is_a_string",
    "files_in_scope_is_an_object",
    "creates_paths_is_a_string",
    "requirement_refs_is_a_string",
    "depends_on_is_a_string",
    "depends_on_is_an_object",
    "files_in_scope_member_is_a_list",
    "creates_paths_member_is_an_object",
    "requirement_refs_member_is_an_object",
    "depends_on_member_is_a_list",
    "string_member_is_not_utf8_encodable",
    "blast_radius_is_nested_beyond_the_recursion_limit",
)


def _wrong_shape_payload(mutation: str):
    """Return ``_DAG_OK`` with one parseable but structurally wrong value."""

    payload = copy.deepcopy(_DAG_OK)
    tier = payload["tiers"][0]
    slice_raw = tier["slices"][0]
    directive = slice_raw["directive"]
    if mutation == "payload_is_a_list":
        return [payload]
    if mutation == "slices_is_a_string":
        tier["slices"] = "s0"
    elif mutation == "slices_is_an_object":
        tier["slices"] = {"id": "s0"}
    elif mutation == "slice_is_a_string":
        tier["slices"] = ["oops"]
    elif mutation == "directive_is_prose":
        slice_raw["directive"] = "do it"
    elif mutation == "directive_is_a_list":
        slice_raw["directive"] = ["x"]
    elif mutation == "blast_radius_is_a_string":
        directive["blast_radius"] = "small"
    elif mutation == "blast_radius_is_a_list":
        directive["blast_radius"] = ["src"]
    elif mutation == "blast_radius_is_a_pair_list":
        directive["blast_radius"] = [["max_files", 1]]
    elif mutation == "files_in_scope_is_a_string":
        directive["files_in_scope"] = "src/a.py"
    elif mutation == "files_in_scope_is_an_object":
        directive["files_in_scope"] = {"a": 1}
    elif mutation == "creates_paths_is_a_string":
        directive["creates_paths"] = "src/new.py"
    elif mutation == "requirement_refs_is_a_string":
        directive["requirement_refs"] = "do"
    elif mutation == "depends_on_is_a_string":
        tier["depends_on"] = "t0"
    elif mutation == "depends_on_is_an_object":
        tier["depends_on"] = {"t0": 1}
    elif mutation == "files_in_scope_member_is_a_list":
        directive["files_in_scope"] = [["src/thing.py"]]
    elif mutation == "creates_paths_member_is_an_object":
        directive["creates_paths"] = [{"path": "src/new.py"}]
    elif mutation == "requirement_refs_member_is_an_object":
        directive["requirement_refs"] = [{"text": "do the thing"}]
    elif mutation == "depends_on_member_is_a_list":
        tier["depends_on"] = [["t0"]]
    elif mutation == "string_member_is_not_utf8_encodable":
        # What ``json.loads`` yields for the pure-ASCII escape ``\ud800``.
        directive["intent"] = "lone surrogate \ud800"
    elif mutation == "blast_radius_is_nested_beyond_the_recursion_limit":
        nested: dict = {"leaf": 1}
        for _ in range(sys.getrecursionlimit() * 5):
            nested = {"n": nested}
        directive["blast_radius"] = {"max_files": 1, "deep": nested}
    else:  # pragma: no cover - guards the parametrisation itself
        raise AssertionError(mutation)
    return payload


@pytest.mark.parametrize("mutation", _WRONG_SHAPE_MUTATIONS)
def test_planner_wrong_shape_parse_is_closed(mutation):
    """Parseable JSON of the wrong shape is no candidate and never raises.

    A bare string must not be split into characters, an object must not be
    read as its keys, a container must not be stringified into a path or id,
    and a value that cannot be persisted as UTF-8 must not reach review.
    """

    assert _parse_tier_dag(_wrong_shape_payload(mutation)) is None


def test_parse_tier_dag_keeps_absent_and_null_lists_empty():
    """The lenient defaults for absent, null and empty list fields stay."""

    payload = copy.deepcopy(_DAG_OK)
    tier = payload["tiers"][0]
    directive = tier["slices"][0]["directive"]
    tier["depends_on"] = None
    directive["files_in_scope"] = None
    directive["creates_paths"] = None
    directive["requirement_refs"] = None
    directive["blast_radius"] = None

    dag = _parse_tier_dag(payload)

    assert dag is not None
    assert dag.tiers[0].depends_on == ()
    parsed = dag.tiers[0].slices[0].directive
    assert parsed.files_in_scope == ()
    assert parsed.creates_paths == ()
    assert parsed.requirement_refs == ()
    assert parsed.blast_radius == {}
    del tier["depends_on"]
    del directive["files_in_scope"]
    assert _parse_tier_dag(payload) == dag


@pytest.mark.parametrize(
    ("field", "falsy", "empty"),
    [
        ("slices", 0, []),
        ("files_in_scope", "", []),
        ("directive", [], {}),
    ],
    ids=[
        "slices_is_zero",
        "files_in_scope_is_an_empty_string",
        "directive_is_an_empty_list",
    ],
)
def test_parse_tier_dag_reads_a_falsy_value_of_the_wrong_type_as_empty(
    field, falsy, empty
):
    """Pins today's leniency: a falsy value of the wrong type reads as empty.

    ``"slices": 0`` and ``"files_in_scope": ""`` parse like ``[]`` and
    ``"directive": []`` parses like ``{}``; only a non-empty value of the
    wrong type is a failed attempt. The stricter parser, which would accept
    only an absent field, ``null`` and the empty value of the right type, is
    an open decision.
    """

    def parsed_with(value):
        payload = copy.deepcopy(_DAG_OK)
        tier = payload["tiers"][0]
        if field == "slices":
            tier["slices"] = value
        elif field == "directive":
            tier["slices"][0]["directive"] = value
        else:
            tier["slices"][0]["directive"][field] = value
        return _parse_tier_dag(payload)

    dag = parsed_with(falsy)

    assert dag is not None
    assert dag == parsed_with(empty)
    if field == "slices":
        assert dag.tiers[0].slices == ()
    else:
        assert dag.tiers[0].slices[0].directive.files_in_scope == ()


def test_parse_tier_dag_still_coerces_scalar_members_to_text():
    """Scalar ids and list members keep their ``str()`` coercion."""

    payload = copy.deepcopy(_DAG_OK)
    tier = payload["tiers"][0]
    tier["tier_id"] = 0
    payload["tiers"].append({"tier_id": 1, "depends_on": [0], "slices": []})

    dag = _parse_tier_dag(payload)

    assert dag is not None
    assert [parsed.tier_id for parsed in dag.tiers] == ["0", "1"]
    assert dag.tiers[1].depends_on == ("0",)


_SINGLE_ROUND_RETRY_POLICY = PlanPolicy(
    max_critique_rounds=1,
    judge_required=False,
    breaker_required=False,
    persistence_veto_threshold=10,
)


@pytest.mark.parametrize(
    "mutation",
    ["slice_is_a_string", "string_member_is_not_utf8_encodable"],
)
def test_plan_feeds_wrong_shape_planner_reply_back_as_parse_failure(
    tmp_path: Path,
    mutation: str,
):
    """A wrong-shape reply costs one attempt; it never escapes ``plan()``."""

    bad_reply = json.dumps(_wrong_shape_payload(mutation))
    assert bad_reply.isascii()
    outcome, planner_backend, critic_backend, _ = _plan_with_scripts(
        _make_spec(),
        Corpus(tmp_path),
        planner=[bad_reply, json.dumps(_DAG_OK)],
        critic=[_VERDICT_PASS],
        policy=_SINGLE_ROUND_RETRY_POLICY,
    )

    assert outcome.decision == "accepted"
    assert outcome.spec.tier_dag == _parse_tier_dag(_DAG_OK)
    assert len(planner_backend.invocations) == 2
    assert len(critic_backend.invocations) == 1
    feedback = planner_backend.invocations[1].user
    assert "planner_parse_failure" in feedback
    assert "did not match the TierDAG schema" in feedback
    assert outcome.cost_usd == pytest.approx(0.03)


@pytest.mark.parametrize(
    "case",
    [
        "nesting_beyond_the_recursion_limit",
        "blast_radius_nested_beyond_the_recursion_limit",
        "blast_radius_nested_beyond_the_parser_but_loadable",
        "integer_beyond_the_digit_limit",
    ],
)
def test_plan_feeds_unloadable_planner_json_back_as_parse_failure(
    tmp_path: Path,
    case: str,
):
    """``json.loads`` failures that are not ``JSONDecodeError`` stay contained.

    So does a reply that ``json.loads`` accepts and the parser cannot walk.
    The ``..._but_loadable`` case nests ``blast_radius`` less deeply than the
    case before it, so that the parser inside ``plan()`` is what rejects the
    reply; it is skipped on an interpreter whose ``json.loads`` rejects that
    nesting as well.
    """

    depth = sys.getrecursionlimit() * 100
    if case == "nesting_beyond_the_recursion_limit":
        bad_reply = '{"tiers": ' + "[" * depth + "]" * depth + "}"
    elif case in (
        "blast_radius_nested_beyond_the_recursion_limit",
        "blast_radius_nested_beyond_the_parser_but_loadable",
    ):
        loadable = case == "blast_radius_nested_beyond_the_parser_but_loadable"
        if loadable:
            depth = sys.getrecursionlimit() * 5
        marker = '"blast_radius": {'
        bad_reply = json.dumps(_DAG_OK)
        assert marker in bad_reply
        bad_reply = bad_reply.replace(
            marker,
            marker + '"deep": ' + '{"n": ' * depth + "1" + "}" * depth + ", ",
        )
        if loadable:
            try:
                json.loads(bad_reply)
            except RecursionError:
                pytest.skip(
                    "json.loads of this interpreter rejects this nesting"
                )
    else:
        digit_limit = getattr(sys, "get_int_max_str_digits", lambda: 0)()
        if not digit_limit:
            pytest.skip("this interpreter does not limit integer literals")
        bad_reply = json.dumps(_DAG_OK).replace(
            '"tier_id": "t0"', '"tier_id": ' + "1" * (digit_limit + 1)
        )
        assert bad_reply != json.dumps(_DAG_OK)
    outcome, planner_backend, critic_backend, _ = _plan_with_scripts(
        _make_spec(),
        Corpus(tmp_path),
        planner=[bad_reply, json.dumps(_DAG_OK)],
        critic=[_VERDICT_PASS],
        policy=_SINGLE_ROUND_RETRY_POLICY,
    )

    assert outcome.decision == "accepted"
    assert outcome.spec.tier_dag == _parse_tier_dag(_DAG_OK)
    assert len(planner_backend.invocations) == 2
    assert len(critic_backend.invocations) == 1
    assert "planner_parse_failure" in planner_backend.invocations[1].user


def test_plan_never_reviews_a_bare_string_scope_split_into_characters(
    tmp_path: Path,
):
    bare_string_scope = copy.deepcopy(_DAG_OK)
    bare_string_scope["tiers"][0]["slices"][0]["directive"]["files_in_scope"] = (
        "src/thing.py"
    )
    outcome, planner_backend, critic_backend, _ = _plan_with_scripts(
        _make_spec(),
        Corpus(tmp_path),
        planner=[json.dumps(bare_string_scope), json.dumps(_DAG_OK)],
        critic=[_VERDICT_PASS],
        policy=_SINGLE_ROUND_RETRY_POLICY,
    )

    assert outcome.decision == "accepted"
    assert outcome.spec.tier_dag is not None
    directive = outcome.spec.tier_dag.tiers[0].slices[0].directive
    assert directive.files_in_scope == ("src/thing.py",)
    assert len(planner_backend.invocations) == 2
    assert len(critic_backend.invocations) == 1


# ----------------------------------------------------------------------
# _canonicalize_scope_path — strip a workspace/project-name prefix so the
# planner's paths are project-root-relative (the cwd the build runs from).
# ----------------------------------------------------------------------


def test_canonicalize_strips_leading_project_prefix():
    # The planner sometimes prefixes with the project/submodule name; strip it.
    assert (
        _canonicalize_scope_path("fabric-usd/crates/foo.rs", "fabric-usd")
        == "crates/foo.rs"
    )


def test_canonicalize_noop_when_already_relative():
    assert _canonicalize_scope_path("crates/foo.rs", "fabric-usd") == "crates/foo.rs"


def test_canonicalize_noop_on_empty_prefix():
    assert _canonicalize_scope_path("crates/foo.rs", "") == "crates/foo.rs"


def test_canonicalize_keeps_real_nested_dir_prefix(tmp_path):
    # Doubled kit/kit layout: the submodule root `kit/` holds an inner `kit/`.
    # `kit/source/foo.cpp` is a REAL path (resolves to <base>/kit/source/foo.cpp);
    # stripping the `kit/` prefix would point downstream rules at a nonexistent
    # `source/foo.cpp`. With base_dir given and the inner `kit/` on disk, keep it.
    base = tmp_path / "kit"  # project root = <workspace>/<submodule>
    (base / "kit" / "source").mkdir(parents=True)
    (base / "kit" / "source" / "foo.cpp").write_text("x")
    assert (
        _canonicalize_scope_path("kit/source/foo.cpp", "kit", str(base))
        == "kit/source/foo.cpp"
    )


@pytest.mark.parametrize(
    "path",
    [
        "kit/source/new.cpp",  # a new file beside an existing one
        "kit/fresh/new.cpp",  # a new file in a new directory
        "kit/rendering/bar.cpp",  # exists only as <base>/rendering/bar.cpp
    ],
)
def test_canonicalize_keeps_every_path_under_real_nested_dir(tmp_path, path):
    # The same-named directory is real, so the segment is part of a
    # project-root-relative path whether or not the file exists yet. A path
    # that only repeats the project name is not guessed at and rewritten here.
    base = tmp_path / "kit"
    (base / "kit" / "source").mkdir(parents=True)
    (base / "rendering").mkdir()
    (base / "rendering" / "bar.cpp").write_text("x")
    assert _canonicalize_scope_path(path, "kit", str(base)) == path


def test_canonicalize_strips_when_base_has_no_same_named_dir(tmp_path):
    # fabric-usd case: <base>/fabric-usd does not exist (only crates/ does),
    # so the leading prefix IS a redundant project-name prefix — strip it.
    base = tmp_path / "fabric-usd"
    (base / "crates").mkdir(parents=True)
    assert (
        _canonicalize_scope_path("fabric-usd/crates/foo.rs", "fabric-usd", str(base))
        == "crates/foo.rs"
    )


def test_canonicalize_strips_when_same_named_entry_is_a_regular_file(tmp_path):
    # Nothing can live below a regular file, so the prefix repeats the name.
    base = tmp_path / "kit"
    base.mkdir()
    (base / "kit").write_text("x")
    assert (
        _canonicalize_scope_path("kit/source/foo.cpp", "kit", str(base))
        == "source/foo.cpp"
    )


def test_canonicalize_safe_when_prefix_is_namespaced():
    # swebench sets project="swebench/<repo>"; a real source path like
    # "django/db/models.py" must NOT be stripped (it doesn't start with the
    # full namespaced prefix) — guards the project-name-collision footgun.
    assert (
        _canonicalize_scope_path("django/db/models.py", "swebench/django/django")
        == "django/db/models.py"
    )


def test_canonicalize_only_strips_full_prefix_segment():
    # A prefix that is a substring but not a full leading path segment is left.
    assert _canonicalize_scope_path("fabric-usd-extra/x.rs", "fabric-usd") == (
        "fabric-usd-extra/x.rs"
    )


@pytest.mark.parametrize("path", ["/etc/passwd", r"C:\Windows\system.ini"])
def test_canonicalize_preserves_absolute_scope_for_consumer_rejection(path):
    assert _canonicalize_scope_path(path, "project") == path.replace("\\", "/")


def test_parse_tier_dag_canonicalizes_scope_paths():
    dag = _parse_tier_dag(
        {
            "tiers": [
                {
                    "tier_id": "t0",
                    "depends_on": [],
                    "slices": [
                        {
                            "id": "s0",
                            "directive": {
                                "files_in_scope": ["fabric-usd/crates/a.rs"],
                                "creates_paths": ["fabric-usd/crates/b.rs"],
                            },
                        }
                    ],
                }
            ]
        },
        strip_prefix="fabric-usd",
    )
    assert dag is not None
    d = dag.tiers[0].slices[0].directive
    assert d.files_in_scope == ("crates/a.rs",)
    assert d.creates_paths == ("crates/b.rs",)


def _same_named_nested_project(tmp_path: Path) -> tuple[Spec, Path, Path]:
    """Return ``(spec, workspace, project_root)`` for a doubled ``kit/kit`` tree.

    The project root is ``<workspace>/kit``. It holds a real nested ``kit``
    directory, so every ``kit/...`` path is project-relative as written.
    ``rendering/bar.cpp`` exists only directly below the project root.
    """

    workspace = tmp_path / "ws"
    project_root = workspace / "kit"
    (project_root / "kit" / "source").mkdir(parents=True)
    (project_root / "kit" / "source" / "foo.cpp").write_text("x")
    (project_root / "rendering").mkdir()
    (project_root / "rendering" / "bar.cpp").write_text("x")
    base = _make_spec()
    spec = dataclasses.replace(
        base,
        project_context=dataclasses.replace(
            base.project_context, project="kit", submodule_path="kit"
        ),
    )
    return spec, workspace, project_root


def _plan_scope_paths(
    spec: Spec,
    corpus_root: Path,
    *,
    files_in_scope: list[str],
    creates_paths: list[str] | None = None,
    **plan_kwargs,
):
    """Plan one accepted round whose planner reply carries the given scopes."""

    payload = copy.deepcopy(_DAG_OK)
    directive = payload["tiers"][0]["slices"][0]["directive"]
    directive["files_in_scope"] = files_in_scope
    directive["creates_paths"] = creates_paths or []
    planner_backend = ScriptedBackend([json.dumps(payload)])
    critic_backend = ScriptedBackend([_VERDICT_PASS])
    outcome = plan(
        spec,
        planner_backend=planner_backend,
        critic_backend=critic_backend,
        judge_backend=None,
        corpus=Corpus(corpus_root),
        critic_rubric=_rubric("critic"),
        policy=PlanPolicy(
            max_critique_rounds=0,
            judge_required=False,
            breaker_required=False,
            persistence_veto_threshold=10,
        ),
        **plan_kwargs,
    )
    return outcome, planner_backend, critic_backend


@pytest.mark.parametrize("root_type", [str, Path])
def test_plan_canonicalizes_scope_against_project_root_from_any_process_cwd(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    root_type,
):
    """A real same-named directory keeps the segment on every scope path.

    The existing file, the new file beside it, and the new file in a new
    directory stay together below ``kit/``. ``kit/rendering/bar.cpp`` names
    nothing (the file is ``rendering/bar.cpp``); it is kept as written so the
    consumer's deterministic scope gate reports it, never silently rewritten.
    """

    spec, _, project_root = _same_named_nested_project(tmp_path)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)

    outcome, _, _ = _plan_scope_paths(
        spec,
        tmp_path / "corpus",
        files_in_scope=["kit/source/foo.cpp", "kit/rendering/bar.cpp"],
        creates_paths=["kit/source/new.cpp", "kit/fresh/new.cpp"],
        project_root=root_type(project_root),
    )

    assert outcome.decision == "accepted"
    assert outcome.spec.tier_dag is not None
    directive = outcome.spec.tier_dag.tiers[0].slices[0].directive
    assert directive.files_in_scope == (
        "kit/source/foo.cpp",
        "kit/rendering/bar.cpp",
    )
    assert directive.creates_paths == ("kit/source/new.cpp", "kit/fresh/new.cpp")


def test_plan_strips_repeated_project_name_when_project_root_has_no_such_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Without a same-named directory the segment can only repeat the name."""

    spec, workspace, _ = _same_named_nested_project(tmp_path)
    flat_root = tmp_path / "flat" / "kit"
    (flat_root / "rendering").mkdir(parents=True)
    (flat_root / "rendering" / "bar.cpp").write_text("x")
    # The process cwd holds ``kit/kit``; only the explicit root decides.
    monkeypatch.chdir(workspace)

    outcome, _, _ = _plan_scope_paths(
        spec,
        tmp_path / "corpus",
        files_in_scope=["kit/rendering/bar.cpp"],
        creates_paths=["kit/rendering/new.cpp"],
        project_root=flat_root,
    )

    assert outcome.decision == "accepted"
    assert outcome.spec.tier_dag is not None
    directive = outcome.spec.tier_dag.tiers[0].slices[0].directive
    assert directive.files_in_scope == ("rendering/bar.cpp",)
    assert directive.creates_paths == ("rendering/new.cpp",)


@pytest.mark.parametrize("process_cwd", ["workspace", "project_root"])
def test_plan_without_project_root_never_probes_the_process_cwd(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    process_cwd: str,
):
    """Without a root there is no proof, whatever the process cwd holds.

    Each natural cwd fallback would keep the segment from one of these
    directories: a ``<cwd>/<prefix>`` base finds ``kit/kit`` from the
    workspace, a plain ``os.getcwd()`` base finds it from the project root.
    """

    spec, workspace, project_root = _same_named_nested_project(tmp_path)
    monkeypatch.chdir(
        {"workspace": workspace, "project_root": project_root}[process_cwd]
    )

    outcome, _, _ = _plan_scope_paths(
        spec,
        tmp_path / "corpus",
        files_in_scope=["kit/source/foo.cpp"],
        creates_paths=["kit/source/new.cpp"],
    )

    assert outcome.decision == "accepted"
    assert outcome.spec.tier_dag is not None
    directive = outcome.spec.tier_dag.tiers[0].slices[0].directive
    assert directive.files_in_scope == ("source/foo.cpp",)
    assert directive.creates_paths == ("source/new.cpp",)


@pytest.mark.parametrize(
    ("case", "error"),
    [
        ("relative", ValueError),
        ("empty", ValueError),
        ("regular_file", ValueError),
        ("missing", ValueError),
        ("not_a_path", TypeError),
        ("bytes_path", TypeError),
    ],
)
def test_plan_rejects_invalid_project_root_before_any_backend_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
    error: type[Exception],
):
    spec, workspace, project_root = _same_named_nested_project(tmp_path)
    # A relative root would silently resolve against this directory.
    monkeypatch.chdir(workspace)
    root: object = {
        "relative": "kit",
        "empty": "",
        "regular_file": str(project_root / "rendering" / "bar.cpp"),
        "missing": str(tmp_path / "missing"),
        "not_a_path": 3,
        "bytes_path": bytes(project_root),
    }[case]
    planner_backend = ScriptedBackend([json.dumps(_DAG_OK)])
    critic_backend = ScriptedBackend([_VERDICT_PASS])

    with pytest.raises(error, match="project_root "):
        plan(
            spec,
            planner_backend=planner_backend,
            critic_backend=critic_backend,
            judge_backend=None,
            corpus=Corpus(tmp_path / "corpus"),
            critic_rubric=_rubric("critic"),
            policy=PlanPolicy(max_critique_rounds=0, judge_required=False),
            project_root=root,
        )

    assert planner_backend.invocations == []
    assert critic_backend.invocations == []


@pytest.mark.parametrize("root_type", [str, Path])
def test_validated_project_root_returns_the_normpath_of_its_argument(
    tmp_path: Path,
    root_type,
):
    """Pins today's behaviour: the root is returned through ``normpath``.

    The directory check reads the spelling as given and the
    ``os.path.normpath`` that follows is lexical. Dropping ``normpath``, so
    that the returned root is the validated spelling, is an open decision.
    """

    _, _, project_root = _same_named_nested_project(tmp_path)
    spelling = root_type(project_root / "kit" / "..")
    assert str(spelling).endswith("..")

    assert _validated_project_root(spelling) == str(project_root)


# ----------------------------------------------------------------------
# _planner_user_message
# ----------------------------------------------------------------------


def test_planner_user_message_includes_intent():
    msg = _planner_user_message(_make_spec("custom intent here"))
    assert "custom intent here" in msg
    assert "Produce the initial" in msg


def test_planner_user_message_renders_exact_requirement_source_catalog():
    spec = dataclasses.replace(
        _make_spec('preserve "quoted" intent\nwithout a wrapper'),
        constraints=(
            BlastRadiusConstraint(no_edits_outside=("alias_resolution.py",)),
        ),
        done_criteria=(
            AssertionCriterion(test_name="test_alias_resolution", must_pass=True),
        ),
    )

    msg = _planner_user_message(spec)
    catalog_line = next(
        line for line in msg.splitlines() if line.startswith('{"intent":')
    )

    assert json.loads(catalog_line) == dict(_root_requirement_sources(spec))
    assert "source-id to exact-citable-text catalog" in msg
    assert "Copy only an exact contiguous excerpt from a JSON string value" in msg
    assert "Never copy a source id, JSON syntax, Markdown label" in msg
    assert "- `blast_radius`: BlastRadiusConstraint" not in msg


def test_requirement_source_catalog_has_bounded_linear_rendering():
    intent = "x" * 10_000

    msg = _planner_user_message(_make_spec(intent))

    assert msg.count(intent) == 1
    assert len(msg) < len(intent) + 2_000


def test_planner_system_prompt_requires_root_semantic_fidelity():
    prompt = " ".join(_PLANNER_SYSTEM_PROMPT.split())

    assert "Every observable behavior claimed anywhere in the plan" in prompt
    assert "MUST be entailed" in prompt
    for preserved_dimension in (
        "ordering and precedence",
        "quantifiers",
        "modality",
        "scope and conditions",
        "replacement-versus-combination",
    ):
        assert preserved_dimension in prompt
    assert "keep that ambiguity explicit in the directive" in prompt
    assert "Do not silently choose one interpretation" in prompt
    assert "proposed test or documentation expectations" in prompt
    assert '"requirement_refs"' in prompt
    assert prompt.count("## Required output contract") == 1
    assert "serial within one Tier checkout" in prompt
    assert "execute in parallel" not in prompt
    assert "immutable source linkage" in prompt


def test_planner_user_message_includes_critic_feedback_on_revision():
    from assay import Finding
    f = Finding(
        id="missing_tests",
        severity="High",
        category="completeness",
        evidence=(),
        suggested_action="add tests for slice X",
        source="llm",
    )
    msg = _planner_user_message(_make_spec(), prior_critic_findings=(f,))
    assert "missing_tests" in msg
    assert "add tests for slice X" in msg
    assert "Revise" in msg


def test_planner_user_message_includes_previous_canonical_dag_and_bounds():
    dag = _parse_tier_dag(_DAG_OK)
    assert dag is not None

    msg = _planner_user_message(
        _make_spec(),
        previous_dag=dag,
        slice_cap=8,
        tier_cap=6,
        compaction_required=True,
        planner_guidance="Use independently verifiable increments.",
    )

    assert "Previous canonical TierDAG" in msg
    assert '"files_in_scope": [' in msg
    assert '"src/thing.py"' in msg
    assert "at most 8 total slices" in msg
    assert "at most 6 total tiers" in msg
    assert "single bounded compaction repair" in msg
    assert "independently verifiable increments" in msg


def test_active_planner_feedback_excludes_terminal_and_collapses_lineage():
    def finding(
        fid: str,
        *,
        disposition: str = "confirmed",
        targets: tuple[str, ...] = (),
        location: str = "t0:s0",
    ) -> Finding:
        return Finding(
            id=fid,
            severity="High",
            category="clarity",
            criterion_id="plan.clarity",
            evidence=(
                Evidence(
                    source_id="artifact",
                    kind="dag_excerpt",
                    location=location,
                    excerpt="same grounded defect",
                ),
            ),
            suggested_action="split the independently verifiable increments",
            source="llm",
            disposition=disposition,
            targets=targets,
        )

    renamed = finding("renamed-defect")
    addressed = finding(
        "addressed-history", disposition="addressed", location="t1:s1"
    )
    suppressed = dataclasses.replace(
        finding("suppressed", location="t2:s2"), suppressed=True
    )
    critic, judge = _active_planner_feedback(
        (finding("original-defect"), renamed, addressed, suppressed), ()
    )

    assert critic == (renamed,)
    assert judge == ()


def test_judge_target_supersedes_critic_feedback_lineage():
    critic_finding = Finding(
        id="too-broad",
        severity="High",
        category="clarity",
        evidence=(),
        suggested_action="split it",
        source="llm",
    )
    judge_closure = Finding(
        id="closure",
        severity="High",
        category="clarity",
        evidence=(),
        suggested_action=None,
        source="llm",
        disposition="addressed",
        targets=(
            "prior:critic:0:sha256-"
            + "a" * 64
            + ":too-broad",
        ),
    )

    assert _active_planner_feedback(
        (critic_finding,), (judge_closure,)
    ) == ((), ())


def test_semantic_lineage_ignores_mutable_spans_but_keeps_distinct_actions():
    original = Finding(
        id="old-name",
        severity="High",
        category="clarity",
        criterion_id="plan.clarity",
        evidence=(Evidence(
            source_id="artifact",
            kind="dag_excerpt",
            location="chars:10-20",
            excerpt="old candidate slice",
        ),),
        suggested_action="split the independently verifiable increments",
        source="llm",
    )
    revised_span = dataclasses.replace(
        original,
        id="new-name",
        evidence=(Evidence(
            source_id="artifact",
            kind="dag_excerpt",
            location="chars:80-104",
            excerpt="rewritten candidate slice",
        ),),
    )
    separate_defect = dataclasses.replace(
        revised_span,
        suggested_action="add the missing dependency edge",
    )

    assert _finding_semantic_key(original) == _finding_semantic_key(revised_span)
    assert _finding_semantic_key(original) != _finding_semantic_key(separate_defect)


def test_cross_role_bare_id_reuse_does_not_close_critic_lineage():
    critic_finding = Finding(
        id="generic-defect",
        severity="High",
        category="clarity",
        evidence=(Evidence(
            source_id="artifact",
            kind="dag_excerpt",
            location="t0:s0",
            excerpt="critic defect",
        ),),
        suggested_action="split it",
        source="llm",
    )
    unrelated_judge_history = Finding(
        id="generic-defect",
        severity="High",
        category="correctness",
        evidence=(Evidence(
            source_id="artifact",
            kind="dag_excerpt",
            location="t1:s1",
            excerpt="different judge observation",
        ),),
        suggested_action=None,
        source="llm",
        disposition="addressed",
    )

    assert _active_planner_feedback(
        (critic_finding,), (unrelated_judge_history,)
    ) == ((critic_finding,), ())

    active_same_shape = dataclasses.replace(
        critic_finding,
        id="judge-observation",
    )
    assert _active_planner_feedback(
        (critic_finding,), (active_same_shape,)
    ) == ((critic_finding,), (active_same_shape,))


def test_malformed_or_noncritic_target_cannot_close_critic_lineage():
    critic_finding = Finding(
        id="too-broad",
        severity="High",
        category="clarity",
        evidence=(),
        suggested_action="split it",
        source="llm",
    )
    for target in (
        "prior:critic:0:not-a-digest:too-broad",
        "prior:judge:0:sha256-" + "a" * 64 + ":too-broad",
    ):
        judge_closure = Finding(
            id="closure",
            severity="High",
            category="clarity",
            evidence=(),
            suggested_action=None,
            source="llm",
            disposition="addressed",
            targets=(target,),
        )

        assert _active_planner_feedback(
            (critic_finding,), (judge_closure,)
        ) == ((critic_finding,), ())


def test_active_targeted_descendant_owns_one_persistence_lineage():
    critic_finding = Finding(
        id="too-broad",
        severity="High",
        category="clarity",
        evidence=(),
        suggested_action="split it",
        source="llm",
    )
    judge_descendant = Finding(
        id="still-broad",
        severity="High",
        category="clarity",
        evidence=(),
        suggested_action="separate the increments",
        source="llm",
        disposition="confirmed",
        targets=(
            "prior:critic:0:sha256-" + "a" * 64 + ":too-broad",
        ),
    )

    frontier = _active_finding_frontier(
        (critic_finding,), (judge_descendant,)
    )

    assert frontier == ((
        "judge",
        judge_descendant,
        _finding_semantic_key(critic_finding),
    ),)
    counts: dict[object, int] = {}
    _update_persistence(
        counts,
        (judge_descendant,),
        semantic_keys=(frontier[0][2],),
    )
    assert counts == {_finding_semantic_key(critic_finding): 1}


# ----------------------------------------------------------------------
# _persistence_veto
# ----------------------------------------------------------------------


def test_persistence_veto_returns_first_threshold_hit():
    counts = {"a": 1, "b": 2, "c": 3}
    veto = _persistence_veto(counts, threshold=2)
    assert veto is not None
    assert veto[1] >= 2


def test_persistence_veto_returns_none_when_below():
    assert _persistence_veto({"a": 1}, threshold=2) is None


def test_persistence_veto_returns_none_on_zero_threshold():
    assert _persistence_veto({"a": 5}, threshold=0) is None


def test_persistence_counts_active_ids_once_and_resets_inactive_state():
    active = Finding(
        id="f1",
        severity="Critical",
        category="correctness",
        evidence=(),
        suggested_action=None,
        source="llm",
        disposition="confirmed",
    )
    duplicate_from_other_role = Finding(
        id="f1",
        severity="High",
        category="correctness",
        evidence=(),
        suggested_action=None,
        source="llm",
        disposition="suspected",
    )
    counts: dict[object, int] = {}

    _update_persistence(counts, (active, duplicate_from_other_role))
    assert counts == {_finding_semantic_key(active): 1}

    addressed = Finding(
        id="f1",
        severity="Critical",
        category="correctness",
        evidence=(),
        suggested_action=None,
        source="llm",
        disposition="addressed",
    )
    _update_persistence(counts, (addressed,))
    assert counts == {}

    suppressed = Finding(
        id="f1",
        severity="Critical",
        category="correctness",
        evidence=(),
        suggested_action=None,
        source="llm",
        disposition="confirmed",
        suppressed=True,
    )
    _update_persistence(counts, (suppressed,))
    assert counts == {}


def test_weighted_severity_ignores_resolved_and_suppressed_findings():
    weights = (("Critical", 10.0),)
    active = Finding(
        id="active",
        severity="Critical",
        category="correctness",
        evidence=(),
        suggested_action=None,
        source="llm",
    )
    addressed = Finding(
        id="addressed",
        severity="Critical",
        category="correctness",
        evidence=(),
        suggested_action=None,
        source="llm",
        disposition="addressed",
    )
    dismissed = Finding(
        id="dismissed",
        severity="Critical",
        category="correctness",
        evidence=(),
        suggested_action=None,
        source="llm",
        disposition="dismissed",
    )
    suppressed = Finding(
        id="suppressed",
        severity="Critical",
        category="correctness",
        evidence=(),
        suggested_action=None,
        source="llm",
        suppressed=True,
    )

    assert _compute_weighted_severity(
        (addressed, dismissed, suppressed), weights
    ) == 0.0
    assert _compute_weighted_severity(
        (active, addressed, dismissed, suppressed), weights
    ) == 10.0


# ----------------------------------------------------------------------
# plan() — end-to-end happy path
# ----------------------------------------------------------------------


def test_plan_first_round_passes(tmp_path: Path):
    """Critic passes immediately; no revision needed; spec carries TierDAG."""
    corpus = Corpus(tmp_path)
    spec = _make_spec()
    outcome, *_ = _plan_with_scripts(
        spec, corpus,
        planner=[json.dumps(_DAG_OK)],
        critic=[_VERDICT_PASS],
        policy=PlanPolicy(
            max_critique_rounds=1,
            judge_required=False,
            breaker_required=False,
            persistence_veto_threshold=2,
        ),
    )
    new_spec = outcome.spec
    assert outcome.decision == "accepted"
    assert new_spec.tier_dag is not None
    assert len(new_spec.tier_dag.tiers) == 1
    assert new_spec.version > spec.version
    assert len(new_spec.verdict_refs) == 1  # critic only


def test_plan_aggregates_ordered_pricing_evidence_across_semantic_rounds(
    tmp_path: Path,
):
    """Logical retries and role calls remain ordered in the outcome ledger."""

    planner_retry_0 = UsagePricingSegment(11, 3, 2, 1, 0.11)
    planner_retry_1 = UsagePricingSegment(13, 5, 0, 4, 0.12)
    critic_round_0 = UsagePricingSegment(17, 7, 3, 2, 0.21)
    judge_round_0 = UsagePricingSegment(19, 11, 4, 1, 0.31)
    planner_round_1 = UsagePricingSegment(23, 13, 1, 5, 0.41)
    critic_round_1 = UsagePricingSegment(29, 17, 2, 6, 0.51)
    judge_round_1 = UsagePricingSegment(31, 19, 7, 3, 0.61)

    outcome, *_ = _plan_with_scripts(
        _make_spec(),
        Corpus(tmp_path),
        planner=[
            _priced_entry(
                json.dumps(_DAG_OK),
                planner_retry_0,
                planner_retry_1,
            ),
            _priced_entry(json.dumps(_DAG_OK), planner_round_1),
        ],
        critic=[
            _priced_entry(_VERDICT_FAIL, critic_round_0),
            _priced_entry(_VERDICT_PASS, critic_round_1),
        ],
        judge=[
            _priced_entry(_VERDICT_PASS, judge_round_0),
            _priced_entry(_VERDICT_PASS, judge_round_1),
        ],
        policy=PlanPolicy(
            max_critique_rounds=1,
            judge_required=True,
            breaker_required=False,
            persistence_veto_threshold=10,
        ),
    )

    expected_segments = (
        planner_retry_0,
        planner_retry_1,
        critic_round_0,
        judge_round_0,
        planner_round_1,
        critic_round_1,
        judge_round_1,
    )
    expected_evidence = UsagePricingEvidence(
        segments=expected_segments,
        complete=True,
    )
    assert outcome.accepted
    assert outcome.rounds_used == 2
    assert outcome.usage == expected_evidence.usage
    assert outcome.cost_usd == expected_evidence.usage.cost_usd
    assert outcome.execution_completeness == _COMPLETE_ACCOUNTING
    assert outcome.pricing_evidence == expected_evidence
    assert outcome.pricing_evidence.reconciles(outcome.usage)


def test_plan_does_not_complete_pricing_evidence_when_one_call_omits_it(
    tmp_path: Path,
):
    planner_segment = UsagePricingSegment(11, 3, 2, 1, 0.11)
    critic_usage = Usage(input_tokens=17, output_tokens=7, cost_usd=0.21)

    outcome, *_ = _plan_with_scripts(
        _make_spec(),
        Corpus(tmp_path),
        planner=[_priced_entry(json.dumps(_DAG_OK), planner_segment)],
        critic=[
            {
                "final": _VERDICT_PASS,
                "usage": critic_usage,
                "completeness": _COMPLETE_ACCOUNTING,
            }
        ],
        policy=PlanPolicy(
            max_critique_rounds=0,
            judge_required=False,
            breaker_required=False,
            persistence_veto_threshold=10,
        ),
    )

    assert outcome.accepted
    assert outcome.usage == Usage(
        input_tokens=28,
        output_tokens=10,
        cost_usd=0.32,
        cache_creation_tokens=2,
        cache_read_tokens=1,
    )
    assert outcome.execution_completeness == _COMPLETE_ACCOUNTING
    assert outcome.pricing_evidence == UsagePricingEvidence(
        segments=(planner_segment,),
        complete=False,
    )
    assert not outcome.pricing_evidence.reconciles(outcome.usage)


def test_plan_uses_verdict_cache_totals_when_incomplete_segments_repeat(
    tmp_path: Path,
):
    """Cumulative reviewer segments must not replace exact review totals."""

    planner_segment = UsagePricingSegment(11, 3, 2, 1, 0.11)
    cumulative_snapshot = UsagePricingSegment(17, 1, 15, 0, 0.10)
    repeated_evidence = UsagePricingEvidence(
        segments=(cumulative_snapshot, cumulative_snapshot),
        complete=False,
    )
    critic_usage = Usage(
        input_tokens=17,
        output_tokens=7,
        cost_usd=0.21,
        cache_creation_tokens=15,
    )

    outcome, *_ = _plan_with_scripts(
        _make_spec(),
        Corpus(tmp_path),
        planner=[_priced_entry(json.dumps(_DAG_OK), planner_segment)],
        critic=[{
            "final": _VERDICT_PASS,
            "usage": critic_usage,
            "completeness": _COMPLETE_ACCOUNTING,
            "pricing_evidence": repeated_evidence,
        }],
        policy=PlanPolicy(
            max_critique_rounds=0,
            judge_required=False,
            breaker_required=False,
            persistence_veto_threshold=10,
        ),
    )

    assert outcome.accepted
    assert outcome.usage == Usage(
        input_tokens=28,
        output_tokens=10,
        cost_usd=0.32,
        cache_creation_tokens=17,
        cache_read_tokens=1,
    )
    assert outcome.execution_completeness == _COMPLETE_ACCOUNTING
    assert outcome.pricing_evidence == UsagePricingEvidence(
        segments=(
            planner_segment,
            cumulative_snapshot,
            cumulative_snapshot,
        ),
        complete=False,
    )
    assert outcome.pricing_evidence.usage.cache_creation_tokens > (
        outcome.usage.input_tokens
    )


def test_plan_recovers_legacy_cache_totals_only_from_complete_evidence(
    tmp_path: Path,
):
    planner_segment = UsagePricingSegment(11, 3, 2, 1, 0.11)
    legacy_segment = UsagePricingSegment(17, 7, 15, 0, 0.21)
    legacy_evidence = UsagePricingEvidence(
        segments=(legacy_segment,),
        complete=True,
    )

    def legacy_review(artifact, rubric, *, corpus, kind, **kwargs):
        del kwargs
        return Verdict(
            rubric=rubric.name,
            decision="pass",
            findings=(),
            artifact_ref=corpus.put_artifact(
                artifact,
                kind="reviewed_artifacts",
            ),
            artifact_commit=None,
            reasoning="legacy complete verdict",
            coverage=ReviewCoverage(
                complete=True,
                sources_reviewed=("artifact",),
                omissions=(),
            ),
            backend_name="legacy",
            transcript_ref=None,
            cost_usd=0.21,
            execution=None,
            input_tokens=17,
            output_tokens=7,
            kind=kind,
            execution_completeness=_COMPLETE_ACCOUNTING,
            pricing_evidence=legacy_evidence,
        )

    outcome = plan(
        _make_spec(),
        planner_backend=ScriptedBackend([
            _priced_entry(json.dumps(_DAG_OK), planner_segment),
        ]),
        critic_backend=ScriptedBackend([]),
        judge_backend=None,
        corpus=Corpus(tmp_path),
        critic_rubric=_rubric("critic"),
        policy=PlanPolicy(
            max_critique_rounds=0,
            judge_required=False,
            breaker_required=False,
            persistence_veto_threshold=10,
        ),
        review_fn=legacy_review,
    )

    assert outcome.accepted
    assert outcome.usage == Usage(
        input_tokens=28,
        output_tokens=10,
        cost_usd=0.32,
        cache_creation_tokens=17,
        cache_read_tokens=1,
    )
    assert outcome.execution_completeness == _COMPLETE_ACCOUNTING
    assert outcome.pricing_evidence == UsagePricingEvidence(
        segments=(planner_segment, legacy_segment),
        complete=True,
    )


def test_plan_marks_legacy_cache_totals_unknown_for_incomplete_evidence(
    tmp_path: Path,
):
    planner_segment = UsagePricingSegment(11, 3, 2, 1, 0.11)
    repeated_snapshot = UsagePricingSegment(17, 1, 15, 0, 0.10)
    incomplete_evidence = UsagePricingEvidence(
        segments=(repeated_snapshot, repeated_snapshot),
        complete=False,
    )

    def legacy_review(artifact, rubric, *, corpus, kind, **kwargs):
        del kwargs
        return Verdict(
            rubric=rubric.name,
            decision="pass",
            findings=(),
            artifact_ref=corpus.put_artifact(
                artifact,
                kind="reviewed_artifacts",
            ),
            artifact_commit=None,
            reasoning="legacy incomplete verdict",
            coverage=ReviewCoverage(
                complete=True,
                sources_reviewed=("artifact",),
                omissions=(),
            ),
            backend_name="legacy",
            transcript_ref=None,
            cost_usd=0.21,
            execution=None,
            input_tokens=17,
            output_tokens=7,
            kind=kind,
            execution_completeness=_COMPLETE_ACCOUNTING,
            pricing_evidence=incomplete_evidence,
        )

    outcome = plan(
        _make_spec(),
        planner_backend=ScriptedBackend([
            _priced_entry(json.dumps(_DAG_OK), planner_segment),
        ]),
        critic_backend=ScriptedBackend([]),
        judge_backend=None,
        corpus=Corpus(tmp_path),
        critic_rubric=_rubric("critic"),
        policy=PlanPolicy(
            max_critique_rounds=0,
            judge_required=False,
            breaker_required=False,
            persistence_veto_threshold=10,
        ),
        review_fn=legacy_review,
    )

    assert outcome.accepted
    assert outcome.usage == Usage(
        input_tokens=28,
        output_tokens=10,
        cost_usd=0.32,
        cache_creation_tokens=2,
        cache_read_tokens=1,
    )
    assert outcome.execution_completeness == dataclasses.replace(
        _COMPLETE_ACCOUNTING,
        token_usage_complete=False,
    )
    assert outcome.accounting_debt == ("token_usage_complete",)
    assert outcome.pricing_evidence is not None
    assert outcome.pricing_evidence.complete is False
    assert outcome.pricing_evidence.usage.cache_creation_tokens > (
        outcome.usage.input_tokens
    )


def test_plan_consensus_precedes_advisory_persistence_veto(tmp_path: Path):
    """A pass-allowed advisory cannot become a threshold-one hard veto."""

    advisory = Finding(
        id="intent_coverage.advisory_ambiguity",
        severity="Medium",
        category="ungrounded_intent",
        evidence=(Evidence(
            source_id="artifact",
            kind="directive_field",
            location="tiers[0].slices[0].directive.intent",
            excerpt="preserve behavior outside the required domain",
        ),),
        suggested_action="keep the ambiguity explicit",
        source="llm",
        criterion_id="intent_coverage",
        confidence=0.55,
        disposition="suspected",
    )
    calls, review_fn = _scripted_typed_review([
        ("pass", (advisory,)),
        ("pass", ()),
    ])
    planner_backend = ScriptedBackend([json.dumps(_DAG_OK)])
    corpus = Corpus(tmp_path)
    outcome = plan(
        _make_spec(),
        planner_backend=planner_backend,
        critic_backend=ScriptedBackend([]),
        judge_backend=ScriptedBackend([]),
        corpus=corpus,
        critic_rubric=_rubric("critic", severity_floor="High"),
        judge_rubric=_rubric("judge", severity_floor="High"),
        policy=PlanPolicy(
            max_critique_rounds=0,
            judge_required=True,
            breaker_required=False,
            persistence_veto_threshold=1,
        ),
        review_fn=review_fn,
    )

    assert outcome.accepted
    assert outcome.status == "accepted"
    assert outcome.final_critic_decision == "pass"
    assert outcome.final_judge_decision == "pass"
    assert outcome.rounds_used == 1
    assert outcome.cost_usd == pytest.approx(0.03)
    assert outcome.spec.tier_dag is not None
    assert outcome.candidate_ref is not None
    assert len(outcome.spec.verdict_refs) == 2
    assert len(outcome.spec.lifecycle_event_refs) == 1
    event = corpus.get_record(
        outcome.spec.lifecycle_event_refs[0],
        as_type=LifecycleEvent,
    )
    assert isinstance(event, LifecycleEvent)
    assert event.kind == "planned"
    assert "critic + judge both passed" in event.reason
    assert len(planner_backend.invocations) == 1
    assert calls == ["critic", "judge"]


def test_plan_consensus_still_runs_weighted_judge_backstop(tmp_path: Path):
    blocker = Finding(
        id="judge.weighted_blocker",
        severity="Medium",
        category="correctness",
        evidence=(Evidence(
            source_id="artifact",
            kind="directive_field",
            location="tiers[0].slices[0].directive.intent",
            excerpt="blocking contradiction",
        ),),
        suggested_action="remove the contradiction",
        source="llm",
        criterion_id="contradiction",
        confidence=1.0,
        disposition="confirmed",
    )
    calls, review_fn = _scripted_typed_review([
        ("pass", ()),
        ("pass", (blocker,)),
    ])
    corpus = Corpus(tmp_path)
    outcome = plan(
        _make_spec(),
        planner_backend=ScriptedBackend([json.dumps(_DAG_OK)]),
        critic_backend=ScriptedBackend([]),
        judge_backend=ScriptedBackend([]),
        corpus=corpus,
        critic_rubric=_rubric("critic", severity_floor="High"),
        judge_rubric=_rubric("judge", severity_floor="High"),
        policy=PlanPolicy(
            max_critique_rounds=0,
            judge_required=True,
            breaker_required=False,
            persistence_veto_threshold=1,
            judge_veto_weighted_threshold=1.0,
        ),
        review_fn=review_fn,
    )

    assert outcome.decision == "rejected"
    assert outcome.status == "weighted_severity_veto"
    assert outcome.rounds_used == 1
    assert outcome.cost_usd == pytest.approx(0.03)
    assert outcome.spec.tier_dag is None
    assert outcome.candidate_dag is not None
    assert outcome.candidate_ref is not None
    assert len(outcome.spec.verdict_refs) == 2
    assert len(outcome.spec.lifecycle_event_refs) == 1
    event = corpus.get_record(
        outcome.spec.lifecycle_event_refs[0],
        as_type=LifecycleEvent,
    )
    assert isinstance(event, LifecycleEvent)
    assert event.kind == "plan_rejected"
    assert "weighted-severity Judge veto" in event.reason
    assert calls == ["critic", "judge"]


def test_planner_invocation_has_strict_tier_dag_response_schema(tmp_path: Path):
    outcome, planner_backend, *_ = _plan_with_scripts(
        _make_spec(),
        Corpus(tmp_path),
        planner=[json.dumps(_DAG_OK)],
        critic=[_VERDICT_PASS],
        policy=PlanPolicy(
            max_critique_rounds=0,
            judge_required=False,
            breaker_required=False,
            persistence_veto_threshold=2,
        ),
    )

    assert outcome.accepted
    schema = planner_backend.invocations[0].response_schema
    assert schema == _tier_dag_response_schema()
    assert schema is not None
    assert schema["additionalProperties"] is False
    assert schema["required"] == ["tiers", "build_settings"]
    tier_schema = schema["properties"]["tiers"]["items"]
    assert tier_schema["additionalProperties"] is False
    assert tier_schema["required"] == ["tier_id", "depends_on", "slices"]
    directive_schema = tier_schema["properties"]["slices"]["items"]["properties"][
        "directive"
    ]
    assert directive_schema["additionalProperties"] is False
    assert "requirement_refs" in directive_schema["required"]
    assert directive_schema["properties"]["requirement_refs"] == {
        "type": "array",
        "items": {"type": "string", "minLength": 1},
    }
    assert directive_schema["properties"]["verify_mode"]["enum"] == [
        "skip",
        "build_only",
        "tests",
        "bench",
    ]
    assert directive_schema["properties"]["blast_radius"] == {
        "type": "object",
        "properties": {
            "max_files": {"type": "integer", "minimum": 0},
            "languages": {
                "type": "array",
                "items": {"type": "string", "minLength": 1},
                "uniqueItems": True,
            },
        },
        "required": ["max_files", "languages"],
        "additionalProperties": False,
    }


def test_requirement_refs_parse_serialize_round_trip():
    dag = _parse_tier_dag(_DAG_OK)
    assert dag is not None
    assert dag.tiers[0].slices[0].directive.requirement_refs == (
        "do the thing",
    )

    serialized = json.loads(_serialize_tier_dag(dag))
    directive = serialized["tiers"][0]["slices"][0]["directive"]
    assert directive["requirement_refs"] == ["do the thing"]
    reparsed = _parse_tier_dag(serialized)
    assert reparsed == dag


def test_plan_retries_missing_and_non_root_requirement_refs_before_review(
    tmp_path: Path,
):
    missing_ref = json.loads(json.dumps(_DAG_OK))
    del missing_ref["tiers"][0]["slices"][0]["directive"][
        "requirement_refs"
    ]
    non_root_ref = json.loads(json.dumps(_DAG_OK))
    non_root_ref["tiers"][0]["slices"][0]["directive"][
        "requirement_refs"
    ] = ["generated implementation claim"]

    outcome, planner_backend, critic_backend, _ = _plan_with_scripts(
        _make_spec(),
        Corpus(tmp_path),
        planner=[
            json.dumps(missing_ref),
            json.dumps(non_root_ref),
            json.dumps(_DAG_OK),
        ],
        critic=[_VERDICT_PASS],
        policy=PlanPolicy(
            max_critique_rounds=2,
            judge_required=False,
            breaker_required=False,
            persistence_veto_threshold=10,
        ),
    )

    assert outcome.accepted
    assert len(planner_backend.invocations) == 3
    assert len(critic_backend.invocations) == 1
    assert "missing_requirement_ref_round_0_0_0" in (
        planner_backend.invocations[1].user
    )
    assert "non_root_requirement_ref_round_1_0_0_0" in (
        planner_backend.invocations[2].user
    )
    assert "generated implementation claim" in (
        planner_backend.invocations[2].user
    )


def _spec_with_blast_radius_requirement() -> Spec:
    return dataclasses.replace(
        _make_spec(),
        constraints=(
            BlastRadiusConstraint(no_edits_outside=("alias_resolution.py",)),
        ),
    )


@pytest.mark.parametrize("list_prefix", ["", "- "])
def test_plan_repairs_exact_legacy_requirement_display_wrappers(
    tmp_path: Path,
    list_prefix: str,
):
    spec = _spec_with_blast_radius_requirement()
    canonical = str(spec.constraints[0])
    wrapped = f"{list_prefix}`blast_radius`: {canonical}"
    invalid = json.loads(json.dumps(_DAG_OK))
    invalid["tiers"][0]["slices"][0]["directive"][
        "requirement_refs"
    ] = [wrapped]
    repaired = json.loads(json.dumps(invalid))
    repaired["tiers"][0]["slices"][0]["directive"][
        "requirement_refs"
    ] = [canonical]

    outcome, planner_backend, critic_backend, _ = _plan_with_scripts(
        spec,
        Corpus(tmp_path),
        planner=[json.dumps(invalid), json.dumps(repaired)],
        critic=[_VERDICT_PASS],
        policy=PlanPolicy(
            max_critique_rounds=0,
            judge_required=False,
            breaker_required=False,
            persistence_veto_threshold=2,
        ),
        candidate_validator=lambda _candidate: (),
        max_candidate_validation_repairs=1,
    )

    assert outcome.accepted
    assert outcome.candidate_validation_repairs_used == 1
    assert len(planner_backend.invocations) == 2
    assert len(critic_backend.invocations) == 1
    feedback = planner_backend.invocations[1].user
    replacement = json.dumps(
        {
            "source_id": "constraints[0]",
            "exact_citable_text": canonical,
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )
    handoff = json.loads(next(
        line
        for line in feedback.splitlines()
        if line.startswith('{"id": "non_root_requirement_ref_')
    ))
    assert replacement in handoff["evidence"][0]["excerpt"]
    assert replacement in handoff["suggested_action"]
    assert "non-citable prompt display wrapper" in handoff["evidence"][0][
        "excerpt"
    ]
    assert "with only the exact_citable_text" in handoff["suggested_action"]


def test_requirement_ref_feedback_stays_generic_for_nonmatching_text():
    spec = _spec_with_blast_radius_requirement()
    canonical = str(spec.constraints[0])
    invalid = json.loads(json.dumps(_DAG_OK))
    invalid["tiers"][0]["slices"][0]["directive"][
        "requirement_refs"
    ] = [f"blast_radius: {canonical}"]
    dag = _parse_tier_dag(invalid)
    assert dag is not None

    findings = _requirement_ref_source_findings(
        dag,
        root_spec=spec,
        round_index=0,
    )

    assert len(findings) == 1
    assert "canonical_replacement" not in findings[0].evidence[0].excerpt
    assert findings[0].suggested_action == (
        "replace this value with one exact contiguous excerpt from the root "
        "intent, constraints, or done criteria; do not cite generated plan "
        "text, repository text, or review feedback"
    )


def test_requirement_ref_feedback_stays_generic_for_ambiguous_wrapper():
    constraint = BlastRadiusConstraint(
        no_edits_outside=("alias_resolution.py",),
    )
    spec = dataclasses.replace(
        _make_spec(),
        constraints=(constraint, constraint),
    )
    invalid = json.loads(json.dumps(_DAG_OK))
    invalid["tiers"][0]["slices"][0]["directive"][
        "requirement_refs"
    ] = [f"`blast_radius`: {constraint}"]
    dag = _parse_tier_dag(invalid)
    assert dag is not None

    findings = _requirement_ref_source_findings(
        dag,
        root_spec=spec,
        round_index=0,
    )

    assert len(findings) == 1
    assert "canonical_replacement" not in findings[0].evidence[0].excerpt
    assert "exact_citable_text" not in (findings[0].suggested_action or "")


def test_requirement_ref_validator_keeps_canonical_refs_unchanged():
    spec = _spec_with_blast_radius_requirement()
    canonical = str(spec.constraints[0])
    valid = json.loads(json.dumps(_DAG_OK))
    valid["tiers"][0]["slices"][0]["directive"][
        "requirement_refs"
    ] = [canonical, "alias_resolution.py"]
    dag = _parse_tier_dag(valid)
    assert dag is not None

    assert _requirement_ref_source_findings(
        dag,
        root_spec=spec,
        round_index=0,
    ) == ()


_KIMI_QUOTE_FIXTURE = json.loads(
    (Path(__file__).parent / "fixtures" / "plan_kimi_missing_backticks.json")
    .read_text(encoding="utf-8")
)


@pytest.mark.parametrize(
    "case", _KIMI_QUOTE_FIXTURE["cases"], ids=lambda case: case["id"],
)
def test_captured_kimi_backtick_refs_offer_exact_hints_without_acceptance(case):
    spec = _make_spec(_KIMI_QUOTE_FIXTURE["root_intent"])
    payload = copy.deepcopy(_DAG_OK)
    payload["tiers"][0]["slices"][0]["directive"]["requirement_refs"] = [
        case["invalid_requirement_ref"],
    ]
    dag = _parse_tier_dag(payload)
    assert dag is not None
    findings = _requirement_ref_source_findings(dag, root_spec=spec, round_index=0)

    assert len(findings) == 1
    assert findings[0].severity == "High"
    assert dag.tiers[0].slices[0].directive.requirement_refs == (
        case["invalid_requirement_ref"],
    )
    hint = json.loads(findings[0].evidence[0].excerpt.split("canonical_replacement=", 1)[1])
    assert hint["source_id"] == "intent"
    assert hint["exact_citable_text"] == case["exact_citable_text"]
    span = hint["normalized_source_span"]
    source = dict(_root_requirement_sources(spec))[hint["source_id"]]
    assert source[span["start"]:span["end"]] == hint["exact_citable_text"]
    assert json.dumps(hint, ensure_ascii=False, separators=(",", ":")) in findings[0].suggested_action

    payload["tiers"][0]["slices"][0]["directive"]["requirement_refs"] = [
        hint["exact_citable_text"],
    ]
    corrected = _parse_tier_dag(payload)
    assert corrected is not None
    assert _requirement_ref_source_findings(corrected, root_spec=spec, round_index=1) == ()


def test_captured_kimi_quotes_repair_once_before_critic_and_judge(tmp_path):
    spec = _make_spec(_KIMI_QUOTE_FIXTURE["root_intent"])
    invalid = copy.deepcopy(_DAG_OK)
    invalid["tiers"][0]["slices"][0]["directive"]["requirement_refs"] = [
        case["invalid_requirement_ref"] for case in _KIMI_QUOTE_FIXTURE["cases"]
    ]
    repaired = copy.deepcopy(invalid)
    repaired["tiers"][0]["slices"][0]["directive"]["requirement_refs"] = [
        case["exact_citable_text"] for case in _KIMI_QUOTE_FIXTURE["cases"]
    ]
    outcome, planner, critic, judge = _plan_with_scripts(
        spec, Corpus(tmp_path),
        planner=[json.dumps(invalid), json.dumps(repaired)],
        critic=[_VERDICT_PASS], judge=[_VERDICT_PASS],
        policy=PlanPolicy(
            max_critique_rounds=0, judge_required=True,
            breaker_required=False, persistence_veto_threshold=2,
        ),
        candidate_validator=lambda _candidate: (),
        max_candidate_validation_repairs=1,
    )
    assert outcome.accepted
    assert outcome.candidate_validation_repairs_used == 1
    assert len(planner.invocations) == 2
    assert len(critic.invocations) == len(judge.invocations) == 1
    hints = [
        json.loads(line)
        for line in planner.invocations[1].user.splitlines()
        if line.startswith('{"id": "non_root_requirement_ref_')
    ]
    assert len(hints) == 4
    for hint, case in zip(hints, _KIMI_QUOTE_FIXTURE["cases"]):
        replacement = json.loads(hint["evidence"][0]["excerpt"].split("canonical_replacement=", 1)[1])
        assert replacement["exact_citable_text"] == case["exact_citable_text"]
    assert outcome.candidate_dag == _parse_tier_dag(repaired)
    assert outcome.spec.intent == spec.intent
    assert outcome.spec.constraints == spec.constraints
    assert outcome.spec.done_criteria == spec.done_criteria


# Markup-only reference repair: a reference copied word for word whose only
# loss is whole backtick pairs and whole double-quote pairs inside code spans.
_MARKUP_RECORDS = 'The store keeps a `"records"` key at the top level.'
_MARKUP_OPEN = "`pkg.store.open_store(path)` returns a handle to the store file."
_MARKUP_BROKEN = (
    'A broken store prints `"store is damaged"` to stderr and starts over.'
)
_MARKUP_COUNTS = (
    'The `pkg.store.Store` class reports `"hits"` and `"misses"` counts.'
)
_MARKUP_PROSE = 'The writer keeps a "plain" note in prose.'
_MARKUP_INTENT = " ".join((
    _MARKUP_RECORDS,
    _MARKUP_OPEN,
    _MARKUP_BROKEN,
    _MARKUP_COUNTS,
    _MARKUP_PROSE,
    "Each row has the `id` field.",
    "Every index sorts by the `id` field too.",
    "Patterns like `a\\d+` are skipped.",
))


@pytest.mark.parametrize(
    ("requirement_ref", "expected_span"),
    [
        pytest.param(
            "pkg.store.open_store(path) returns a handle to the store file.",
            _MARKUP_OPEN, id="dropped_backtick_pair",
        ),
        pytest.param(
            "The store keeps a `records` key at the top level.",
            _MARKUP_RECORDS, id="dropped_quote_pair_in_code_span",
        ),
        pytest.param(
            "The store keeps a records key at the top level.",
            _MARKUP_RECORDS, id="dropped_backticks_and_quotes",
        ),
        pytest.param(
            'The store keeps a "records" key at the top level.',
            _MARKUP_RECORDS, id="dropped_backticks_kept_quotes",
        ),
        pytest.param(
            "The pkg.store.Store class reports hits and misses counts.",
            _MARKUP_COUNTS, id="several_code_spans",
        ),
        pytest.param(
            "prints store is damaged to stderr",
            'prints `"store is damaged"` to stderr', id="inner_excerpt",
        ),
        pytest.param(
            "A broken store prints store is damaged",
            'A broken store prints `"store is damaged"`', id="ends_in_code_span",
        ),
        pytest.param(
            "pkg.store.open_store(path) returns a handle",
            "`pkg.store.open_store(path)` returns a handle",
            id="starts_in_code_span",
        ),
    ],
)
def test_markup_only_repair_maps_to_one_verbatim_source_span(
    requirement_ref: str, expected_span: str,
):
    spec = _make_spec(_MARKUP_INTENT)
    repair = markup_only_requirement_repair(requirement_ref, root_spec=spec)

    assert repair is not None
    assert repair.source_id == "intent"
    assert repair.span == expected_span
    source = dict(_root_requirement_sources(spec))["intent"]
    assert source[repair.start:repair.end] == expected_span
    assert source.count(expected_span) == 1


@pytest.mark.parametrize(
    "requirement_ref",
    [
        pytest.param(_MARKUP_RECORDS, id="already_exact"),
        pytest.param("the id field", id="ambiguous_short_words"),
        pytest.param("id field", id="ambiguous_short_word_pair"),
        pytest.param(
            "The store keeps a records key at the very top level.",
            id="added_word",
        ),
        pytest.param(
            'The store keeps a `"records"` key at the `top` level.',
            id="added_backticks",
        ),
        pytest.param(
            'The store keeps a ""records"" key at the top level.',
            id="added_quotes",
        ),
        pytest.param(
            "the store keeps a records key at the top level.",
            id="case_change",
        ),
        pytest.param(
            "The writer keeps a plain note in prose.",
            id="dropped_quotes_in_prose",
        ),
        pytest.param(
            'The store keeps a `\\"records\\"` key at the top level.',
            id="backslash_escaped_quotes",
        ),
        pytest.param("Patterns like a\\d+ are skipped.", id="backslash_in_span"),
        pytest.param(
            'A broken store prints "store is damaged to stderr and starts over.',
            id="half_quote_pair",
        ),
        pytest.param(
            "`pkg.store.open_store(path) returns a handle to the store file.",
            id="half_backtick_pair",
        ),
        pytest.param(
            "store.open_store(path) returns a handle", id="cuts_a_code_span",
        ),
        pytest.param('`""`', id="markup_only"),
        pytest.param("   ", id="blank"),
    ],
)
def test_markup_only_repair_rejects_everything_but_whole_markup_loss(
    requirement_ref: str,
):
    spec = _make_spec(_MARKUP_INTENT)
    assert markup_only_requirement_repair(requirement_ref, root_spec=spec) is None


@pytest.mark.parametrize(
    "intent",
    [
        'Keep \\`raw\\` text and `"key"` here.',
        'Keep ``raw text and `"key"` here.',
        'Keep `raw text and `"key"` here.',
    ],
    ids=["escaped_backtick", "unclosed_double_backtick", "unbalanced_backtick"],
)
def test_markup_only_repair_fails_closed_on_unsupported_source_markup(
    intent: str,
):
    spec = _make_spec(intent)
    assert markup_only_requirement_repair(
        "text and key here", root_spec=spec,
    ) is None


def test_markup_only_repair_needs_one_match_across_all_root_sources():
    spec = dataclasses.replace(
        _make_spec("unrelated wording"),
        constraints=(BlastRadiusConstraint(no_edits_outside=(_MARKUP_OPEN,)),),
    )
    ref = "pkg.store.open_store(path) returns a handle to the store file."
    repair = markup_only_requirement_repair(ref, root_spec=spec)
    assert repair is not None
    assert repair.source_id == "constraints[0]"
    assert repair.span == _MARKUP_OPEN

    both = dataclasses.replace(spec, intent=_MARKUP_OPEN)
    assert markup_only_requirement_repair(ref, root_spec=both) is None


def _spec_with_constraint(intent: str, constraint: str) -> Spec:
    return dataclasses.replace(
        _make_spec(intent),
        constraints=(BlastRadiusConstraint(no_edits_outside=(constraint,)),),
    )


@pytest.mark.parametrize(
    ("spec", "requirement_ref"),
    [
        pytest.param(
            _spec_with_constraint('run `"x"` now', 'run `"""x"` now'),
            'run "x" now', id="second_source_needs_a_quote_pair_deleted",
        ),
        pytest.param(
            _make_spec('" a`""`""'), 'a""',
            id="code_quotes_then_prose_quotes_after_a_quote",
        ),
        pytest.param(
            _make_spec('Use key`""`"" first.'), 'Use key""',
            id="span_may_end_before_or_after_the_prose_quotes",
        ),
        pytest.param(
            _make_spec('Set `mode""`"" then.'), 'Set mode""',
            id="code_span_ends_in_quotes_before_prose_quotes",
        ),
        pytest.param(
            _spec_with_constraint('Write `"""doc"""` text', 'Write `"doc"` text'),
            'Write "doc" text', id="triple_quoted_code_span_in_another_source",
        ),
    ],
)
def test_markup_only_repair_counts_every_alignment_toward_uniqueness(
    spec: Spec, requirement_ref: str,
):
    assert markup_only_requirement_repair(requirement_ref, root_spec=spec) is None


@pytest.mark.parametrize(
    ("intent", "requirement_ref", "expected_span"),
    [
        ('run `"""x"` now', 'run "x" now', 'run `"""x"` now'),
        ('Write `"""doc"""` text', 'Write "doc" text', 'Write `"""doc"""` text'),
        ('Use key`""`" next', 'Use key" next', 'Use key`""`" next'),
    ],
    ids=[
        "leading_quote_pair_deleted",
        "outer_quote_pairs_deleted",
        "code_quotes_before_a_prose_quote",
    ],
)
def test_markup_only_repair_finds_a_match_that_drops_only_some_quote_pairs(
    intent: str, requirement_ref: str, expected_span: str,
):
    repair = markup_only_requirement_repair(
        requirement_ref, root_spec=_make_spec(intent),
    )
    assert repair is not None
    assert repair.span == expected_span
    assert (repair.start, repair.end) == (0, len(expected_span))


def _quote_heavy_code_span(quotes_per_side: int) -> tuple[str, str]:
    """A code span full of quotes, and a copy that dropped only its ticks."""
    quotes = '"' * quotes_per_side
    return f"a`{quotes}x{quotes}`b", f"a{quotes}x{quotes}b"


def test_markup_only_repair_gives_up_beyond_its_step_bound(monkeypatch):
    # The documentation states this number; the cases below show the bound
    # acts, this line shows it is the documented one.
    assert sys.modules["assay.primitives.plan"]._MARKUP_REPAIR_STEP_LIMIT == 1_000_000

    small_source, small_ref = _quote_heavy_code_span(200)
    small = markup_only_requirement_repair(
        small_ref, root_spec=_make_spec(small_source),
    )
    assert small is not None
    assert (small.span, small.start, small.end) == (
        small_source, 0, len(small_source),
    )

    large_source, large_ref = _quote_heavy_code_span(2000)
    large_spec = _make_spec(large_source)
    assert markup_only_requirement_repair(large_ref, root_spec=large_spec) is None

    plan_module = sys.modules["assay.primitives.plan"]
    monkeypatch.setattr(plan_module, "_MARKUP_REPAIR_STEP_LIMIT", 10**8)
    unbounded = markup_only_requirement_repair(large_ref, root_spec=large_spec)
    assert unbounded is not None
    assert (unbounded.start, unbounded.end) == (0, len(large_source))


def _whole_pair_deletions(text: str, start: int, end: int) -> set[str]:
    """Every result of deleting whole pairs from ``text[start:end]``.

    Backticks pair from left to right into code spans; inside a code span
    double quotes pair from left to right when there is an even number of
    them. A range that cuts a code span has no results.
    """
    ticks = [index for index, char in enumerate(text) if char == "`"]
    pairs: list[tuple[int, int]] = []
    for opening, closing in zip(ticks[::2], ticks[1::2]):
        if start <= opening and closing < end:
            pairs.append((opening, closing))
            quotes = [
                index for index in range(opening + 1, closing)
                if text[index] == '"'
            ]
            if len(quotes) % 2 == 0:
                pairs.extend(zip(quotes[::2], quotes[1::2]))
        elif opening < end and closing >= start:
            return set()
    results = set()
    for chosen in itertools.product((False, True), repeat=len(pairs)):
        dropped = {
            index for drop, pair in zip(chosen, pairs) if drop for index in pair
        }
        results.add("".join(
            text[index] for index in range(start, end) if index not in dropped
        ))
    return results


def _short_sources(alphabet: str, longest: int) -> list[str]:
    """Normalized texts whose backticks all pair into single-backtick spans."""
    return [
        text
        for length in range(1, longest + 1)
        for text in map("".join, itertools.product(alphabet, repeat=length))
        if text == " ".join(text.split())
        and "``" not in text
        and text.count("`") % 2 == 0
    ]


@pytest.mark.parametrize(
    ("alphabet", "longest", "source_count"),
    [("a `\"", 8, 1), ("ab`\"", 6, 1), ("a`\"", 4, 2), ("a`\"", 3, 3)],
    ids=[
        "one_source_with_space",
        "one_source_two_letters",
        "two_sources",
        "three_sources",
    ],
)
def test_markup_only_repair_agrees_with_brute_force_on_short_sources(
    alphabet: str, longest: int, source_count: int,
):
    labels = ("intent", "constraints[0]", "done_criteria[0]")
    for sources in itertools.product(
        _short_sources(alphabet, longest), repeat=source_count,
    ):
        places: dict[str, set[tuple[int, int, int]]] = {}
        for which, text in enumerate(sources):
            for start in range(len(text)):
                for end in range(start + 1, len(text) + 1):
                    for reference in _whole_pair_deletions(text, start, end):
                        places.setdefault(reference, set()).add(
                            (which, start, end)
                        )
        spec = cast(Spec, SimpleNamespace(
            intent=sources[0],
            constraints=sources[1:2],
            done_criteria=sources[2:3],
        ))
        for reference in list(places) + [ref + '"' for ref in places]:
            if (
                reference != " ".join(reference.split())
                or any(reference in text for text in sources)
                or not reference.replace("`", "").replace('"', "").strip()
            ):
                continue
            repair = markup_only_requirement_repair(reference, root_spec=spec)
            found = places.get(reference, set())
            if len(found) != 1:
                assert repair is None, (sources, reference, sorted(found))
                continue
            which, start, end = next(iter(found))
            assert repair == (
                labels[which], sources[which][start:end], start, end,
            ), (sources, reference)


_MARKUP_MIXED = 'Set the "fast" mode with `--fast` and `"x"` now.'


@pytest.mark.parametrize(
    "requirement_ref",
    [
        'Set the "fast" mode with --fast and `"x"` now.',
        'Set the "fast" mode with --fast and x now.',
        'Set the "fast" mode with `--fast` and `x` now.',
        'the "fast" mode with --fast',
    ],
    ids=[
        "prose_quotes_kept_backticks_dropped",
        "prose_quotes_kept_code_quotes_dropped",
        "prose_quotes_kept_only_code_quotes_dropped",
        "prose_quotes_kept_inner_excerpt",
    ],
)
def test_markup_only_repair_keeps_prose_quotes_the_reference_copied(
    requirement_ref: str,
):
    spec = _make_spec(_MARKUP_MIXED)
    repair = markup_only_requirement_repair(requirement_ref, root_spec=spec)

    assert repair is not None
    source = dict(_root_requirement_sources(spec))["intent"]
    assert source[repair.start:repair.end] == repair.span
    assert repair.span.replace("`", "").replace('"', "") == (
        requirement_ref.replace("`", "").replace('"', "")
    )


@pytest.mark.parametrize(
    "requirement_ref",
    [
        "Set the fast mode with `--fast` and `\"x\"` now.",
        "Set the fast mode with --fast and x now.",
        'Set the "fast mode with --fast and x now.',
    ],
    ids=["prose_quotes_dropped", "prose_and_code_markup_dropped", "half_prose_pair"],
)
def test_markup_only_repair_rejects_prose_quote_loss_next_to_code_spans(
    requirement_ref: str,
):
    spec = _make_spec(_MARKUP_MIXED)
    assert markup_only_requirement_repair(requirement_ref, root_spec=spec) is None


@pytest.mark.parametrize(
    "intent",
    [
        "Run `tool --x` first. Example: ```\ncode\n``` end.",
        "Run `tool --x` first. Then ``a`b`` later.",
        "Run `tool --x` first. A stray ` later.",
        "Run `tool --x` first. Then \\`raw\\` later.",
    ],
    ids=["fence_later", "double_backtick_later", "odd_backtick_later", "escaped_later"],
)
def test_markup_only_repair_ignores_unsupported_markup_after_the_span(
    intent: str,
):
    spec = _make_spec(intent)
    repair = markup_only_requirement_repair("Run tool --x first.", root_spec=spec)

    assert repair is not None
    assert repair.span == "Run `tool --x` first."
    assert repair.start == 0


@pytest.mark.parametrize(
    ("intent", "requirement_ref", "span"),
    [
        (
            "Example: ```code``` end. Run `tool --x` first.",
            "Run tool --x first.",
            "Run `tool --x` first.",
        ),
        (
            "Use ``a`b`` early.\n```\nx ` y\n```\nThen run `tool --x` and "
            "`--y` later.",
            "Then run tool --x and --y later.",
            "Then run `tool --x` and `--y` later.",
        ),
        (
            "Use ``a`b`` early. Then run `tool --x` and `\"y\"` later.",
            "Then run `tool --x` and y later.",
            "Then run `tool --x` and `\"y\"` later.",
        ),
        (
            'Keep ``raw`` text and `"key"` here.',
            "text and key here",
            'text and `"key"` here',
        ),
    ],
    ids=[
        "fence_before",
        "pairs_after_spans",
        "code_quotes_after_span",
        "double_backtick_before",
    ],
)
def test_markup_only_repair_resumes_pairing_after_an_opaque_span(
    intent: str, requirement_ref: str, span: str,
):
    spec = _make_spec(intent)
    repair = markup_only_requirement_repair(requirement_ref, root_spec=spec)

    assert repair is not None
    source = dict(_root_requirement_sources(spec))["intent"]
    assert repair.span == span
    assert source[repair.start:repair.end] == span


@pytest.mark.parametrize(
    ("intent", "requirement_ref"),
    [
        ("A stray ` early. Run `tool --x` first.", "Run tool --x first."),
        ("Run `tool --x` ```code``` end.", "Run tool --x code end."),
        ("Run `tool --x````code``` end.", "Run tool --x"),
        ("Example: ```code`` end. Run `tool --x` first.", "Run tool --x first."),
        ("Example: ``code``` end. Run `tool --x` first.", "Run tool --x first."),
        ("Example: ```code end. Run `tool --x` first.", "Run tool --x first."),
        (
            "Example: ``code\\`` end. Run `tool --x` first.",
            "Run tool --x first.",
        ),
        (
            "Example: ``code`` and ` stray. Run `tool --x` first.",
            "Run tool --x first.",
        ),
        ("Set ``say `hi` now`` or say `hi` now.", "say hi now"),
        ("Run `tool ``x`` now` first.", "Run tool x now first."),
    ],
    ids=[
        "odd_backtick_before",
        "fence_inside",
        "touches_fence",
        "unequal_runs",
        "unequal_runs_shorter_first",
        "unclosed_run",
        "escaped_closer",
        "odd_backtick_after_span",
        "rival_inside_span",
        "run_inside_single_span",
    ],
)
def test_markup_only_repair_fails_closed_at_or_after_unsupported_markup(
    intent: str, requirement_ref: str,
):
    spec = _make_spec(intent)
    assert markup_only_requirement_repair(requirement_ref, root_spec=spec) is None


def test_markup_only_repair_is_exported_as_public_api():
    import assay.primitives as primitives

    plan_module = sys.modules["assay.primitives.plan"]
    assert "markup_only_requirement_repair" in primitives.__all__
    assert "markup_only_requirement_repair" in plan_module.__all__
    assert primitives.markup_only_requirement_repair is (
        markup_only_requirement_repair
    )


@pytest.mark.parametrize(
    ("requirement_ref", "expected_span"),
    [
        ("The store keeps a `records` key at the top level.", _MARKUP_RECORDS),
        ("The store keeps a records key at the top level.", _MARKUP_RECORDS),
        ("The pkg.store.Store class reports hits and misses counts.", _MARKUP_COUNTS),
    ],
    ids=["quotes", "backticks_and_quotes", "several_spans"],
)
def test_code_span_quote_loss_gets_exact_hint_but_stays_invalid(
    requirement_ref: str, expected_span: str,
):
    spec = _make_spec(_MARKUP_INTENT)
    payload = copy.deepcopy(_DAG_OK)
    payload["tiers"][0]["slices"][0]["directive"]["requirement_refs"] = [
        requirement_ref,
    ]
    dag = _parse_tier_dag(payload)
    assert dag is not None

    findings = _requirement_ref_source_findings(dag, root_spec=spec, round_index=0)

    assert len(findings) == 1
    assert findings[0].severity == "High"
    hint = json.loads(
        findings[0].evidence[0].excerpt.split("canonical_replacement=", 1)[1]
    )
    assert hint["source_id"] == "intent"
    assert hint["exact_citable_text"] == expected_span
    span = hint["normalized_source_span"]
    source = dict(_root_requirement_sources(spec))["intent"]
    assert source[span["start"]:span["end"]] == expected_span
    payload["tiers"][0]["slices"][0]["directive"]["requirement_refs"] = [
        expected_span,
    ]
    corrected = _parse_tier_dag(payload)
    assert corrected is not None
    assert _requirement_ref_source_findings(
        corrected, root_spec=spec, round_index=1,
    ) == ()


# Quote-class reference repair: a reference copied word for word whose only
# change is that runs of quote characters were written as other runs of quote
# characters (two apostrophes for a double quote, typographic quotes, doubled
# backticks).
_QUOTE_CLASS = "\"'`‘’“”„"
_QUOTE_WRITES = (
    'The reader writes `"ledger.db"` beside the input'
    " and logs `\"ledger is stale\"` when stamps differ."
)
_QUOTE_RUN = "Run `tool --sync` before `tool --report` on each host."
_QUOTE_INTENT = " ".join((
    _QUOTE_WRITES,
    _QUOTE_RUN,
    "Each row keeps the `id` field.",
    "Every index sorts by the `id` field.",
    "Patterns like `a\\d+` are skipped.",
    "A plain sentence without markup.",
))


@pytest.mark.parametrize(
    ("requirement_ref", "expected_span"),
    [
        pytest.param(
            "The reader writes `''ledger.db''` beside the input",
            'The reader writes `"ledger.db"` beside the input',
            id="double_quote_as_two_apostrophes",
        ),
        pytest.param(
            "The reader writes `''ledger.db''` beside the input"
            " and logs `''ledger is stale''` when stamps differ.",
            _QUOTE_WRITES, id="two_code_spans_as_apostrophes",
        ),
        pytest.param(
            "and logs `''ledger is stale''` when stamps",
            'and logs `"ledger is stale"` when stamps',
            id="inner_excerpt_as_apostrophes",
        ),
        pytest.param(
            "Run ``tool --sync`` before ``tool --report`` on each host.",
            _QUOTE_RUN, id="doubled_backticks",
        ),
        pytest.param(
            "Run ``tool --sync`` before `tool --report` on",
            "Run `tool --sync` before `tool --report` on",
            id="one_span_doubled",
        ),
        pytest.param(
            "and logs `“ledger is stale”` when stamps differ.",
            'and logs `"ledger is stale"` when stamps differ.',
            id="typographic_double_quotes",
        ),
        pytest.param(
            "The reader writes `‘ledger.db’` beside",
            'The reader writes `"ledger.db"` beside',
            id="typographic_single_quotes",
        ),
        pytest.param(
            "and logs 'ledger is stale' when",
            'and logs `"ledger is stale"` when',
            id="run_of_another_kind",
        ),
        pytest.param(
            "`''ledger.db''`", '`"ledger.db"`', id="whole_code_span_alone",
        ),
        pytest.param(
            "and logs `„ledger is stale“` when stamps differ.",
            'and logs `"ledger is stale"` when stamps differ.',
            id="low_nine_double_quote",
        ),
        pytest.param(
            "Run ```tool --sync``` before",
            "Run `tool --sync` before",
            id="tripled_backticks_in_the_reference",
        ),
    ],
)
def test_quote_class_repair_maps_to_one_verbatim_source_span(
    requirement_ref: str, expected_span: str,
):
    spec = _make_spec(_QUOTE_INTENT)
    repair = quote_class_requirement_repair(requirement_ref, root_spec=spec)

    assert repair is not None
    assert repair.source_id == "intent"
    assert repair.span == expected_span
    source = dict(_root_requirement_sources(spec))["intent"]
    assert source[repair.start:repair.end] == expected_span
    assert source.count(expected_span) == 1
    assert markup_only_requirement_repair(
        requirement_ref, root_spec=spec,
    ) is None


@pytest.mark.parametrize(
    "requirement_ref",
    [
        pytest.param(_QUOTE_WRITES, id="already_exact"),
        pytest.param(
            "The reader writes `tmp_ledger.db` beside the input",
            id="quotes_as_invented_prefix",
        ),
        pytest.param(
            "and logs `ledger_is_stale` when stamps differ.",
            id="quoted_words_as_one_identifier",
        ),
        pytest.param(
            "The reader writes `''ledger.db", id="cuts_a_code_span_at_the_end",
        ),
        pytest.param(
            "ledger.db''` beside the input", id="cuts_a_code_span_at_the_start",
        ),
        pytest.param(
            "logs `''ledger is", id="ends_inside_a_code_span",
        ),
        pytest.param(
            "Patterns like `a\\d+` are skipped.", id="backslash_already_exact",
        ),
        pytest.param(
            "Patterns like 'a\\d+' are skipped.", id="backslash_in_reference",
        ),
        pytest.param(
            "the reader writes `''ledger.db''` beside the input",
            id="case_change",
        ),
        pytest.param(
            "The reader writes `''ledger.db''` right beside the input",
            id="added_word",
        ),
        pytest.param(
            "The reader writes `''ledger.db''` beside the input!",
            id="changed_punctuation",
        ),
        pytest.param(
            "The reader writes ledger.db beside the input",
            id="whole_runs_dropped",
        ),
        pytest.param(
            "A 'plain' sentence without markup.", id="quotes_added_in_prose",
        ),
        pytest.param(
            "and logs `´ledger is stale´` when", id="acute_accent",
        ),
        pytest.param("the 'id' field.", id="ambiguous_short_span"),
        pytest.param("''", id="only_apostrophes"),
        pytest.param("“”", id="only_typographic_quotes"),
        pytest.param("` ' `", id="only_quotes_and_space"),
        pytest.param("   ", id="blank"),
    ],
)
def test_quote_class_repair_rejects_everything_but_quote_run_substitution(
    requirement_ref: str,
):
    spec = _make_spec(_QUOTE_INTENT)
    assert quote_class_requirement_repair(
        requirement_ref, root_spec=spec,
    ) is None


@pytest.mark.parametrize(
    ("intent", "requirement_ref"),
    [
        ("It’s here.", "'"),
        ("It’s here.", "``"),
        ('Type " " to pause.', "' '"),
    ],
    ids=["one_apostrophe", "two_backticks", "quotes_and_space"],
)
def test_quote_class_repair_never_maps_a_reference_of_quotes_alone(
    intent: str, requirement_ref: str,
):
    # The source has exactly one placement for the reference, so only the
    # quotes-alone rule refuses it.
    spec = _make_spec(intent)
    assert quote_class_requirement_repair(
        requirement_ref, root_spec=spec,
    ) is None


@pytest.mark.parametrize(
    ("intent", "requirement_ref"),
    [
        ("Run ``tool`` now.", "Run 'tool' now."),
        ("Run ``tool`` now.", "Run `tool` now."),
        ("See ```code``` here.", "See 'code' here."),
        ("See ```code``` here.", "See `code` here."),
        ("See `x` then ```\ncode\n``` here.", "See 'x' then ' code ' here."),
        ('Call `f("a", "b")` once.', "f('a', 'b')"),
        ("Keep \\`raw\\` text.", "Keep 'raw' text."),
        ("Keep `raw text and `\"key\"` here.", "and 'key' here."),
        ("A stray ` early. Use `x` now.", "Use 'x' now."),
        ('Say "ok" now```\nrun\n``` later.', "Say “ok” now"),
        ('Set "x" to``a`b`` here.', "Set “x” to"),
        ('See ```\nUse "x" now\n``` here.', "Use “x” now"),
    ],
    ids=[
        "double_backtick_span",
        "double_backtick_span_as_single",
        "fence",
        "fence_as_single",
        "multiline_fence_after_a_span",
        "inside_one_code_span",
        "escaped_backticks",
        "unbalanced_backtick",
        "stray_backtick_before",
        "span_edge_beside_a_fence",
        "span_edge_beside_a_multi_backtick_span",
        "inside_a_fence",
    ],
)
def test_quote_class_repair_fails_closed_on_unsupported_source_markup(
    intent: str, requirement_ref: str,
):
    spec = _make_spec(intent)
    assert quote_class_requirement_repair(
        requirement_ref, root_spec=spec,
    ) is None


@pytest.mark.parametrize(
    "intent",
    [
        "Use `x` now. Example: ```\ncode\n``` end.",
        "Use `x` now. Then ``a`b`` later.",
        "Use `x` now. A stray ` later.",
        "Use `x` now. Then \\`raw\\` later.",
    ],
    ids=["fence_later", "double_backtick_later", "odd_backtick_later", "escaped_later"],
)
def test_quote_class_repair_ignores_unsupported_markup_after_the_span(
    intent: str,
):
    repair = quote_class_requirement_repair(
        "Use 'x' now.", root_spec=_make_spec(intent),
    )
    assert repair is not None
    assert (repair.span, repair.start, repair.end) == ("Use `x` now.", 0, 12)


def test_quote_class_repair_resumes_after_a_fence():
    # Single-backtick pairing resumes after a fence, so a span after it is
    # answered, and a code span after it may still not be cut.
    spec = _make_spec('See ```\ncode\n``` then `"x"` here.')
    repair = quote_class_requirement_repair(
        "then `''x''` here.", root_spec=spec,
    )
    assert repair is not None
    assert repair.span == 'then `"x"` here.'
    assert quote_class_requirement_repair("then `''x", root_spec=spec) is None


def test_quote_class_repair_counts_a_fail_closed_placement_toward_uniqueness():
    spec = _make_spec('Use `x` now. Then ``Use "x" now`` later.')
    assert quote_class_requirement_repair("Use 'x' now", root_spec=spec) is None


def test_quote_class_repair_needs_one_match_across_all_root_sources():
    spec = _spec_with_constraint("unrelated wording", _QUOTE_RUN)
    ref = "Run ``tool --sync`` before ``tool --report`` on each host."
    repair = quote_class_requirement_repair(ref, root_spec=spec)
    assert repair is not None
    assert repair.source_id == "constraints[0]"
    assert repair.span == _QUOTE_RUN

    both = dataclasses.replace(spec, intent=_QUOTE_RUN)
    assert quote_class_requirement_repair(ref, root_spec=both) is None


def test_quote_class_repair_work_is_linear_in_the_sources():
    # Where the markup-only predicate reaches its step bound, the quote-class
    # predicate still answers: one projection per source and at most two
    # substring searches decide it.
    quotes = '"' * 2000
    source = f"a`{quotes}x{quotes}`b"
    spec = _make_spec(source)
    assert markup_only_requirement_repair(
        f"a{quotes}x{quotes}b", root_spec=spec,
    ) is None
    repair = quote_class_requirement_repair("a`'x'`b", root_spec=spec)
    assert repair is not None
    assert (repair.span, repair.start, repair.end) == (source, 0, len(source))

    filler = " ".join(f"Row `k{index}` holds `\"v{index}\"`." for index in range(20000))
    long_spec = _make_spec(f"{filler} Last `\"tail\"` row.")
    found = quote_class_requirement_repair(
        "Last `''tail''` row.", root_spec=long_spec,
    )
    assert found is not None
    assert found.span == 'Last `"tail"` row.'
    assert quote_class_requirement_repair(
        "Row ''k1'' holds", root_spec=long_spec,
    ) is not None
    assert quote_class_requirement_repair(
        "holds ''", root_spec=long_spec,
    ) is None


def _quote_class_pattern(reference: str) -> re.Pattern[str]:
    """A regular expression for the spans a reference's quote runs replace.

    Written independently of the predicate: each maximal run of quote
    characters in the reference stands for one maximal non-empty run in the
    source, every other character for itself.
    """
    quote = "[" + re.escape(_QUOTE_CLASS) + "]"
    parts = re.split(f"({quote}+)", reference)
    return re.compile("".join(
        f"(?<!{quote}){quote}+(?!{quote})" if index % 2 else re.escape(part)
        for index, part in enumerate(parts)
    ))


@pytest.mark.parametrize(
    ("alphabet", "longest_source", "longest_reference"),
    [
        ("a '\"", 4, 3),
        ("ab\"“„", 4, 3),
        ("a\"„‟‚", 4, 3),
        ("a`'", 5, 4),
        ("a`„", 5, 4),
    ],
    ids=[
        "space_and_quotes",
        "two_letters_typographic",
        "low_nine_and_marks_outside_the_class",
        "backticks",
        "backticks_and_low_nine",
    ],
)
def test_quote_class_repair_agrees_with_a_regular_expression_on_short_sources(
    alphabet: str, longest_source: int, longest_reference: int,
):
    def texts(longest: int) -> list[str]:
        return [
            text
            for length in range(1, longest + 1)
            for text in map("".join, itertools.product(alphabet, repeat=length))
            if text == " ".join(text.split())
        ]

    references = [
        text for text in texts(longest_reference)
        if any(char in _QUOTE_CLASS for char in text)
        and any(char not in _QUOTE_CLASS for char in text.replace(" ", ""))
    ]
    patterns = {reference: _quote_class_pattern(reference) for reference in references}
    for source in texts(longest_source):
        spec = _make_spec(source)
        for reference in references:
            if reference in source:
                continue
            repair = quote_class_requirement_repair(reference, root_spec=spec)
            found = {
                (start, match.end())
                for start in range(len(source))
                if (match := patterns[reference].match(source, start))
            }
            if len(found) != 1:
                assert repair is None, (source, reference, sorted(found))
                continue
            start, end = next(iter(found))
            low, high = start, end
            while low and source[low - 1] in _QUOTE_CLASS:
                low -= 1
            while high < len(source) and source[high] in _QUOTE_CLASS:
                high += 1
            # Independent of the parser: a placement that, widened over
            # adjacent quote characters, holds or touches a run of two or
            # more backticks (a fence or a multi-backtick span) is refused.
            if re.search("``", source[low:high]):
                assert repair is None, (source, reference)
                continue
            # Otherwise the refusal oracle reuses the parser on purpose; the
            # named fail-closed cases pin the parser's limit independently.
            spans, _, opaque, limit = _code_span_markup(source)
            refused = high > limit or any(
                low < opaque_end and opaque_start < high
                for opaque_start, opaque_end in opaque
            ) or any(
                opening < end and start < span_end
                and not (start <= opening and span_end <= end)
                for opening, span_end in spans
            )
            expected = None if refused else ("intent", source[start:end], start, end)
            assert repair == expected, (source, reference)


def test_quote_class_repair_leaves_the_gate_finding_unchanged():
    spec = _make_spec(_QUOTE_INTENT)
    requirement_ref = "The reader writes `''ledger.db''` beside the input"
    assert quote_class_requirement_repair(
        requirement_ref, root_spec=spec,
    ) is not None
    payload = copy.deepcopy(_DAG_OK)
    payload["tiers"][0]["slices"][0]["directive"]["requirement_refs"] = [
        requirement_ref,
    ]
    dag = _parse_tier_dag(payload)
    assert dag is not None

    findings = _requirement_ref_source_findings(dag, root_spec=spec, round_index=0)

    assert len(findings) == 1
    assert findings[0].id == "non_root_requirement_ref_round_0_0_0_0"
    assert findings[0].evidence[0].excerpt == (
        f"{requirement_ref!r} is not a whitespace-normalized verbatim excerpt "
        "of any root source; checked intent"
    )
    assert "canonical_replacement" not in (findings[0].suggested_action or "")


def test_quote_class_repair_is_exported_as_public_api():
    import assay.primitives as primitives

    plan_module = sys.modules["assay.primitives.plan"]
    assert "quote_class_requirement_repair" in primitives.__all__
    assert "quote_class_requirement_repair" in plan_module.__all__
    assert primitives.quote_class_requirement_repair is (
        quote_class_requirement_repair
    )


# The double low-9 quotation mark (U+201E) is in the class; the double
# reversed-9 mark (U+201F) and the single low-9 and reversed-9 marks (U+201A,
# U+201B) are not.
_LOW_NINE_INTENT = 'Name the file "out.txt" first. Use the a-b form.'


@pytest.mark.parametrize(
    "requirement_ref",
    [
        "Name the file „out.txt“ first.",
        'Name the file „out.txt" first.',
        "the file „out.txt„ first",
    ],
    ids=["typographic_closer", "straight_closer", "low_nine_closer"],
)
def test_quote_class_repair_maps_a_low_nine_double_quote_onto_a_quote_run(
    requirement_ref: str,
):
    spec = _make_spec(_LOW_NINE_INTENT)
    repair = quote_class_requirement_repair(requirement_ref, root_spec=spec)

    assert repair is not None
    expected = requirement_ref.replace("„", '"').replace("“", '"')
    assert (repair.source_id, repair.span) == ("intent", expected)
    source = dict(_root_requirement_sources(spec))["intent"]
    assert source[repair.start:repair.end] == expected


@pytest.mark.parametrize(
    ("intent", "requirement_ref"),
    [
        (_LOW_NINE_INTENT, "Use the a„b form."),
        (_LOW_NINE_INTENT, "Name the file „out„txt“ first."),
        ("It’s here.", "„"),
        ('Type " " to pause.', "„ “"),
        ('Run `say "hi"` now.', "Run `say „hi"),
        ("Type ```yes``` to go on.", "Type „yes„ to go on."),
        ('Say "ok" now```\nrun\n``` later.', "Say „ok“ now"),
        ("Use ``a`b`` here.", "Use „a`b„ here."),
        ('Set "x" to``a`b`` here.', "Set „x“ to"),
        ('Use "a\\b" here.', "Use „a\\b“ here."),
        (_LOW_NINE_INTENT, "Name the file „out.txt first."),
        (_LOW_NINE_INTENT, "Name the file out.txt first."),
    ],
    ids=[
        "in_place_of_a_hyphen",
        "in_place_of_a_dot",
        "quote_alone",
        "quotes_and_space_alone",
        "cuts_a_code_span",
        "beside_a_fence",
        "span_edge_beside_a_fence",
        "beside_a_multi_backtick_span",
        "span_edge_beside_a_multi_backtick_span",
        "backslash",
        "one_quote_run_dropped",
        "every_quote_run_dropped",
    ],
)
def test_quote_class_repair_refuses_a_low_nine_double_quote_outside_substitution(
    intent: str, requirement_ref: str,
):
    spec = _make_spec(intent)
    assert quote_class_requirement_repair(
        requirement_ref, root_spec=spec,
    ) is None


def test_quote_class_repair_refuses_a_low_nine_reference_with_two_matches():
    ref = "Keep „a“ here."
    one = _spec_with_constraint("unrelated wording", 'Keep "a" here.')
    assert quote_class_requirement_repair(ref, root_spec=one) is not None
    other = dataclasses.replace(one, intent="Keep ‘a’ here.")
    assert quote_class_requirement_repair(ref, root_spec=other) is None


@pytest.mark.parametrize(
    "mark", ["‟", "‚", "‛", "´"],
    ids=["double_reversed_nine", "single_low_nine", "single_reversed_nine", "acute"],
)
def test_quote_class_repair_leaves_other_marks_out_of_the_class(mark: str):
    assert mark not in _QUOTE_CLASS_CHARS
    spec = _make_spec(_LOW_NINE_INTENT)
    assert quote_class_requirement_repair(
        f"Name the file {mark}out.txt{mark} first.", root_spec=spec,
    ) is None
    assert quote_class_requirement_repair(
        f"Name the file „out.txt{mark} first.", root_spec=spec,
    ) is None


def test_quote_class_repair_class_is_eight_named_characters():
    assert _QUOTE_CLASS_CHARS == frozenset(_QUOTE_CLASS)
    assert sorted(f"U+{ord(char):04X}" for char in _QUOTE_CLASS_CHARS) == [
        "U+0022", "U+0027", "U+0060",
        "U+2018", "U+2019", "U+201C", "U+201D", "U+201E",
    ]


def test_plan_candidate_transform_identity_preserves_candidate(tmp_path: Path):
    seen = []

    def identity(candidate):
        seen.append(candidate)
        return candidate

    outcome, *_ = _plan_with_scripts(
        _make_spec(),
        Corpus(tmp_path),
        planner=[json.dumps(_DAG_OK)],
        critic=[_VERDICT_PASS],
        policy=PlanPolicy(
            max_critique_rounds=0,
            judge_required=False,
            breaker_required=False,
            persistence_veto_threshold=2,
        ),
        candidate_transform=identity,
    )

    assert outcome.accepted
    assert len(seen) == 1
    assert outcome.candidate_dag is seen[0]


def test_plan_uses_transformed_candidate_for_review_and_outcome(tmp_path: Path):
    def replace_scope(candidate):
        tier = candidate.tiers[0]
        candidate_slice = tier.slices[0]
        directive = candidate_slice.directive
        transformed_directive = dataclasses.replace(
            directive,
            files_in_scope=("src/transformed.py",),
        )
        transformed_slice = dataclasses.replace(
            candidate_slice,
            directive=transformed_directive,
        )
        transformed_tier = dataclasses.replace(tier, slices=(transformed_slice,))
        return dataclasses.replace(candidate, tiers=(transformed_tier,))

    outcome, _, critic_backend, _ = _plan_with_scripts(
        _make_spec(),
        Corpus(tmp_path),
        planner=[json.dumps(_DAG_OK)],
        critic=[_VERDICT_PASS],
        policy=PlanPolicy(
            max_critique_rounds=0,
            judge_required=False,
            breaker_required=False,
            persistence_veto_threshold=2,
        ),
        candidate_transform=replace_scope,
    )

    assert outcome.accepted
    assert outcome.candidate_dag is not None
    directive = outcome.candidate_dag.tiers[0].slices[0].directive
    assert directive.files_in_scope == ("src/transformed.py",)
    assert "src/transformed.py" in critic_backend.invocations[0].user
    assert "src/thing.py" not in critic_backend.invocations[0].user


@pytest.mark.parametrize("mode", ["raise", "wrong_type"])
def test_plan_candidate_transform_failure_is_fail_closed(
    tmp_path: Path,
    mode: str,
):
    def failing_transform(candidate):
        if mode == "raise":
            raise RuntimeError("normalization failed")
        return {"tiers": candidate.tiers}

    outcome, _, critic_backend, _ = _plan_with_scripts(
        _make_spec(),
        Corpus(tmp_path),
        planner=[json.dumps(_DAG_OK)],
        critic=[_VERDICT_PASS],
        policy=PlanPolicy(
            max_critique_rounds=0,
            judge_required=False,
            breaker_required=False,
            persistence_veto_threshold=2,
        ),
        candidate_transform=failing_transform,
    )

    assert outcome.decision == "inconclusive"
    assert outcome.status == "candidate_transform_failed"
    assert outcome.spec.tier_dag is None
    assert outcome.candidate_dag is not None
    assert len(critic_backend.invocations) == 0


def test_plan_repairs_deterministic_candidate_before_paid_review(
    tmp_path: Path,
):
    invalid = json.loads(json.dumps(_DAG_OK))
    invalid["tiers"][0]["slices"][0]["directive"][
        "files_in_scope"
    ] = ["src/phantom.py"]
    seen: list[str] = []

    def validate_candidate(candidate):
        path = candidate.tiers[0].slices[0].directive.files_in_scope[0]
        seen.append(path)
        if path == "src/phantom.py":
            return (
                Finding(
                    id="missing_files_in_scope__s0__src/phantom.py",
                    severity="Critical",
                    category="phantom_reference",
                    evidence=(
                        Evidence(
                            kind="filesystem_check",
                            location="t0.s0.files_in_scope",
                            excerpt="src/phantom.py does not exist",
                        ),
                    ),
                    suggested_action="use the grounded path",
                    source="deterministic",
                ),
            )
        return ()

    outcome, planner_backend, critic_backend, _ = _plan_with_scripts(
        _make_spec(),
        Corpus(tmp_path),
        planner=[json.dumps(invalid), json.dumps(_DAG_OK)],
        critic=[_VERDICT_PASS],
        policy=PlanPolicy(
            max_critique_rounds=0,
            judge_required=False,
            breaker_required=False,
            persistence_veto_threshold=2,
        ),
        candidate_validator=validate_candidate,
        max_candidate_validation_repairs=1,
    )

    assert outcome.accepted
    assert outcome.candidate_validation_repairs_used == 1
    assert seen == ["src/phantom.py", "src/thing.py"]
    assert len(planner_backend.invocations) == 2
    assert len(critic_backend.invocations) == 1
    assert "missing_files_in_scope__s0__src/phantom.py" in (
        planner_backend.invocations[1].user
    )


def test_plan_allows_missing_file_to_move_into_creates_paths(
    tmp_path: Path,
):
    invalid = json.loads(json.dumps(_DAG_OK))
    directive = invalid["tiers"][0]["slices"][0]["directive"]
    directive["files_in_scope"] = ["src/new_contract.py"]

    repaired = json.loads(json.dumps(invalid))
    repaired_directive = repaired["tiers"][0]["slices"][0]["directive"]
    repaired_directive["files_in_scope"] = []
    repaired_directive["creates_paths"] = ["src/new_contract.py"]

    def validate_candidate(candidate):
        candidate_directive = candidate.tiers[0].slices[0].directive
        if "src/new_contract.py" not in candidate_directive.files_in_scope:
            return ()
        return (
            Finding(
                id="missing_files_in_scope__s0__src/new_contract.py",
                severity="Critical",
                category="phantom_reference",
                evidence=(
                    Evidence(
                        kind="filesystem_check",
                        location="t0.s0.files_in_scope",
                        excerpt="src/new_contract.py does not exist",
                    ),
                ),
                suggested_action=(
                    "move the intended new output from files_in_scope to "
                    "creates_paths"
                ),
                source="deterministic",
            ),
        )

    outcome, planner_backend, critic_backend, _ = _plan_with_scripts(
        _make_spec(),
        Corpus(tmp_path),
        planner=[json.dumps(invalid), json.dumps(repaired)],
        critic=[_VERDICT_PASS],
        policy=PlanPolicy(
            max_critique_rounds=0,
            judge_required=False,
            breaker_required=False,
            persistence_veto_threshold=2,
        ),
        candidate_validator=validate_candidate,
        max_candidate_validation_repairs=1,
    )

    assert outcome.accepted
    assert outcome.candidate_validation_repairs_used == 1
    repaired_directive = outcome.spec.tier_dag.tiers[0].slices[0].directive
    assert repaired_directive.files_in_scope == ()
    assert repaired_directive.creates_paths == ("src/new_contract.py",)
    assert len(planner_backend.invocations) == 2
    assert len(critic_backend.invocations) == 1


def test_plan_rejects_scope_addition_smuggled_with_path_reclassification(
    tmp_path: Path,
):
    invalid = json.loads(json.dumps(_DAG_OK))
    directive = invalid["tiers"][0]["slices"][0]["directive"]
    directive["files_in_scope"] = ["src/new_contract.py"]

    overbroad_repair = json.loads(json.dumps(invalid))
    repaired_directive = overbroad_repair["tiers"][0]["slices"][0][
        "directive"
    ]
    repaired_directive["files_in_scope"] = []
    repaired_directive["creates_paths"] = [
        "src/new_contract.py",
        "src/unrelated.py",
    ]

    def validate_candidate(candidate):
        candidate_directive = candidate.tiers[0].slices[0].directive
        if "src/new_contract.py" not in candidate_directive.files_in_scope:
            return ()
        return (
            Finding(
                id="missing_files_in_scope__s0__src/new_contract.py",
                severity="Critical",
                category="phantom_reference",
                evidence=(
                    Evidence(
                        kind="filesystem_check",
                        location="t0.s0.files_in_scope",
                        excerpt="src/new_contract.py does not exist",
                    ),
                ),
                suggested_action="correct files_in_scope",
                source="deterministic",
            ),
        )

    outcome, planner_backend, critic_backend, _ = _plan_with_scripts(
        _make_spec(),
        Corpus(tmp_path),
        planner=[json.dumps(invalid), json.dumps(overbroad_repair)],
        critic=[_VERDICT_PASS],
        policy=PlanPolicy(
            max_critique_rounds=0,
            judge_required=False,
            breaker_required=False,
            persistence_veto_threshold=2,
        ),
        candidate_validator=validate_candidate,
        max_candidate_validation_repairs=1,
    )

    assert outcome.decision == "rejected"
    assert outcome.status == "planner_contract_failure"
    assert outcome.spec.tier_dag is None
    assert len(planner_backend.invocations) == 2
    assert len(critic_backend.invocations) == 0


def test_plan_allows_blast_radius_finding_to_repair_scope_fields(
    tmp_path: Path,
):
    invalid = json.loads(json.dumps(_DAG_OK))
    invalid_path = "outside/thing.py"
    invalid["tiers"][0]["slices"][0]["directive"][
        "files_in_scope"
    ] = [invalid_path]

    def validate_candidate(candidate):
        path = candidate.tiers[0].slices[0].directive.files_in_scope[0]
        return (
            (_blast_radius_directive_path_finding(path),)
            if path == invalid_path
            else ()
        )

    outcome, planner_backend, critic_backend, _ = _plan_with_scripts(
        _make_spec(),
        Corpus(tmp_path),
        planner=[json.dumps(invalid), json.dumps(_DAG_OK)],
        critic=[_VERDICT_PASS],
        policy=PlanPolicy(
            max_critique_rounds=0,
            judge_required=False,
            breaker_required=False,
            persistence_veto_threshold=2,
        ),
        candidate_validator=validate_candidate,
        max_candidate_validation_repairs=1,
    )

    assert outcome.accepted
    assert outcome.candidate_validation_repairs_used == 1
    assert len(planner_backend.invocations) == 2
    assert len(critic_backend.invocations) == 1


def test_plan_rejects_blast_radius_smuggled_with_scope_repair(
    tmp_path: Path,
):
    invalid = json.loads(json.dumps(_DAG_OK))
    invalid_path = "outside/thing.py"
    invalid["tiers"][0]["slices"][0]["directive"][
        "files_in_scope"
    ] = [invalid_path]
    overbroad_repair = json.loads(json.dumps(_DAG_OK))
    overbroad_repair["tiers"][0]["slices"][0]["directive"][
        "blast_radius"
    ] = {"max_files": 99}

    def validate_candidate(candidate):
        path = candidate.tiers[0].slices[0].directive.files_in_scope[0]
        return (
            (_blast_radius_directive_path_finding(path),)
            if path == invalid_path
            else ()
        )

    outcome, planner_backend, critic_backend, _ = _plan_with_scripts(
        _make_spec(),
        Corpus(tmp_path),
        planner=[json.dumps(invalid), json.dumps(overbroad_repair)],
        critic=[_VERDICT_PASS],
        policy=PlanPolicy(
            max_critique_rounds=0,
            judge_required=False,
            breaker_required=False,
            persistence_veto_threshold=2,
        ),
        candidate_validator=validate_candidate,
        max_candidate_validation_repairs=1,
    )

    assert outcome.decision == "rejected"
    assert outcome.status == "planner_contract_failure"
    assert outcome.spec.tier_dag is None
    assert len(planner_backend.invocations) == 2
    assert len(critic_backend.invocations) == 0


def test_plan_allows_parallel_finding_to_repair_creates_paths(
    tmp_path: Path,
):
    invalid = json.loads(json.dumps(_DAG_OK))
    first_slice = invalid["tiers"][0]["slices"][0]
    first_slice["directive"]["files_in_scope"] = []
    first_slice["directive"]["creates_paths"] = ["src/shared.py"]
    second_slice = json.loads(json.dumps(first_slice))
    second_slice["id"] = "s1"
    second_slice["directive"]["slice_id"] = "s1"
    invalid["tiers"][0]["slices"].append(second_slice)

    repaired = json.loads(json.dumps(invalid))
    repaired["tiers"][0]["slices"][1]["directive"][
        "creates_paths"
    ] = ["src/independent.py"]

    def validate_candidate(candidate):
        creates = tuple(
            candidate_slice.directive.creates_paths
            for candidate_slice in candidate.tiers[0].slices
        )
        if creates == (("src/shared.py",), ("src/shared.py",)):
            return (
                _parallel_tier_shared_path_finding("src/shared.py"),
            )
        return ()

    outcome, planner_backend, critic_backend, _ = _plan_with_scripts(
        _make_spec(),
        Corpus(tmp_path),
        planner=[json.dumps(invalid), json.dumps(repaired)],
        critic=[_VERDICT_PASS],
        policy=PlanPolicy(
            max_critique_rounds=0,
            judge_required=False,
            breaker_required=False,
            persistence_veto_threshold=2,
        ),
        candidate_validator=validate_candidate,
        max_candidate_validation_repairs=1,
    )

    assert outcome.accepted
    assert outcome.candidate_validation_repairs_used == 1
    assert len(planner_backend.invocations) == 2
    assert len(critic_backend.invocations) == 1


@pytest.mark.parametrize("smuggle_blast_radius", [False, True])
def test_plan_intent_repair_cannot_smuggle_blast_radius(
    tmp_path: Path,
    smuggle_blast_radius: bool,
):
    invalid = json.loads(json.dumps(_DAG_OK))
    invalid["tiers"][0]["slices"][0]["directive"][
        "intent"
    ] = "delete outside/generated.py"
    repaired = json.loads(json.dumps(_DAG_OK))
    if smuggle_blast_radius:
        repaired["tiers"][0]["slices"][0]["directive"][
            "blast_radius"
        ] = {"max_files": 99}

    def validate_candidate(candidate):
        intent = candidate.tiers[0].slices[0].directive.intent
        return (
            (_deletion_intent_finding(),)
            if intent == "delete outside/generated.py"
            else ()
        )

    outcome, planner_backend, critic_backend, _ = _plan_with_scripts(
        _make_spec(),
        Corpus(tmp_path),
        planner=[json.dumps(invalid), json.dumps(repaired)],
        critic=[_VERDICT_PASS],
        policy=PlanPolicy(
            max_critique_rounds=0,
            judge_required=False,
            breaker_required=False,
            persistence_veto_threshold=2,
        ),
        candidate_validator=validate_candidate,
        max_candidate_validation_repairs=1,
    )

    assert outcome.accepted is not smuggle_blast_radius
    assert outcome.candidate_validation_repairs_used == 1
    assert len(planner_backend.invocations) == 2
    assert len(critic_backend.invocations) == (
        0 if smuggle_blast_radius else 1
    )
    if smuggle_blast_radius:
        assert outcome.status == "planner_contract_failure"
        assert outcome.spec.tier_dag is None


def test_plan_repeated_deterministic_candidate_failure_skips_all_reviews(
    tmp_path: Path,
):
    invalid = json.loads(json.dumps(_DAG_OK))
    invalid["tiers"][0]["slices"][0]["directive"][
        "files_in_scope"
    ] = ["src/phantom.py"]

    def reject_candidate(_candidate):
        return (
            Finding(
                id="missing_files_in_scope__s0__src/phantom.py",
                severity="Critical",
                category="phantom_reference",
                evidence=(
                    Evidence(
                        kind="filesystem_check",
                        location="t0.s0.files_in_scope",
                        excerpt="src/phantom.py does not exist",
                    ),
                ),
                suggested_action="use a grounded path",
                source="deterministic",
            ),
        )

    outcome, planner_backend, critic_backend, judge_backend = (
        _plan_with_scripts(
            _make_spec(),
            Corpus(tmp_path),
            planner=[json.dumps(invalid), json.dumps(invalid)],
            critic=[_VERDICT_PASS],
            judge=[_VERDICT_PASS],
            policy=PlanPolicy(
                max_critique_rounds=0,
                judge_required=True,
                breaker_required=False,
                persistence_veto_threshold=2,
            ),
            candidate_validator=reject_candidate,
            max_candidate_validation_repairs=1,
        )
    )

    assert outcome.decision == "rejected"
    assert outcome.status == "planner_contract_failure"
    assert outcome.candidate_validation_repairs_used == 1
    assert outcome.spec.tier_dag is None
    assert outcome.candidate_dag is not None
    assert len(outcome.spec.verdict_refs) == 2
    assert outcome.cost_usd == pytest.approx(0.02)
    assert len(planner_backend.invocations) == 2
    assert len(critic_backend.invocations) == 0
    assert judge_backend is not None
    assert len(judge_backend.invocations) == 0


def test_candidate_repair_metric_requires_an_actual_planner_attempt(
    tmp_path: Path,
):
    invalid = json.loads(json.dumps(_DAG_OK))
    invalid["tiers"][0]["slices"][0]["directive"][
        "files_in_scope"
    ] = ["src/phantom.py"]

    def reject_candidate(_candidate):
        return (
            Finding(
                id="missing_files_in_scope__s0__src/phantom.py",
                severity="Critical",
                category="phantom_reference",
                evidence=(
                    Evidence(
                        kind="filesystem_check",
                        location="t0.s0.files_in_scope",
                        excerpt="src/phantom.py does not exist",
                    ),
                ),
                suggested_action="correct files_in_scope",
                source="deterministic",
            ),
        )

    outcome, planner_backend, critic_backend, _ = _plan_with_scripts(
        _make_spec(),
        Corpus(tmp_path),
        planner=[json.dumps(invalid), json.dumps(_DAG_OK)],
        critic=[_VERDICT_PASS],
        policy=PlanPolicy(
            max_critique_rounds=0,
            judge_required=False,
            breaker_required=False,
            persistence_veto_threshold=2,
        ),
        candidate_validator=reject_candidate,
        max_candidate_validation_repairs=1,
        budget_usd=0.01,
    )

    assert outcome.status == "budget_exhausted"
    assert outcome.candidate_validation_repairs_used == 0
    assert len(planner_backend.invocations) == 1
    assert len(critic_backend.invocations) == 0


def test_round_exhaustion_names_candidate_validation_correction_truthfully(
    tmp_path: Path,
):
    invalid = json.loads(json.dumps(_DAG_OK))
    invalid["tiers"][0]["slices"][0]["directive"][
        "files_in_scope"
    ] = ["src/phantom.py"]

    def reject_phantom(candidate):
        path = candidate.tiers[0].slices[0].directive.files_in_scope[0]
        if path != "src/phantom.py":
            return ()
        return (
            Finding(
                id="missing_files_in_scope__s0__src/phantom.py",
                severity="Critical",
                category="phantom_reference",
                evidence=(
                    Evidence(
                        kind="filesystem_check",
                        location="t0.s0.files_in_scope",
                        excerpt="src/phantom.py does not exist",
                    ),
                ),
                suggested_action="correct files_in_scope",
                source="deterministic",
            ),
        )

    outcome, planner_backend, critic_backend, _ = _plan_with_scripts(
        _make_spec(),
        Corpus(tmp_path),
        planner=[json.dumps(invalid), json.dumps(_DAG_OK)],
        critic=[_VERDICT_FAIL],
        policy=PlanPolicy(
            max_critique_rounds=0,
            judge_required=False,
            breaker_required=False,
            persistence_veto_threshold=10,
        ),
        candidate_validator=reject_phantom,
        max_candidate_validation_repairs=1,
    )

    assert outcome.status == "rounds_exhausted"
    assert outcome.rounds_used == 2
    assert outcome.candidate_validation_repairs_used == 1
    assert "1 bounded candidate-validation correction attempt(s)" in outcome.reason
    assert "compaction" not in outcome.reason
    assert len(planner_backend.invocations) == 2
    assert len(critic_backend.invocations) == 1


def test_plan_rejects_unrelated_field_change_in_candidate_repair(
    tmp_path: Path,
):
    invalid = json.loads(json.dumps(_DAG_OK))
    invalid["tiers"][0]["slices"][0]["directive"][
        "files_in_scope"
    ] = ["src/phantom.py"]
    overbroad_repair = json.loads(json.dumps(_DAG_OK))
    overbroad_repair["tiers"][0]["slices"][0]["directive"][
        "intent"
    ] = "unrelated semantic rewrite"

    def reject_phantom(candidate):
        path = candidate.tiers[0].slices[0].directive.files_in_scope[0]
        if path != "src/phantom.py":
            return ()
        return (
            Finding(
                id="missing_files_in_scope__s0__src/phantom.py",
                severity="Critical",
                category="phantom_reference",
                evidence=(
                    Evidence(
                        kind="filesystem_check",
                        location="t0.s0.files_in_scope",
                        excerpt="src/phantom.py does not exist",
                    ),
                ),
                suggested_action="correct files_in_scope only",
                source="deterministic",
            ),
        )

    outcome, planner_backend, critic_backend, _ = _plan_with_scripts(
        _make_spec(),
        Corpus(tmp_path),
        planner=[json.dumps(invalid), json.dumps(overbroad_repair)],
        critic=[_VERDICT_PASS],
        policy=PlanPolicy(
            max_critique_rounds=0,
            judge_required=False,
            breaker_required=False,
            persistence_veto_threshold=2,
        ),
        candidate_validator=reject_phantom,
        max_candidate_validation_repairs=1,
    )

    assert outcome.decision == "rejected"
    assert outcome.status == "planner_contract_failure"
    assert outcome.spec.tier_dag is None
    assert len(planner_backend.invocations) == 2
    assert len(critic_backend.invocations) == 0


def test_plan_parse_and_candidate_gates_share_one_repair_allowance(
    tmp_path: Path,
):
    invalid = json.loads(json.dumps(_DAG_OK))
    invalid["tiers"][0]["slices"][0]["directive"][
        "files_in_scope"
    ] = ["src/phantom.py"]

    def reject_phantom(candidate):
        path = candidate.tiers[0].slices[0].directive.files_in_scope[0]
        if path != "src/phantom.py":
            return ()
        return (
            Finding(
                id="missing_files_in_scope__s0__src/phantom.py",
                severity="Critical",
                category="phantom_reference",
                evidence=(
                    Evidence(
                        kind="filesystem_check",
                        location="t0.s0.files_in_scope",
                        excerpt="src/phantom.py does not exist",
                    ),
                ),
                suggested_action="use a grounded path",
                source="deterministic",
            ),
        )

    outcome, planner_backend, critic_backend, judge_backend = (
        _plan_with_scripts(
            _make_spec(),
            Corpus(tmp_path),
            planner=["not JSON", json.dumps(invalid)],
            critic=[_VERDICT_PASS],
            judge=[_VERDICT_PASS],
            policy=PlanPolicy(
                max_critique_rounds=0,
                judge_required=True,
                breaker_required=False,
                persistence_veto_threshold=2,
            ),
            candidate_validator=reject_phantom,
            max_candidate_validation_repairs=1,
        )
    )

    assert outcome.decision == "rejected"
    assert outcome.status == "planner_contract_failure"
    assert outcome.spec.tier_dag is None
    assert len(outcome.spec.verdict_refs) == 2
    assert len(planner_backend.invocations) == 2
    assert len(critic_backend.invocations) == 0
    assert judge_backend is not None
    assert len(judge_backend.invocations) == 0


@pytest.mark.parametrize("mode", ["raise", "wrong_type"])
def test_plan_candidate_validator_failure_is_fail_closed(
    tmp_path: Path,
    mode: str,
):
    def failing_validator(_candidate):
        if mode == "raise":
            raise RuntimeError("validator unavailable")
        return ["not-a-finding"]

    outcome, _, critic_backend, _ = _plan_with_scripts(
        _make_spec(),
        Corpus(tmp_path),
        planner=[json.dumps(_DAG_OK)],
        critic=[_VERDICT_PASS],
        policy=PlanPolicy(
            max_critique_rounds=0,
            judge_required=False,
            breaker_required=False,
            persistence_veto_threshold=2,
        ),
        candidate_validator=failing_validator,
        max_candidate_validation_repairs=1,
    )

    assert outcome.decision == "inconclusive"
    assert outcome.status == "candidate_validation_failed"
    assert outcome.spec.tier_dag is None
    assert len(critic_backend.invocations) == 0


def test_plan_revises_once_then_passes(tmp_path: Path):
    """Round 0 critic fails; round 1 critic passes; final DAG persisted."""
    corpus = Corpus(tmp_path)
    outcome, *_ = _plan_with_scripts(
        _make_spec(), corpus,
        planner=[json.dumps(_DAG_OK), json.dumps(_DAG_OK)],
        critic=[_VERDICT_FAIL, _VERDICT_PASS],
        policy=PlanPolicy(
            max_critique_rounds=1,
            judge_required=False,
            breaker_required=False,
            persistence_veto_threshold=10,  # high — don't fire veto
        ),
    )
    new_spec = outcome.spec
    assert outcome.decision == "accepted"
    assert new_spec.tier_dag is not None
    assert len(new_spec.verdict_refs) == 2  # two critic verdicts


def test_plan_two_revisions_then_passes_both_independent_reviewers(
    tmp_path: Path,
):
    """Every authorizable candidate retains both Critic and Judge review."""

    outcome, planner_backend, critic_backend, judge_backend = (
        _plan_with_scripts(
            _make_spec(),
            Corpus(tmp_path),
            planner=[json.dumps(_DAG_OK)] * 3,
            critic=[_VERDICT_FAIL, _VERDICT_FAIL, _VERDICT_PASS],
            judge=[_VERDICT_PASS] * 3,
            policy=PlanPolicy(
                max_critique_rounds=2,
                judge_required=True,
                breaker_required=False,
                persistence_veto_threshold=10,
            ),
        )
    )

    assert outcome.accepted
    assert outcome.rounds_used == 3
    assert len(planner_backend.invocations) == 3
    assert len(critic_backend.invocations) == 3
    assert judge_backend is not None
    assert len(judge_backend.invocations) == 3
    assert len(outcome.spec.verdict_refs) == 6


def test_plan_judge_runs_when_critic_findings_present(tmp_path: Path):
    """Judge runs when critic has findings and judge_required=True."""
    corpus = Corpus(tmp_path)
    outcome, *_ = _plan_with_scripts(
        _make_spec(), corpus,
        planner=[json.dumps(_DAG_OK), json.dumps(_DAG_OK)],
        critic=[_VERDICT_FAIL, _VERDICT_PASS],
        judge=[_VERDICT_PASS, _VERDICT_PASS],
        policy=PlanPolicy(
            max_critique_rounds=1,
            judge_required=True,
            breaker_required=False,
            persistence_veto_threshold=10,
        ),
    )
    # A required independent Judge runs on every candidate, including when
    # the Critic passes with no findings.
    assert len(outcome.spec.verdict_refs) == 4


def test_plan_review_prompt_compacts_findings_but_preserves_history_indices(
    tmp_path: Path,
):
    corpus = Corpus(tmp_path)
    planner_backend = ScriptedBackend([
        json.dumps(_DAG_OK),
        json.dumps(_DAG_OK),
    ])
    critic_backend = ScriptedBackend([
        _verdict_fail_with_ids("critic-round-zero"),
        _VERDICT_PASS,
    ])
    judge_backend = ScriptedBackend([
        _verdict_fail_with_ids("judge-round-zero"),
        _VERDICT_PASS,
    ])
    calls: list[tuple[str, dict]] = []

    def tracking_review(*args, **kwargs):
        calls.append((kwargs["kind"], dict(kwargs["context"])))
        return assay_review(*args, **kwargs)

    outcome = plan(
        _make_spec(),
        planner_backend=planner_backend,
        critic_backend=critic_backend,
        judge_backend=judge_backend,
        corpus=corpus,
        critic_rubric=_rubric("critic"),
        judge_rubric=_rubric("judge"),
        policy=PlanPolicy(
            max_critique_rounds=1,
            judge_required=True,
            breaker_required=False,
            persistence_veto_threshold=10,
        ),
        review_fn=tracking_review,
    )

    assert outcome.accepted
    assert [kind for kind, _ in calls] == ["critic", "judge", "critic", "judge"]
    expected_context_keys = {
        "spec_intent",
        "spec_constraints",
        "spec_done_criteria",
        "prior_critic_findings",
        "prior_judge_findings",
    }
    assert all(set(context) == expected_context_keys for _, context in calls)
    assert all("prior_findings" not in context for _, context in calls)
    assert json.loads(calls[0][1]["spec_constraints"]) == {
        "schema_version": "assay.plan-review-context.v1",
        "root_constraints": [],
        "effective_caps": {
            # The first candidate anchors the relative inflation bound before
            # review, so the reviewer sees the same effective cap enforced by
            # the post-parse gate rather than the pre-candidate planner hint.
            "hard_max_total_slices": 8,
            "hard_max_total_tiers": None,
            "hard_max_verification_only_empty_scope_slices": None,
        },
    }
    first_judge_history = json.loads(calls[1][1]["prior_critic_findings"])
    assert first_judge_history[-1]["round"] == 0
    assert first_judge_history[-1]["findings"][0]["id"] == "critic-round-zero"
    second_critic_judges = json.loads(calls[2][1]["prior_judge_findings"])
    assert second_critic_judges[-1]["findings"][0]["id"] == "judge-round-zero"
    final_judge_critics = json.loads(calls[3][1]["prior_critic_findings"])
    assert [entry["round"] for entry in final_judge_critics] == [0, 1]
    assert [entry["findings"] for entry in final_judge_critics] == [[], []]
    final_judge_history = json.loads(calls[3][1]["prior_judge_findings"])
    assert final_judge_history[0]["findings"][0]["id"] == "judge-round-zero"
    # All four complete Verdicts remain independently persisted even though
    # resolved finding bodies are absent from later prompt contexts.
    assert len(outcome.spec.verdict_refs) == 4
    assert "critic-round-zero" in planner_backend.invocations[1].user
    assert "judge-round-zero" in planner_backend.invocations[1].user


def test_plan_fresh_judge_reassessment_omits_only_its_own_frontier(
    tmp_path: Path,
):
    """A passing Critic can trigger a fresh, still-mandatory Judge audit."""

    corpus = Corpus(tmp_path)
    planner_backend = ScriptedBackend([
        json.dumps(_DAG_OK),
        json.dumps(_DAG_OK),
    ])
    critic_backend = ScriptedBackend([
        _verdict_fail_with_ids("critic-round-zero"),
        _VERDICT_PASS,
    ])
    judge_backend = ScriptedBackend([
        _verdict_fail_with_ids("judge-round-zero"),
        _VERDICT_PASS,
    ])
    calls: list[tuple[str, dict]] = []

    def tracking_review(*args, **kwargs):
        calls.append((kwargs["kind"], dict(kwargs["context"])))
        return assay_review(*args, **kwargs)

    policy = PlanPolicy(
        max_critique_rounds=1,
        judge_required=True,
        fresh_judge_reassessment_min_prior_rounds=1,
        breaker_required=False,
        persistence_veto_threshold=10,
        max_total_slices=1,
        max_total_tiers=1,
        max_verification_only_empty_scope_slices=0,
        planner_guidance="PRIVATE PRODUCT GUIDANCE",
    )
    outcome = plan(
        dataclasses.replace(_make_spec(), plan_policy=policy),
        planner_backend=planner_backend,
        critic_backend=critic_backend,
        judge_backend=judge_backend,
        corpus=corpus,
        critic_rubric=_rubric("critic"),
        judge_rubric=_rubric("judge"),
        review_fn=tracking_review,
    )

    assert outcome.accepted
    assert [kind for kind, _ in calls] == ["critic", "judge", "critic", "judge"]
    # The prior Judge finding was delivered to the Planner before any prompt
    # softening, so the revised candidate is accountable to that feedback.
    assert "critic-round-zero" in planner_backend.invocations[1].user
    assert "judge-round-zero" in planner_backend.invocations[1].user
    final_judge_context = calls[-1][1]
    assert json.loads(final_judge_context["prior_judge_findings"]) == []
    projected_constraints = json.loads(
        final_judge_context["spec_constraints"]
    )
    assert projected_constraints == {
        "schema_version": "assay.plan-review-context.v1",
        "root_constraints": [],
        "effective_caps": {
            "hard_max_total_slices": 1,
            "hard_max_total_tiers": 1,
            "hard_max_verification_only_empty_scope_slices": 0,
        },
    }
    assert "PRIVATE PRODUCT GUIDANCE" not in final_judge_context[
        "spec_constraints"
    ]
    final_critic_history = json.loads(
        final_judge_context["prior_critic_findings"]
    )
    assert [entry["round"] for entry in final_critic_history] == [0, 1]
    assert [entry["findings"] for entry in final_critic_history] == [[], []]
    # Nothing is erased from durable debate evidence.
    assert len(outcome.spec.verdict_refs) == 4


def test_plan_fresh_judge_reassessment_still_fails_closed_on_revise(
    tmp_path: Path,
):
    """A delayed blind re-audit cannot turn a new Judge blocker into pass."""

    calls: list[tuple[str, dict]] = []

    def tracking_review(*args, **kwargs):
        calls.append((kwargs["kind"], dict(kwargs["context"])))
        return assay_review(*args, **kwargs)

    outcome, planner_backend, critic_backend, judge_backend = (
        _plan_with_scripts(
            _make_spec(),
            Corpus(tmp_path),
            planner=[json.dumps(_DAG_OK)] * 4,
            critic=[
                _verdict_fail_with_ids("critic-stable"),
                _verdict_fail_with_ids("critic-stable"),
                _verdict_fail_with_ids("critic-stable"),
                _review_response(
                    "pass",
                    [_review_finding("critic-stable", severity="Low")],
                ),
            ],
            judge=[
                _verdict_fail_with_ids("judge-stable"),
                _verdict_fail_with_ids("judge-stable"),
                _verdict_fail_with_ids("judge-stable"),
                _verdict_fail_with_ids("judge-fresh-untargeted"),
            ],
            policy=PlanPolicy(
                max_critique_rounds=3,
                judge_required=True,
                fresh_judge_reassessment_min_prior_rounds=3,
                breaker_required=False,
                persistence_veto_threshold=10,
            ),
            review_fn=tracking_review,
        )
    )

    assert outcome.decision == "inconclusive"
    assert outcome.status == "rounds_exhausted"
    assert outcome.spec.tier_dag is None
    assert outcome.candidate_dag is not None
    assert len(planner_backend.invocations) == 4
    assert len(critic_backend.invocations) == 4
    assert judge_backend is not None
    assert len(judge_backend.invocations) == 4
    assert len(outcome.spec.verdict_refs) == 8
    assert "judge-stable" in planner_backend.invocations[3].user
    # Prior Judge feedback remains visible until the configured threshold and
    # Critic-pass conjunction is reached.
    assert json.loads(calls[3][1]["prior_judge_findings"])
    assert json.loads(calls[5][1]["prior_judge_findings"])
    assert json.loads(calls[-1][1]["prior_judge_findings"]) == []
    final_critic_history = json.loads(
        calls[-1][1]["prior_critic_findings"]
    )
    assert final_critic_history[-1]["findings"][0]["id"] == "critic-stable"
    assert final_critic_history[-1]["findings"][0]["severity"] == "Low"


def test_plan_fresh_judge_reassessment_counts_only_conclusive_rounds(
    tmp_path: Path,
):
    """Inconclusive Judge attempts neither unlock nor consume the escape hatch."""

    calls: list[tuple[str, dict]] = []

    def tracking_review(*args, **kwargs):
        calls.append((kwargs["kind"], dict(kwargs["context"])))
        return assay_review(*args, **kwargs)

    outcome, _, _, _ = _plan_with_scripts(
        _make_spec(),
        Corpus(tmp_path),
        planner=[json.dumps(_DAG_OK)] * 5,
        critic=[
            _verdict_fail_with_ids("critic-stable"),
            _verdict_fail_with_ids("critic-stable"),
            _verdict_fail_with_ids("critic-stable"),
            _verdict_fail_with_ids("critic-stable"),
            _VERDICT_PASS,
        ],
        judge=[
            _INVALID_REVIEW,
            _verdict_fail_with_ids("judge-stable"),
            _INVALID_REVIEW,
            _verdict_fail_with_ids("judge-stable"),
            _VERDICT_PASS,
        ],
        policy=PlanPolicy(
            max_critique_rounds=4,
            judge_required=True,
            fresh_judge_reassessment_min_prior_rounds=2,
            breaker_required=False,
            persistence_veto_threshold=10,
            max_judge_failures=3,
        ),
        review_fn=tracking_review,
    )

    assert outcome.accepted
    assert len(outcome.spec.verdict_refs) == 10
    # Before the second conclusive Judge verdict, two inconclusive attempts
    # plus one revise must not satisfy the threshold.
    assert json.loads(calls[7][1]["prior_judge_findings"])
    # After the second revise is delivered to the Planner and the Critic
    # passes its revision, the one-shot fresh reassessment becomes eligible.
    assert json.loads(calls[9][1]["prior_judge_findings"]) == []


@pytest.mark.parametrize(
    ("final_judge", "expected_decision", "expected_status"),
    [
        (_VERDICT_PASS, "accepted", "accepted"),
        (
            _verdict_fail_with_ids("judge-stable"),
            "rejected",
            "persistence_veto",
        ),
    ],
)
def test_plan_fresh_judge_reassessment_precedes_product_persistence_veto(
    tmp_path: Path,
    final_judge: str,
    expected_decision: str,
    expected_status: str,
):
    """DeepSWE's 2/3 thresholds permit one fresh but still fail-closed audit."""

    calls: list[tuple[str, dict]] = []

    def tracking_review(*args, **kwargs):
        calls.append((kwargs["kind"], dict(kwargs["context"])))
        return assay_review(*args, **kwargs)

    outcome, _, _, _ = _plan_with_scripts(
        _make_spec(),
        Corpus(tmp_path),
        planner=[json.dumps(_DAG_OK)] * 3,
        critic=[
            _verdict_fail_with_ids("critic-stable"),
            _verdict_fail_with_ids("critic-stable"),
            _VERDICT_PASS,
        ],
        judge=[
            _verdict_fail_with_ids("judge-stable"),
            _verdict_fail_with_ids("judge-stable"),
            final_judge,
        ],
        policy=PlanPolicy(
            max_critique_rounds=2,
            judge_required=True,
            fresh_judge_reassessment_min_prior_rounds=2,
            breaker_required=False,
            persistence_veto_threshold=3,
        ),
        review_fn=tracking_review,
    )

    assert outcome.decision == expected_decision
    assert outcome.status == expected_status
    assert json.loads(calls[-1][1]["prior_judge_findings"]) == []
    assert len(outcome.spec.verdict_refs) == 6


def test_plan_fresh_judge_pass_still_runs_weighted_backstop(tmp_path: Path):
    """Blind re-audit changes context, never current-verdict veto policy."""

    stable = Finding(
        id="stable",
        severity="High",
        category="correctness",
        evidence=(),
        suggested_action="repair the candidate",
        source="llm",
        disposition="confirmed",
    )
    current_critical = Finding(
        id="fresh-critical",
        severity="Critical",
        category="correctness",
        evidence=(),
        suggested_action="do not execute this candidate",
        source="llm",
        disposition="confirmed",
    )
    scripted_calls, scripted_review = _scripted_typed_review([
        ("revise", (stable,)),
        ("revise", (stable,)),
        ("pass", ()),
        ("pass", (current_critical,)),
    ])
    contexts: list[tuple[str, dict]] = []

    def tracking_review(*args, **kwargs):
        contexts.append((kwargs["kind"], dict(kwargs["context"])))
        return scripted_review(*args, **kwargs)

    outcome, _, _, _ = _plan_with_scripts(
        _make_spec(),
        Corpus(tmp_path),
        planner=[json.dumps(_DAG_OK)] * 2,
        critic=[],
        judge=[],
        policy=PlanPolicy(
            max_critique_rounds=1,
            judge_required=True,
            fresh_judge_reassessment_min_prior_rounds=1,
            breaker_required=False,
            persistence_veto_threshold=10,
        ),
        review_fn=tracking_review,
    )

    assert outcome.decision == "rejected"
    assert outcome.status == "weighted_severity_veto"
    assert outcome.spec.tier_dag is None
    assert outcome.candidate_dag is not None
    assert scripted_calls == ["critic", "judge", "critic", "judge"]
    assert json.loads(contexts[-1][1]["prior_judge_findings"]) == []


def test_plan_fresh_judge_reassessment_is_one_shot(tmp_path: Path):
    """A fresh blocker restores ordinary Judge history on the next round."""

    calls: list[tuple[str, dict]] = []

    def tracking_review(*args, **kwargs):
        calls.append((kwargs["kind"], dict(kwargs["context"])))
        return assay_review(*args, **kwargs)

    outcome, planner_backend, _, _ = _plan_with_scripts(
        _make_spec(),
        Corpus(tmp_path),
        planner=[json.dumps(_DAG_OK)] * 5,
        critic=[
            _verdict_fail_with_ids("critic-stable"),
            _verdict_fail_with_ids("critic-stable"),
            _verdict_fail_with_ids("critic-stable"),
            _VERDICT_PASS,
            _VERDICT_PASS,
        ],
        judge=[
            _verdict_fail_with_ids("judge-stable"),
            _verdict_fail_with_ids("judge-stable"),
            _verdict_fail_with_ids("judge-stable"),
            _verdict_fail_with_ids("judge-fresh-blocker"),
            _verdict_fail_with_ids("judge-still-blocking"),
        ],
        policy=PlanPolicy(
            max_critique_rounds=4,
            judge_required=True,
            fresh_judge_reassessment_min_prior_rounds=3,
            breaker_required=False,
            persistence_veto_threshold=10,
        ),
        review_fn=tracking_review,
    )

    assert outcome.decision == "inconclusive"
    assert outcome.status == "rounds_exhausted"
    blind_judge_context = calls[7][1]
    later_judge_context = calls[9][1]
    assert json.loads(blind_judge_context["prior_judge_findings"]) == []
    restored_frontier = json.loads(
        later_judge_context["prior_judge_findings"]
    )
    assert restored_frontier[-1]["findings"][0]["id"] == (
        "judge-fresh-blocker"
    )
    assert "judge-fresh-blocker" in planner_backend.invocations[4].user
    assert len(outcome.spec.verdict_refs) == 10


@pytest.mark.parametrize(
    ("debits", "accepted"),
    [
        *((order, True) for order in itertools.permutations((2.2416, 2.13348, 0.62492))),
        # One cached token either side of the limit.
        ((2.2416, 2.13348, 0.6249196), True),
        ((2.2416, 2.13348, 0.6249204), False),
    ],
)
def test_plan_budget_tracks_each_debit_independently_of_order(
    tmp_path: Path, debits: tuple[float, ...], accepted: bool,
):
    outcome, planner, critic, judge = _plan_with_scripts(
        _make_spec(), Corpus(tmp_path),
        planner=[{"final": json.dumps(_DAG_OK), "cost": debits[0]}],
        critic=[{"final": _VERDICT_PASS, "cost": debits[1]}],
        judge=[{"final": _VERDICT_PASS, "cost": debits[2]}],
        policy=PlanPolicy(max_critique_rounds=0, judge_required=True),
        budget_usd=5.0,
    )
    remaining = Decimal(5)
    for backend, debit in zip((planner, critic, judge), debits, strict=True):
        (call,) = backend.invocations
        assert call.budget_usd == float(remaining)
        remaining -= Decimal(str(debit))
    assert outcome.status == ("accepted" if accepted else "budget_exhausted")
    assert outcome.decision == ("accepted" if accepted else "inconclusive")
    assert (outcome.spec.tier_dag is not None) == accepted
    assert outcome.cost_usd == math.fsum(debits)


def test_plan_exact_exhaustion_before_judge_prevents_dispatch(tmp_path: Path):
    outcome, _, critic, judge = _plan_with_scripts(
        _make_spec(), Corpus(tmp_path),
        planner=[{"final": json.dumps(_DAG_OK), "cost": 2.2416}],
        critic=[{"final": _VERDICT_PASS, "cost": 2.7584}],
        judge=[],
        policy=PlanPolicy(max_critique_rounds=0, judge_required=True),
        budget_usd=5.0,
    )
    assert critic.invocations[0].budget_usd == 2.7584
    assert judge.invocations == []
    assert outcome.status == "budget_exhausted"
    assert outcome.spec.tier_dag is None


def test_plan_tiny_debit_cannot_authorize_the_full_limit_again(tmp_path: Path):
    outcome, _, critic, _ = _plan_with_scripts(
        _make_spec(), Corpus(tmp_path),
        planner=[{"final": json.dumps(_DAG_OK), "cost": 1e-16}],
        critic=[{"final": _VERDICT_PASS, "cost": 5.0}],
        policy=PlanPolicy(max_critique_rounds=0, judge_required=False),
        budget_usd=5.0,
    )
    assert critic.invocations[0].budget_usd == math.nextafter(5.0, 0.0)
    # The reported total rounds to the limit but the final debit exceeded it.
    assert outcome.cost_usd == 5.0
    assert outcome.status == "budget_exhausted"
    assert outcome.spec.tier_dag is None


@pytest.mark.parametrize("cost", [-1, True, "0.1", float("inf"), float("nan")])
def test_capped_plan_rejects_malformed_planner_cost_before_review(
    tmp_path: Path, cost: object,
):
    planner = ScriptedBackend([{
        "final": json.dumps(_DAG_OK),
        "usage": Usage(1, 2, cost),
        "completeness": ExecutionCompleteness(cost_complete=False),
    }])
    critic = ScriptedBackend([])
    judge = ScriptedBackend([])
    with pytest.raises(ValueError, match="budget debit"):
        plan(
            _make_spec(), planner_backend=planner, critic_backend=critic,
            judge_backend=judge, corpus=Corpus(tmp_path),
            critic_rubric=_rubric("critic"), judge_rubric=_rubric("judge"),
            budget_usd=5.0,
        )
    assert len(planner.invocations) == 1
    assert critic.invocations == judge.invocations == []


def test_plan_does_not_start_critic_after_planner_consumes_budget(tmp_path: Path):
    planner_backend = ScriptedBackend([{
        "final": json.dumps(_DAG_OK),
        "cost": 0.01,
    }])
    critic_backend = ScriptedBackend([_VERDICT_PASS])
    outcome = plan(
        _make_spec(),
        planner_backend=planner_backend,
        critic_backend=critic_backend,
        judge_backend=None,
        corpus=Corpus(tmp_path),
        critic_rubric=_rubric("critic"),
        policy=PlanPolicy(
            max_critique_rounds=0,
            judge_required=False,
            breaker_required=False,
            persistence_veto_threshold=10,
        ),
        budget_usd=0.01,
    )

    assert outcome.decision == "inconclusive"
    assert outcome.status == "budget_exhausted"
    assert len(critic_backend.invocations) == 0


@pytest.mark.parametrize(
    ("error", "expected_status"),
    [
        (
            BudgetExhausted(spent_usd=0.01, limit_usd=0.01),
            "budget_exhausted",
        ),
        (ExternalCancellation(message="cancelled"), "cancelled"),
        (ContentRejected(message="denied"), "hard_fail_content_rejected"),
        (MaxTurnsExceeded(message="turn cap"), "hard_fail_max_turns"),
        (
            IncompleteEvidence(
                missing=("terminal_complete",),
                message="terminal evidence missing",
            ),
            "planner_protocol_failure",
        ),
    ],
)
def test_plan_never_retries_terminal_backend_stop(
    tmp_path: Path,
    error,
    expected_status: str,
):
    planner_backend = ScriptedBackend([
        {"error": error, "cost": 0.01},
        json.dumps(_DAG_OK),
    ])
    critic_backend = ScriptedBackend([_VERDICT_PASS])

    outcome = plan(
        _make_spec(),
        planner_backend=planner_backend,
        critic_backend=critic_backend,
        judge_backend=None,
        corpus=Corpus(tmp_path),
        critic_rubric=_rubric("critic"),
        policy=PlanPolicy(
            max_critique_rounds=1,
            judge_required=False,
            breaker_required=False,
            persistence_veto_threshold=10,
        ),
    )

    assert outcome.status == expected_status
    assert outcome.decision == "inconclusive"
    assert outcome.cost_usd == pytest.approx(0.01)
    assert len(planner_backend.invocations) == 1
    assert len(critic_backend.invocations) == 0


def test_planner_backend_error_status_is_one_rule():
    """One rule names a planning attempt that ended on a typed backend error.

    A retriable error that is not a cancellation is a lost call; every other
    error ends planning at once under its own status. A caller that joins
    several independent attempts applies the same rule to each of them.
    """
    from assay.primitives.plan import _planner_backend_error_status

    cases = [
        (TransportError(message="reset"), "planner_infrastructure_failure"),
        (
            TransportError(message="refused", retriable=False),
            "planner_protocol_failure",
        ),
        (BudgetExhausted(spent_usd=0.01, limit_usd=0.01), "budget_exhausted"),
        (ExternalCancellation(message="cancelled"), "cancelled"),
        (ContentRejected(message="denied"), "hard_fail_content_rejected"),
        (MaxTurnsExceeded(message="turn cap"), "hard_fail_max_turns"),
        (
            IncompleteEvidence(missing=("terminal_complete",)),
            "planner_protocol_failure",
        ),
        (StaleConversation(message="unknown handle"), "planner_protocol_failure"),
    ]

    assert [_planner_backend_error_status(error) for error, _ in cases] == [
        status for _, status in cases
    ]


def test_plan_requires_independent_backends_and_mandatory_judge(tmp_path: Path):
    corpus = Corpus(tmp_path)
    shared = ScriptedBackend([])
    policy = PlanPolicy(
        max_critique_rounds=0,
        judge_required=True,
        breaker_required=False,
        persistence_veto_threshold=2,
    )
    with pytest.raises(ValueError, match="judge_rubric"):
        plan(
            _make_spec(),
            planner_backend=ScriptedBackend([]),
            critic_backend=ScriptedBackend([]),
            judge_backend=None,
            corpus=corpus,
            critic_rubric=_rubric("critic"),
            policy=policy,
        )
    with pytest.raises(ValueError, match="independent"):
        plan(
            _make_spec(),
            planner_backend=shared,
            critic_backend=shared,
            judge_backend=ScriptedBackend([]),
            corpus=corpus,
            critic_rubric=_rubric("critic"),
            judge_rubric=_rubric("judge"),
            policy=policy,
        )


def test_plan_judge_reject_never_attaches_candidate(tmp_path: Path):
    reject = _review_response("reject", [_review_finding("fundamental")])
    outcome, *_ = _plan_with_scripts(
        _make_spec(), Corpus(tmp_path),
        planner=[json.dumps(_DAG_OK)],
        critic=[_VERDICT_PASS],
        judge=[reject],
        policy=PlanPolicy(
            max_critique_rounds=0,
            judge_required=True,
            breaker_required=False,
            persistence_veto_threshold=2,
        ),
    )
    assert outcome.decision == "rejected"
    assert outcome.spec.tier_dag is None
    assert outcome.candidate_dag is not None


def test_plan_persistence_veto_short_circuits(tmp_path: Path):
    """A finding surviving threshold rounds triggers an early veto exit."""
    corpus = Corpus(tmp_path)
    outcome, planner_backend, critic_backend, _ = _plan_with_scripts(
        _make_spec(), corpus,
        planner=[json.dumps(_DAG_OK), json.dumps(_DAG_OK)],
        critic=[_VERDICT_FAIL, _VERDICT_FAIL],
        policy=PlanPolicy(
            max_critique_rounds=5,  # plenty of headroom
            judge_required=False,
            breaker_required=False,
            persistence_veto_threshold=2,
        ),
    )
    # Loop exited after the second critic round.
    assert len(planner_backend.invocations) == 2
    assert len(critic_backend.invocations) == 2
    assert outcome.decision == "rejected"
    assert outcome.spec.tier_dag is None
    assert outcome.candidate_dag is not None


def test_plan_persistence_uses_judge_target_closure_frontier(tmp_path: Path):
    critic_blocker = _review_response(
        "revise", [_review_finding("too-broad")]
    )
    judge_closure = _review_response(
        "pass",
        [_review_finding(
            "closure",
            disposition="addressed",
            targets=(
                "prior:critic:0:sha256-" + "a" * 64 + ":too-broad",
            ),
        )],
    )
    outcome, planner_backend, critic_backend, judge_backend = _plan_with_scripts(
        _make_spec(),
        Corpus(tmp_path),
        planner=[json.dumps(_DAG_OK), json.dumps(_DAG_OK)],
        critic=[critic_blocker, _VERDICT_PASS],
        judge=[judge_closure, _VERDICT_PASS],
        policy=PlanPolicy(
            max_critique_rounds=1,
            judge_required=True,
            persistence_veto_threshold=1,
        ),
    )

    assert outcome.accepted
    assert len(planner_backend.invocations) == 2
    assert len(critic_backend.invocations) == 2
    assert judge_backend is not None
    assert len(judge_backend.invocations) == 2


def test_plan_persistence_veto_survives_finding_id_rename(tmp_path: Path):
    first = _review_response(
        "revise", [_review_finding("broad-old", location="t0:s0")]
    )
    renamed = _review_response(
        "revise", [_review_finding("broad-renamed", location="t0:s0")]
    )
    outcome, planner_backend, critic_backend, _ = _plan_with_scripts(
        _make_spec(),
        Corpus(tmp_path),
        planner=[json.dumps(_DAG_OK), json.dumps(_DAG_OK)],
        critic=[first, renamed],
        policy=PlanPolicy(
            max_critique_rounds=5,
            judge_required=False,
            persistence_veto_threshold=2,
        ),
    )

    assert outcome.decision == "rejected"
    assert outcome.status == "persistence_veto"
    assert "broad-renamed" in outcome.reason
    assert len(planner_backend.invocations) == 2
    assert len(critic_backend.invocations) == 2


def test_plan_persistence_does_not_merge_same_id_different_defects(
    tmp_path: Path,
):
    first = _review_response(
        "revise", [_review_finding("reused-id", location="t0:s0")]
    )
    distinct = _review_response(
        "revise", [_review_finding("reused-id", location="t1:s1")]
    )
    outcome, planner_backend, critic_backend, _ = _plan_with_scripts(
        _make_spec(),
        Corpus(tmp_path),
        planner=[json.dumps(_DAG_OK), json.dumps(_DAG_OK)],
        critic=[first, distinct],
        policy=PlanPolicy(
            max_critique_rounds=1,
            judge_required=False,
            persistence_veto_threshold=2,
        ),
    )

    assert outcome.decision == "inconclusive"
    assert outcome.status == "rounds_exhausted"
    assert len(planner_backend.invocations) == 2
    assert len(critic_backend.invocations) == 2


def test_plan_resolved_finding_resets_persistence_before_acceptance(
    tmp_path: Path,
):
    """An addressed prior defect is audit history, not a surviving defect."""

    addressed = _review_response(
        "pass",
        [_review_finding("f1", severity="Critical", disposition="addressed")],
    )
    outcome, planner_backend, critic_backend, _ = _plan_with_scripts(
        _make_spec(),
        Corpus(tmp_path),
        planner=[json.dumps(_DAG_OK), json.dumps(_DAG_OK)],
        critic=[_VERDICT_FAIL, addressed],
        policy=PlanPolicy(
            max_critique_rounds=1,
            judge_required=False,
            breaker_required=False,
            persistence_veto_threshold=2,
        ),
    )

    assert outcome.accepted
    assert len(planner_backend.invocations) == 2
    assert len(critic_backend.invocations) == 2


def test_plan_13033_style_addressed_critical_judge_findings_do_not_veto(
    tmp_path: Path,
):
    """Resolved Critical history cannot trip persistence or weighted vetoes."""

    resolved_critical_findings = [
        _review_finding(
            "prior-critical-1",
            severity="Critical",
            disposition="addressed",
        ),
        _review_finding(
            "prior-critical-2",
            severity="Critical",
            disposition="addressed",
        ),
    ]
    judge_pass = _review_response("pass", resolved_critical_findings)
    outcome, _, _, judge_backend = _plan_with_scripts(
        _make_spec(),
        Corpus(tmp_path),
        planner=[json.dumps(_DAG_OK)],
        critic=[_VERDICT_PASS],
        judge=[judge_pass],
        policy=PlanPolicy(
            max_critique_rounds=0,
            judge_required=True,
            breaker_required=False,
            # Either old bug would reject this round immediately.
            persistence_veto_threshold=1,
            judge_veto_weighted_threshold=10.0,
        ),
    )

    assert outcome.accepted
    assert outcome.status == "accepted"
    assert judge_backend is not None
    assert len(judge_backend.invocations) == 1


def test_plan_returns_unchanged_on_unparseable_planner(tmp_path: Path):
    corpus = Corpus(tmp_path)
    # max_critique_rounds=1 means the planner runs round 0 + one
    # retry-with-rebuke round on parse failure. Script both so the
    # loop exhausts cleanly and the primitive bails to "no DAG".
    spec = _make_spec()
    outcome, *_ = _plan_with_scripts(
        spec, corpus,
        planner=["not json at all", "still not json after the rebuke"],
        critic=[],
        policy=PlanPolicy(
            max_critique_rounds=1,
            judge_required=False,
            breaker_required=False,
            persistence_veto_threshold=2,
        ),
    )
    new_spec = outcome.spec
    # Planner ran the full retry budget and bailed without a parseable
    # DAG. It stamps a lifecycle event recording the failed attempt
    # (audit trail), so the returned Spec is a fresh version with no
    # tier_dag — not identity-equal to the input.
    assert new_spec.tier_dag is None
    assert outcome.decision == "inconclusive"
    assert any(
        ref for ref in new_spec.lifecycle_event_refs
    )  # at least one lifecycle event recording the attempt


def test_plan_max_rounds_exhausted(tmp_path: Path):
    """Exhaustion preserves a diagnostic candidate but never executes it."""
    corpus = Corpus(tmp_path)
    outcome, *_ = _plan_with_scripts(
        _make_spec(), corpus,
        planner=[json.dumps(_DAG_OK), json.dumps(_DAG_OK)],
        critic=[_VERDICT_FAIL, _VERDICT_FAIL],
        policy=PlanPolicy(
            max_critique_rounds=1,  # rounds = 1+1 = 2
            judge_required=False,
            breaker_required=False,
            persistence_veto_threshold=10,
        ),
    )
    assert outcome.decision == "inconclusive"
    assert outcome.spec.tier_dag is None
    assert outcome.candidate_dag is not None
    assert len(outcome.spec.verdict_refs) == 2


def test_plan_critic_failure_limit_stops_consecutive_inconclusive_reviews(
    tmp_path: Path,
):
    """Critic parse/backend/schema failures cannot consume every plan round."""
    outcome, planner_backend, critic_backend, _ = _plan_with_scripts(
        _make_spec(), Corpus(tmp_path),
        planner=[json.dumps(_DAG_OK)] * 2,
        critic=[_INVALID_REVIEW] * 2,
        policy=PlanPolicy(
            max_critique_rounds=5,
            judge_required=False,
            breaker_required=False,
            persistence_veto_threshold=99,
            max_critic_failures=2,
        ),
    )

    assert outcome.decision == "inconclusive"
    assert outcome.status == "critic_failures_exhausted"
    assert outcome.rounds_used == 2
    assert outcome.final_critic_decision == "inconclusive"
    assert outcome.spec.tier_dag is None
    assert outcome.candidate_dag is not None
    assert len(planner_backend.invocations) == 2
    assert len(critic_backend.invocations) == 2


def test_plan_conclusive_critic_decision_resets_failure_count(tmp_path: Path):
    outcome, planner_backend, critic_backend, _ = _plan_with_scripts(
        _make_spec(), Corpus(tmp_path),
        planner=[json.dumps(_DAG_OK)] * 4,
        critic=[
            _INVALID_REVIEW,
            _VERDICT_FAIL,
            _INVALID_REVIEW,
            _VERDICT_PASS,
        ],
        policy=PlanPolicy(
            max_critique_rounds=3,
            judge_required=False,
            breaker_required=False,
            persistence_veto_threshold=99,
            max_critic_failures=2,
        ),
    )

    assert outcome.decision == "accepted"
    assert outcome.status == "accepted"
    assert len(planner_backend.invocations) == 4
    assert len(critic_backend.invocations) == 4


def test_plan_judge_failure_limit_stops_consecutive_inconclusive_reviews(
    tmp_path: Path,
):
    outcome, planner_backend, critic_backend, judge_backend = _plan_with_scripts(
        _make_spec(), Corpus(tmp_path),
        planner=[json.dumps(_DAG_OK)] * 2,
        critic=[_VERDICT_PASS] * 2,
        judge=[_INVALID_REVIEW] * 2,
        policy=PlanPolicy(
            max_critique_rounds=5,
            judge_required=True,
            breaker_required=False,
            persistence_veto_threshold=99,
            max_judge_failures=2,
        ),
    )

    assert outcome.decision == "inconclusive"
    assert outcome.status == "judge_failures_exhausted"
    assert outcome.rounds_used == 2
    assert outcome.final_critic_decision == "pass"
    assert outcome.final_judge_decision == "inconclusive"
    assert outcome.spec.tier_dag is None
    assert outcome.candidate_dag is not None
    assert len(planner_backend.invocations) == 2
    assert len(critic_backend.invocations) == 2
    assert judge_backend is not None
    assert len(judge_backend.invocations) == 2


def test_plan_conclusive_judge_decision_resets_failure_count(tmp_path: Path):
    outcome, planner_backend, critic_backend, judge_backend = _plan_with_scripts(
        _make_spec(), Corpus(tmp_path),
        planner=[json.dumps(_DAG_OK)] * 4,
        critic=[_VERDICT_PASS] * 4,
        judge=[
            _INVALID_REVIEW,
            _VERDICT_FAIL,
            _INVALID_REVIEW,
            _VERDICT_PASS,
        ],
        policy=PlanPolicy(
            max_critique_rounds=3,
            judge_required=True,
            breaker_required=False,
            persistence_veto_threshold=99,
            max_judge_failures=2,
        ),
    )

    assert outcome.decision == "accepted"
    assert outcome.status == "accepted"
    assert len(planner_backend.invocations) == 4
    assert len(critic_backend.invocations) == 4
    assert judge_backend is not None
    assert len(judge_backend.invocations) == 4


def test_plan_no_inflation_when_round_zero_only(tmp_path: Path):
    """First-round critic findings can never be inflation — guard stays silent."""
    corpus = Corpus(tmp_path)
    outcome, *_ = _plan_with_scripts(
        _make_spec(), corpus,
        planner=[json.dumps(_DAG_OK)],
        critic=[_verdict_fail_with_ids("f1", "f2")],
        policy=PlanPolicy(
            max_critique_rounds=0,
            judge_required=False,
            breaker_required=False,
            persistence_veto_threshold=10,
        ),
    )
    # Only the critic verdict — no synthetic inflation verdict appended.
    assert len(outcome.spec.verdict_refs) == 1


def _staged_verdicts(corpus: Corpus, outcome) -> list[Verdict]:
    return [
        corpus.get_record(ref, as_type=Verdict)
        for ref in outcome.spec.verdict_refs
    ]


def test_plan_no_inflation_when_first_critic_review_follows_failed_planner_round(
    tmp_path: Path,
):
    """The attempt index also counts attempts that never reached the Critic."""
    corpus = Corpus(tmp_path)
    outcome, planner_backend, critic_backend, _ = _plan_with_scripts(
        _make_spec(), corpus,
        planner=["not json", json.dumps(_DAG_OK)],
        critic=[_verdict_fail_with_ids("f1", "f2")],
        policy=PlanPolicy(
            max_critique_rounds=1,
            judge_required=False,
            breaker_required=False,
            persistence_veto_threshold=10,
        ),
    )

    assert len(planner_backend.invocations) == 2
    assert len(critic_backend.invocations) == 1
    assert [v.kind for v in _staged_verdicts(corpus, outcome)] == ["critic"]


def test_plan_inflation_counts_only_findings_added_after_first_critic_review(
    tmp_path: Path,
):
    corpus = Corpus(tmp_path)
    outcome, *_ = _plan_with_scripts(
        _make_spec(), corpus,
        planner=["not json", json.dumps(_DAG_OK), json.dumps(_DAG_OK)],
        critic=[
            _verdict_fail_with_ids("f1"),
            _verdict_fail_with_ids("f1", "f2"),
        ],
        policy=PlanPolicy(
            max_critique_rounds=2,
            judge_required=False,
            breaker_required=False,
            persistence_veto_threshold=10,
        ),
    )

    verdicts = _staged_verdicts(corpus, outcome)
    assert [v.kind for v in verdicts] == ["critic", "critic", "inflation"]
    assert [f.evidence[0].excerpt for f in verdicts[-1].findings] == ["f2"]


def test_plan_no_inflation_when_first_conclusive_critic_review_follows_inconclusive(
    tmp_path: Path,
):
    """A Critic reply without a verdict is not a prior review of a candidate."""
    corpus = Corpus(tmp_path)
    outcome, *_ = _plan_with_scripts(
        _make_spec(), corpus,
        planner=[json.dumps(_DAG_OK), json.dumps(_DAG_OK)],
        critic=[_INVALID_REVIEW, _verdict_fail_with_ids("f1", "f2")],
        policy=PlanPolicy(
            max_critique_rounds=1,
            judge_required=False,
            breaker_required=False,
            persistence_veto_threshold=10,
            max_critic_failures=3,
        ),
    )

    verdicts = _staged_verdicts(corpus, outcome)
    assert [(v.kind, v.decision) for v in verdicts] == [
        ("critic", "inconclusive"),
        ("critic", "revise"),
    ]


def test_plan_no_inflation_when_findings_persist(tmp_path: Path):
    """Same finding ids round-over-round → no inflation; only persistence."""
    corpus = Corpus(tmp_path)
    outcome, *_ = _plan_with_scripts(
        _make_spec(), corpus,
        planner=[json.dumps(_DAG_OK), json.dumps(_DAG_OK)],
        critic=[
            _verdict_fail_with_ids("f1"),
            _verdict_fail_with_ids("f1"),
        ],
        policy=PlanPolicy(
            max_critique_rounds=1,
            judge_required=False,
            breaker_required=False,
            persistence_veto_threshold=10,
        ),
    )
    # Two critic verdicts, no inflation Verdict.
    assert len(outcome.spec.verdict_refs) == 2


def test_plan_no_inflation_when_same_semantic_finding_is_renamed(tmp_path: Path):
    """Model-generated ids may change without creating a new defect lineage."""

    first = _review_response(
        "revise", [_review_finding("old-name", location="t0:s0")]
    )
    renamed = _review_response(
        "revise", [_review_finding("new-name", location="t0:s0")]
    )
    outcome, *_ = _plan_with_scripts(
        _make_spec(),
        Corpus(tmp_path),
        planner=[json.dumps(_DAG_OK), json.dumps(_DAG_OK)],
        critic=[first, renamed],
        policy=PlanPolicy(
            max_critique_rounds=1,
            judge_required=False,
            persistence_veto_threshold=10,
        ),
    )

    assert len(outcome.spec.verdict_refs) == 2


def test_plan_inflation_when_revision_adds_new_id(tmp_path: Path):
    """Round 1 introduces a finding id absent in round 0 → inflation Verdict."""
    corpus = Corpus(tmp_path)
    outcome, *_ = _plan_with_scripts(
        _make_spec(), corpus,
        planner=[json.dumps(_DAG_OK), json.dumps(_DAG_OK)],
        critic=[
            _verdict_fail_with_ids("f1"),
            _verdict_fail_with_ids("f1", "f2"),
        ],
        policy=PlanPolicy(
            max_critique_rounds=1,
            judge_required=False,
            breaker_required=False,
            persistence_veto_threshold=10,
        ),
    )
    # 2 critic + 1 synthetic inflation Verdict = 3 refs.
    assert len(outcome.spec.verdict_refs) == 3


def test_plan_inflation_when_first_critic_review_had_no_active_finding(
    tmp_path: Path,
):
    """An earlier Critic verdict arms the guard, not an earlier finding.

    The Critic passes the first candidate without a finding and the Judge
    asks for a revision. The finding the Critic then adds on the revised
    candidate is stamped, although no Critic finding was seen before it.
    """
    corpus = Corpus(tmp_path)
    judge_revise = _review_response("revise", [_review_finding("j1")])
    outcome, *_ = _plan_with_scripts(
        _make_spec(), corpus,
        planner=[json.dumps(_DAG_OK), json.dumps(_DAG_OK)],
        critic=[_VERDICT_PASS, _verdict_fail_with_ids("f1")],
        judge=[judge_revise, judge_revise],
        policy=PlanPolicy(
            max_critique_rounds=1,
            judge_required=True,
            breaker_required=False,
            persistence_veto_threshold=10,
        ),
    )

    verdicts = _staged_verdicts(corpus, outcome)
    assert [(v.kind, v.decision) for v in verdicts[:-1]] == [
        ("critic", "pass"),
        ("judge", "revise"),
        ("critic", "revise"),
        ("judge", "revise"),
    ]
    assert verdicts[-1].kind == "inflation"
    assert [f.evidence[0].excerpt for f in verdicts[-1].findings] == ["f1"]


def test_plan_inflation_collects_across_rounds(tmp_path: Path):
    """Multiple revision rounds each adding new ids → all accumulated."""
    corpus = Corpus(tmp_path)
    outcome, *_ = _plan_with_scripts(
        _make_spec(), corpus,
        planner=[json.dumps(_DAG_OK)] * 3,
        critic=[
            _verdict_fail_with_ids("a"),
            _verdict_fail_with_ids("a", "b"),
            _verdict_fail_with_ids("a", "b", "c"),
        ],
        policy=PlanPolicy(
            max_critique_rounds=2,  # rounds = 3
            judge_required=False,
            breaker_required=False,
            persistence_veto_threshold=10,
        ),
    )
    # 3 critic + 1 synthetic inflation Verdict = 4 refs.
    assert len(outcome.spec.verdict_refs) == 4


def test_plan_inflation_stamped_on_persistence_veto_exit(tmp_path: Path):
    """Inflation Verdict still stamped when persistence_veto fires early."""
    corpus = Corpus(tmp_path)
    outcome, *_ = _plan_with_scripts(
        _make_spec(), corpus,
        planner=[json.dumps(_DAG_OK), json.dumps(_DAG_OK)],
        critic=[
            _verdict_fail_with_ids("a"),
            _verdict_fail_with_ids("a", "b"),
        ],
        policy=PlanPolicy(
            max_critique_rounds=5,
            judge_required=False,
            breaker_required=False,
            persistence_veto_threshold=2,  # 'a' surviving 2 rounds → veto
        ),
    )
    # 2 critic + 1 inflation = 3 refs (loop exited on persistence_veto).
    assert outcome.decision == "rejected"
    assert len(outcome.spec.verdict_refs) == 3


def test_plan_falls_back_to_spec_plan_policy(tmp_path: Path):
    """When policy arg is None, use spec.plan_policy."""
    corpus = Corpus(tmp_path)
    spec = _make_spec()
    from dataclasses import replace
    spec_with_policy = replace(
        spec,
        plan_policy=PlanPolicy(
            max_critique_rounds=0,  # only the initial round
            judge_required=False,
            breaker_required=False,
            persistence_veto_threshold=2,
        ),
    )
    outcome, planner_backend, critic_backend, _ = _plan_with_scripts(
        spec_with_policy, corpus,
        planner=[json.dumps(_DAG_OK)],
        critic=[_VERDICT_PASS],
        policy=spec_with_policy.plan_policy,
    )
    assert outcome.spec.tier_dag is not None
    # max_critique_rounds=0 → rounds=max(1, 0+1)=1 → exactly 1 planner+critic call
    assert len(planner_backend.invocations) == 1
    assert len(critic_backend.invocations) == 1


_DAG_CONFLICT = {
    "tiers": [
        {
            "tier_id": "t0",
            "depends_on": [],
            "slices": [
                {"id": "s0", "directive": {
                    "slice_id": "s0", "intent": "a", "files_in_scope": ["src/x.py"],
                    "creates_paths": [], "verify_mode": "tests",
                    "requirement_refs": ["do the thing"],
                    "blast_radius": {"max_files": 1}}},
                {"id": "s1", "directive": {
                    "slice_id": "s1", "intent": "b", "files_in_scope": ["src/x.py"],
                    "creates_paths": [], "verify_mode": "tests",
                    "requirement_refs": ["do the thing"],
                    "blast_radius": {"max_files": 1}}},
            ],
        }
    ]
}


def _dag_with_slice_count(count: int, *, first_pair_conflicts: bool = False) -> dict:
    slices = []
    for index in range(count):
        path_index = 0 if first_pair_conflicts and index == 1 else index
        slices.append({
            "id": f"s{index}",
            "directive": {
                "slice_id": f"s{index}",
                "intent": f"implement independently verifiable increment {index}",
                "requirement_refs": ["do the thing"],
                "files_in_scope": [f"src/part_{path_index}.py"],
                "creates_paths": [],
                "verify_mode": "tests",
                "blast_radius": {"max_files": 1},
            },
        })
    return {
        "tiers": [{
            "tier_id": "t0",
            "depends_on": [],
            "slices": slices,
        }],
    }


def test_codex_style_1_8_17_plan_gets_one_compaction_repair(tmp_path: Path):
    """A first over-limit revision is repairable, not an immediate veto."""

    outcome, planner_backend, critic_backend, _ = _plan_with_scripts(
        _make_spec(),
        Corpus(tmp_path),
        planner=[
            json.dumps(_dag_with_slice_count(1)),
            json.dumps(_dag_with_slice_count(8)),
            json.dumps(_dag_with_slice_count(17)),
            json.dumps(_dag_with_slice_count(8)),
        ],
        critic=[_VERDICT_FAIL, _VERDICT_FAIL, _VERDICT_PASS],
        policy=PlanPolicy(
            max_critique_rounds=2,
            judge_required=False,
            persistence_veto_threshold=99,
            max_total_slices=16,
            max_total_tiers=12,
            inflation_compaction_retries=1,
        ),
    )

    assert outcome.accepted
    assert outcome.rounds_used == 4
    assert len(planner_backend.invocations) == 4
    assert len(critic_backend.invocations) == 3
    assert outcome.candidate_dag is not None
    assert len(outcome.candidate_dag.all_slices()) == 8
    compaction_prompt = planner_backend.invocations[3].user
    assert "single bounded compaction repair" in compaction_prompt
    assert "at most 8 total slices" in compaction_prompt
    assert '"id": "s16"' in compaction_prompt


def test_early_compaction_does_not_consume_a_configured_review_round(
    tmp_path: Path,
):
    """A repair call is additional to, not a replacement for, review rounds."""

    outcome, planner_backend, critic_backend, _ = _plan_with_scripts(
        _make_spec(),
        Corpus(tmp_path),
        planner=[
            json.dumps(_dag_with_slice_count(17)),
            json.dumps(_dag_with_slice_count(8)),
            json.dumps(_dag_with_slice_count(8)),
            json.dumps(_dag_with_slice_count(8)),
        ],
        critic=[_VERDICT_FAIL, _VERDICT_FAIL, _VERDICT_PASS],
        policy=PlanPolicy(
            max_critique_rounds=2,
            judge_required=False,
            persistence_veto_threshold=99,
            max_total_slices=16,
            inflation_compaction_retries=1,
        ),
    )

    assert outcome.accepted
    assert outcome.rounds_used == 4
    assert len(planner_backend.invocations) == 4
    assert len(critic_backend.invocations) == 3
    assert "single bounded compaction repair" in planner_backend.invocations[1].user


@pytest.mark.parametrize(
    ("compacted_slice_count", "expected_status", "expected_reviews"),
    [(8, "accepted", 2), (17, "inflation_veto", 1)],
)
def test_candidate_validation_and_compaction_repairs_are_independently_reachable(
    tmp_path: Path,
    compacted_slice_count: int,
    expected_status: str,
    expected_reviews: int,
):
    """Both conditional slots are reachable; repeated excess fails closed."""

    invalid = _dag_with_slice_count(1)
    invalid["tiers"][0]["slices"][0]["directive"]["files_in_scope"] = ["src/phantom.py"]

    def reject_phantom(candidate):
        path = candidate.tiers[0].slices[0].directive.files_in_scope[0]
        if path != "src/phantom.py":
            return ()
        return (
            Finding(
                id="missing_files_in_scope__s0__src/phantom.py",
                severity="Critical",
                category="phantom_reference",
                evidence=(
                    Evidence(
                        kind="filesystem_check",
                        location="t0.s0.files_in_scope",
                        excerpt="src/phantom.py does not exist",
                    ),
                ),
                suggested_action="use a grounded path",
                source="deterministic",
            ),
        )

    outcome, planner_backend, critic_backend, _ = _plan_with_scripts(
        _make_spec(),
        Corpus(tmp_path),
        planner=[
            json.dumps(invalid),
            json.dumps(_dag_with_slice_count(1)),
            json.dumps(_dag_with_slice_count(17)),
            json.dumps(_dag_with_slice_count(compacted_slice_count)),
        ],
        critic=[_VERDICT_FAIL, _VERDICT_PASS],
        policy=PlanPolicy(
            max_critique_rounds=1,
            judge_required=False,
            persistence_veto_threshold=99,
            max_total_slices=16,
            max_total_tiers=12,
            inflation_compaction_retries=1,
        ),
        candidate_validator=reject_phantom,
        max_candidate_validation_repairs=1,
    )

    assert outcome.status == expected_status
    assert outcome.rounds_used == 4
    assert outcome.candidate_validation_repairs_used == 1
    assert len(planner_backend.invocations) == 4
    # The invalid candidate and every oversized candidate remain pre-review.
    assert len(critic_backend.invocations) == expected_reviews
    assert (
        "missing_files_in_scope__s0__src/phantom.py"
        in planner_backend.invocations[1].user
    )
    assert "single bounded compaction repair" in planner_backend.invocations[3].user
    assert outcome.candidate_dag is not None
    assert len(outcome.candidate_dag.all_slices()) == (
        compacted_slice_count if expected_status == "accepted" else 1
    )


def test_repeated_excess_veto_retains_last_bounded_candidate(tmp_path: Path):
    outcome, planner_backend, critic_backend, _ = _plan_with_scripts(
        _make_spec(),
        Corpus(tmp_path),
        planner=[
            json.dumps(_dag_with_slice_count(1)),
            json.dumps(_dag_with_slice_count(8)),
            json.dumps(_dag_with_slice_count(17)),
            json.dumps(_dag_with_slice_count(17)),
        ],
        critic=[_VERDICT_FAIL, _VERDICT_FAIL],
        policy=PlanPolicy(
            max_critique_rounds=2,
            judge_required=False,
            persistence_veto_threshold=99,
            max_total_slices=16,
            inflation_compaction_retries=1,
        ),
    )

    assert outcome.decision == "rejected"
    assert outcome.status == "inflation_veto"
    assert len(planner_backend.invocations) == 4
    assert len(critic_backend.invocations) == 2
    assert outcome.candidate_dag is not None
    assert len(outcome.candidate_dag.all_slices()) == 8


def test_glm_style_conflicting_anchor_then_53_slices_compacts(tmp_path: Path):
    """The first transformed DAG anchors even when its scopes conflict."""

    outcome, planner_backend, critic_backend, _ = _plan_with_scripts(
        _make_spec(),
        Corpus(tmp_path),
        planner=[
            json.dumps(_dag_with_slice_count(5, first_pair_conflicts=True)),
            json.dumps(_dag_with_slice_count(53)),
            json.dumps(_dag_with_slice_count(10)),
        ],
        critic=[_VERDICT_PASS],
        policy=PlanPolicy(
            max_critique_rounds=1,
            judge_required=False,
            persistence_veto_threshold=99,
            max_total_slices=16,
            max_total_tiers=12,
            inflation_compaction_retries=1,
        ),
    )

    assert outcome.accepted
    assert len(planner_backend.invocations) == 3
    assert len(critic_backend.invocations) == 1
    # floor=8, int(anchor 5 * ratio 2.5)=12; the conflicting first DAG,
    # rather than the pathological 53-slice revision, owns the anchor.
    assert "at most 12 total slices" in planner_backend.invocations[1].user
    assert "single bounded compaction repair" in planner_backend.invocations[2].user
    assert outcome.candidate_dag is not None
    assert len(outcome.candidate_dag.all_slices()) == 10


def test_empty_scope_gate_allows_one_verification_only_slice():
    payload = _dag_with_slice_count(1)
    directive = payload["tiers"][0]["slices"][0]["directive"]
    directive["intent"] = "run tests to verify the completed increments"
    directive["files_in_scope"] = []
    dag = _parse_tier_dag(payload)
    assert dag is not None

    assert _empty_scope_findings(
        dag, allowed_verification_only=1, round_index=0
    ) == ()


def test_empty_scope_gate_rejects_mutation_shaped_filler():
    payload = _dag_with_slice_count(1)
    directive = payload["tiers"][0]["slices"][0]["directive"]
    directive["files_in_scope"] = []
    dag = _parse_tier_dag(payload)
    assert dag is not None

    findings = _empty_scope_findings(
        dag, allowed_verification_only=1, round_index=2
    )
    assert len(findings) == 1
    assert findings[0].id == "empty_scope_filler_2_s0"


def _lost_planner_attempt() -> dict:
    """A planner call whose backend returned a retriable error and no reply."""
    return {
        "error": TransportError(
            http_status=529, message="overloaded", retriable=True
        ),
    }


def test_plan_backend_error_is_not_treated_as_parse_failure(tmp_path: Path, caplog):
    """APLAN-1: a backend error each round must be logged as a backend
    error (and fed back as such) — NOT as a 'your JSON was invalid'
    rebuke. The loop retries; with every attempt lost the outcome names the
    planner backend instead of a planner that produced no candidate."""
    import logging

    corpus = Corpus(tmp_path)
    with caplog.at_level(logging.WARNING, logger="assay.primitives.plan"):
        outcome, planner_backend, critic_backend, _ = _plan_with_scripts(
            _make_spec(), corpus,
            planner=[_lost_planner_attempt(), _lost_planner_attempt()],
            critic=[],
            policy=PlanPolicy(max_critique_rounds=1, judge_required=False,
                              breaker_required=False, persistence_veto_threshold=99),
        )
    assert outcome.spec.tier_dag is None
    assert "backend error" in caplog.text
    assert "not valid" not in caplog.text  # NOT the parse-failure rebuke path
    assert outcome.decision == "inconclusive"
    assert outcome.status == "planner_infrastructure_failure"
    assert "final 2 planning attempt(s)" in outcome.reason
    assert "transport" in outcome.reason
    assert "overloaded" in outcome.reason
    assert outcome.candidate_dag is None
    assert outcome.rounds_used == 2
    assert len(planner_backend.invocations) == 2
    assert len(critic_backend.invocations) == 0


@pytest.mark.parametrize(
    "case",
    [
        "reviewed_then_lost",
        "unparseable_then_lost",
        "lost_then_reviewed_then_lost",
    ],
)
def test_plan_reports_planner_infrastructure_failure_when_final_attempts_are_lost(
    tmp_path: Path,
    case: str,
):
    """A round budget that ends on a lost planner call did not fail to agree.

    The reason counts the lost calls at the end of the budget, not every lost
    call: ``lost_then_reviewed_then_lost`` loses two attempts, ends on one of
    them and names one.
    """
    corpus = Corpus(tmp_path)
    reviewed = case != "unparseable_then_lost"
    planner: list[str | dict] = [
        json.dumps(_DAG_OK) if reviewed else "not json",
        _lost_planner_attempt(),
    ]
    if case == "lost_then_reviewed_then_lost":
        planner.insert(0, _lost_planner_attempt())
    attempts = len(planner)
    outcome, planner_backend, critic_backend, _ = _plan_with_scripts(
        _make_spec(), corpus,
        planner=planner,
        critic=[_VERDICT_FAIL] if reviewed else [],
        policy=PlanPolicy(
            max_critique_rounds=attempts - 1,
            judge_required=False,
            breaker_required=False,
            persistence_veto_threshold=10,
        ),
    )

    assert outcome.decision == "inconclusive"
    assert outcome.status == "planner_infrastructure_failure"
    assert "final 1 planning attempt(s)" in outcome.reason
    assert "transport: overloaded" in outcome.reason
    assert outcome.rounds_used == attempts
    assert outcome.spec.tier_dag is None
    assert outcome.candidate_dag == (
        _parse_tier_dag(_DAG_OK) if reviewed else None
    )
    assert len(planner_backend.invocations) == attempts
    assert len(critic_backend.invocations) == (1 if reviewed else 0)
    event = corpus.get_record(
        outcome.spec.lifecycle_event_refs[-1], as_type=LifecycleEvent
    )
    assert event.kind == "plan_inconclusive"


@pytest.mark.parametrize(
    ("case", "expected_status", "expected_reason"),
    [
        (
            "lost_then_unparseable",
            "no_candidate",
            "planner produced no safe bounded tier_dag in any round",
        ),
        (
            "lost_then_reviewed",
            "rounds_exhausted",
            "max rounds (2) exhausted without consensus",
        ),
    ],
    ids=["lost_then_unparseable", "lost_then_reviewed"],
)
def test_plan_backend_loss_before_a_final_planner_reply_keeps_existing_status(
    tmp_path: Path,
    case: str,
    expected_status: str,
    expected_reason: str,
):
    """Only a round budget that ENDS on a lost planner call changes the status.

    A lost call that a later planner reply follows leaves the ordinary status
    in place. The two statuses of this test, ``no_candidate`` and
    ``rounds_exhausted``, count the lost attempts in their reason.
    """
    reviewed = case == "lost_then_reviewed"
    outcome, planner_backend, critic_backend, _ = _plan_with_scripts(
        _make_spec(), Corpus(tmp_path),
        planner=[
            _lost_planner_attempt(),
            json.dumps(_DAG_OK) if reviewed else "not json",
        ],
        critic=[_VERDICT_FAIL] if reviewed else [],
        policy=PlanPolicy(
            max_critique_rounds=1,
            judge_required=False,
            breaker_required=False,
            persistence_veto_threshold=10,
        ),
    )

    assert outcome.decision == "inconclusive"
    assert outcome.status == expected_status
    assert expected_reason in outcome.reason
    assert (
        "1 planning attempt(s) were lost to retriable planner backend errors "
        "(last: transport)"
    ) in outcome.reason
    assert len(planner_backend.invocations) == 2
    assert len(critic_backend.invocations) == (1 if reviewed else 0)


def test_plan_accepts_after_a_lost_planner_attempt_without_naming_it(
    tmp_path: Path,
):
    outcome, planner_backend, _, _ = _plan_with_scripts(
        _make_spec(), Corpus(tmp_path),
        planner=[_lost_planner_attempt(), json.dumps(_DAG_OK)],
        critic=[_VERDICT_PASS],
        policy=PlanPolicy(
            max_critique_rounds=1,
            judge_required=False,
            breaker_required=False,
            persistence_veto_threshold=10,
        ),
    )

    assert outcome.decision == "accepted"
    assert outcome.status == "accepted"
    assert "lost" not in outcome.reason
    assert len(planner_backend.invocations) == 2


def test_plan_rejects_parallel_tier_conflict_and_replans(tmp_path: Path, caplog):
    """APLAN-2: a DAG with two same-tier slices writing the same file is a
    parallel conflict — fed back for re-plan, never adopted."""
    import logging

    corpus = Corpus(tmp_path)
    with caplog.at_level(logging.WARNING, logger="assay.primitives.plan"):
        outcome, *_ = _plan_with_scripts(
            _make_spec(), corpus,
            planner=[json.dumps(_DAG_CONFLICT), json.dumps(_DAG_CONFLICT)],
            critic=[],
            policy=PlanPolicy(max_critique_rounds=1, judge_required=False,
                              breaker_required=False, persistence_veto_threshold=99),
        )
    assert outcome.spec.tier_dag is None  # conflicting DAG never adopted
    assert "parallel-tier file conflict" in caplog.text


def _gate_failing_payload(gate: str) -> tuple[dict, PlanPolicy]:
    if gate == "conflict":
        return copy.deepcopy(_DAG_CONFLICT), PlanPolicy()
    payload = copy.deepcopy(_DAG_OK)
    directive = payload["tiers"][0]["slices"][0]["directive"]
    if gate == "empty_scope":
        directive["files_in_scope"] = []
        return payload, PlanPolicy(max_verification_only_empty_scope_slices=0)
    directive["requirement_refs"] = ["not copied from root authority"]
    return payload, PlanPolicy()


_GATES = ("conflict", "empty_scope", "requirement_ref")


def _gate_corrected_payload(gate: str) -> dict:
    if gate != "conflict":
        return copy.deepcopy(_DAG_OK)
    payload = copy.deepcopy(_DAG_CONFLICT)
    payload["tiers"][0]["slices"][1]["directive"]["files_in_scope"] = [
        "src/y.py",
    ]
    return payload


@pytest.mark.parametrize("gate", _GATES)
def test_fixed_candidate_gate_log_names_terminal_end_not_replan(
    tmp_path: Path, caplog, gate: str,
):
    import logging

    payload, policy = _gate_failing_payload(gate)
    candidate = _parse_tier_dag(payload)
    assert candidate is not None
    calls, review_fn = _scripted_typed_review([])
    with caplog.at_level(logging.WARNING, logger="assay.primitives.plan"):
        outcome = plan(
            _make_spec(),
            candidate_dag=candidate,
            critic_backend=object(),
            judge_backend=object(),
            corpus=Corpus(tmp_path),
            critic_rubric=_rubric("critic"),
            judge_rubric=_rubric("judge"),
            policy=policy,
            review_fn=review_fn,
        )

    assert calls == []
    assert outcome.status == "candidate_validation_rejected"
    assert "re-plan" not in caplog.text
    assert "repeated" not in caplog.text
    assert "fixed candidate failed" in caplog.text
    assert "deterministic candidate check(s)" in caplog.text
    assert "terminating before review" in caplog.text


@pytest.mark.parametrize("gate", _GATES)
def test_zero_repair_gate_log_names_terminal_end_not_replan(
    tmp_path: Path, caplog, gate: str,
):
    import logging

    payload, policy = _gate_failing_payload(gate)
    policy = dataclasses.replace(
        policy, max_critique_rounds=1, judge_required=False,
        breaker_required=False, persistence_veto_threshold=99,
    )
    with caplog.at_level(logging.WARNING, logger="assay.primitives.plan"):
        outcome, planner, critic, _ = _plan_with_scripts(
            _make_spec(), Corpus(tmp_path),
            planner=[json.dumps(payload)],
            critic=[],
            policy=policy,
            candidate_validator=lambda _candidate: (),
            max_candidate_validation_repairs=0,
        )

    assert outcome.status == "planner_contract_failure"
    assert len(planner.invocations) == 1
    assert not critic.invocations
    assert "re-plan" not in caplog.text
    assert "repeated" not in caplog.text
    assert "no correction allowed" in caplog.text
    assert "terminating before review" in caplog.text


@pytest.mark.parametrize("gate", _GATES)
def test_granted_repair_gate_log_names_the_correction_not_replan(
    tmp_path: Path, caplog, gate: str,
):
    import logging

    payload, policy = _gate_failing_payload(gate)
    policy = dataclasses.replace(
        policy, max_critique_rounds=0, judge_required=False,
        breaker_required=False, persistence_veto_threshold=99,
    )
    with caplog.at_level(logging.WARNING, logger="assay.primitives.plan"):
        outcome, planner, critic, _ = _plan_with_scripts(
            _make_spec(), Corpus(tmp_path),
            planner=[
                json.dumps(payload), json.dumps(_gate_corrected_payload(gate)),
            ],
            critic=[_VERDICT_PASS],
            policy=policy,
            candidate_validator=lambda _candidate: (),
            max_candidate_validation_repairs=1,
        )

    assert outcome.accepted
    assert len(planner.invocations) == 2
    assert "granting correction 1/1 before review" in caplog.text
    assert "re-plan" not in caplog.text
    assert "terminating" not in caplog.text


@pytest.mark.parametrize("gate", _GATES)
def test_unconditional_gate_log_says_feeding_back_for_replan(
    tmp_path: Path, caplog, gate: str,
):
    import logging

    payload, policy = _gate_failing_payload(gate)
    policy = dataclasses.replace(
        policy, max_critique_rounds=1, judge_required=False,
        breaker_required=False, persistence_veto_threshold=99,
    )
    with caplog.at_level(logging.WARNING, logger="assay.primitives.plan"):
        outcome, planner, _, _ = _plan_with_scripts(
            _make_spec(), Corpus(tmp_path),
            planner=[
                json.dumps(payload), json.dumps(_gate_corrected_payload(gate)),
            ],
            critic=[_VERDICT_PASS],
            policy=policy,
        )

    assert outcome.accepted
    assert len(planner.invocations) == 2
    assert caplog.text.count("feeding back for re-plan") == 1
    assert "terminating" not in caplog.text


def _dag_with_read_only_reference():
    payload = copy.deepcopy(_DAG_OK)
    payload["tiers"][0]["slices"][0]["directive"]["read_only_references"] = [{
        "reference_id": "test-existing",
        "path": "tests/test_existing.py",
        "sha256": "sha256:" + "a" * 64,
        "start_line": 11,
        "end_line": 19,
    }]
    return payload


def test_read_only_references_preserve_historical_hashes_and_round_trip(tmp_path):
    # Recorded from untouched Assay 6548947: both canonical and review artifact.
    old = _parse_tier_dag(_DAG_OK)
    assert hash_record(old) == (
        "sha256:f35ddadd871c8b81facf71fdeba25f7997b1187d3d70eccb6b369489e32c265a"
    )
    assert hashlib.sha256(_serialize_tier_dag(old)).hexdigest() == (
        "aaaeefd820505faee8f7d7aa8967d61ed1c6e4e41236f83af85c801203e1879d"
    )
    assert decode_dataclass(parse(serialize(old)), TierDAG) == old
    explicit_empty = copy.deepcopy(_DAG_OK)
    explicit_empty["tiers"][0]["slices"][0]["directive"]["read_only_references"] = []
    assert _serialize_tier_dag(_parse_tier_dag(explicit_empty)) == _serialize_tier_dag(old)
    dag = _parse_tier_dag(_dag_with_read_only_reference())
    reference = dag.tiers[0].slices[0].directive.read_only_references[0]
    assert type(reference) is ReadOnlySourceReference
    assert _parse_tier_dag(json.loads(_serialize_tier_dag(dag))) == dag
    assert hash_record(dag) != hash_record(old)
    corpus = Corpus(tmp_path)
    key = corpus.put_artifact(serialize(dag), kind="plan_candidates")
    assert decode_dataclass(parse(corpus.get_artifact(key)), TierDAG) == dag
    schema = _tier_dag_response_schema()["properties"]["tiers"]["items"][
        "properties"
    ]["slices"]["items"]["properties"]["directive"]
    assert "read_only_references" in schema["required"]
    ref_schema = schema["properties"]["read_only_references"]["items"]
    assert ref_schema["additionalProperties"] is False
    assert set(ref_schema["required"]) == {
        "reference_id", "path", "sha256", "start_line", "end_line",
    }


@pytest.mark.parametrize("mutation", [
    "null", "object", "unknown_key", "missing_key", "boolean_line",
    "string_line", "bad_hash", "unnormalized_path", "duplicate_id",
])
def test_planner_read_only_reference_parse_is_closed(mutation):
    payload = _dag_with_read_only_reference()
    directive = payload["tiers"][0]["slices"][0]["directive"]
    refs = directive["read_only_references"]
    if mutation == "null":
        directive["read_only_references"] = None
    elif mutation == "object":
        directive["read_only_references"] = refs[0]
    elif mutation == "unknown_key":
        refs[0]["write"] = True
    elif mutation == "missing_key":
        del refs[0]["sha256"]
    elif mutation == "boolean_line":
        refs[0]["start_line"] = True
    elif mutation == "string_line":
        refs[0]["start_line"] = "11"
    elif mutation == "bad_hash":
        refs[0]["sha256"] = "a" * 64
    elif mutation == "unnormalized_path":
        refs[0]["path"] = "./tests/test_existing.py"
    elif mutation == "duplicate_id":
        refs.append(dict(refs[0]))
    assert _parse_tier_dag(payload) is None


def test_read_only_references_do_not_normalize_away_authored_source_identity():
    payload = _dag_with_read_only_reference()
    payload["tiers"][0]["slices"][0]["directive"]["read_only_references"][0][
        "path"
    ] = "demo/tests/test_existing.py"
    dag = _parse_tier_dag(payload, strip_prefix="demo")
    assert dag.tiers[0].slices[0].directive.read_only_references[0].path == (
        "demo/tests/test_existing.py"
    )


def test_read_only_reference_delta_is_not_hidden_inside_requirement_repair():
    before = _parse_tier_dag(_DAG_OK)
    after = _parse_tier_dag(_dag_with_read_only_reference())
    assert _candidate_repair_changed_fields(before, after) == {"read_only_references"}
    finding = _candidate_repair_delta_finding(
        before=before, after=after, source="requirement_ref_source_gate", findings=(),
    )
    assert finding is not None
    assert "read_only_references" in str(finding)


def test_shared_read_only_references_do_not_expand_parallel_mutation_scope():
    dag = _parse_tier_dag(_dag_with_read_only_reference())
    first = dag.tiers[0].slices[0]
    second = dataclasses.replace(
        first, id="s1", directive=dataclasses.replace(
            first.directive, slice_id="s1", files_in_scope=("different.py",),
        ),
    )
    parallel = dataclasses.replace(dag, tiers=(dataclasses.replace(
        dag.tiers[0], slices=(first, second),
    ),))
    assert parallel.parallel_conflicts() == []
    assert first.directive.files_in_scope == ("src/thing.py",)
    assert first.directive.creates_paths == ()
    assert first.directive.blast_radius == {"max_files": 1, "languages": ()}


@pytest.mark.parametrize("failure", [
    "raise", "not_mapping", "non_string_key", "empty_key", "non_string_value",
    "invalid_utf8_key", "invalid_utf8_value",
    "artifact", "spec_intent", "spec_constraints", "spec_done_criteria",
    "prior_critic_findings", "prior_judge_findings",
])
@pytest.mark.parametrize("fixed", [False, True])
def test_candidate_context_failure_retains_candidate_and_usage_before_reviews(
    tmp_path, failure, fixed,
):
    def capture(candidate):
        assert candidate == _parse_tier_dag(_DAG_OK)
        if failure == "raise":
            raise RuntimeError("source changed")
        if failure == "not_mapping":
            return [("sources", "text")]
        if failure == "non_string_key":
            return {1: "text"}
        if failure == "empty_key":
            return {" ": "text"}
        if failure == "non_string_value":
            return {"sources": {"text": "mutable"}}
        if failure == "invalid_utf8_key":
            return {"\ud800": "source"}
        if failure == "invalid_utf8_value":
            return {"sources": "\ud800"}
        return {failure: "do the thing"}

    critic, judge = ScriptedBackend([]), ScriptedBackend([])
    planner = ScriptedBackend([json.dumps(_DAG_OK)])
    outcome = plan(
        _make_spec(),
        candidate_dag=_parse_tier_dag(_DAG_OK) if fixed else None,
        planner_backend=None if fixed else planner,
        critic_backend=critic, judge_backend=judge,
        corpus=Corpus(tmp_path), critic_rubric=_rubric("critic"),
        judge_rubric=_rubric("judge"), candidate_context_provider=capture,
    )
    assert outcome.decision == "inconclusive"
    assert outcome.status == "candidate_context_failed"
    assert outcome.candidate_dag == _parse_tier_dag(_DAG_OK)
    assert outcome.candidate_ref is not None
    assert outcome.spec.tier_dag is None
    assert outcome.cost_usd == (0.0 if fixed else 0.01)
    assert outcome.usage.cost_usd == (0.0 if fixed else 0.01)
    assert outcome.usage.input_tokens == (0 if fixed else 1)
    assert outcome.usage.output_tokens == (0 if fixed else 2)
    assert len(planner.invocations) == (0 if fixed else 1)
    assert critic.invocations == judge.invocations == []


def test_candidate_context_is_captured_once_and_immutable_between_roles(tmp_path):
    source = {"read_only_sources": "exact verified bytes"}
    captured = []
    calls, delegate = _scripted_typed_review([("pass", ()), ("pass", ())])
    seen_contexts = []

    def capture(candidate):
        captured.append(candidate)
        return source

    def review(artifact, rubric, **kwargs):
        context = kwargs["context"]
        seen_contexts.append(context)
        assert context["read_only_sources"] == "exact verified bytes"
        with pytest.raises(TypeError):
            context["read_only_sources"] = "reviewer mutation"
        source["read_only_sources"] = "external mutation after capture"
        return delegate(artifact, rubric, **kwargs)

    candidate = _parse_tier_dag(_dag_with_read_only_reference())
    outcome = plan(
        _make_spec(), candidate_dag=candidate,
        critic_backend=object(), judge_backend=object(), corpus=Corpus(tmp_path),
        critic_rubric=_rubric("critic"), judge_rubric=_rubric("judge"),
        candidate_context_provider=capture, review_fn=review,
    )
    assert outcome.accepted
    assert captured == [candidate]
    assert calls == ["critic", "judge"]
    assert seen_contexts[0]["spec_intent"] == seen_contexts[1]["spec_intent"]
    assert seen_contexts[0]["read_only_sources"] == seen_contexts[1]["read_only_sources"]


def test_candidate_context_only_captures_after_deterministic_admission(tmp_path):
    capture_calls = []
    def forbidden(_candidate):
        capture_calls.append(_candidate)
        raise AssertionError("invalid candidate must not acquire source context")

    invalid = copy.deepcopy(_DAG_OK)
    invalid["tiers"][0]["slices"][0]["directive"]["requirement_refs"] = ["invented"]
    outcome = plan(
        _make_spec(), candidate_dag=_parse_tier_dag(invalid),
        critic_backend=object(), judge_backend=object(), corpus=Corpus(tmp_path),
        critic_rubric=_rubric("critic"), judge_rubric=_rubric("judge"),
        candidate_context_provider=forbidden,
    )
    assert outcome.status == "candidate_validation_rejected"
    assert capture_calls == []


def test_candidate_context_is_rendered_and_hash_bound_by_real_review(tmp_path):
    source_text = "def verify_existing_contract():\n    return True\n"
    context_calls = []
    corpus = Corpus(tmp_path)
    critic, judge = ScriptedBackend([_VERDICT_PASS]), ScriptedBackend([_VERDICT_PASS])

    def capture(candidate):
        context_calls.append(candidate)
        return {"read_only_sources": source_text}

    rubric = dataclasses.replace(
        _rubric("critic"), user_template="Review: {artifact}\nSources: {read_only_sources}",
    )
    outcome = plan(
        _make_spec(), candidate_dag=_parse_tier_dag(_dag_with_read_only_reference()),
        critic_backend=critic, judge_backend=judge, corpus=corpus,
        critic_rubric=rubric, judge_rubric=dataclasses.replace(rubric, name="judge"),
        candidate_context_provider=capture,
    )
    assert outcome.accepted
    assert len(context_calls) == 1
    expected_digest = "sha256:" + hashlib.sha256(source_text.encode()).hexdigest()
    for backend in (critic, judge):
        assert len(backend.invocations) == 1
        envelope = json.loads(backend.invocations[0].user.split("\nSources: ", 1)[1])
        assert envelope["source_id"] == "context:read_only_sources"
        assert envelope["text"] == source_text
        assert envelope["sha256"] == expected_digest


def test_noncallable_context_provider_rejects_before_planner_transport(tmp_path):
    planner, critic = ScriptedBackend([]), ScriptedBackend([])
    with pytest.raises(TypeError, match="candidate_context_provider"):
        plan(
            _make_spec(), planner_backend=planner, critic_backend=critic,
            judge_backend=None, corpus=Corpus(tmp_path), critic_rubric=_rubric("critic"),
            candidate_context_provider={"read_only_sources": "not a callback"},
        )
    assert planner.invocations == critic.invocations == []


# ----------------------------------------------------------------------
# Per-slice correction guard, correction prompt and verdict wording
# ----------------------------------------------------------------------


def _correction_payload() -> dict:
    def directive(slice_id, intent, files, creates=(), refs=()):
        return {
            "slice_id": slice_id,
            "intent": intent,
            "requirement_refs": ["do the thing"],
            "read_only_references": [dict(ref) for ref in refs],
            "files_in_scope": list(files),
            "creates_paths": list(creates),
            "verify_mode": "tests",
            "blast_radius": {"max_files": 2, "languages": []},
        }

    settings_ref = {
        "reference_id": "ref-settings",
        "path": "pkg/settings.py",
        "sha256": "sha256:" + "b" * 64,
        "start_line": 1,
        "end_line": 9,
    }
    return {"tiers": [
        {"tier_id": "t0", "depends_on": [], "slices": [
            {"id": "s0", "directive": directive(
                "s0", "Add the store.", ["pkg/store.py"], ["pkg/cache.py"],
            )},
            {"id": "s1", "directive": directive(
                "s1",
                "Read options as ref-settings shows; pkg/engine.py calls it.",
                ["pkg/settings.py"],
                refs=(settings_ref,),
            )},
        ]},
        {"tier_id": "t1", "depends_on": ["t0"], "slices": [
            {"id": "s2", "directive": directive(
                "s2", "Wire the store in.", ["pkg/engine.py"],
            )},
        ]},
    ]}


def _correction_dag(edit=None) -> TierDAG:
    payload = _correction_payload()
    if edit is not None:
        edit(payload)
    dag = _parse_tier_dag(payload)
    assert dag is not None
    return dag


def _directive_of(payload: dict, tier: int, index: int) -> dict:
    return payload["tiers"][tier]["slices"][index]["directive"]


def _scope_finding(
    location: str = "t0.s1.intent",
    *,
    path: str = "pkg/engine.py",
    targets: tuple[str, ...] = ("pkg/engine.py",),
    source: str = "deterministic",
) -> Finding:
    return Finding(
        id=f"scope_omits_referenced_path__s1__{path}",
        severity="Critical",
        category="scope_omits_referenced_path",
        evidence=(Evidence(
            kind="intent_text_scan",
            location=location,
            excerpt=f"intent references '{path}' but files_in_scope omits it",
        ),),
        suggested_action=(
            f"remove '{path}' from the intent, or add it to files_in_scope"
        ),
        source=source,
        targets=targets,
    )


def _reference_finding(reference_id: str = "ref-settings") -> Finding:
    return Finding(
        id=f"read_only_source_invalid__s1__{reference_id}",
        severity="High",
        category="read_only_source_invalid",
        evidence=(Evidence(
            kind="source_reference_validation",
            location="t0.s1.read_only_references",
            excerpt=(
                f"{reference_id} pkg/settings.py overlaps the slice write "
                "scope; requirement_refs files_in_scope verify_mode"
            ),
        ),),
        suggested_action="drop the reference or the edit",
        source="deterministic",
    )


def _guard(after: TierDAG, findings) -> tuple[Finding, ...]:
    from assay.primitives.plan import candidate_correction_guard

    return candidate_correction_guard(
        before=_correction_dag(), after=after, findings=tuple(findings),
    )


def test_correction_guard_admits_either_suggested_scope_fix():
    def drop_token(payload):
        _directive_of(payload, 0, 1)["intent"] = (
            "Read options as ref-settings shows."
        )

    def widen(payload):
        directive = _directive_of(payload, 0, 1)
        directive["files_in_scope"].append("pkg/engine.py")
        directive["blast_radius"]["max_files"] = 3

    assert _guard(_correction_dag(drop_token), (_scope_finding(),)) == ()
    assert _guard(_correction_dag(widen), (_scope_finding(),)) == ()
    assert _guard(_correction_dag(), (_scope_finding(),)) == ()


@pytest.mark.parametrize("bucket", ["files_in_scope", "creates_paths"])
def test_correction_guard_rejects_widening_to_an_unnamed_path(bucket):
    def widen(payload):
        _directive_of(payload, 0, 1)[bucket].append("pkg/other.py")

    findings = {
        f.id: f for f in _guard(_correction_dag(widen), (_scope_finding(),))
    }

    # The scope finding grants files_in_scope only; creates_paths is also an
    # unrelated field.
    assert set(findings) == {"candidate_correction_scope_gain__s1"} | (
        {"candidate_correction_unrelated_delta__s1"}
        if bucket == "creates_paths" else set()
    )
    gain = findings["candidate_correction_scope_gain__s1"]
    assert gain.severity == "Critical"
    assert gain.evidence[0].location == "t0.s1"
    assert "pkg/other.py" in gain.evidence[0].excerpt


def test_correction_guard_takes_paths_from_targets_not_planner_text():
    def widen(payload):
        _directive_of(payload, 0, 1)["files_in_scope"].append("pkg/engine.py")

    # The id and the excerpt name the path; only the typed targets grant it.
    untargeted = _scope_finding(targets=())
    findings = _guard(_correction_dag(widen), (untargeted,))
    assert [f.id for f in findings] == ["candidate_correction_scope_gain__s1"]


@pytest.mark.parametrize("inactive", [
    {"suppressed": True},
    {"disposition": "dismissed"},
    {"disposition": "addressed"},
])
def test_correction_grants_nothing_for_an_inactive_finding(inactive):
    from assay.primitives.plan import (
        candidate_correction_grants,
        render_candidate_correction_prompt,
    )

    def fix(payload):
        directive = _directive_of(payload, 0, 1)
        directive["intent"] = "Read options; changed."
        directive["files_in_scope"].append("pkg/engine.py")

    finding = dataclasses.replace(_scope_finding(), **inactive)

    # The prompt never shows it, so it grants nothing.
    assert finding.id not in render_candidate_correction_prompt(
        _make_spec(), _correction_dag(), (finding,), backend=object(),
    ).user
    assert candidate_correction_grants(_correction_dag(), (finding,)) == ()
    assert [f.id for f in _guard(_correction_dag(fix), (finding,))] == [
        "candidate_correction_unrelated_delta__s1",
        "candidate_correction_scope_gain__s1",
    ]


@pytest.mark.parametrize("disposition", ["confirmed", "suspected", "unfixable"])
def test_correction_grants_from_an_active_finding(disposition):
    from assay.primitives.plan import (
        CandidateCorrectionGrant,
        candidate_correction_grants,
    )

    def fix(payload):
        directive = _directive_of(payload, 0, 1)
        directive["intent"] = "Read options; changed."
        directive["files_in_scope"].append("pkg/engine.py")

    finding = dataclasses.replace(_scope_finding(), disposition=disposition)

    assert candidate_correction_grants(_correction_dag(), (finding,)) == (
        CandidateCorrectionGrant(
            tier_id="t0",
            slice_id="s1",
            fields=frozenset({"intent", "files_in_scope", "blast_radius"}),
            scope_paths=frozenset({"pkg/engine.py"}),
        ),
    )
    assert _guard(_correction_dag(fix), (finding,)) == ()


def test_correction_grants_nothing_from_an_earlier_finding_a_later_one_shadows():
    from assay.primitives.plan import render_candidate_correction_prompt

    # Same agreement key, other targets: the prompt shows only the later one.
    earlier = dataclasses.replace(
        _scope_finding(targets=("pkg/other.py",)), id="scope_shadowed_earlier",
    )
    later = _scope_finding()

    def gain_other(payload):
        _directive_of(payload, 0, 1)["files_in_scope"].append("pkg/other.py")

    user = render_candidate_correction_prompt(
        _make_spec(), _correction_dag(), (earlier, later), backend=object(),
    ).user
    assert later.id in user
    assert earlier.id not in user and "pkg/other.py" not in user
    # The shadowed finding is not in the prompt, so its target is not granted.
    assert [
        f.id for f in _guard(_correction_dag(gain_other), (earlier, later))
    ] == ["candidate_correction_scope_gain__s1"]


def _case_twin_payload() -> dict:
    # A third tier-0 slice whose id differs from s1 only by case.
    payload = _correction_payload()
    twin = copy.deepcopy(payload["tiers"][0]["slices"][1])
    twin["id"] = "S1"
    twin["directive"].update(
        slice_id="S1",
        intent="Upper twin; pkg/engine.py calls it.",
        files_in_scope=["pkg/upper.py"],
        read_only_references=[],
    )
    payload["tiers"][0]["slices"].append(twin)
    return payload


def _case_twin_dag(edit=None) -> TierDAG:
    payload = _case_twin_payload()
    if edit is not None:
        edit(payload)
    dag = _parse_tier_dag(payload)
    assert dag is not None
    return dag


def test_correction_grants_nothing_on_a_case_twin_slice_the_prompt_hides():
    from assay.primitives.plan import (
        candidate_correction_grants,
        candidate_correction_guard,
        render_candidate_correction_prompt,
    )

    # The agreement key lowercases the location, so the later finding on s1
    # shadows the earlier one on S1; the prompt never names S1.
    earlier = dataclasses.replace(
        _scope_finding(location="t0.S1.intent", targets=("pkg/hidden.py",)),
        id="scope_on_upper_twin",
    )
    later = _scope_finding(location="t0.s1.intent")
    findings = (earlier, later)
    user = render_candidate_correction_prompt(
        _make_spec(), _case_twin_dag(), findings, backend=object(),
    ).user
    assert later.id in user and earlier.id not in user

    assert [
        (g.slice_id, g.scope_paths)
        for g in candidate_correction_grants(_case_twin_dag(), findings)
    ] == [("s1", frozenset({"pkg/engine.py"}))]

    def edit_twin(payload):
        directive = _directive_of(payload, 0, 2)
        directive["intent"] = "Rewritten upper twin."
        directive["files_in_scope"].append("pkg/hidden.py")

    assert [
        f.id for f in candidate_correction_guard(
            before=_case_twin_dag(), after=_case_twin_dag(edit_twin),
            findings=findings,
        )
    ] == [
        "candidate_correction_unrelated_delta__S1",
        "candidate_correction_scope_gain__S1",
    ]


def test_correction_grants_from_two_findings_that_differ_in_the_action():
    from assay.primitives.plan import render_candidate_correction_prompt

    earlier = dataclasses.replace(
        _scope_finding(targets=("pkg/other.py",)),
        id="scope_other_action",
        suggested_action="add 'pkg/other.py' to files_in_scope",
    )
    later = _scope_finding()

    def gain_both(payload):
        _directive_of(payload, 0, 1)["files_in_scope"].extend(
            ["pkg/other.py", "pkg/engine.py"]
        )

    user = render_candidate_correction_prompt(
        _make_spec(), _correction_dag(), (earlier, later), backend=object(),
    ).user
    assert earlier.id in user and later.id in user
    assert _guard(_correction_dag(gain_both), (earlier, later)) == ()


def test_correction_grants_come_from_exactly_the_findings_the_prompt_shows():
    from assay.primitives.plan import (
        candidate_correction_grants,
        render_candidate_correction_prompt,
    )

    def scope(finding_id, location, target, **changes):
        return dataclasses.replace(
            _scope_finding(location=location, targets=(target,)),
            id=finding_id, **changes,
        )

    findings = (
        scope("mix_shadowed", "t0.s1.intent", "pkg/m_shadowed.py"),
        scope("mix_case_twin", "t0.S1.intent", "pkg/m_twin.py"),
        scope("mix_inactive", "t0.s0.intent", "pkg/m_inactive.py",
              disposition="dismissed"),
        scope("mix_suppressed", "t1.s2.intent", "pkg/m_suppressed.py",
              suppressed=True),
        scope("mix_own_action", "t0.s1.intent", "pkg/m_action.py",
              suggested_action="add 'pkg/m_action.py' to files_in_scope"),
        scope("mix_shown_twin", "t0.s1.intent", "pkg/m_shown.py"),
        scope("mix_other_slice", "t1.s2.intent", "pkg/m_other.py"),
    )
    user = render_candidate_correction_prompt(
        _make_spec(), _case_twin_dag(), findings, backend=object(),
    ).user
    shown = {f.id for f in findings if f.id in user}
    granted_paths = set().union(*(
        g.scope_paths
        for g in candidate_correction_grants(_case_twin_dag(), findings)
    ))
    granted = {f.id for f in findings if set(f.targets) <= granted_paths}

    assert shown == {"mix_own_action", "mix_shown_twin", "mix_other_slice"}
    assert granted == shown


def test_correction_guard_rejects_a_change_to_an_unnamed_slice():
    def touch_other_slices(payload):
        _directive_of(payload, 0, 1)["intent"] = "Read options as ref-settings shows."
        _directive_of(payload, 0, 0)["intent"] = "Add the store and more."
        _directive_of(payload, 1, 0)["verify_mode"] = "build_only"

    findings = _guard(_correction_dag(touch_other_slices), (_scope_finding(),))

    assert [f.id for f in findings] == [
        "candidate_correction_unrelated_delta__s0",
        "candidate_correction_unrelated_delta__s2",
    ]
    assert "intent" in findings[0].evidence[0].excerpt
    assert "verify_mode" in findings[1].evidence[0].excerpt


def test_correction_guard_rejects_an_unnamed_field_of_a_named_slice():
    def edit(payload):
        _directive_of(payload, 0, 1)["verify_mode"] = "skip"

    findings = _guard(_correction_dag(edit), (_scope_finding(),))
    assert [f.id for f in findings] == ["candidate_correction_unrelated_delta__s1"]


def _drop_slice(payload):
    payload["tiers"][0]["slices"].pop(0)


def _add_slice(payload):
    extra = copy.deepcopy(payload["tiers"][1]["slices"][0])
    extra["id"] = extra["directive"]["slice_id"] = "s3"
    payload["tiers"][1]["slices"].append(extra)


def _move_slice(payload):
    payload["tiers"][1]["slices"].append(payload["tiers"][0]["slices"].pop(1))


def _reorder_slices(payload):
    payload["tiers"][0]["slices"].reverse()


def _add_tier(payload):
    payload["tiers"].append(
        {"tier_id": "t2", "depends_on": ["t1"], "slices": []}
    )


def _drop_tier(payload):
    payload["tiers"].pop()


def _rename_tier(payload):
    payload["tiers"][1]["tier_id"] = "t9"


def _rewire_tier(payload):
    payload["tiers"][1]["depends_on"] = []


def _rename_slice(payload):
    payload["tiers"][0]["slices"][1]["id"] = "s1b"


@pytest.mark.parametrize("edit", [
    _drop_slice, _add_slice, _move_slice, _reorder_slices, _add_tier,
    _drop_tier, _rename_tier, _rewire_tier, _rename_slice,
])
def test_correction_guard_rejects_any_structure_change(edit):
    findings = _guard(
        _correction_dag(edit), (_scope_finding(), _reference_finding()),
    )

    assert [f.id for f in findings] == ["candidate_correction_structure_changed"]
    assert findings[0].evidence[0].location == "tier_dag"


def test_correction_guard_grants_nothing_keyed_on_planner_text():
    # A reference id spelled like a directive field must not grant that field.
    finding = _reference_finding("requirement_refs")

    def edit(payload):
        _directive_of(payload, 0, 1)["requirement_refs"] = ["the thing"]

    findings = _guard(_correction_dag(edit), (finding,))
    assert [f.id for f in findings] == ["candidate_correction_unrelated_delta__s1"]
    assert "requirement_refs" in findings[0].evidence[0].excerpt


def test_correction_guard_lets_a_widened_slice_drop_only_its_reference_to_that_path():
    from assay.primitives.plan import candidate_correction_guard

    engine_ref = {
        "reference_id": "ref-engine",
        "path": "pkg/engine.py",
        "sha256": "sha256:" + "c" * 64,
        "start_line": 2,
        "end_line": 4,
    }

    def cite_engine(payload):
        _directive_of(payload, 0, 1)["read_only_references"].append(engine_ref)

    before = _correction_dag(cite_engine)

    def widen(drop_ids):
        def edit(payload):
            cite_engine(payload)
            directive = _directive_of(payload, 0, 1)
            directive["files_in_scope"].append("pkg/engine.py")
            directive["read_only_references"] = [
                ref for ref in directive["read_only_references"]
                if ref["reference_id"] not in drop_ids
            ]
        return _correction_dag(edit)

    def check(after):
        return [f.id for f in candidate_correction_guard(
            before=before, after=after, findings=(_scope_finding(),),
        )]

    # Widening to the named path makes the slice's own reference to it an
    # overlap; dropping exactly that reference is part of the widening.
    assert check(widen({"ref-engine"})) == []
    assert check(widen({"ref-engine", "ref-settings"})) == [
        "candidate_correction_unrelated_delta__s1",
    ]
    assert check(widen(set())) == []


@pytest.mark.parametrize(("named", "admitted"), [
    ("pkg/sub", True),
    ("pkg/sub/", True),
    # A sibling prefix of the directory does not contain the referenced file.
    ("pkg/su", False),
])
def test_correction_guard_lets_a_slice_gaining_a_directory_drop_its_reference_under_it(
    named, admitted,
):
    from assay.primitives.plan import candidate_correction_guard

    util_ref = {
        "reference_id": "ref-util",
        "path": "pkg/sub/util.py",
        "sha256": "sha256:" + "e" * 64,
        "start_line": 3,
        "end_line": 7,
    }

    def cite_util(payload):
        _directive_of(payload, 0, 1)["read_only_references"].append(util_ref)

    before = _correction_dag(cite_util)
    finding = _scope_finding(path=named, targets=(named,))

    def widen(drop_ids):
        def edit(payload):
            cite_util(payload)
            directive = _directive_of(payload, 0, 1)
            directive["files_in_scope"].append(named)
            directive["read_only_references"] = [
                ref for ref in directive["read_only_references"]
                if ref["reference_id"] not in drop_ids
            ]
        return _correction_dag(edit)

    def check(after):
        return [f.id for f in candidate_correction_guard(
            before=before, after=after, findings=(finding,),
        )]

    refused = ["candidate_correction_unrelated_delta__s1"]
    assert check(widen({"ref-util"})) == ([] if admitted else refused)
    # Keeping the reference is no change; dropping an unrelated one is refused.
    assert check(widen(set())) == []
    assert check(widen({"ref-settings"})) == refused
    assert check(widen({"ref-util", "ref-settings"})) == refused


def test_correction_guard_lets_an_overlap_fix_drop_the_reference_and_its_id():
    def drop_reference(payload):
        directive = _directive_of(payload, 0, 1)
        directive["read_only_references"] = []
        directive["intent"] = "Read options; pkg/engine.py calls it."

    assert _guard(_correction_dag(drop_reference), (_reference_finding(),)) == ()


def test_correction_guard_admits_any_reference_change_under_a_reference_grant():
    from assay.primitives.plan import candidate_correction_guard

    engine_ref = {
        "reference_id": "ref-engine",
        "path": "pkg/engine.py",
        "sha256": "sha256:" + "c" * 64,
        "start_line": 2,
        "end_line": 4,
    }

    def cite_engine(payload):
        _directive_of(payload, 0, 1)["read_only_references"].append(engine_ref)

    def widen_keep_engine(payload):
        cite_engine(payload)
        directive = _directive_of(payload, 0, 1)
        directive["files_in_scope"].append("pkg/engine.py")
        directive["read_only_references"] = [engine_ref]

    def check(findings):
        return [f.id for f in candidate_correction_guard(
            before=_correction_dag(cite_engine),
            after=_correction_dag(widen_keep_engine),
            findings=findings,
        )]

    # The allowance applies to a slice whose grant lacks read_only_references;
    # a slice that holds that grant may change its references freely.
    assert check((_scope_finding(),)) == [
        "candidate_correction_unrelated_delta__s1",
    ]
    assert check((_scope_finding(), _reference_finding())) == []


def test_correction_grants_come_in_the_order_the_dag_lists_its_tiers():
    from assay.primitives.plan import candidate_correction_grants

    def list_later_tier_first(payload):
        payload["tiers"].reverse()

    dag = _correction_dag(list_later_tier_first)
    findings = (
        _scope_finding("t0.s1.intent"),
        _scope_finding("t0.s0.intent"),
        _scope_finding("t1.s2.intent"),
    )

    # t1 depends on t0 but is listed first: grants follow the listing.
    assert [tier.tier_id for tier in dag.tiers] == ["t1", "t0"]
    assert [
        grant.slice_id for grant in candidate_correction_grants(dag, findings)
    ] == ["s2", "s0", "s1"]


@pytest.mark.parametrize("finding", [
    _scope_finding(source="llm"),
    _scope_finding(location="t0.s9.intent"),
    _scope_finding(location="t0.s1.intent.extra"),
    dataclasses.replace(_scope_finding(), category="scope_omits_referenced"),
    Finding(
        id="read_only_source_invalid",
        severity="High",
        category="read_only_source_invalid",
        evidence=(Evidence(
            kind="source_reference_validation",
            location="tier_dag.read_only_references",
            excerpt="t0.s1 pkg/settings.py",
        ),),
        suggested_action="fix it",
        source="deterministic",
    ),
], ids=["model_finding", "unknown_slice", "unknown_location", "unknown_category",
        "dag_level"])
def test_correction_guard_fails_closed_for_unlocated_or_unknown_findings(finding):
    from assay.primitives.plan import candidate_correction_grants

    def edit(payload):
        _directive_of(payload, 0, 1)["intent"] = "Read options as ref-settings shows."

    assert candidate_correction_grants(_correction_dag(), (finding,)) == ()
    findings = _guard(_correction_dag(edit), (finding,))
    assert [f.id for f in findings] == ["candidate_correction_unrelated_delta__s1"]


@pytest.mark.parametrize("slice_index", [0, 1], ids=["unnamed_slice", "named_slice"])
def test_correction_guard_compares_every_directive_field(slice_index):
    from assay.types.dag import MutationRegion

    before = _correction_dag()
    tier = before.tiers[0]
    target = tier.slices[slice_index]
    regioned = dataclasses.replace(target, directive=dataclasses.replace(
        target.directive,
        mutation_regions=(MutationRegion(file=target.directive.files_in_scope[0]),),
    ))
    slices = list(tier.slices)
    slices[slice_index] = regioned
    after = dataclasses.replace(before, tiers=(
        dataclasses.replace(tier, slices=tuple(slices)), *before.tiers[1:],
    ))

    findings = _guard(after, (_scope_finding(),))
    assert [f.id for f in findings] == [
        f"candidate_correction_unrelated_delta__{target.id}"
    ]
    assert "mutation_regions" in findings[0].evidence[0].excerpt


def test_correction_guard_rejects_a_tier_bench_change():
    from assay.types.bench import BenchConfig

    before = _correction_dag()
    after = dataclasses.replace(before, tiers=(
        before.tiers[0],
        dataclasses.replace(
            before.tiers[1],
            smoke_bench_config=BenchConfig(bench_id="bench", runner="runner"),
        ),
    ))

    findings = _guard(after, (_scope_finding(), _reference_finding()))
    assert [f.id for f in findings] == ["candidate_correction_structure_changed"]
    assert "smoke_bench_config" in findings[0].evidence[0].excerpt


_REFERENCE_KEY = ("read_only_source_invalid", "source_reference_validation")
_SCOPE_KEY = ("scope_omits_referenced_path", "intent_text_scan")


@pytest.mark.parametrize(("tier_id", "slice_id", "key", "location"), [
    ("tier_dag", "read_only_references", _REFERENCE_KEY,
     "tier_dag.read_only_references"),
    ("project_context", "runners", _REFERENCE_KEY, "project_context.runners"),
    ("spec", "constraints", _REFERENCE_KEY, "spec.constraints.intent"),
    # The pinned form rendered from the planner's ids spells each location
    # below, so only the DAG-level root rule refuses it.
    ("spec", "constraints", _SCOPE_KEY, "spec.constraints.intent"),
    ("tier_dag", "x", _REFERENCE_KEY, "tier_dag.x.read_only_references"),
    ("plan", "s", _REFERENCE_KEY, "plan.s.read_only_references"),
    ("project_context", "runners", _REFERENCE_KEY,
     "project_context.runners.read_only_references"),
    ("reconcile", "r", _SCOPE_KEY, "reconcile.r.intent"),
])
def test_correction_grants_ignore_dag_level_locations_spelled_by_planner_ids(
    tier_id, slice_id, key, location,
):
    from assay.primitives.plan import (
        candidate_correction_grants,
        candidate_correction_guard,
    )

    def rename(payload):
        payload["tiers"][0]["tier_id"] = tier_id
        payload["tiers"][1]["depends_on"] = [tier_id]
        named = payload["tiers"][0]["slices"][1]
        named["id"] = named["directive"]["slice_id"] = slice_id

    def edit(payload):
        rename(payload)
        _directive_of(payload, 0, 1)["intent"] = "Read options."

    category, kind = key
    finding = Finding(
        id=category,
        severity="High",
        category=category,
        evidence=(Evidence(
            kind=kind,
            location=location,
            excerpt="a DAG-level error",
        ),),
        suggested_action="fix it",
        source="deterministic",
    )
    before = _correction_dag(rename)
    after = _correction_dag(edit)

    assert candidate_correction_grants(before, (finding,)) == ()
    findings = candidate_correction_guard(
        before=before, after=after, findings=(finding,),
    )
    assert [f.id for f in findings] == [
        f"candidate_correction_unrelated_delta__{slice_id}"
    ]
    if key == _REFERENCE_KEY:
        # The single-track repair grants no intent there either.
        delta = _single_track_delta(after, finding, before=before)
        assert delta is not None
        assert delta.id == "candidate_repair_unrelated_delta"


def test_correction_grants_are_typed_per_slice():
    from assay.primitives.plan import (
        CandidateCorrectionGrant,
        candidate_correction_grants,
    )

    grants = candidate_correction_grants(
        _correction_dag(), (_scope_finding(), _reference_finding()),
    )

    assert grants == (CandidateCorrectionGrant(
        tier_id="t0",
        slice_id="s1",
        fields=frozenset({
            "intent", "files_in_scope", "blast_radius", "read_only_references",
        }),
        scope_paths=frozenset({"pkg/engine.py"}),
    ),)


def test_correction_grants_cover_assay_gate_locations():
    from assay.primitives.plan import candidate_correction_grants

    dag = _correction_dag()
    gate_findings = (
        *_requirement_ref_source_findings(
            _correction_dag(
                lambda p: _directive_of(p, 1, 0).update(requirement_refs=["x"])
            ),
            root_spec=_make_spec(),
            round_index=0,
        ),
        Finding(
            id="parallel_conflict_t0_s0_s1",
            severity="Critical",
            category="other",
            evidence=(Evidence(
                kind="parallel_conflict", location="t0:s0|s1", excerpt="shared",
            ),),
            suggested_action="split",
            source="deterministic",
        ),
    )

    grants = {
        grant.slice_id: grant.fields
        for grant in candidate_correction_grants(dag, gate_findings)
    }
    assert grants == {
        "s0": frozenset({"files_in_scope", "creates_paths"}),
        "s1": frozenset({"files_in_scope", "creates_paths"}),
        "s2": frozenset({"requirement_refs"}),
    }


# Every location form a finding could carry for slice s1 of tier t0.
_S1_LOCATION_FORMS = (
    "t0.s1",
    "t0.s1.intent",
    "t0.s1.read_only_references",
    "t0.s1.files_in_scope",
    "t0.s1.creates_paths",
    "t0.s1.directive.slice_id",
    "tier_dag[t0].slices[s1]",
    "tier_dag[t0].slices[s1].directive.intent",
    "tier_dag[t0].slices[s1].directive.verify_mode",
    "t0:s1",
    "t0:s1|s0",
    "tiers[0].slices[1].directive.requirement_refs",
    "tiers[0].slices[1].directive.requirement_refs[0]",
)

_S1_INTENT = "tier_dag[t0].slices[s1].directive.intent"

# The location form each entry of the grant table is emitted at, for s1.
_S1_PINNED_LOCATIONS = {
    ("scope_omits_referenced_path", "intent_text_scan"): {"t0.s1.intent"},
    ("read_only_source_invalid", "source_reference_validation"): {
        "t0.s1.read_only_references",
    },
    ("phantom_reference", "filesystem_check"): {"t0.s1.files_in_scope"},
    ("scope_escape", "path_containment"): {
        "t0.s1.files_in_scope", "t0.s1.creates_paths",
    },
    ("overwrite_collision", "filesystem_check"): {"t0.s1.creates_paths"},
    ("phantom_anchor", "filesystem_check"): {"t0.s1.creates_paths"},
    ("creates_path_not_file", "plan_structure"): {"t0.s1.creates_paths"},
    ("slice_identity_mismatch", "plan_structure"): {"t0.s1.directive.slice_id"},
    ("blast_radius", "directive_path"): {"tier_dag[t0].slices[s1]"},
    ("blast_radius", "scope_size"): {"tier_dag[t0].slices[s1]"},
    ("creates_declaration", "intent_excerpt"): {_S1_INTENT},
    ("deletion", "intent_excerpt"): {_S1_INTENT},
    ("phantom_symbol", "intent_symbol"): {_S1_INTENT},
    ("ungrounded_citation", "intent_cite"): {_S1_INTENT},
    ("verify_mode", "directive_field"): {
        "tier_dag[t0].slices[s1].directive.verify_mode",
    },
    ("other", "missing_requirement_ref"): {
        "tiers[0].slices[1].directive.requirement_refs",
    },
    ("other", "non_root_requirement_ref"): {
        "tiers[0].slices[1].directive.requirement_refs[0]",
    },
    ("other", "empty_plan_scope"): {"t0:s1"},
    ("other", "parallel_conflict"): {"t0:s1|s0"},
    ("test_path_trips_existing", "test_path_probe"): {"t0.s1.creates_paths"},
}

# Entries that grant only through a finding carrying targets.
_TARGETED_ENTRIES = {("test_path_trips_existing", "test_path_probe")}


def _located_finding(category: str, kind: str, location: str) -> Finding:
    return Finding(
        id=f"{category}__{kind}",
        severity="High",
        category=category,
        evidence=(Evidence(kind=kind, location=location, excerpt="located"),),
        suggested_action="fix it",
        source="deterministic",
        targets=(
            ("pkg/elsewhere_test.py",)
            if (category, kind) in _TARGETED_ENTRIES else ()
        ),
    )


def test_correction_grant_table_pins_one_location_form_per_entry():
    from assay.primitives.plan import _CANDIDATE_CORRECTION_FIELD_GRANTS

    assert set(_S1_PINNED_LOCATIONS) == set(_CANDIDATE_CORRECTION_FIELD_GRANTS)


@pytest.mark.parametrize("location", _S1_LOCATION_FORMS)
@pytest.mark.parametrize("entry", sorted(_S1_PINNED_LOCATIONS))
def test_correction_grants_match_only_the_pinned_location_form(entry, location):
    from assay.primitives.plan import candidate_correction_grants

    finding = _located_finding(*entry, location)
    named = {
        grant.slice_id
        for grant in candidate_correction_grants(_correction_dag(), (finding,))
    }

    assert ("s1" in named) == (location in _S1_PINNED_LOCATIONS[entry])


# A consumer's probe found that a planned new test path makes existing tests
# fail; its finding names verified alternative paths as targets.
_PROBE_TARGETS = ("tests/unit/new_test.py", "tests/new_test.py")


def _with_new_test(payload, path: str = "tests/ci/new_test.py") -> None:
    directive = _directive_of(payload, 0, 1)
    directive["creates_paths"] = [path]
    directive["intent"] = f"Read options as ref-settings shows; add {path}."


def _probe_finding(
    location: str = "t0.s1.creates_paths",
    *,
    kind: str = "test_path_probe",
    targets: tuple[str, ...] = _PROBE_TARGETS,
    source: str = "deterministic",
) -> Finding:
    return Finding(
        id="test_path_trips_existing__t0__s1",
        severity="Critical",
        category="test_path_trips_existing",
        evidence=(Evidence(
            kind=kind,
            location=location,
            excerpt=(
                "placeholders at tests/ci/new_test.py made "
                "tests/test_cfg.py::test_lists fail"
            ),
        ),),
        suggested_action="Move tests/ci/new_test.py to one of the targets.",
        source=source,
        targets=targets,
    )


def test_probe_finding_grants_creates_paths_and_intent_on_its_slice_only():
    from assay.primitives.plan import (
        CandidateCorrectionGrant,
        candidate_correction_grants,
    )

    grants = candidate_correction_grants(
        _correction_dag(_with_new_test), (_probe_finding(),),
    )

    assert grants == (
        CandidateCorrectionGrant(
            tier_id="t0",
            slice_id="s1",
            fields=frozenset({"creates_paths", "intent"}),
            scope_paths=frozenset(_PROBE_TARGETS),
        ),
    )


@pytest.mark.parametrize("finding", [
    _probe_finding(targets=()),
    _probe_finding(source="llm"),
    _probe_finding(kind="filesystem_check"),
    _probe_finding("t0.s1.files_in_scope"),
    _probe_finding("t0.s1.intent"),
    _probe_finding("t0.s0.creates_paths", targets=()),
], ids=[
    "no_targets", "model_source", "other_kind", "scope_location",
    "intent_location", "other_slice_no_targets",
])
def test_probe_finding_grants_nothing_without_targets_or_off_its_form(finding):
    from assay.primitives.plan import candidate_correction_grants

    assert candidate_correction_grants(
        _correction_dag(_with_new_test), (finding,),
    ) == ()


def _moved(path: str, *, intent: bool = True):
    def edit(payload):
        _with_new_test(payload)
        directive = _directive_of(payload, 0, 1)
        directive["creates_paths"] = [path]
        if intent:
            directive["intent"] = f"Read options as ref-settings shows; add {path}."

    return edit


@pytest.mark.parametrize("target", _PROBE_TARGETS)
@pytest.mark.parametrize("intent", [True, False])
def test_correction_guard_admits_moving_a_new_test_path_to_a_probe_target(
    target, intent,
):
    from assay.primitives.plan import candidate_correction_guard

    assert candidate_correction_guard(
        before=_correction_dag(_with_new_test),
        after=_correction_dag(_moved(target, intent=intent)),
        findings=(_probe_finding(),),
    ) == ()


def _also(*edits):
    def edit(payload):
        for one in edits:
            one(payload)

    return edit


@pytest.mark.parametrize(("edit", "findings", "refused"), [
    (
        _moved("tests/ci/other_test.py"),
        (_probe_finding(),),
        ["candidate_correction_scope_gain__s1"],
    ),
    (
        _also(
            _moved(_PROBE_TARGETS[0]),
            lambda payload: _directive_of(payload, 0, 1)[
                "files_in_scope"
            ].append(_PROBE_TARGETS[1]),
        ),
        (_probe_finding(),),
        ["candidate_correction_unrelated_delta__s1"],
    ),
    (
        _also(
            _moved(_PROBE_TARGETS[0]),
            lambda payload: _directive_of(payload, 0, 1).update(
                verify_mode="build_only",
            ),
        ),
        (_probe_finding(),),
        ["candidate_correction_unrelated_delta__s1"],
    ),
    (
        _also(
            _moved(_PROBE_TARGETS[0]),
            lambda payload: _directive_of(payload, 0, 0).update(
                creates_paths=[_PROBE_TARGETS[1]],
            ),
        ),
        (_probe_finding(),),
        [
            "candidate_correction_unrelated_delta__s0",
            "candidate_correction_scope_gain__s0",
        ],
    ),
    (
        _moved(_PROBE_TARGETS[0]),
        (_probe_finding(targets=()),),
        [
            "candidate_correction_unrelated_delta__s1",
            "candidate_correction_scope_gain__s1",
        ],
    ),
], ids=[
    "unlisted_path", "files_in_scope", "other_field", "other_slice",
    "finding_without_targets",
])
def test_correction_guard_refuses_more_than_a_move_to_a_probe_target(
    edit, findings, refused,
):
    from assay.primitives.plan import candidate_correction_guard

    assert [
        finding.id
        for finding in candidate_correction_guard(
            before=_correction_dag(_with_new_test),
            after=_correction_dag(edit),
            findings=findings,
        )
    ] == refused


def test_probe_finding_targets_reach_the_prompt_and_survive_the_corpus(tmp_path):
    from assay.primitives.plan import (
        candidate_correction_grants,
        render_candidate_correction_prompt,
    )

    before = _correction_dag(_with_new_test)
    finding = _probe_finding()
    user = render_candidate_correction_prompt(
        _make_spec(), before, (finding,), backend=object(),
    ).user
    assert finding.id in user
    assert all(target in user for target in _PROBE_TARGETS)

    corpus = Corpus(tmp_path)
    verdict = Verdict(
        rubric="pre_review_candidate_gate",
        decision="reject",
        findings=(finding,),
        artifact_ref=corpus.put_artifact(b"candidate", kind="reviewed_artifacts"),
        artifact_commit=None,
        reasoning="deterministic candidate validation",
        coverage=ReviewCoverage(
            complete=True,
            sources_reviewed=("artifact",),
            omissions=(),
        ),
        backend_name=None,
        transcript_ref=None,
        cost_usd=0.0,
        execution=None,
        kind="validate",
    )
    restored = corpus.get_record(
        corpus.put_record(verdict, kind="verdicts"), as_type=Verdict,
    )
    assert restored.findings == (finding,)
    assert [
        (grant.slice_id, grant.scope_paths)
        for grant in candidate_correction_grants(before, restored.findings)
    ] == [("s1", frozenset(_PROBE_TARGETS))]


def test_no_library_code_emits_the_probe_category():
    source_root = Path(__file__).resolve().parents[1] / "src" / "assay"
    naming = sorted(
        path.relative_to(source_root).as_posix()
        for path in source_root.rglob("*.py")
        if "test_path_trips_existing" in path.read_text(encoding="utf-8")
    )
    text = (source_root / "primitives" / "plan.py").read_text(encoding="utf-8")

    # The category is a grant-table key and a docstring word, never a
    # finding the library raises.
    assert naming == ["primitives/plan.py"]
    assert "category=\"test_path_trips_existing\"" not in text
    assert "category='test_path_trips_existing'" not in text


@pytest.mark.parametrize("empty_tier_id", ["t0.s1", "t0:s1"])
def test_correction_grants_ignore_a_tier_id_spelled_as_a_slice_location(
    empty_tier_id,
):
    from assay.primitives.plan import (
        candidate_correction_grants,
        candidate_correction_guard,
    )

    def add_empty_tier(payload):
        payload["tiers"].append(
            {"tier_id": empty_tier_id, "depends_on": ["t1"], "slices": []}
        )

    def shrink(payload):
        add_empty_tier(payload)
        _directive_of(payload, 0, 1)["files_in_scope"] = []
        _directive_of(payload, 0, 1)["creates_paths"] = ["pkg/settings.py"]

    finding = _located_finding("other", "empty_plan_scope", empty_tier_id)
    before = _correction_dag(add_empty_tier)

    assert candidate_correction_grants(before, (finding,)) == ()
    findings = candidate_correction_guard(
        before=before, after=_correction_dag(shrink), findings=(finding,),
    )
    assert [f.id for f in findings] == ["candidate_correction_unrelated_delta__s1"]


def test_correction_grants_nothing_for_a_location_two_slices_render():
    from assay.primitives.plan import (
        candidate_correction_grants,
        candidate_correction_guard,
    )

    # Slice "x.s1" of tier t0 and slice "s1" of tier "t0.x" both render the
    # scope location "t0.x.s1.intent".
    def collide(payload):
        first = payload["tiers"][0]["slices"][0]
        first["id"] = first["directive"]["slice_id"] = "x.s1"
        extra = copy.deepcopy(payload["tiers"][1]["slices"][0])
        extra["id"] = extra["directive"]["slice_id"] = "s1"
        extra["directive"]["files_in_scope"] = ["pkg/extra.py"]
        payload["tiers"].append(
            {"tier_id": "t0.x", "depends_on": ["t1"], "slices": [extra]}
        )

    def edit(tier, index):
        def apply(payload):
            collide(payload)
            _directive_of(payload, tier, index)["intent"] = "Changed."
        return apply

    finding = _scope_finding("t0.x.s1.intent", targets=())
    before = _correction_dag(collide)

    assert candidate_correction_grants(before, (finding,)) == ()
    for tier, index, slice_id in ((0, 0, "x.s1"), (2, 0, "s1")):
        findings = candidate_correction_guard(
            before=before, after=_correction_dag(edit(tier, index)),
            findings=(finding,),
        )
        assert [f.id for f in findings] == [
            f"candidate_correction_unrelated_delta__{slice_id}"
        ]


def test_correction_scope_paths_come_only_from_scope_granting_findings():
    def widen(payload):
        _directive_of(payload, 0, 1)["files_in_scope"].append("pkg/engine.py")

    # The reference finding grants no scope field, so its targets name no
    # path the slice may gain; the scope finding names none.
    reference = dataclasses.replace(
        _reference_finding(), targets=("pkg/engine.py",),
    )
    findings = _guard(
        _correction_dag(widen), (reference, _scope_finding(targets=())),
    )

    assert [f.id for f in findings] == ["candidate_correction_scope_gain__s1"]


def test_correction_scope_gain_excerpt_names_the_targets_it_checks():
    def widen(payload):
        _directive_of(payload, 0, 1)["files_in_scope"].append("pkg/named.py")

    # A finding on another slice names the path; it grants s1 nothing.
    elsewhere = _scope_finding(
        "t1.s2.intent", path="pkg/named.py", targets=("pkg/named.py",),
    )
    findings = {
        f.id: f for f in _guard(_correction_dag(widen), (elsewhere,))
    }

    assert findings["candidate_correction_scope_gain__s1"].evidence[0].excerpt == (
        "correction gave slice 's1' write scope ['pkg/named.py'] outside the "
        "targets of the findings that grant this slice a scope field; those "
        "targets were []"
    )


def _single_track_delta(after: TierDAG, *findings: Finding, before=None):
    return _candidate_repair_delta_finding(
        before=_correction_dag() if before is None else before,
        after=after,
        source="candidate_validator",
        findings=tuple(findings),
    )


@pytest.mark.parametrize("reference_id", [
    "requirement_refs", "verify_mode", "files_in_scope", "creates_paths",
    "slice_id", "dependency-intent", "cycle", "blast_radius",
])
def test_single_track_reference_finding_grants_nothing_its_text_spells(
    reference_id,
):
    def rewire(payload):
        payload["tiers"][1]["depends_on"] = []

    def edit_field(field, value):
        def apply(payload):
            _directive_of(payload, 0, 1)[field] = value
        return apply

    finding = _reference_finding(reference_id)
    for edit in (
        edit_field("requirement_refs", ["the thing"]),
        edit_field("verify_mode", "build_only"),
        edit_field("blast_radius", {"max_files": 9, "languages": []}),
        rewire,
        # Neither the write scope nor the slice id of the named slice.
        edit_field("files_in_scope", ["pkg/settings.py", "pkg/extra.py"]),
        edit_field("files_in_scope", []),
        edit_field("creates_paths", ["pkg/new.py"]),
        edit_field("slice_id", "s1-renamed"),
    ):
        delta = _single_track_delta(_correction_dag(edit), finding)
        assert delta is not None
        assert delta.id == "candidate_repair_unrelated_delta"


def test_single_track_reference_finding_grants_its_slice_references_and_intent():
    def fix_named_slice(payload):
        directive = _directive_of(payload, 0, 1)
        directive["read_only_references"] = []
        directive["intent"] = "Read options; pkg/engine.py calls it."

    def touch_other_slice(field, value):
        def apply(payload):
            fix_named_slice(payload)
            _directive_of(payload, 0, 0)[field] = value
        return apply

    finding = _reference_finding()
    assert _single_track_delta(_correction_dag(fix_named_slice), finding) is None
    for edit in (
        touch_other_slice("intent", "Add the store and more."),
        touch_other_slice("read_only_references", [{
            "reference_id": "ref-other",
            "path": "pkg/other.py",
            "sha256": "sha256:" + "d" * 64,
            "start_line": 1,
            "end_line": 2,
        }]),
    ):
        assert _single_track_delta(_correction_dag(edit), finding) is not None


def test_single_track_reference_category_of_another_kind_keeps_the_text_grant():
    def edit_verify_mode(payload):
        _directive_of(payload, 0, 0)["verify_mode"] = "build_only"

    # Only the located kind is exempt from the text grant: a finding of the
    # same category whose entries are all of another kind still grants the
    # field its excerpt spells.
    other_kind = dataclasses.replace(
        _reference_finding(),
        evidence=(dataclasses.replace(
            _reference_finding().evidence[0], kind="another_check",
        ),),
    )
    assert _single_track_delta(
        _correction_dag(edit_verify_mode), other_kind,
    ) is None
    assert _single_track_delta(
        _correction_dag(edit_verify_mode), _reference_finding(),
    ) is not None
    # One entry of the located kind keeps the whole finding from the text
    # grant, so its entry of another kind spells no field either.
    mixed = dataclasses.replace(
        _reference_finding(),
        evidence=(*_reference_finding().evidence, *other_kind.evidence),
    )
    assert _single_track_delta(_correction_dag(edit_verify_mode), mixed) is not None


def test_single_track_reference_finding_at_an_unresolved_location_grants_no_intent():
    def edit_intent(payload):
        _directive_of(payload, 0, 1)["intent"] = "Read options."

    def drop_references(payload):
        _directive_of(payload, 0, 1)["read_only_references"] = []

    dag_level = _located_finding(
        "read_only_source_invalid", "source_reference_validation",
        "tier_dag.read_only_references",
    )
    unknown = _located_finding(
        "read_only_source_invalid", "source_reference_validation",
        "t0.s9.read_only_references",
    )

    # The candidate-wide location still grants read-only references on every
    # slice; neither it nor an unknown slice grants an intent change.
    assert _single_track_delta(_correction_dag(drop_references), dag_level) is None
    assert _single_track_delta(_correction_dag(edit_intent), dag_level) is not None
    assert _single_track_delta(_correction_dag(edit_intent), unknown) is not None
    assert _single_track_delta(_correction_dag(drop_references), unknown) is not None

    # A real slice named in any form other than the pinned one grants nothing.
    for location in (
        "t0:s1",
        "t0.s1.intent",
        "tier_dag[t0].slices[s1].directive.intent",
    ):
        other_form = _located_finding(
            "read_only_source_invalid", "source_reference_validation", location,
        )
        assert _single_track_delta(
            _correction_dag(drop_references), other_form,
        ) is not None, location
        assert _single_track_delta(
            _correction_dag(edit_intent), other_form,
        ) is not None, location


@pytest.mark.parametrize("tier, index", [(0, 0), (0, 1), (1, 0)])
def test_single_track_wide_reference_finding_grants_nothing_its_text_spells(
    tier, index,
):
    def with_reference(payload):
        directive = _directive_of(payload, tier, index)
        if not directive["read_only_references"]:
            directive["read_only_references"] = [{
                "reference_id": "ref-other",
                "path": "pkg/other.py",
                "sha256": "sha256:" + "d" * 64,
                "start_line": 1,
                "end_line": 2,
            }]

    def edit_field(field, value):
        def apply(payload):
            with_reference(payload)
            _directive_of(payload, tier, index)[field] = value
        return apply

    finding = Finding(
        id="read_only_source_invalid__candidate",
        severity="High",
        category="read_only_source_invalid",
        evidence=(Evidence(
            kind="source_reference_validation",
            location="tier_dag.read_only_references",
            excerpt=(
                "a reference overlaps a write scope; files_in_scope "
                "creates_paths slice_id intent"
            ),
        ),),
        suggested_action=(
            "drop the reference, or change files_in_scope, creates_paths "
            "or slice_id"
        ),
        source="deterministic",
    )
    before = _correction_dag(with_reference)

    # The candidate-wide location grants read-only references on every slice.
    assert _single_track_delta(
        _correction_dag(edit_field("read_only_references", [])),
        finding, before=before,
    ) is None
    # Nothing its text spells: not the write scope, not the slice id.
    for edit in (
        edit_field("files_in_scope", ["pkg/settings.py", "pkg/extra.py"]),
        edit_field("files_in_scope", []),
        edit_field("creates_paths", ["pkg/new.py"]),
        edit_field("slice_id", "renamed"),
    ):
        delta = _single_track_delta(_correction_dag(edit), finding, before=before)
        assert delta is not None
        assert delta.id == "candidate_repair_unrelated_delta"


_OTHER_REFERENCE = {
    "reference_id": "ref-other",
    "path": "pkg/other.py",
    "sha256": "sha256:" + "d" * 64,
    "start_line": 1,
    "end_line": 2,
}


def _edit_directive(*edits):
    def apply(payload):
        for tier, index, field, value in edits:
            _directive_of(payload, tier, index)[field] = copy.deepcopy(value)
    return apply


_LOCATED_GRANT_TAIL = (
    "; that repair was also allowed ['intent', 'read_only_references'] "
    "on slice 's1'"
)


@pytest.mark.parametrize("edits, extra_evidence, changed", [
    # Another slice gains a reference.
    ([(0, 0, "read_only_references", [_OTHER_REFERENCE])], (),
     "['read_only_references']"),
    # The named slice drops its reference and another slice gains one.
    ([(0, 1, "read_only_references", []),
      (0, 0, "read_only_references", [_OTHER_REFERENCE])], (),
     "['read_only_references']"),
    # A field the finding's text spells, on the named slice.
    ([(0, 1, "verify_mode", "build_only")], (), "['verify_mode']"),
    # A second evidence entry of the same finding located at that field.
    ([(0, 1, "verify_mode", "build_only")],
     (Evidence(kind="x", location="t0.s1.verify_mode", excerpt="e"),),
     "['verify_mode']"),
    # The intent of another slice.
    ([(0, 0, "intent", "Changed s0.")], (), "['intent']"),
])
def test_single_track_delta_excerpt_names_the_located_grant(
    edits, extra_evidence, changed,
):
    finding = _reference_finding()
    finding = dataclasses.replace(
        finding, evidence=finding.evidence + extra_evidence,
    )

    delta = _single_track_delta(_correction_dag(_edit_directive(*edits)), finding)

    assert delta is not None
    assert delta.evidence[0].excerpt == (
        f"repair changed unrelated fields {changed}; allowed fields were []"
        + _LOCATED_GRANT_TAIL
    )


def test_single_track_delta_excerpt_lists_located_grants_in_dag_order():
    second = dataclasses.replace(
        _reference_finding(),
        id="read_only_source_invalid__s0",
        evidence=(Evidence(
            kind="source_reference_validation",
            location="t0.s0.read_only_references",
            excerpt="overlap",
        ),),
    )
    after = _correction_dag(_edit_directive((1, 0, "verify_mode", "build_only")))

    for findings in ((_reference_finding(), second), (second, _reference_finding())):
        delta = _single_track_delta(after, *findings)
        assert delta is not None
        assert delta.evidence[0].excerpt == (
            "repair changed unrelated fields ['verify_mode']; allowed fields "
            "were []; that repair was also allowed "
            "['intent', 'read_only_references'] on slice 's0' and "
            "['intent', 'read_only_references'] on slice 's1'"
        )


def test_single_track_delta_excerpt_names_no_grant_when_slice_ids_repeat():
    def repeat_id(payload):
        last = payload["tiers"][1]["slices"][0]
        last["id"] = last["directive"]["slice_id"] = "s1"

    def drop_references(payload):
        repeat_id(payload)
        _directive_of(payload, 0, 1)["read_only_references"] = []

    delta = _single_track_delta(
        _correction_dag(drop_references), _reference_finding(),
        before=_correction_dag(repeat_id),
    )

    # Repeated ids admit no located grant, so the excerpt names none.
    assert delta is not None
    assert delta.evidence[0].excerpt.endswith("; allowed fields were []")


def test_single_track_delta_excerpt_is_unchanged_without_a_located_grant():
    wide = _located_finding(
        "read_only_source_invalid", "source_reference_validation",
        "tier_dag.read_only_references",
    )
    unknown = _located_finding(
        "read_only_source_invalid", "source_reference_validation",
        "t0.s9.read_only_references",
    )
    intent = _correction_dag(_edit_directive((0, 1, "intent", "Read options.")))

    assert _single_track_delta(intent, wide).evidence[0].excerpt == (
        "repair changed unrelated fields ['intent']; allowed fields were "
        "['read_only_references']"
    )
    assert _single_track_delta(intent, unknown).evidence[0].excerpt == (
        "repair changed unrelated fields ['intent']; allowed fields were []"
    )
    # What is admitted does not change.
    assert _single_track_delta(
        _correction_dag(_edit_directive(
            (0, 1, "intent", "Read options."),
            (0, 1, "read_only_references", []),
        )),
        _reference_finding(),
    ) is None


def _name_reference_slice(slice_id):
    def apply(payload):
        named = payload["tiers"][0]["slices"][1]
        named["id"] = named["directive"]["slice_id"] = slice_id
    return apply


def _reference_finding_on(slice_id):
    return dataclasses.replace(
        _reference_finding(),
        evidence=(Evidence(
            kind="source_reference_validation",
            location=f"t0.{slice_id}.read_only_references",
            excerpt="the reference overlaps the slice write scope",
        ),),
    )


# Slice ids that spell a directive field or a structural token.
_SPELLING_SLICE_IDS = ("s1", "depends_on", "files_in_scope")


@pytest.mark.parametrize("slice_id", _SPELLING_SLICE_IDS)
def test_single_track_delta_finding_grants_no_more_on_the_next_repair(slice_id):
    before = _correction_dag(_name_reference_slice(slice_id))

    def edit(payload):
        _name_reference_slice(slice_id)(payload)
        _directive_of(payload, 0, 0)["verify_mode"] = "build_only"

    delta = _single_track_delta(
        _correction_dag(edit), _reference_finding_on(slice_id), before=before,
    )

    assert delta is not None
    assert delta.evidence[0].excerpt.endswith(
        "; that repair was also allowed ['intent', 'read_only_references'] "
        f"on slice {slice_id!r}"
    )
    # The next repair is granted what the excerpt granted before it named the
    # located grant: the fields named ahead of it, nothing on any slice.
    assert _candidate_repair_allowed_fields(
        source="candidate_repair_delta_gate", findings=(delta,),
    ) == frozenset({"verify_mode"})


@pytest.mark.parametrize("slice_id, second", [
    ("s1", "other_intent"),
    ("depends_on", "rewire"),
    ("files_in_scope", "other_scope"),
])
def test_single_track_second_repair_after_a_delta_rejection_stays_narrow(
    tmp_path: Path, slice_id, second,
):
    first = _correction_payload()
    _name_reference_slice(slice_id)(first)
    repair1 = copy.deepcopy(first)
    _directive_of(repair1, 0, 0)["verify_mode"] = "build_only"
    repair2 = copy.deepcopy(repair1)
    if second == "other_intent":
        _directive_of(repair2, 1, 0)["intent"] = "Rewritten freely."
    elif second == "rewire":
        repair2["tiers"][1]["depends_on"] = []
    else:
        _directive_of(repair2, 1, 0)["files_in_scope"] = [
            "pkg/engine.py", "pkg/elsewhere.py",
        ]
    calls = []

    def validate_candidate(candidate):
        calls.append(candidate)
        return (_reference_finding_on(slice_id),) if len(calls) == 1 else ()

    outcome, planner_backend, _critic, _judge = _plan_with_scripts(
        _make_spec(),
        Corpus(tmp_path),
        planner=[json.dumps(p) for p in (first, repair1, repair2)],
        critic=[_VERDICT_PASS],
        judge=[_VERDICT_PASS],
        policy=PlanPolicy(
            max_critique_rounds=0,
            judge_required=True,
            breaker_required=False,
            persistence_veto_threshold=2,
        ),
        candidate_validator=validate_candidate,
        max_candidate_validation_repairs=2,
    )

    assert len(planner_backend.invocations) == 3
    assert outcome.decision == "rejected"
    assert outcome.status == "planner_contract_failure"
    assert outcome.spec.tier_dag is None


def test_fixed_candidate_still_refuses_candidate_validation_repairs(tmp_path):
    with pytest.raises(
        ValueError, match="does not permit candidate validation repairs",
    ):
        plan(
            _make_spec(),
            candidate_dag=_fixed_candidate(),
            critic_backend=object(),
            judge_backend=object(),
            corpus=Corpus(tmp_path),
            critic_rubric=_rubric("critic"),
            judge_rubric=_rubric("judge"),
            max_candidate_validation_repairs=1,
        )


def _missing_scope_finding() -> Finding:
    return Finding(
        id="missing_files_in_scope__s0__src/thing.py",
        severity="Critical",
        category="phantom_reference",
        evidence=(Evidence(
            kind="filesystem_check",
            location="t0.s0.files_in_scope",
            excerpt="src/thing.py does not exist",
        ),),
        suggested_action="correct files_in_scope",
        source="deterministic",
    )


def test_correction_prompt_is_the_existing_repair_prompt(tmp_path):
    from assay.primitives.plan import (
        CandidateCorrectionPrompt,
        render_candidate_correction_prompt,
    )

    finding = _missing_scope_finding()
    seen: list[TierDAG] = []

    def validate_candidate(candidate):
        seen.append(candidate)
        return (finding,)

    policy = PlanPolicy(
        max_critique_rounds=0,
        judge_required=False,
        breaker_required=False,
        max_total_slices=7,
        max_total_tiers=3,
        planner_guidance="Keep increments small.",
    )
    spec = _make_spec()
    outcome, planner_backend, _, _ = _plan_with_scripts(
        spec,
        Corpus(tmp_path),
        planner=[json.dumps(_DAG_OK), json.dumps(_DAG_OK)],
        critic=[],
        policy=policy,
        candidate_validator=validate_candidate,
        max_candidate_validation_repairs=1,
    )
    assert outcome.status == "planner_contract_failure"
    repair_invocation = planner_backend.invocations[1]

    prompt = render_candidate_correction_prompt(
        spec, seen[0], (finding,), backend=planner_backend, policy=policy,
    )

    assert isinstance(prompt, CandidateCorrectionPrompt)
    assert prompt.system == repair_invocation.system
    assert prompt.user == repair_invocation.user
    assert prompt.response_schema == repair_invocation.response_schema
    assert prompt.user.count('"suggested_action": "correct files_in_scope"') == 1


def test_correction_prompt_omits_the_relative_bound_of_a_later_gate_repair(tmp_path):
    from assay.primitives.plan import render_candidate_correction_prompt

    unquoted = copy.deepcopy(_DAG_OK)
    unquoted["tiers"][0]["slices"][0]["directive"]["requirement_refs"] = [
        "a clause the task never states",
    ]
    policy = PlanPolicy(
        max_critique_rounds=0, judge_required=False, breaker_required=False,
    )
    spec = _make_spec()
    _, planner_backend, _, _ = _plan_with_scripts(
        spec,
        Corpus(tmp_path),
        planner=[json.dumps(unquoted), json.dumps(unquoted)],
        critic=[],
        policy=policy,
        candidate_validator=lambda candidate: (),
        max_candidate_validation_repairs=1,
    )
    repair = planner_backend.invocations[1]
    candidate = _parse_tier_dag(unquoted)
    findings = _requirement_ref_source_findings(
        candidate, root_spec=spec, round_index=0,
    )
    assert findings

    prompt = render_candidate_correction_prompt(
        spec, candidate, findings, backend=planner_backend, policy=policy,
    )

    assert prompt.system == repair.system
    rendered, sent = prompt.user.splitlines(), repair.user.splitlines()
    assert set(rendered) <= set(sent)
    extra = [line for line in sent if line not in set(rendered)]
    assert any("at most" in line and "total slices" in line for line in extra)


def test_correction_prompt_reads_the_spec_policy_by_default():
    from assay.primitives.plan import render_candidate_correction_prompt

    spec = dataclasses.replace(
        _make_spec(), plan_policy=PlanPolicy(max_total_tiers=4),
    )
    prompt = render_candidate_correction_prompt(
        spec, _fixed_candidate(), (_missing_scope_finding(),),
        backend=ScriptedBackend([]),
    )
    assert "at most 4 total tiers" in prompt.user
    assert "Previous canonical TierDAG" in prompt.user


def test_correction_prompt_is_the_repair_of_the_candidate_the_validator_saw(
    tmp_path,
):
    from assay.primitives.plan import render_candidate_correction_prompt

    finding = _missing_scope_finding()
    seen: list[TierDAG] = []

    def mark(candidate):
        tier = candidate.tiers[0]
        first = tier.slices[0]
        directive = dataclasses.replace(
            first.directive, intent=first.directive.intent + " Marked.",
        )
        return dataclasses.replace(candidate, tiers=(dataclasses.replace(
            tier, slices=(dataclasses.replace(first, directive=directive),),
        ),))

    def validate_candidate(candidate):
        seen.append(candidate)
        return (finding,)

    policy = PlanPolicy(
        max_critique_rounds=0, judge_required=False, breaker_required=False,
    )
    spec = _make_spec()
    _, planner_backend, _, _ = _plan_with_scripts(
        spec,
        Corpus(tmp_path),
        planner=[json.dumps(_DAG_OK), json.dumps(_DAG_OK)],
        critic=[],
        policy=policy,
        candidate_transform=mark,
        candidate_validator=validate_candidate,
        max_candidate_validation_repairs=1,
    )
    repair = planner_backend.invocations[1]

    def render(candidate):
        return render_candidate_correction_prompt(
            spec, candidate, (finding,), backend=planner_backend, policy=policy,
        )

    # Equal for the candidate as the validator received it, after the
    # transform; not for the planner's parsed output.
    assert render(seen[0]).user == repair.user
    assert render(_parse_tier_dag(_DAG_OK)).user != repair.user


def test_correction_prompt_omits_the_compaction_section_of_a_size_repair(
    tmp_path,
):
    from assay.primitives.plan import render_candidate_correction_prompt

    candidate = _correction_dag()
    policy = PlanPolicy(
        max_critique_rounds=0, judge_required=False, breaker_required=False,
        max_total_slices=2, inflation_compaction_retries=1,
    )
    spec = _make_spec()
    _, planner_backend, _, _ = _plan_with_scripts(
        spec,
        Corpus(tmp_path),
        planner=[json.dumps(_correction_payload())] * 2,
        critic=[],
        policy=policy,
        candidate_validator=lambda _candidate: (),
        max_candidate_validation_repairs=1,
    )
    repair = planner_backend.invocations[1]
    bound = Finding(
        id="plan_size_bound_exceeded",
        severity="High",
        category="other",
        evidence=(Evidence(
            kind="plan_size_bound",
            location="plan_round_0",
            excerpt=(
                "3 slices exceeds cap 2; anchor=3, the complete DAG must "
                "preserve intent within the cap"
            ),
        ),),
        suggested_action=(
            "compact tightly coupled work into independently implementable "
            "and verifiable increments while preserving all original "
            "behavior and grounded paths"
        ),
        source="deterministic",
    )

    prompt = render_candidate_correction_prompt(
        spec, candidate, (bound,), backend=planner_backend, policy=policy,
    )

    assert prompt.system == repair.system
    rendered, sent = prompt.user.splitlines(), repair.user.splitlines()
    assert [line for line in rendered if line not in set(sent)] == []
    extra = [line for line in sent if line not in set(rendered)]
    assert extra[0] == "## Required bounded compaction repair"
    assert len(extra) == 2 and "compaction repair" in extra[1]


def test_correction_prompt_shows_one_finding_per_feedback_key():
    from assay.primitives.plan import render_candidate_correction_prompt

    def finding(
        finding_id, *, source_id="artifact", kind="filesystem_check",
        location="t0.s0.files_in_scope", action="correct files_in_scope",
    ):
        return Finding(
            id=finding_id,
            severity="High",
            category="phantom_reference",
            evidence=(Evidence(
                kind=kind,
                location=location,
                excerpt="the path does not exist",
                source_id=source_id,
            ),),
            suggested_action=action,
            source="deterministic",
        )

    def shown(*findings):
        user = render_candidate_correction_prompt(
            _make_spec(), _fixed_candidate(), findings, backend=object(),
        ).user
        return [f.id for f in findings if f'"id": "{f.id}"' in user]

    # Every source that begins with prior: counts as one; the later is shown.
    assert shown(
        finding("first", source_id="prior:critic:1:x"),
        finding("second", source_id="prior:judge:2:y"),
    ) == ["second"]
    # Other sources and the kind are compared exactly.
    assert shown(
        finding("first", source_id="alpha"), finding("second", source_id="beta"),
    ) == ["first", "second"]
    assert shown(
        finding("first"), finding("second", kind="FILESYSTEM_CHECK"),
    ) == ["first", "second"]
    # The location is lowercased and trimmed, with character spans ignored;
    # the action is lowercased with whitespace collapsed.
    assert shown(
        finding("first", location="t0.s0.files_in_scope chars:1-4"),
        finding(
            "second",
            location=" T0.S0.FILES_IN_SCOPE chars:7-9 ",
            action="Correct  files_in_scope",
        ),
    ) == ["second"]


def test_correction_names_are_exported_as_public_api():
    import assay.primitives as primitives

    plan_module = sys.modules["assay.primitives.plan"]
    for name in (
        "CandidateCorrectionGrant",
        "CandidateCorrectionPrompt",
        "candidate_correction_grants",
        "candidate_correction_guard",
        "render_candidate_correction_prompt",
    ):
        assert name in primitives.__all__
        assert name in plan_module.__all__
        assert getattr(primitives, name) is getattr(plan_module, name)


def _candidate_validation_reasoning(corpus: Corpus, outcome) -> list[str]:
    return [
        verdict.reasoning
        for verdict in _staged_verdicts(corpus, outcome)
        if verdict.rubric == "candidate_validation"
    ]


def test_candidate_validation_verdict_names_the_fixed_candidate_rule(tmp_path):
    corpus = Corpus(tmp_path)
    outcome = plan(
        _make_spec(),
        candidate_dag=_fixed_candidate(),
        critic_backend=object(),
        judge_backend=object(),
        corpus=corpus,
        critic_rubric=_rubric("critic"),
        judge_rubric=_rubric("judge"),
        candidate_validator=lambda _candidate: (_missing_scope_finding(),),
    )

    (reasoning,) = _candidate_validation_reasoning(corpus, outcome)
    assert outcome.status == "candidate_validation_rejected"
    assert "exhausted" not in reasoning
    assert reasoning.endswith(
        "a fixed candidate permits no correction; revised bytes require a "
        "new invocation."
    )


def test_candidate_validation_verdict_names_a_zero_allowance(tmp_path):
    corpus = Corpus(tmp_path)
    outcome, _, _, _ = _plan_with_scripts(
        _make_spec(),
        corpus,
        planner=[json.dumps(_DAG_OK)],
        critic=[],
        policy=PlanPolicy(max_critique_rounds=0, judge_required=False),
        candidate_validator=lambda _candidate: (_missing_scope_finding(),),
    )

    (reasoning,) = _candidate_validation_reasoning(corpus, outcome)
    assert outcome.status == "planner_contract_failure"
    assert "exhausted" not in reasoning
    assert reasoning.endswith("no correction is allowed (allowance 0).")


def test_candidate_validation_verdict_counts_used_corrections(tmp_path):
    corpus = Corpus(tmp_path)
    outcome, _, _, _ = _plan_with_scripts(
        _make_spec(),
        corpus,
        planner=[json.dumps(_DAG_OK), json.dumps(_DAG_OK)],
        critic=[],
        policy=PlanPolicy(max_critique_rounds=0, judge_required=False),
        candidate_validator=lambda _candidate: (_missing_scope_finding(),),
        max_candidate_validation_repairs=1,
    )

    first, second = _candidate_validation_reasoning(corpus, outcome)
    assert first.endswith("one bounded Planner-only correction was authorized.")
    assert second.endswith("1 of 1 bounded correction(s) used; none remains.")


def test_planner_protocol_states_the_reference_rules():
    prompt = " ".join(_PLANNER_SYSTEM_PROMPT.split())

    assert (
        "Refer to a read-only reference in intent only by its `reference_id`, "
        "never by its path." in prompt
    )
    assert (
        "Never cite a file in the slice's own `files_in_scope` or "
        "`creates_paths` as a read-only reference." in prompt
    )
    assert "Refer to the stable ID in intent;" not in prompt
