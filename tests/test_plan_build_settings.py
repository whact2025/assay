# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""The plan's optional build settings (``TierDAG.build_settings``).

A plan without settings keeps its exact review bytes and canonical hash; a
plan with settings carries them through the planner reply, the review bytes
and the persisted record.
"""

from __future__ import annotations

import copy
import json

import pytest

from assay import Slice, Spec, Tier, TierDAG
from assay.canonical import hash_record, parse, serialize
from assay.corpus.codec import decode_dataclass
from assay.primitives.plan import (
    _PLANNER_SYSTEM_PROMPT,
    _parse_tier_dag,
    _serialize_tier_dag,
    _tier_dag_response_schema,
)

_PAYLOAD = {
    "tiers": [{
        "tier_id": "t0",
        "depends_on": [],
        "slices": [{
            "id": "s1",
            "directive": {
                "slice_id": "s1",
                "intent": "Add the widget.",
                "requirement_refs": ["Add the widget."],
                "files_in_scope": ["widget.go"],
                "creates_paths": [],
                "verify_mode": "tests",
                "blast_radius": {"max_files": 1, "languages": []},
            },
        }],
    }],
}

# Taken before ``build_settings`` existed: a plan without settings keeps them.
_REVIEW_BYTES_SHA256 = (
    "9baec972a539ca1f4f40319ed534f23b382723dafcfd0c2ae0273e0694bb540d"
)
_CANONICAL_HASH = (
    "sha256:0cc04dfed1ff44fec9b728255d650ca7c7e49bd9ee64134f2b2dd0e57c41019b"
)


def _dag(**extra: object) -> TierDAG:
    payload = copy.deepcopy(_PAYLOAD)
    payload.update(extra)
    dag = _parse_tier_dag(payload)
    assert dag is not None
    return dag


def test_plan_without_settings_keeps_its_bytes_and_hash():
    import hashlib

    dag = _dag()
    review = _serialize_tier_dag(dag)
    assert b"build_settings" not in review
    assert hashlib.sha256(review).hexdigest() == _REVIEW_BYTES_SHA256
    assert hash_record(dag) == _CANONICAL_HASH
    assert b"build_settings" not in serialize(dag)


def test_reply_with_settings_round_trips():
    dag = _dag(build_settings=["widgets"])
    assert dag.build_settings == ("widgets",)
    review = json.loads(_serialize_tier_dag(dag))
    assert review["build_settings"] == ["widgets"]
    assert list(review) == ["tiers", "build_settings"]
    assert _parse_tier_dag(review) == dag
    assert hash_record(dag) != hash_record(_dag())


@pytest.mark.parametrize(
    "value",
    [
        pytest.param("widgets", id="not-a-list"),
        pytest.param([1], id="not-a-string"),
        pytest.param([["widgets"]], id="nested"),
        pytest.param([{"tag": "widgets"}], id="object"),
    ],
)
def test_reply_with_malformed_settings_is_no_candidate(value):
    payload = copy.deepcopy(_PAYLOAD)
    payload["build_settings"] = value
    assert _parse_tier_dag(payload) is None


def test_reply_and_stored_bytes_without_the_key_have_no_settings():
    assert _dag().build_settings == ()
    assert TierDAG(tiers=()).build_settings == ()


def test_tier_dag_requires_a_tuple_of_strings():
    with pytest.raises(TypeError):
        TierDAG(tiers=(), build_settings=["widgets"])  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        TierDAG(tiers=(), build_settings=(1,))  # type: ignore[arg-type]


def test_response_schema_requires_bounded_single_token_settings():
    schema = _tier_dag_response_schema()
    assert schema["required"] == ["tiers", "build_settings"]
    assert schema["additionalProperties"] is False
    assert schema["properties"]["build_settings"] == {
        "type": "array",
        "items": {
            "type": "string",
            "pattern": "^[A-Za-z0-9_.]+$",
            "minLength": 1,
            "maxLength": 64,
        },
        "maxItems": 8,
        "uniqueItems": True,
    }


def test_planner_prompt_states_the_build_settings_rule():
    assert (
        "`build_settings` (top level, beside `tiers`) lists the compile-time "
        "build settings"
    ) in " ".join(_PLANNER_SYSTEM_PROMPT.split())
    assert "never infer one from the repository" in " ".join(
        _PLANNER_SYSTEM_PROMPT.split()
    )


_SPEC_YAML = """
schema_version: 1
project_context:
  project: widget
  repo_url: https://example.test/widget.git
  base_commit: "0000000"
  branch: main
  submodule_path: null
  runners: {}
intent: |
  Build the widget with the widgets tag.
constraints: []
done_criteria: []
"""


def _spec(dag: TierDAG) -> Spec:
    return Spec.from_yaml(_SPEC_YAML).with_tier_dag(dag)


def test_persisted_plan_decodes_with_and_without_the_field():
    with_settings = _spec(_dag(build_settings=["widgets"]))
    restored = decode_dataclass(parse(serialize(with_settings)), Spec)
    assert restored.tier_dag.build_settings == ("widgets",)
    assert restored == with_settings

    legacy = parse(serialize(_spec(_dag())))
    assert "build_settings" not in legacy["tier_dag"]
    assert decode_dataclass(legacy, Spec).tier_dag.build_settings == ()


def test_slice_and_tier_types_are_unchanged():
    tier = Tier(tier_id="t0", slices=(Slice(id="s1", directive=_dag().tiers[0]
                                            .slices[0].directive),),
                depends_on=())
    assert TierDAG(tiers=(tier,)) == TierDAG(tiers=(tier,), build_settings=())
