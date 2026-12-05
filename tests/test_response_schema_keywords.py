# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""No response schema node combines ``pattern`` with a length bound.

Some constrained decoders cannot enforce a pattern together with
``minLength`` or ``maxLength`` and refuse every request that carries such a
node. A bounded pattern states its bound inside the pattern instead (a
counted repetition between the anchors).

The walk covers every response schema the library hands to a backend: the
planner's TierDAG schema (also rendered by its output contract) and the
review, chunk-map and intermediate-reduce schemas with their finding schema.
A new schema factory or schema-bearing output contract fails the inventory
test below until it is added to the walk.
"""

from __future__ import annotations

import copy
import importlib
import pkgutil
import re
from collections.abc import Iterator
from typing import Any

import pytest

import assay.primitives
from assay import Rubric
from assay.primitives.plan import _parse_tier_dag, _tier_dag_response_schema
from assay.primitives.prompt_abi import PromptOutputContract

# The package re-exports functions named like these modules.
plan_module = importlib.import_module("assay.primitives.plan")
review_module = importlib.import_module("assay.primitives.review")

_LENGTH_KEYWORDS = ("minLength", "maxLength")


def _rubric(required_criteria: tuple[str, ...]) -> Rubric:
    return Rubric(
        name="schema-walk",
        system_prompt="Review the artifact.",
        user_template="{artifact}",
        required_criteria=required_criteria,
    )


def _response_schemas() -> dict[str, Any]:
    return {
        "plan._tier_dag_response_schema": _tier_dag_response_schema(),
        "plan._PLANNER_OUTPUT_CONTRACT": (
            plan_module._PLANNER_OUTPUT_CONTRACT.response_schema
        ),
        "review._finding_response_schema": (
            review_module._finding_response_schema()
        ),
        "review._review_response_schema": (
            review_module._review_response_schema(_rubric(()))
        ),
        "review._review_response_schema[criteria]": (
            review_module._review_response_schema(_rubric(("c1", "c2")))
        ),
        "review._chunk_response_schema": review_module._chunk_response_schema(),
        "review._intermediate_response_schema": (
            review_module._intermediate_response_schema()
        ),
    }


def _schema_nodes(value: object, path: str) -> Iterator[tuple[str, dict]]:
    if isinstance(value, dict):
        yield path, value
        for key, child in value.items():
            yield from _schema_nodes(child, f"{path}/{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from _schema_nodes(child, f"{path}/{index}")


def _pattern_with_length_bound(schema: object) -> list[str]:
    return [
        path
        for path, node in _schema_nodes(schema, "#")
        if isinstance(node.get("pattern"), str)
        and any(
            isinstance(node.get(keyword), int) for keyword in _LENGTH_KEYWORDS
        )
    ]


@pytest.mark.parametrize("name", sorted(_response_schemas()))
def test_no_response_schema_node_combines_pattern_with_a_length_bound(name):
    schema = _response_schemas()[name]
    assert schema is not None
    assert _pattern_with_length_bound(schema) == []


def test_walk_finds_a_pattern_beside_a_length_bound():
    node = {"type": "string", "pattern": "^[a-z]+$", "maxLength": 4}
    schema = {
        "type": "object",
        "properties": {"pattern": {"type": "string"}, "name": node},
    }
    assert _pattern_with_length_bound(schema) == ["#/properties/name"]
    assert _pattern_with_length_bound(
        {"type": "array", "items": {**node, "minLength": 1}}
    ) == ["#/items"]


def test_walk_covers_every_schema_factory_and_output_contract():
    """Every response schema the library defines is in the walk above."""

    found: dict[int, str] = {}
    for info in pkgutil.iter_modules(assay.primitives.__path__):
        module = importlib.import_module(f"assay.primitives.{info.name}")
        for attr, value in vars(module).items():
            schema_factory = callable(value) and attr.endswith(
                "_response_schema"
            )
            schema_contract = (
                isinstance(value, PromptOutputContract)
                and value.response_schema is not None
            )
            if schema_factory or schema_contract:
                found.setdefault(id(value), f"{info.name}.{attr}")
    walked = {
        id(plan_module._tier_dag_response_schema),
        id(plan_module._PLANNER_OUTPUT_CONTRACT),
        id(review_module._finding_response_schema),
        id(review_module._review_response_schema),
        id(review_module._chunk_response_schema),
        id(review_module._intermediate_response_schema),
    }
    assert sorted(found[key] for key in set(found) - walked) == []
    assert walked <= set(found)


# --- the build_settings node: boundaries ------------------------------------

_BUILD_SETTING_CASES = [
    pytest.param("", id="empty"),
    pytest.param("w", id="one-character"),
    pytest.param("w" * 64, id="64-characters"),
    pytest.param("w" * 65, id="65-characters"),
    pytest.param("wid-gets", id="character-outside-the-set"),
    pytest.param("widgets\n", id="final-line-feed"),
    pytest.param("w" * 63 + "\n", id="63-characters-and-line-feed"),
    pytest.param("w" * 64 + "\n", id="64-characters-and-line-feed"),
]


def _build_settings_items() -> dict[str, Any]:
    items = _tier_dag_response_schema()["properties"]["build_settings"]["items"]
    assert isinstance(items, dict)
    return items


def test_build_settings_node_states_its_bound_inside_the_pattern():
    assert _build_settings_items() == {
        "type": "string",
        "pattern": "^[A-Za-z0-9_.]{1,64}$",
    }


@pytest.mark.parametrize("value", _BUILD_SETTING_CASES)
def test_build_settings_node_admits_one_to_64_characters_of_the_set(value):
    """JSON Schema patterns are ECMA-262: ``$`` matches only at the end.

    So the node admits exactly one to 64 characters of the set, as the
    previous pattern with ``minLength`` 1 and ``maxLength`` 64 did.
    """

    pattern = _build_settings_items()["pattern"]
    assert isinstance(pattern, str) and pattern.endswith("$")
    ecma_end = pattern[:-1] + r"\Z"
    expected = (
        1 <= len(value) <= 64
        and re.fullmatch(r"[A-Za-z0-9_.]+", value) is not None
    )
    assert (re.search(ecma_end, value) is not None) is expected


@pytest.mark.parametrize("value", _BUILD_SETTING_CASES)
def test_parser_keeps_any_string_setting_for_the_workflow_rule(value):
    """The parser checks only that settings are strings, before and after.

    Which strings are admissible is the workflow's rule after transport; the
    response schema never stands in for that check.
    """

    payload = {
        "tiers": [],
        "build_settings": [value],
    }
    dag = _parse_tier_dag(copy.deepcopy(payload))
    assert dag is not None
    assert dag.build_settings == (value,)
