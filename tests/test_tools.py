from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import Annotated, Any, Literal

import pytest

from agentic_workflow_engine import (
    Tool,
    ToolArgumentError,
    ToolNotFoundError,
    ToolRegistry,
    ToolSchemaError,
    schema_for,
    tool,
)
from agentic_workflow_engine.tools import parse_docstring, serialize_result


class Priority(enum.Enum):
    LOW = "low"
    HIGH = "high"


@dataclass
class Address:
    """A postal address."""

    city: str
    zip_code: str | None = None


@tool
def create_ticket(
    title: str,
    priority: Priority = Priority.LOW,
    tags: list[str] | None = None,
    estimate_hours: float = 1.0,
    channel: Literal["email", "chat"] = "email",
) -> dict[str, Any]:
    """Open a support ticket.

    The ticket is stored in the help desk.

    Args:
        title: Short summary of the issue.
        priority: How urgent the ticket is.
        tags: Free-form labels used for
            routing and reporting.
        estimate_hours: Expected effort.
        channel: Where the customer reached out.
    """
    return {
        "title": title,
        "priority": priority,
        "tags": tags,
        "estimate_hours": estimate_hours,
        "channel": channel,
    }


def test_schema_generated_from_type_hints_and_docstring() -> None:
    assert create_ticket.name == "create_ticket"
    assert create_ticket.description == "Open a support ticket."
    params = create_ticket.parameters
    assert params["type"] == "object"
    assert params["required"] == ["title"]
    assert params["additionalProperties"] is False
    props = params["properties"]
    assert props["title"] == {"type": "string", "description": "Short summary of the issue."}
    assert props["priority"] == {
        "enum": ["low", "high"],
        "type": "string",
        "description": "How urgent the ticket is.",
        "default": "low",
    }
    assert props["tags"]["anyOf"] == [
        {"type": "array", "items": {"type": "string"}},
        {"type": "null"},
    ]
    assert props["tags"]["description"] == "Free-form labels used for routing and reporting."
    assert props["estimate_hours"]["type"] == "number"
    assert props["channel"]["enum"] == ["email", "chat"]


@pytest.mark.parametrize(
    ("annotation", "expected"),
    [
        (str, {"type": "string"}),
        (int, {"type": "integer"}),
        (float, {"type": "number"}),
        (bool, {"type": "boolean"}),
        (None, {"type": "null"}),
        (Any, {}),
        (dict[str, int], {"type": "object", "additionalProperties": {"type": "integer"}}),
        (set[int], {"type": "array", "items": {"type": "integer"}, "uniqueItems": True}),
        (tuple[int, ...], {"type": "array", "items": {"type": "integer"}}),
        (
            tuple[int, str],
            {
                "type": "array",
                "prefixItems": [{"type": "integer"}, {"type": "string"}],
                "minItems": 2,
                "maxItems": 2,
            },
        ),
        (Literal[1, 2], {"enum": [1, 2], "type": "integer"}),
        (Annotated[int, "how many"], {"type": "integer", "description": "how many"}),
        (int | str, {"anyOf": [{"type": "integer"}, {"type": "string"}]}),
    ],
)
def test_schema_for_supported_types(annotation: Any, expected: dict[str, Any]) -> None:
    assert schema_for(annotation) == expected


def test_schema_for_dataclass_is_nested_object() -> None:
    assert schema_for(Address) == {
        "type": "object",
        "properties": {
            "city": {"type": "string"},
            "zip_code": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        },
        "required": ["city"],
        "additionalProperties": False,
        "description": "A postal address.",
    }


def test_unsupported_annotations_raise() -> None:
    with pytest.raises(ToolSchemaError):
        schema_for(object)
    with pytest.raises(ToolSchemaError, match="dict keys"):
        schema_for(dict[int, str])


def no_annotation(x):  # type: ignore[no-untyped-def]
    return x


def var_args(*items: int) -> int:
    return sum(items)


def test_signatures_that_cannot_be_described_are_rejected() -> None:
    with pytest.raises(ToolSchemaError, match="type annotation"):
        Tool.from_function(no_annotation)
    with pytest.raises(ToolSchemaError, match=r"\*args"):
        Tool.from_function(var_args)
    with pytest.raises(ToolSchemaError, match="invalid tool name"):
        Tool.from_function(var_args, name="has spaces")


def test_invoke_validates_and_converts_arguments() -> None:
    result = create_ticket.invoke(
        {"title": "Printer on fire", "priority": "high", "estimate_hours": 2, "tags": ["hw"]}
    )
    assert result["priority"] is Priority.HIGH
    assert result["estimate_hours"] == 2.0
    assert isinstance(result["estimate_hours"], float)
    assert result["tags"] == ["hw"]


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({}, "missing required field 'title'"),
        ({"title": "x", "bogus": 1}, "unexpected field 'bogus'"),
        ({"title": 3}, "expected string"),
        ({"title": "x", "priority": "urgent"}, "not one of"),
        ({"title": "x", "estimate_hours": True}, "expected number"),
        ({"title": "x", "tags": ["ok", 2]}, "matches none"),
        ({"title": "x", "channel": "fax"}, "not one of"),
    ],
)
def test_invalid_arguments_raise_tool_argument_error(arguments: dict, message: str) -> None:
    with pytest.raises(ToolArgumentError, match=message):
        create_ticket.invoke(arguments)


@tool(name="ship", description="Ship a parcel.", sensitive=True)
def ship_parcel(to: Address, weights: tuple[float, float]) -> str:
    return f"{to.city}:{to.zip_code}:{weights}"


def test_dataclass_and_tuple_arguments_are_rebuilt() -> None:
    assert ship_parcel.sensitive is True
    assert ship_parcel.description == "Ship a parcel."
    out = ship_parcel.invoke({"to": {"city": "Lyon", "zip_code": "69001"}, "weights": [1, 2.5]})
    assert out == "Lyon:69001:(1.0, 2.5)"
    with pytest.raises(ToolArgumentError, match="unexpected field 'country'"):
        ship_parcel.invoke({"to": {"city": "Lyon", "country": "FR"}, "weights": [1, 2]})
    with pytest.raises(ToolArgumentError, match="expected 2 items"):
        ship_parcel.invoke({"to": {"city": "Lyon"}, "weights": [1]})


def test_integer_rejects_booleans_and_floats() -> None:
    @tool
    def repeat(times: int) -> int:
        return times

    assert repeat.invoke({"times": 3}) == 3
    for bad in (True, 2.5, "3"):
        with pytest.raises(ToolArgumentError):
            repeat.invoke({"times": bad})


def test_tool_object_stays_directly_callable() -> None:
    assert create_ticket("x")["priority"] is Priority.LOW


def test_registry_register_get_and_schemas() -> None:
    registry = ToolRegistry([create_ticket])

    @registry.tool(sensitive=True)
    def delete_ticket(ticket_id: int) -> str:
        """Delete a ticket permanently."""
        return f"deleted {ticket_id}"

    assert len(registry) == 2
    assert "delete_ticket" in registry
    assert registry.get("delete_ticket").sensitive is True
    assert [s["name"] for s in registry.schemas()] == ["create_ticket", "delete_ticket"]
    assert registry.schemas()[1]["parameters"]["properties"] == {"ticket_id": {"type": "integer"}}
    assert {t.name for t in registry} == {"create_ticket", "delete_ticket"}

    with pytest.raises(ToolNotFoundError, match="unknown tool 'nope'"):
        registry.get("nope")
    with pytest.raises(ToolSchemaError, match="already registered"):
        registry.register(create_ticket)


def test_register_can_override_sensitivity_without_mutating_original() -> None:
    registry = ToolRegistry()
    registered = registry.register(create_ticket, sensitive=True)
    assert registered.sensitive is True
    assert create_ticket.sensitive is False


def test_parse_docstring_handles_types_and_other_sections() -> None:
    summary, params = parse_docstring(
        """Search the knowledge base
        for articles.

        Args:
            query (str): Text to look for.
            limit: Max results.

        Returns:
            matches: ignored because it is not an argument.
        """
    )
    assert summary == "Search the knowledge base for articles."
    assert params == {"query": "Text to look for.", "limit": "Max results."}
    assert parse_docstring(None) == ("", {})


def test_serialize_result() -> None:
    assert serialize_result("plain") == "plain"
    assert serialize_result({"a": 1}) == '{"a": 1}'
    assert serialize_result(Address(city="Paris")) == '{"city": "Paris", "zip_code": null}'
    assert serialize_result(Priority.HIGH) == '"high"'
