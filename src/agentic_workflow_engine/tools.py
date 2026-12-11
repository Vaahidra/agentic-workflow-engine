"""Tool registry with JSON-schema generation from Python type hints.

Decorate a plain, fully annotated function with :func:`tool` and the engine
derives everything the model needs:

* the tool description from the first paragraph of the docstring,
* parameter descriptions from a Google-style ``Args:`` section or from
  ``Annotated[T, "description"]``,
* a JSON schema (draft 2020-12 subset) from the annotations and defaults.

Arguments produced by the model are validated against that schema and
converted back to rich Python values (enums, dataclasses, tuples) before the
function is called.
"""

from __future__ import annotations

import dataclasses
import enum
import inspect
import json
import re
import types
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal, Union, get_args, get_origin, get_type_hints, overload

from .errors import ToolArgumentError, ToolNotFoundError, ToolSchemaError

JsonSchema = dict[str, Any]

_TOOL_NAME = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_PRIMITIVES: dict[type, str] = {str: "string", int: "integer", float: "number", bool: "boolean"}


# -- schema generation --------------------------------------------------------------------------


def schema_for(annotation: Any) -> JsonSchema:
    """Return the JSON schema describing ``annotation``.

    Supported: ``str``, ``int``, ``float``, ``bool``, ``None``, ``Any``,
    ``list[T]``, ``set[T]``, ``tuple[T, ...]``, ``dict[str, T]``, ``Literal``,
    ``Enum`` subclasses, ``X | Y`` / ``Optional[X]``, ``Annotated`` and dataclasses.
    """
    if annotation is Any:
        return {}
    if annotation is None or annotation is type(None):
        return {"type": "null"}

    origin = get_origin(annotation)
    args = get_args(annotation)

    if origin is Annotated:
        schema = schema_for(args[0])
        description = next((a for a in args[1:] if isinstance(a, str)), None)
        if description:
            schema["description"] = description
        return schema
    if origin is Literal:
        values = list(args)
        schema: JsonSchema = {"enum": values}
        kinds = {_PRIMITIVES.get(type(v)) for v in values}
        if len(kinds) == 1 and None not in kinds:
            schema["type"] = kinds.pop()
        return schema
    if origin in (Union, types.UnionType):
        return {"anyOf": [schema_for(a) for a in args]}
    if origin in (list, set, frozenset, Sequence, Iterable):
        item = args[0] if args else Any
        schema = {"type": "array", "items": schema_for(item)}
        if origin in (set, frozenset):
            schema["uniqueItems"] = True
        return schema
    if origin is tuple:
        if len(args) == 2 and args[1] is Ellipsis:
            return {"type": "array", "items": schema_for(args[0])}
        if not args:
            return {"type": "array"}
        return {
            "type": "array",
            "prefixItems": [schema_for(a) for a in args],
            "minItems": len(args),
            "maxItems": len(args),
        }
    if origin in (dict, Mapping):
        key, value = args if args else (str, Any)
        if key is not str:
            raise ToolSchemaError(f"dict keys must be str for JSON, got {key!r}")
        return {"type": "object", "additionalProperties": schema_for(value)}

    if isinstance(annotation, type):
        if issubclass(annotation, enum.Enum):
            values = [member.value for member in annotation]
            schema = {"enum": values}
            kinds = {_PRIMITIVES.get(type(v)) for v in values}
            if len(kinds) == 1 and None not in kinds:
                schema["type"] = kinds.pop()
            return schema
        # bool must be checked before int because bool is a subclass of int.
        for py_type in (bool, int, float, str):
            if annotation is py_type:
                return {"type": _PRIMITIVES[py_type]}
        if annotation in (list, tuple, set):
            return {"type": "array"}
        if annotation is dict:
            return {"type": "object"}
        if dataclasses.is_dataclass(annotation):
            return _dataclass_schema(annotation)

    raise ToolSchemaError(f"unsupported type annotation for tool schema: {annotation!r}")


def _dataclass_schema(cls: type) -> JsonSchema:
    hints = get_type_hints(cls, include_extras=True)
    properties: dict[str, JsonSchema] = {}
    required: list[str] = []
    for f in dataclasses.fields(cls):
        if not f.init:
            continue
        properties[f.name] = schema_for(hints[f.name])
        if f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING:
            required.append(f.name)
    schema: JsonSchema = {
        "type": "object",
        "properties": properties,
        "additionalProperties": False,
    }
    if required:
        schema["required"] = required
    if cls.__doc__ and not cls.__doc__.startswith(f"{cls.__name__}("):
        schema["description"] = inspect.cleandoc(cls.__doc__).split("\n\n")[0]
    return schema


def parse_docstring(doc: str | None) -> tuple[str, dict[str, str]]:
    """Split a Google-style docstring into (summary, {param: description})."""
    if not doc:
        return "", {}
    lines = inspect.cleandoc(doc).splitlines()
    summary_lines: list[str] = []
    for line in lines:
        if not line.strip() or _SECTION.fullmatch(line):
            break
        summary_lines.append(line.strip())

    params: dict[str, str] = {}
    section: str | None = None
    base_indent: int | None = None
    current: str | None = None
    for line in lines:
        header = _SECTION.fullmatch(line)
        if header:
            section, base_indent, current = header.group(1), None, None
            continue
        if section not in ("Args", "Arguments", "Parameters") or not line.strip():
            continue
        indent = len(line) - len(line.lstrip())
        if base_indent is None:
            base_indent = indent
        entry = _PARAM_LINE.match(line.strip())
        if entry and indent == base_indent:
            current = entry.group(1).lstrip("*")
            params[current] = entry.group(2).strip()
        elif current is not None:
            params[current] = f"{params[current]} {line.strip()}".strip()
    return " ".join(summary_lines), params


_SECTION = re.compile(
    r"(Args|Arguments|Parameters|Returns|Yields|Raises|Examples?|Notes?|Attributes):\s*"
)
_PARAM_LINE = re.compile(r"(\*{0,2}\w+)\s*(?:\([^)]*\))?\s*:\s*(.*)$")


# -- validation and conversion ------------------------------------------------------------------


def validate(value: Any, schema: Mapping[str, Any], path: str = "$") -> None:
    """Validate ``value`` against the schema subset produced by :func:`schema_for`."""
    if "anyOf" in schema:
        for option in schema["anyOf"]:
            try:
                validate(value, option, path)
            except ToolArgumentError:
                continue
            return
        raise ToolArgumentError(f"{path}: value {value!r} matches none of the allowed types")
    if "enum" in schema and value not in schema["enum"]:
        raise ToolArgumentError(f"{path}: {value!r} is not one of {schema['enum']}")
    kind = schema.get("type")
    if kind is None:
        return
    checks: dict[str, Callable[[Any], bool]] = {
        "string": lambda v: isinstance(v, str),
        "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
        "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
        "boolean": lambda v: isinstance(v, bool),
        "null": lambda v: v is None,
        "array": lambda v: isinstance(v, (list, tuple)),
        "object": lambda v: isinstance(v, Mapping),
    }
    if not checks[kind](value):
        raise ToolArgumentError(f"{path}: expected {kind}, got {type(value).__name__}")
    if kind == "array":
        prefix = schema.get("prefixItems")
        if prefix is not None:
            if len(value) != len(prefix):
                raise ToolArgumentError(f"{path}: expected {len(prefix)} items, got {len(value)}")
            for i, (item, item_schema) in enumerate(zip(value, prefix, strict=True)):
                validate(item, item_schema, f"{path}[{i}]")
        elif "items" in schema:
            for i, item in enumerate(value):
                validate(item, schema["items"], f"{path}[{i}]")
    elif kind == "object":
        properties = schema.get("properties", {})
        for name in schema.get("required", []):
            if name not in value:
                raise ToolArgumentError(f"{path}: missing required field {name!r}")
        extra = schema.get("additionalProperties", True)
        for key, item in value.items():
            if key in properties:
                validate(item, properties[key], f"{path}.{key}")
            elif extra is False:
                raise ToolArgumentError(f"{path}: unexpected field {key!r}")
            elif isinstance(extra, Mapping):
                validate(item, extra, f"{path}.{key}")


def convert(value: Any, annotation: Any) -> Any:
    """Turn a validated JSON value into the Python type requested by ``annotation``."""
    if value is None or annotation is Any:
        return value
    origin = get_origin(annotation)
    args = get_args(annotation)
    if origin is Annotated:
        return convert(value, args[0])
    if origin in (Union, types.UnionType):
        for option in args:
            if option is type(None):
                continue
            try:
                validate(value, schema_for(option))
            except ToolArgumentError:
                continue
            return convert(value, option)
        return value
    if origin in (list, Sequence, Iterable):
        return [convert(v, args[0]) for v in value] if args else list(value)
    if origin in (set, frozenset):
        items = [convert(v, args[0]) for v in value] if args else value
        return origin(items)
    if origin is tuple:
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(convert(v, args[0]) for v in value)
        if args:
            return tuple(convert(v, a) for v, a in zip(value, args, strict=True))
        return tuple(value)
    if origin in (dict, Mapping) and args:
        return {k: convert(v, args[1]) for k, v in value.items()}
    if isinstance(annotation, type):
        if issubclass(annotation, enum.Enum):
            return annotation(value)
        if annotation is float and isinstance(value, int):
            return float(value)
        if dataclasses.is_dataclass(annotation):
            hints = get_type_hints(annotation, include_extras=True)
            return annotation(**{k: convert(v, hints[k]) for k, v in value.items()})
    return value


def serialize_result(result: Any) -> str:
    """Render a tool's return value as text for the model."""
    if isinstance(result, str):
        return result
    if dataclasses.is_dataclass(result) and not isinstance(result, type):
        result = dataclasses.asdict(result)
    if isinstance(result, enum.Enum):
        result = result.value
    return json.dumps(result, default=str, ensure_ascii=False)


# -- tools ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Tool:
    """A callable exposed to the model, with its JSON schema."""

    name: str
    description: str
    fn: Callable[..., Any]
    parameters: JsonSchema
    sensitive: bool = False
    annotations: Mapping[str, Any] = field(default_factory=dict, repr=False)

    @classmethod
    def from_function(
        cls,
        fn: Callable[..., Any],
        *,
        name: str | None = None,
        description: str | None = None,
        sensitive: bool = False,
    ) -> Tool:
        tool_name = name or fn.__name__
        if not _TOOL_NAME.match(tool_name):
            raise ToolSchemaError(
                f"invalid tool name {tool_name!r}: use 1-64 letters, digits, '_' or '-'"
            )
        summary, param_docs = parse_docstring(fn.__doc__)
        try:
            hints = get_type_hints(fn, include_extras=True)
        except Exception as exc:  # unresolved forward references, typos...
            raise ToolSchemaError(f"cannot resolve type hints of {tool_name!r}: {exc}") from exc

        properties: dict[str, JsonSchema] = {}
        required: list[str] = []
        annotations: dict[str, Any] = {}
        for param in inspect.signature(fn).parameters.values():
            if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
                raise ToolSchemaError(
                    f"tool {tool_name!r}: *args/**kwargs cannot be described as a JSON schema"
                )
            if param.kind is param.POSITIONAL_ONLY:
                raise ToolSchemaError(
                    f"tool {tool_name!r}: positional-only parameter {param.name!r} is not supported"
                )
            if param.name not in hints:
                raise ToolSchemaError(
                    f"tool {tool_name!r}: parameter {param.name!r} needs a type annotation"
                )
            annotation = hints[param.name]
            prop = schema_for(annotation)
            if param.name in param_docs and "description" not in prop:
                prop["description"] = param_docs[param.name]
            if param.default is inspect.Parameter.empty:
                required.append(param.name)
            else:
                prop["default"] = _json_default(param.default)
            properties[param.name] = prop
            annotations[param.name] = annotation

        parameters: JsonSchema = {
            "type": "object",
            "properties": properties,
            "additionalProperties": False,
        }
        if required:
            parameters["required"] = required
        return cls(
            name=tool_name,
            description=description or summary or f"Call {tool_name}.",
            fn=fn,
            parameters=parameters,
            sensitive=sensitive,
            annotations=annotations,
        )

    def schema(self) -> JsonSchema:
        """Provider-neutral definition: ``{"name", "description", "parameters"}``."""
        return {"name": self.name, "description": self.description, "parameters": self.parameters}

    def prepare_arguments(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        """Validate raw model arguments and convert them to Python values."""
        if not isinstance(arguments, Mapping):
            raise ToolArgumentError(f"{self.name}: arguments must be an object")
        validate(arguments, self.parameters, path=self.name)
        return {k: convert(v, self.annotations[k]) for k, v in arguments.items()}

    def invoke(self, arguments: Mapping[str, Any]) -> Any:
        """Validate ``arguments`` then call the underlying function."""
        return self.fn(**self.prepare_arguments(arguments))

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Call the wrapped function directly, bypassing validation (handy in unit tests)."""
        return self.fn(*args, **kwargs)


def _json_default(value: Any) -> Any:
    if isinstance(value, enum.Enum):
        return value.value
    if isinstance(value, tuple | set | frozenset):
        return list(value)
    try:
        json.dumps(value)
    except TypeError:
        return repr(value)
    return value


@overload
def tool(fn: Callable[..., Any], /) -> Tool: ...
@overload
def tool(
    *, name: str | None = None, description: str | None = None, sensitive: bool = False
) -> Callable[[Callable[..., Any]], Tool]: ...
def tool(
    fn: Callable[..., Any] | None = None,
    /,
    *,
    name: str | None = None,
    description: str | None = None,
    sensitive: bool = False,
) -> Tool | Callable[[Callable[..., Any]], Tool]:
    """Turn a function into a :class:`Tool`. Usable as ``@tool`` or ``@tool(sensitive=True)``."""

    def wrap(func: Callable[..., Any]) -> Tool:
        return Tool.from_function(func, name=name, description=description, sensitive=sensitive)

    return wrap(fn) if fn is not None else wrap


class ToolRegistry:
    """Named collection of tools offered to the model."""

    def __init__(self, tools: Iterable[Tool | Callable[..., Any]] = ()) -> None:
        self._tools: dict[str, Tool] = {}
        for item in tools:
            self.register(item)

    def register(self, item: Tool | Callable[..., Any], *, sensitive: bool | None = None) -> Tool:
        t = item if isinstance(item, Tool) else Tool.from_function(item)
        if sensitive is not None and sensitive != t.sensitive:
            t = dataclasses.replace(t, sensitive=sensitive)
        if t.name in self._tools:
            raise ToolSchemaError(f"a tool named {t.name!r} is already registered")
        self._tools[t.name] = t
        return t

    def tool(
        self, fn: Callable[..., Any] | None = None, /, **options: Any
    ) -> Tool | Callable[[Callable[..., Any]], Tool]:
        """Decorator registering the function: ``@registry.tool`` or ``@registry.tool(...)``."""

        def wrap(func: Callable[..., Any]) -> Tool:
            return self.register(Tool.from_function(func, **options))

        return wrap(fn) if fn is not None else wrap

    def get(self, name: str) -> Tool:
        try:
            return self._tools[name]
        except KeyError:
            raise ToolNotFoundError(
                f"unknown tool {name!r}; available: {sorted(self._tools)}"
            ) from None

    def schemas(self) -> list[JsonSchema]:
        return [t.schema() for t in self._tools.values()]

    def __contains__(self, name: object) -> bool:
        return name in self._tools

    def __iter__(self) -> Iterator[Tool]:
        return iter(self._tools.values())

    def __len__(self) -> int:
        return len(self._tools)
