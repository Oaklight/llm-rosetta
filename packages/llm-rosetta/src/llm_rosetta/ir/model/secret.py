"""
LLM-Rosetta - IR Secret

IR的密钥类型
A credential value that does not show itself.

A declaration that carries a credential (an MCP server's token, header values
or credential id) holds it as a :class:`Secret`: it prints as ``<redacted>`` in
``repr``, ``str``, f-strings, logs and warning messages, and it refuses to be
serialized as JSON.  Only a writer that puts the value on the wire calls
:meth:`Secret.reveal`.
"""

from __future__ import annotations

import hmac
from typing import Any

#: What a secret prints as, wherever it is shown.
REDACTED = "<redacted>"


class Secret:
    """A credential value that does not show itself.

    ``repr``, ``str``, ``format`` and f-strings give :data:`REDACTED`.
    ``json.dumps`` and ``pickle`` raise ``TypeError`` rather than write the
    value out.  The only way to the value is :meth:`reveal`, so a leak is a
    call someone wrote, and a search for ``.reveal(`` finds every place that
    can put a credential on the wire.

    Two secrets are equal when their values are, compared in constant time.
    A secret is never equal to a plain string.
    """

    __slots__ = ("_value",)
    _value: str

    def __init__(self, value: str) -> None:
        if not isinstance(value, str):
            raise TypeError(f"Secret wraps a str, got {type(value).__name__}")
        object.__setattr__(self, "_value", value)

    def reveal(self) -> str:
        """Return the wrapped value.  Call it only to write it on the wire."""
        return self._value

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("a Secret is immutable")

    def __repr__(self) -> str:
        return f"Secret({REDACTED})"

    def __str__(self) -> str:
        return REDACTED

    def __format__(self, format_spec: str) -> str:
        return format(REDACTED, format_spec)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Secret):
            return NotImplemented
        return hmac.compare_digest(
            self._value.encode("utf-8"), other._value.encode("utf-8")
        )

    def __hash__(self) -> int:
        return hash(("Secret", self._value))

    def __bool__(self) -> bool:
        return bool(self._value)

    def __reduce__(self) -> Any:
        raise TypeError("a Secret cannot be pickled")

    def __copy__(self) -> Secret:
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> Secret:
        return self


def redact_secrets(value: Any) -> Any:
    """Return a copy of ``value`` with every :class:`Secret` replaced.

    The one helper for putting a structure that may hold secrets in front of a
    person or a file: a warning message, a log line, a dump.  It walks dicts,
    lists and tuples.  A value it does not recognize is returned as it is, so
    pass it structures built from the IR, not arbitrary objects.
    """
    if isinstance(value, Secret):
        return REDACTED
    if isinstance(value, dict):
        return {k: redact_secrets(v) for k, v in value.items()}
    if isinstance(value, list):
        return [redact_secrets(v) for v in value]
    if isinstance(value, tuple):
        return tuple(redact_secrets(v) for v in value)
    return value
