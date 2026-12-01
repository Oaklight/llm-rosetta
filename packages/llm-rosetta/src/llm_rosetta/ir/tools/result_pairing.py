"""Pairing a tool result with the call it answers: id first, then order.

A dialect that does not name a call's result (Google's ``functionResponse``
carries the function's name) leaves the pairing to inference.  The rule is
fixed (#1862): a result whose key names a call pairs with that call; anything
else pairs with the first still-unpaired call of the same name, in the order
both appear.  When the order alone decided it — more than one call of that
name was still unpaired — the choice is reported, never silent: two parallel
calls to one tool can only be told apart by their order, and a caller deserves
to know the pairing is an inference.

Pairing by id first matters beyond tidiness: an approval is keyed by the call
it releases, so a result put on the wrong call of the same name would attach
it to the wrong approval.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class Pairing:
    """What each result was paired with, and where order decided it.

    Attributes:
        call_ids: Per result index, the call's id it pairs with; ``""`` when
            it pairs with no call.
        inferred: Tool names whose pairing was decided by order alone, once
            each, in the order they were first inferred.
    """

    call_ids: tuple[str, ...]
    inferred: tuple[str, ...]


def pair_results(
    calls: Sequence[tuple[str, str]], results: Sequence[tuple[str, str]]
) -> Pairing:
    """Pair each result with the call it answers.

    Args:
        calls: ``(call_id, tool_name)`` in the order the turn declared them.
        results: ``(key, tool_name)`` in the order they arrived.  ``key`` is
            the id the client gave the result when it gave one; a result with
            no id passes the name it answered.

    Returns:
        The pairing, with every tool whose pairing by order alone was
        reported once.
    """
    by_id = {call_id: index for index, (call_id, _) in enumerate(calls) if call_id}
    consumed: set[int] = set()
    inferred: list[str] = []
    paired: list[str] = []

    for key, name in results:
        index = by_id.get(key)
        if index is not None and index not in consumed:
            consumed.add(index)
            paired.append(calls[index][0])
            continue
        index = _first_unpaired(calls, consumed, name)
        if index is None:
            paired.append("")
            continue
        if _unpaired_named(calls, consumed, name) > 1 and name not in inferred:
            inferred.append(name)
        consumed.add(index)
        paired.append(calls[index][0])

    return Pairing(tuple(paired), tuple(inferred))


def _first_unpaired(
    calls: Sequence[tuple[str, str]], consumed: set[int], name: str
) -> int | None:
    """The index of the first call of ``name`` still unpaired."""
    for index, (_, call_name) in enumerate(calls):
        if index not in consumed and call_name == name:
            return index
    return None


def _unpaired_named(
    calls: Sequence[tuple[str, str]], consumed: set[int], name: str
) -> int:
    """How many calls of ``name`` are still unpaired."""
    return sum(
        1
        for index, (_, call_name) in enumerate(calls)
        if index not in consumed and call_name == name
    )
