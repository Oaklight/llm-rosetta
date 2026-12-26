"""The one table of how each wire format binds each intrinsic tool kind.

The IR treats every provider-executed tool as one class: ``tool_type ==
"intrinsic"`` on a part, ``type == "intrinsic"`` on a definition, with a
first-class ``intrinsic_kind``.  The formats disagreed only in *how* each kind
is spelled on the wire, and each dialect wrote that knowledge as its own maps
and branches.  This module collects it into one table, one row per
``(kind, format)`` pair, so a dialect asks a question instead of carrying the
answer.

A row names the wire shapes and, just as important, what may be *translated*:
a kind a format has no shape for is a row that says so, and the write path
falls back to the one rule every dialect shares (write natively, replay
same-format, or drop with a warning).

The ``extras`` and ``opaque`` tuples name the provider-only fields a row keeps
verbatim.  They are the only place such fields live: the generic ``_native``
blob is a *same-format replay carrier* (see :data:`NATIVE_CARRIER`), never a
home for named fields on a cross-format write.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

#: The IR key a same-format replay reads the provider's original payload from.
#: It is a carrier, not per-kind knowledge: a write to another format must
#: never read it, and a row's named ``extras`` are what a cross-format write
#: reads instead.  Only ``intrinsic_renderable_part`` / the same-format
#: restore path consult it.
NATIVE_CARRIER = "_native"

#: The formats this table covers, in the order they appear in a row's kind.
FORMATS: tuple[str, ...] = (
    "open_responses",
    "messages",
    "google_generate",
    "google_interactions",
)


@dataclass(frozen=True)
class IntrinsicRow:
    """How one format binds one intrinsic kind, on the wire.

    Attributes:
        kind: Canonical ``intrinsic_kind``.
        fmt: The format this row describes.
        declaration: The tool-definition body a client's declaration becomes,
            or ``None`` when the format cannot declare this kind.
        declared_types: Wire type/name spellings that read as this kind's
            declaration (version aliases included).
        call_type: Wire call item/part type this format writes, or ``None``
            when the kind has no call part here (declaration-only, or the
            kind is carried inline).
        call_types: Spellings that read as this kind's call; defaults to
            ``(call_type,)`` when empty.
        call_payload: ``tool_input`` keys this format reads and writes for the
            call.  An empty tuple means the wire carries no typed payload.
        id_prefix: Prefix the wire puts on a call id, or ``""``.
        result_type: Wire result item/part type this format writes, or
            ``None`` when it has no separate result to write.
        result_types: Spellings that read as this kind's result; defaults to
            ``(result_type,)`` when empty.
        result_on_call: The result is not a separate item: it rides on the
            call item (Open Responses ``web_search_call``).  Then
            ``result_type`` is ``None`` on the write leg.
        result_field: The field on the call item that holds the result, when
            ``result_on_call`` is set.
        requires_result: The wire rejects a call that has no paired result
            block (Anthropic ``server_tool_use``).
        cross_call: A call of this kind, read from another format, may be
            written here.  ``False`` keeps the row same-format only.
        cross_result: Likewise for the result.
        history_replay: A history leg may re-emit the native call.  ``False``
            degrades a history call to a client call (the response leg is
            unaffected).
        history_requires: Fields the call's ``tool_input`` must carry before
            a history replay is written natively.
        history_requires_complete_results: The history replay needs a
            ``results`` list whose every entry has a ``filename`` (file
            search).
        keeps_call_name: The wire call's ``name`` is not the canonical kind and
            must survive the round trip (Anthropic's tool search ships a
            separate regex and BM25 tool, both of one kind).  The readers keep
            the wire name and the writers restore it; other kinds write their
            canonical kind.
        extras: Provider-only fields this row keeps verbatim, by name.
        opaque: Provider-only fields whose structure this library does not
            model, kept verbatim by name (a signature, an id).
    """

    kind: str
    fmt: str
    declaration: Mapping[str, Any] | None = None
    declared_types: tuple[str, ...] = ()
    call_type: str | None = None
    call_types: tuple[str, ...] = ()
    call_payload: tuple[str, ...] = ()
    id_prefix: str = ""
    result_type: str | None = None
    result_types: tuple[str, ...] = ()
    result_on_call: bool = False
    result_field: str | None = None
    requires_result: bool = False
    cross_call: bool = True
    cross_result: bool = True
    history_replay: bool = True
    history_requires: tuple[str, ...] = ()
    history_requires_complete_results: bool = False
    keeps_call_name: bool = False
    extras: tuple[str, ...] = ()
    opaque: tuple[str, ...] = ()

    def read_call_types(self) -> tuple[str, ...]:
        """The wire spellings that read as this row's call."""
        return self.call_types or ((self.call_type,) if self.call_type else ())

    def read_result_types(self) -> tuple[str, ...]:
        """The wire spellings that read as this row's result."""
        return self.result_types or ((self.result_type,) if self.result_type else ())


# ---------------------------------------------------------------------------
# open_responses
# ---------------------------------------------------------------------------

_OPEN_RESPONSES_ROWS: tuple[IntrinsicRow, ...] = (
    IntrinsicRow(
        kind="web_search",
        fmt="open_responses",
        declaration={"type": "web_search"},
        declared_types=("web_search", "web_search_preview"),
        call_type="web_search_call",
        call_payload=("query", "action_type"),
        id_prefix="ws_",
        result_on_call=True,
        result_field="action",
        result_types=("web_search_call_output",),
        # Measured 2026-12-01: a captured ``web_search_call`` replays only
        # beside its own ``reasoning`` item (a bare one is 400 ``was provided
        # without its required 'reasoning' item``), and ``web_search`` forbids
        # ``reasoning.effort: "minimal"``, so the item cannot be dropped.  A
        # call read from another format has none: same-format replay only.
        cross_call=False,
        cross_result=False,
        extras=("action", "action_type"),
    ),
    IntrinsicRow(
        kind="code_interpreter",
        fmt="open_responses",
        declaration={"type": "code_interpreter", "container": {"type": "auto"}},
        declared_types=("code_interpreter",),
        call_type="code_interpreter_call",
        call_payload=("code", "outputs", "container_id"),
        id_prefix="ci_",
        result_type="code_interpreter_call_output",
        history_requires=("container_id",),
        cross_call=False,
        cross_result=False,
        extras=("container_id", "outputs"),
    ),
    IntrinsicRow(
        kind="file_search",
        fmt="open_responses",
        declared_types=("file_search",),
        call_type="file_search_call",
        id_prefix="fs_",
        result_type="file_search_call_output",
        history_requires_complete_results=True,
        cross_call=False,
        cross_result=False,
        extras=("vector_store_ids", "results"),
    ),
    IntrinsicRow(
        kind="shell",
        fmt="open_responses",
        call_type="shell_call",
        result_type="shell_call_output",
        history_replay=False,
        cross_call=False,
        cross_result=False,
        extras=("action",),
    ),
    IntrinsicRow(
        kind="computer_use",
        fmt="open_responses",
        call_type="computer_call",
        result_type="computer_call_output",
        history_replay=False,
        cross_call=False,
        cross_result=False,
        extras=("action", "pending_safety_checks"),
    ),
    IntrinsicRow(
        kind="image_generation",
        fmt="open_responses",
        declaration={"type": "image_generation"},
        declared_types=("image_generation",),
        cross_call=False,
        cross_result=False,
    ),
)

# ---------------------------------------------------------------------------
# messages
# ---------------------------------------------------------------------------

_MESSAGES_ROWS: tuple[IntrinsicRow, ...] = (
    IntrinsicRow(
        kind="web_search",
        fmt="messages",
        declaration={"type": "web_search_20250305", "name": "web_search"},
        declared_types=("web_search",),
        call_type="server_tool_use",
        result_type="web_search_tool_result",
        requires_result=True,
        # Measured 2026-12-01: the pair replays (200), but neither half can
        # cross.  A call alone is 400 ``was found without a corresponding
        # ``web_search_tool_result`` block``, and a foreign result cannot be
        # synthesised because every ``web_search_result`` entry requires
        # ``encrypted_content`` (400 ``Field required``).
        cross_call=False,
        cross_result=False,
        extras=(
            "max_uses",
            "allowed_domains",
            "blocked_domains",
            "user_location",
        ),
    ),
    IntrinsicRow(
        kind="code_execution",
        fmt="messages",
        declaration={"type": "code_execution_20250522", "name": "code_execution"},
        declared_types=("code_execution", "bash_code_execution"),
        call_type="server_tool_use",
        result_type="code_execution_tool_result",
        requires_result=True,
    ),
    # Anthropic reports these two under their own name.  ``web_fetch`` is the
    # Messages spelling of the ``url_context`` capability; the text editor has
    # no counterpart in any other dialect.
    IntrinsicRow(
        kind="web_fetch",
        fmt="messages",
        declared_types=("web_fetch",),
        call_type="server_tool_use",
        result_type="web_fetch_tool_result",
        requires_result=True,
        # Measured 2026-12-01: a synthesized ``web_fetch_result`` pair is a
        # 200 on api.anthropic.com.
        cross_call=True,
        cross_result=True,
    ),
    # Tool search is model-driven, not a provider-hosted search: the client
    # declares the tool and the model decides to call it.  The measured shapes
    # (2026-12-01) are a ``server_tool_use`` call named after the declared
    # tool (``tool_search_tool_regex`` / ``tool_search_tool_bm25``) and a
    # ``tool_search_tool_result`` whose content is a
    # ``tool_search_tool_search_result`` with ``tool_reference`` entries.
    #
    # No declaration body: a kind here with ``declaration`` set would turn the
    # client's tool entry into an intrinsic definition, changing the off path
    # of the gateway's bridge.  The declaration is read as the ordinary
    # function tool it has always been; only the call/result are recognised.
    IntrinsicRow(
        kind="tool_search",
        fmt="messages",
        declared_types=(
            "tool_search_tool",
            "tool_search_tool_regex",
            "tool_search_tool_bm25",
            "tool_search_tool_regex_20251119",
            "tool_search_tool_bm25_20251119",
        ),
        call_type="server_tool_use",
        call_types=("server_tool_use",),
        result_type="tool_search_tool_result",
        result_types=("tool_search_tool_result",),
        requires_result=True,
        cross_call=False,
        cross_result=False,
        keeps_call_name=True,
    ),
    IntrinsicRow(
        kind="text_editor_code_execution",
        fmt="messages",
        declared_types=("text_editor_code_execution",),
        call_type="server_tool_use",
        result_type="text_editor_code_execution_tool_result",
        requires_result=True,
        cross_call=False,
        cross_result=False,
    ),
)

# ---------------------------------------------------------------------------
# google_generate
# ---------------------------------------------------------------------------

_GOOGLE_GENERATE_ROWS: tuple[IntrinsicRow, ...] = (
    IntrinsicRow(
        kind="google_search",
        fmt="google_generate",
        declaration={"google_search": {}},
        declared_types=("google_search", "googleSearch"),
        # Google surfaces what it found in ``groundingMetadata``, never as a
        # content part, so there is no call or result part to write.
        cross_call=False,
        cross_result=False,
    ),
    IntrinsicRow(
        kind="code_execution",
        fmt="google_generate",
        declaration={"code_execution": {}},
        declared_types=("code_execution", "codeExecution"),
        call_type="executableCode",
        call_payload=("code", "language"),
        result_type="codeExecutionResult",
    ),
    # Measured live 2026-12-26 against generativelanguage.googleapis.com:
    # ``{"url_context": {}}`` answers 200 with a candidate
    # ``urlContextMetadata`` whose retrieval status is URL_RETRIEVAL_STATUS_SUCCESS
    # and a ``groundingMetadata`` web chunk; ``{"google_maps": {}}`` answers 200
    # with a ``maps`` chunk carrying ``placeId`` / ``text``.  Neither surfaces a
    # content part, so like ``google_search`` both are declaration-only: their
    # sources arrive as ``groundingMetadata`` and are read as citations.
    IntrinsicRow(
        kind="url_context",
        fmt="google_generate",
        declaration={"url_context": {}},
        declared_types=("url_context", "urlContext"),
        cross_call=False,
        cross_result=False,
    ),
    IntrinsicRow(
        kind="google_maps",
        fmt="google_generate",
        declaration={"google_maps": {}},
        declared_types=("google_maps", "googleMaps"),
        cross_call=False,
        cross_result=False,
    ),
)

# ---------------------------------------------------------------------------
# google_interactions
# ---------------------------------------------------------------------------

# Cross-format facts measured live 2026-12-01.  This API accepts a server call
# with no paired result and with its ``signature`` stripped, so a call read from
# another format lands; a result lands only where the schema can hold a foreign
# payload.  There is no ``retrieval`` row: the API rejects that declaration
# (``'retrieval' is not supported … on the Gemini API``) and no real step can
# exist to replay.
_GOOGLE_INTERACTIONS_ROWS: tuple[IntrinsicRow, ...] = tuple(
    IntrinsicRow(
        kind=kind,
        fmt="google_interactions",
        declaration={"type": kind},
        declared_types=(kind,),
        call_type=call_type,
        result_type=result_type,
        cross_call=cross_call,
        cross_result=cross_result,
    )
    for kind, call_type, result_type, cross_call, cross_result in (
        # A call-only history is a 200; the result is not translated because
        # ``google_search_result`` carries ``search_suggestions`` only — a
        # foreign ``{title, url}`` is 400 ``Unknown parameter 'title'``.
        ("google_search", "google_search_call", "google_search_result", True, False),
        # Synthesized ``{is_error, result}`` is a 200; #1933 measured the fold.
        (
            "code_execution",
            "code_execution_call",
            "code_execution_result",
            True,
            True,
        ),
        # A call-only history is a 200; the result is not translated because
        # ``google_maps_result`` needs ``places[{place_id, name, url}]`` and a
        # foreign place has no ``place_id`` (400 on a foreign shape).
        ("google_maps", "google_maps_call", "google_maps_result", True, False),
        # A store name belongs to the account that provisioned it: same format.
        ("file_search", "file_search_call", "file_search_result", False, False),
        # A minimal ``[{url, status}]`` result is a 200 (its content is not).
        (
            "url_context",
            "url_context_call",
            "url_context_result",
            True,
            True,
        ),
    )
)


class IntrinsicCatalogue:
    """Lookup over every ``(kind, format)`` row."""

    def __init__(self, rows: tuple[IntrinsicRow, ...] = ()) -> None:
        self._by_kind_fmt: dict[tuple[str, str], IntrinsicRow] = {}
        self._by_fmt: dict[str, dict[str, IntrinsicRow]] = {fmt: {} for fmt in FORMATS}
        for row in rows:
            self.add(row)

    def add(self, row: IntrinsicRow) -> None:
        """Register one row (a test may add a fixture row)."""
        self._by_kind_fmt[(row.kind, row.fmt)] = row
        self._by_fmt.setdefault(row.fmt, {})[row.kind] = row

    def row(self, fmt: str, kind: str) -> IntrinsicRow | None:
        """The row binding *kind* in *fmt*, or ``None``."""
        return self._by_kind_fmt.get((kind, fmt))

    def rows(self, fmt: str) -> Mapping[str, IntrinsicRow]:
        """Every row of *fmt*, by kind."""
        return dict(self._by_fmt.get(fmt, {}))

    def declaration(self, fmt: str, kind: str) -> Mapping[str, Any] | None:
        """The declaration body *fmt* writes for *kind*, or ``None``."""
        row = self.row(fmt, kind)
        return None if row is None else row.declaration

    def kind_of(self, fmt: str, wire_type: str) -> str | None:
        """The kind a declaration/call/result spelling reads as in *fmt*."""
        for kind, row in self._by_fmt.get(fmt, {}).items():
            if (
                wire_type in row.declared_types
                or wire_type in row.read_call_types()
                or wire_type in row.read_result_types()
            ):
                return kind
        return None

    def declared_kind_of(self, fmt: str, wire_type: str) -> str | None:
        """The kind a *declaration* spelling reads as in *fmt* (no call/result).

        Separate from :meth:`kind_of` because a tool definition is matched by
        its own spellings only: ``server_tool_use`` is a call type, not a
        declaration, and must not fold a definition onto a kind.
        """
        for kind, row in self._by_fmt.get(fmt, {}).items():
            if wire_type in row.declared_types:
                return kind
        return None

    def renderable(
        self,
        fmt: str,
        kind: str,
        *,
        leg: str = "response",
        fields: Mapping[str, Any] | None = None,
    ) -> bool:
        """Whether *fmt* writes *kind* natively on this leg.

        Args:
            fmt: Target format.
            kind: Canonical intrinsic kind.
            leg: ``"response"`` or ``"history"``.
            fields: The call's ``tool_input``, read for a history requirement.

        Returns:
            True when the dialect's call writer can emit a native shape.
        """
        row = self.row(fmt, kind)
        if row is None:
            return False
        # Declaration-only rows (OR image_generation, GG google_search) have no
        # call part to write.
        if row.call_type is None and not row.result_on_call:
            return False
        if leg != "history":
            return True
        if not row.history_replay:
            return False
        payload = fields if isinstance(fields, Mapping) else {}
        if any(payload.get(key) is None for key in row.history_requires):
            return False
        if row.history_requires_complete_results:
            results = payload.get("results")
            if not (
                payload.get("queries")
                and isinstance(results, list)
                and all(
                    isinstance(entry, dict) and entry.get("filename")
                    for entry in results
                )
            ):
                return False
        return True


CATALOGUE = IntrinsicCatalogue(
    _OPEN_RESPONSES_ROWS
    + _MESSAGES_ROWS
    + _GOOGLE_GENERATE_ROWS
    + _GOOGLE_INTERACTIONS_ROWS
)


__all__ = [
    "CATALOGUE",
    "FORMATS",
    "NATIVE_CARRIER",
    "IntrinsicCatalogue",
    "IntrinsicRow",
]
