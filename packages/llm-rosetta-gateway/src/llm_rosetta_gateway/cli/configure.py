"""Interactive ``gateway configure`` command.

The command is a thin prompt layer over
:class:`llm_rosetta_gateway.config.edit.ConfigDraft`.  Every edit stays in
memory until the operator reviews the diff and saves; the draft then validates
and writes the file once under the config lock.
"""

from __future__ import annotations

import argparse
import getpass
import os
import re
import sys
import textwrap
from collections.abc import Sequence
from typing import Any

from llm_rosetta.api import get_shim, list_shims

from ._audit import commit_draft
from ..config.audit import ConfigAuditError
from ..config.edit import (
    KEEP,
    ConfigConflict,
    ConfigDraft,
    ConfigEditError,
    default_key_env,
)
from ..config.providers import known_provider_types

_SECTIONS = ("providers", "models", "server", "admin", "logging")


def _read_line(prompt: str) -> str:
    return input(prompt)


def _read_secret(prompt: str) -> str:
    return getpass.getpass(prompt)


def _ask(
    prompt: str,
    default: str | None = None,
    *,
    allow_empty: bool = False,
) -> str:
    """Ask for a line, returning *default* when the answer is blank."""
    suffix = f" [{default}]" if default else ""
    while True:
        value = _read_line(f"{prompt}{suffix}: ").strip()
        if value:
            return value
        if default is not None:
            return default
        if allow_empty:
            return ""
        print("A value is required.")


def _ask_bool(prompt: str, default: bool = False) -> bool:
    hint = "Y/n" if default else "y/N"
    while True:
        value = _read_line(f"{prompt} [{hint}]: ").strip().lower()
        if not value:
            return default
        if value in ("y", "yes"):
            return True
        if value in ("n", "no"):
            return False
        print("Please answer yes or no.")


def _ask_keep(
    prompt: str,
    current: Any,
    *,
    clearable: bool = True,
) -> Any:
    """Ask for a replacement, with a blank keeping the stored value."""
    shown = "(unset)" if current in (None, "") else str(current)
    hint = " (blank keeps, '-' clears)" if clearable else " (blank keeps)"
    while True:
        value = _read_line(f"{prompt} [{shown}]{hint}: ").strip()
        if not value:
            return KEEP
        if value == "-":
            if clearable:
                return None
            print("This field cannot be cleared.")
            continue
        return value


def _parse_port(value: str) -> int:
    try:
        port = int(value)
    except ValueError:
        raise ConfigEditError(f"port must be a number, got {value!r}") from None
    if not 1 <= port <= 65535:
        raise ConfigEditError("port must be between 1 and 65535")
    return port


def _ask_port(current: Any) -> Any:
    while True:
        value = _ask_keep("Port", current, clearable=False)
        if value is KEEP:
            return KEEP
        try:
            return _parse_port(str(value))
        except ConfigEditError as exc:
            print(exc)


def _choose(
    prompt: str,
    options: list[tuple[str, str]],
    *,
    default: int = 1,
) -> str:
    """Choose from numbered options, or accept an exact value."""
    for index, (_, label) in enumerate(options, start=1):
        print(f"  {index}) {label}")
    while True:
        value = _read_line(f"{prompt} [{default}]: ").strip()
        if not value:
            return options[default - 1][0]
        if value.isdigit() and 1 <= int(value) <= len(options):
            return options[int(value) - 1][0]
        for key, _ in options:
            if value == key:
                return key
        print(
            f"Choose 1-{len(options)}, or one of: "
            + ", ".join(key for key, _ in options)
        )


def _mask_key(value: Any) -> str:
    if value in (None, ""):
        return "(none)"
    text = str(value)
    if re.fullmatch(r"\$\{[^}]+\}", text):
        return text
    if len(text) <= 8:
        return "***"
    return text[:4] + "***" + text[-4:]


def _unique_provider_name(draft: ConfigDraft, base: str) -> str:
    base = re.sub(r"[^A-Za-z0-9_.-]+", "-", base).strip("-") or "provider"
    if base not in draft.providers:
        return base
    index = 2
    while f"{base}-{index}" in draft.providers:
        index += 1
    return f"{base}-{index}"


def _provider_name_for_type(type_name: str) -> str:
    shim = get_shim(type_name)
    if shim is not None:
        return shim.name.split("--", 1)[0]
    return type_name


def _print_provider_types() -> None:
    base = ", ".join(known_provider_types())
    shims = [shim.name for shim in list_shims() if shim.model_type == "llm"]
    print("Base formats: " + base)
    if shims:
        print(
            textwrap.fill(
                "Vendor shims: " + ", ".join(shims),
                width=88,
                subsequent_indent="  ",
                break_on_hyphens=False,
            )
        )


def _print_provider(name: str, entry: Any, *, index: int | None = None) -> None:
    label = f"{index}. " if index is not None else ""
    if not isinstance(entry, dict):
        print(f"  {label}{name}  (invalid entry)")
        return
    type_name = entry.get("type", name)
    enabled = entry.get("enabled", True) is not False
    state = "enabled" if enabled else "disabled"
    print(
        f"  {label}{name}  type={type_name}  base_url={entry.get('base_url', '')}  "
        f"key={_mask_key(entry.get('api_key'))}  {state}"
    )


def _list_providers(draft: ConfigDraft) -> None:
    names = draft.provider_names()
    if not names:
        print("No providers configured.")
        return
    for index, name in enumerate(names, start=1):
        _print_provider(name, draft.providers[name], index=index)


def _choose_provider(draft: ConfigDraft, prompt: str = "Provider") -> str | None:
    names = draft.provider_names()
    if not names:
        print("No providers configured.")
        return None
    options = [(name, f"{name} ({draft.provider_type(name)})") for name in names]
    return _choose(prompt, options, default=1)


def _credential_for(
    shim: Any,
    name: str,
    *,
    current: Any = KEEP,
) -> Any:
    keyless = bool(shim is not None and shim.connection.keyless)
    current_text = "" if current is KEEP or current is None else str(current)
    match = re.fullmatch(r"\$\{([^}]+)\}", current_text) if current_text else None

    if current is None:
        default_mode = "3"
    elif match:
        default_mode = "1"
    elif current is KEEP:
        default_mode = "3" if keyless else "1"
    else:
        default_mode = "2"

    if match:
        default_env = match.group(1)
    else:
        default_env = (
            shim.connection.api_key_env if shim is not None else None
        ) or default_key_env(name)

    print("Credential source:")
    print("  1) ${ENV} placeholder")
    print("  2) literal key")
    print("  3) no key")
    while True:
        mode = _ask("Credential source", default_mode)
        if mode in ("1", "env", "environment"):
            env_name = _ask("Environment variable", default_env)
            return "${" + env_name + "}"
        if mode in ("2", "key", "literal"):
            secret = _read_secret("API key (not echoed): ").strip()
            if secret:
                return secret
            print("A key is required for this choice.")
            continue
        if mode in ("3", "none"):
            return None
        print("Choose 1, 2 or 3.")


def _add_model_flow(draft: ConfigDraft, *, provider: str | None = None) -> None:
    if provider is None:
        provider = _choose_provider(draft)
        if provider is None:
            return
    name = _ask("Model name (public)")
    existing = name in draft.models
    replace = False
    if existing:
        if not _ask_bool(f"Model {name!r} already exists; replace it?", False):
            return
        replace = True
    upstream = _ask("Upstream model id (blank = same)", allow_empty=True)
    raw_caps = _ask(
        "Capabilities (comma-separated, blank = provider default)",
        allow_empty=True,
    )
    capabilities = [part.strip() for part in raw_caps.split(",") if part.strip()]
    try:
        draft.add_model(
            name,
            provider,
            upstream_model=upstream or None,
            capabilities=capabilities or None,
            replace=replace,
        )
    except ConfigEditError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return
    print(f"Added model {name!r} -> {provider!r}.")


def _add_provider_flow(draft: ConfigDraft) -> None:
    _print_provider_types()
    type_name = _ask("Provider type or shim", "chat_completions")
    shim = get_shim(type_name)
    if shim is None and type_name not in known_provider_types():
        print(f"error: unknown provider type or shim {type_name!r}", file=sys.stderr)
        return
    default_name = _unique_provider_name(draft, _provider_name_for_type(type_name))
    name = _ask("Provider name (config key)", default_name)
    default_url = (shim.connection.base_url if shim is not None else None) or ""
    base_url = _ask("Base URL", default_url) if default_url else _ask("Base URL")
    api_key = _credential_for(shim, name)
    try:
        draft.add_provider(
            name,
            type_name,
            base_url=base_url,
            api_key=api_key,
        )
    except ConfigEditError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return
    print(f"Added provider {name!r} ({type_name}).")
    if shim is not None and getattr(shim, "auth", None) is not None:
        print(
            f"  This shim uses an interactive sign-in: run "
            f"`llm-rosetta gateway credential {name}` when the browser is available."
        )
    if _ask_bool("Add a model for this provider now?", False):
        _add_model_flow(draft, provider=name)


def _edit_provider_flow(draft: ConfigDraft) -> None:
    name = _choose_provider(draft)
    if name is None:
        return
    entry = draft.providers[name]
    if not isinstance(entry, dict):
        print(f"error: provider {name!r} is not an object", file=sys.stderr)
        return
    _print_provider(name, entry)
    current_type = draft.provider_type(name)
    type_name = _ask("Provider type or shim", current_type)
    shim = get_shim(type_name)
    if shim is None and type_name not in known_provider_types():
        print(f"error: unknown provider type or shim {type_name!r}", file=sys.stderr)
        return

    changes: dict[str, Any] = {"type_name": type_name}
    base_url = _ask_keep("Base URL", entry.get("base_url"), clearable=False)
    if base_url is not KEEP:
        changes["base_url"] = base_url
    if _ask_bool("Change credential?", False):
        changes["api_key"] = _credential_for(
            shim, name, current=entry.get("api_key", KEEP)
        )
    enabled = _ask_bool("Enabled?", entry.get("enabled", True) is not False)
    changes["enabled"] = enabled
    proxy = _ask_keep("Provider proxy", entry.get("proxy"), clearable=True)
    if proxy is not KEEP:
        changes["proxy"] = proxy
    try:
        draft.update_provider(name, **changes)
    except ConfigEditError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return
    print(f"Updated provider {name!r}.")


def _remove_provider_flow(draft: ConfigDraft) -> None:
    name = _choose_provider(draft)
    if name is None:
        return
    used = draft.models_using_provider(name)
    if used:
        print("Models using this provider: " + ", ".join(sorted(used)))
    if not _ask_bool(f"Remove provider {name!r}?", False):
        return
    cascade = "refuse"
    if used:
        cascade = _choose(
            "Models using this provider",
            [
                (
                    "trim",
                    "Remove only this provider's lanes; keep models with other lanes",
                ),
                ("delete", "Delete every affected model whole"),
                ("keep", "Keep the provider"),
            ],
            default=1,
        )
        if cascade == "keep":
            print("Provider kept; no changes written.")
            return
    try:
        result = draft.remove_provider(name, cascade=cascade)
    except ConfigEditError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return
    print(f"Removed provider {name!r}.")
    if result.deleted_models:
        label = (
            "Deleted models whole: "
            if cascade == "delete"
            else "Deleted models with no lane left: "
        )
        print(label + ", ".join(sorted(result.deleted_models)))
    if result.trimmed_models:
        print(
            "Removed provider lanes from: " + ", ".join(sorted(result.trimmed_models))
        )


def _provider_menu(draft: ConfigDraft) -> None:
    while True:
        print(f"\nProviders ({len(draft.providers)})")
        print("  1) List")
        print("  2) Add")
        print("  3) Edit")
        print("  4) Remove")
        print("  b) Back")
        choice = _read_line("Select: ").strip().lower()
        if choice in ("b", "back", "q", ""):
            return
        if choice in ("1", "l", "list"):
            _list_providers(draft)
        elif choice in ("2", "a", "add"):
            _add_provider_flow(draft)
        elif choice in ("3", "e", "edit"):
            _edit_provider_flow(draft)
        elif choice in ("4", "r", "remove"):
            _remove_provider_flow(draft)
        else:
            print("Unknown choice.")


def _list_models(draft: ConfigDraft) -> None:
    if not draft.models:
        print("No models configured.")
        return
    for model, value in draft.models.items():
        providers = draft.model_providers(value)
        model_type = value.get("type", "llm") if isinstance(value, dict) else "llm"
        upstream = value.get("upstream_model") if isinstance(value, dict) else None
        suffix = f" upstream={upstream}" if upstream else ""
        print(
            f"  {model}  type={model_type}  provider(s)={', '.join(providers)}{suffix}"
        )


def _choose_model(draft: ConfigDraft) -> str | None:
    names = list(draft.models)
    if not names:
        print("No models configured.")
        return None
    options = [
        (name, f"{name} -> {', '.join(draft.model_providers(draft.models[name]))}")
        for name in names
    ]
    return _choose("Model", options, default=1)


def _remove_model_flow(draft: ConfigDraft) -> None:
    name = _choose_model(draft)
    if name is None:
        return
    if not _ask_bool(f"Remove model {name!r}?", False):
        return
    try:
        draft.remove_model(name)
    except ConfigEditError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return
    print(f"Removed model {name!r}.")


def _model_menu(draft: ConfigDraft) -> None:
    while True:
        print(f"\nModels ({len(draft.models)})")
        print("  1) List")
        print("  2) Add")
        print("  3) Remove")
        print("  b) Back")
        choice = _read_line("Select: ").strip().lower()
        if choice in ("b", "back", "q", ""):
            return
        if choice in ("1", "l", "list"):
            _list_models(draft)
        elif choice in ("2", "a", "add"):
            _add_model_flow(draft)
        elif choice in ("3", "r", "remove"):
            _remove_model_flow(draft)
        else:
            print("Unknown choice.")


def _server_menu(draft: ConfigDraft) -> None:
    server = draft.server
    print("\nServer settings (blank keeps the stored value).")
    changes: dict[str, Any] = {}
    host = _ask_keep("Host", server.get("host"), clearable=False)
    if host is not KEEP:
        changes["host"] = host
    port = _ask_port(server.get("port"))
    if port is not KEEP:
        changes["port"] = port
    for key, label in (
        ("socket", "Unix socket"),
        ("proxy", "Upstream proxy"),
        ("data_dir", "Data directory"),
        ("tls_cert", "TLS certificate"),
        ("tls_key", "TLS private key"),
    ):
        value = _ask_keep(label, server.get(key), clearable=True)
        if value is not KEEP:
            changes[key] = value
    if not changes:
        print("No server settings changed.")
        return
    draft.set_server(**changes)
    print("Server settings updated.")


def _admin_menu(draft: ConfigDraft) -> None:
    server = draft.server
    while True:
        state = "set" if server.get("admin_password") else "not set"
        print(f"\nAdmin (password {state})")
        print("  1) Set or change the admin password")
        print("  2) Remove the admin password")
        print("  b) Back")
        choice = _read_line("Select: ").strip().lower()
        if choice in ("b", "back", "q", ""):
            return
        if choice in ("1", "s", "set"):
            password = _read_secret("New admin password: ")
            if len(password) < 4:
                print("The password must be at least 4 characters.")
                continue
            confirm = _read_secret("Confirm password: ")
            if password != confirm:
                print("Passwords do not match.")
                continue
            draft.set_admin_password(password)
            print(
                "Admin password updated.  It is stored in the config file, "
                "which is written with owner-only permissions."
            )
        elif choice in ("2", "r", "remove"):
            if _ask_bool("Remove the admin password?", False):
                draft.set_admin_password(None)
                print("Admin password removed.")
        else:
            print("Unknown choice.")


def _logging_menu(draft: ConfigDraft) -> None:
    debug = draft.data.get("debug") or {}
    if not isinstance(debug, dict):
        print("error: the debug section must be an object", file=sys.stderr)
        return
    print("\nLogging and debug")
    verbose = _ask_bool("Verbose logging", bool(debug.get("verbose", False)))
    log_bodies = _ask_bool(
        "Log request/response bodies", bool(debug.get("log_bodies", False))
    )
    error_dumps = _ask_bool("Write error dumps", bool(debug.get("error_dumps", True)))
    formats = [
        ("auto", "auto (detect terminal)"),
        ("text", "text"),
        ("json", "json"),
    ]
    current = str(debug.get("log_format", "auto"))
    default = next(
        (
            index
            for index, (value, _) in enumerate(formats, start=1)
            if value == current
        ),
        1,
    )
    log_format = _choose("Log format", formats, default=default)
    draft.set_debug(
        verbose=verbose,
        log_bodies=log_bodies,
        error_dumps=error_dumps,
        log_format=log_format,
    )
    print("Logging settings updated.")


def _print_header(draft: ConfigDraft) -> None:
    state = "new" if not os.path.isfile(draft.path) else "existing"
    print()
    print("llm-rosetta gateway configure")
    print(f"  config:    {draft.path} ({state})")
    print(f"  providers: {len(draft.providers)}    models: {len(draft.models)}")
    if draft.changed:
        print("  unsaved changes")


def _print_main_menu(draft: ConfigDraft) -> None:
    print()
    print("Main menu")
    print("  1) Providers")
    print("  2) Models")
    print("  3) Server")
    print("  4) Admin")
    print("  5) Logging")
    print("  s) Review and save")
    print("  q) Quit")


def _review(draft: ConfigDraft, *, yes: bool, dry_run: bool) -> int:
    validation = draft.validate()
    for warning in validation.warnings:
        print(f"warning: {warning}")
    if validation.errors:
        print("Cannot save:")
        for error in validation.errors:
            print(f"  - {error}")
        return 1
    if not draft.changed:
        print("No changes to save.")
        return 0
    diff = draft.diff()
    if diff:
        print()
        print(diff)
    if dry_run:
        print("\nDry run: no changes written.")
        return 0
    if not yes and not _ask_bool("Save these changes?", False):
        print("Not saved.")
        return 0
    try:
        result = commit_draft(draft)
    except ConfigConflict as exc:
        print(f"error: {exc}", file=sys.stderr)
        if _ask_bool("Reload from disk and discard the draft?", False):
            try:
                draft.reload()
            except ConfigEditError as reload_error:
                print(f"error: {reload_error}", file=sys.stderr)
        return 1
    except ConfigAuditError:
        # The file was saved. Retrying this draft cannot restore its audit row.
        raise
    except ConfigEditError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"\nSaved {result.path}")
    print("Restart or reload the gateway for the changes to take effect.")
    if result.previous_kept:
        print(f"The previous file is kept at {result.path}.prev")
    return 0


def _run_section(draft: ConfigDraft, section: str, *, yes: bool, dry_run: bool) -> int:
    if section == "providers":
        _provider_menu(draft)
    elif section == "models":
        _model_menu(draft)
    elif section == "server":
        _server_menu(draft)
    elif section == "admin":
        _admin_menu(draft)
    elif section == "logging":
        _logging_menu(draft)
    else:  # pragma: no cover - argparse owns the choices
        raise ConfigEditError(f"unknown section {section!r}")
    return _review(draft, yes=yes, dry_run=dry_run)


def _main_loop(draft: ConfigDraft, *, yes: bool, dry_run: bool) -> int:
    while True:
        _print_main_menu(draft)
        choice = _read_line("Select: ").strip().lower()
        if choice in ("q", "quit", "exit"):
            if draft.changed and not yes:
                if not _ask_bool("Discard unsaved changes?", False):
                    continue
            print("No changes written." if draft.changed else "No unsaved changes.")
            return 0
        if choice in ("1", "p", "providers"):
            _provider_menu(draft)
        elif choice in ("2", "m", "models"):
            _model_menu(draft)
        elif choice in ("3", "server"):
            _server_menu(draft)
        elif choice in ("4", "a", "admin"):
            _admin_menu(draft)
        elif choice in ("5", "l", "logging"):
            _logging_menu(draft)
        elif choice in ("s", "save"):
            _review(draft, yes=yes, dry_run=dry_run)
        elif choice == "":
            continue
        else:
            print("Unknown choice.")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llm-rosetta gateway configure",
        description=(
            "Edit the gateway config interactively.  Changes are held in "
            "memory, validated, shown as a diff, and written once."
        ),
        epilog=(
            "Use `llm-rosetta gateway add` for scripted one-shot edits.  "
            "A running gateway does not watch the file; restart or reload it "
            "after saving."
        ),
    )
    parser.add_argument(
        "--config",
        "-c",
        default=None,
        help="Path to the config file (auto-discovered if omitted)",
    )
    parser.add_argument(
        "--section",
        choices=_SECTIONS,
        default=None,
        help="Run one section and review the result, instead of the main menu",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show the diff and validate, but do not write",
    )
    parser.add_argument(
        "--yes",
        "-y",
        action="store_true",
        help="Answer yes to the final save and discard confirmations",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Prompt even when stdin is not a TTY (for tests and wrappers)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run ``llm-rosetta gateway configure``.

    Args:
        argv: Arguments after the verb name; ``sys.argv[1:]`` by default.

    Returns:
        ``0`` on success or a deliberate no-op, ``1`` when validation or the
        write failed, ``2`` for a usage refusal, ``130`` when interrupted.
    """
    args = _parser().parse_args(None if argv is None else list(argv))
    if not args.force and not sys.stdin.isatty():
        print(
            "llm-rosetta gateway configure: refusing to prompt because stdin "
            "is not a terminal.  Use `llm-rosetta gateway add` for scripted "
            "edits, or pass --force from a wrapper.",
            file=sys.stderr,
        )
        return 2
    try:
        draft = ConfigDraft.load(args.config)
    except (ConfigEditError, OSError, ValueError) as exc:
        print(f"llm-rosetta gateway configure: {exc}", file=sys.stderr)
        return 1
    _print_header(draft)
    try:
        if args.section:
            return _run_section(draft, args.section, yes=args.yes, dry_run=args.dry_run)
        return _main_loop(draft, yes=args.yes, dry_run=args.dry_run)
    except ConfigAuditError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except (EOFError, KeyboardInterrupt):
        print("\nCancelled; no changes written.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
