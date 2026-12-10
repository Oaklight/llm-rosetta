"""Shell completion for ``llm-rosetta``.

The completion scripts are thin: on every ``<TAB>`` they run the hidden
``llm-rosetta __complete <words...>`` command and offer what it prints.  The
dispatcher therefore holds the one description of the command tree, and a new
extension or gateway verb is completed as soon as it is installed.

``__complete`` receives the command line words after the program name,
including the word being completed.  It drops that last word, resolves the
remaining context, and prints one candidate per line.  A command may supply its
own candidates through :attr:`~llm_rosetta.contracts.command.CommandSpec.complete`;
a command without one offers only ``-h`` and ``--help``.

``llm-rosetta completions [bash|zsh|fish]`` prints the script for a shell.
``llm-rosetta completions install [bash|zsh|fish]`` writes it where that shell
loads completions from.  Both default to the shell named by ``$SHELL``.
"""

from __future__ import annotations

import argparse
import os
import stat
import sys
from collections.abc import Sequence
from pathlib import Path

PROG = "llm-rosetta"

SHELLS = ("bash", "zsh", "fish")

#: The verbs ``llm-rosetta completions`` knows, for its own completion.
_INSTALL = "install"

_BASH = """\
# bash completion for llm-rosetta
# Load with:  eval "$(llm-rosetta completions bash)"
_llm_rosetta_complete()
{
    local candidates
    candidates=$(llm-rosetta __complete "${COMP_WORDS[@]:1}" 2>/dev/null)
    local IFS=$'\\n'
    COMPREPLY=( $(compgen -W "${candidates}" -- "${COMP_WORDS[COMP_CWORD]}") )
}
complete -F _llm_rosetta_complete llm-rosetta
"""

_ZSH = """\
#compdef llm-rosetta
# Load with:  source <(llm-rosetta completions zsh)
_llm_rosetta()
{
    local -a candidates
    candidates=(${(f)"$(llm-rosetta __complete ${words[2,-1]} 2>/dev/null)"})
    compadd -a candidates
}
if (( $+functions[compdef] )); then
    compdef _llm_rosetta llm-rosetta
fi
"""

_FISH = """\
# fish completion for llm-rosetta
# Load with:  llm-rosetta completions fish | source
complete -c llm-rosetta -f -a "(llm-rosetta __complete (commandline -opc)[2..-1] (commandline -ct) 2>/dev/null)"
"""

_SCRIPTS = {"bash": _BASH, "zsh": _ZSH, "fish": _FISH}

_HELP = """\
usage: llm-rosetta completions [shell]
       llm-rosetta completions install [shell]

Print, or install, the shell completion script for llm-rosetta.

  bash   print a script; load it with  eval "$(llm-rosetta completions bash)"
         install writes it to the bash-completion user directory
  zsh    print a script; load it with  source <(llm-rosetta completions zsh)
         install writes _llm-rosetta under ~/.zsh/completions
  fish   print a script; load it with  llm-rosetta completions fish | source
         install writes it to ~/.config/fish/completions/llm-rosetta.fish

The shell defaults to the one named by $SHELL.
"""


def candidates(words: Sequence[str]) -> list[str]:
    """Return the words the shell may offer next.

    Args:
        words: The command line words after the program name, including the
            word being completed (the last one).  An empty list completes the
            command name itself; ``["ext", ""]`` completes an ``ext`` action.

    Returns:
        The candidates, deduplicated and in display order.  An empty list means
        "no suggestion"; the shell then falls back to its own completion.
    """
    tokens = [str(word) for word in words]
    if tokens:
        tokens.pop()  # the word being completed; the shell filters it by prefix
    return _for_context(tokens)


def _for_context(context: list[str]) -> list[str]:
    if not context:
        return _top_level()
    head = context[0]
    if head == "help":
        return _for_context(context[1:])
    if head == "completions":
        return _completions_candidates(context[1:])
    if head == "ext":
        return _ext_candidates(context[1:])

    catalog = _catalog()
    if head in catalog.conflicts:
        return []
    if head in catalog.commands:
        hook = catalog.commands[head].spec.complete or _declared_hook(head)
        if hook is None:
            return _options(context[1:])
        try:
            found = hook(context[1:])
        except Exception:  # noqa: BLE001 - completion must never fail the shell
            return []
        return _unique(found)

    areas, _ = _areas()
    area = areas.get(head)
    if area is not None:
        return _area_candidates(area, context[1:])
    return []


def _declared_hook(name: str):
    """Return a command's completion hook from its distribution's entry point.

    A command declared only by package metadata (the usual ``pip install``
    case) carries no in-process hook.  Its distribution declares the hook in
    :data:`~llm_rosetta.contracts.command.COMPLETION_ENTRY_POINT_GROUP`; loading
    it imports a light module, never the command's implementation.
    """
    from importlib import metadata

    from llm_rosetta.contracts.command import COMPLETION_ENTRY_POINT_GROUP

    try:
        entries = list(metadata.entry_points(group=COMPLETION_ENTRY_POINT_GROUP))
    except Exception:  # noqa: BLE001 - broken metadata must not stop completion
        return None
    for entry in entries:
        if entry.name != name:
            continue
        try:
            hook = entry.load()
        except Exception:  # noqa: BLE001 - one broken hook must not stop the rest
            return None
        return hook if callable(hook) else None
    return None


def _top_level() -> list[str]:
    from llm_rosetta.contracts.command import CORE_COMMAND_NAMES

    catalog = _catalog()
    areas, _ = _areas()
    names = list(CORE_COMMAND_NAMES)
    names += sorted(catalog.commands)
    names += sorted(areas)
    return _unique(names)


def _completions_candidates(rest: list[str]) -> list[str]:
    if not rest:
        return [*SHELLS, _INSTALL]
    if rest[0] == _INSTALL and len(rest) == 1:
        return list(SHELLS)
    return _options(rest)


def _area_candidates(area, rest: list[str]) -> list[str]:
    """Complete an extension area; only a verb's parser needs its code.

    The area and its verbs come from the manifest, so no extension code is
    imported until a verb is typed.  After that, the extension's optional
    ``build_parser(verb)`` decides what its own words look like.
    """
    if not rest:
        return list(area.verbs)
    verb = rest[0]
    if verb not in area.verbs:
        return []
    from llm_rosetta.cli.areas import completion_parser

    parser = completion_parser(area, verb)
    if parser is None:
        return ["-h", "--help"]
    return _parser_candidates(parser, rest[1:])


def _parser_candidates(parser: argparse.ArgumentParser, typed: list[str]) -> list[str]:
    """Walk an extension's parser and list what may come next."""
    node = parser
    for token in typed:
        subcommands = _subcommands(node)
        if token in subcommands:
            node = subcommands[token]
    names = list(_subcommands(node))
    names.extend(_option_strings(node))
    return _unique(names)


def _ext_candidates(rest: list[str]) -> list[str]:
    """Complete ``ext`` from its own parser, so actions never drift from it."""
    from llm_rosetta.authoring.ext_scaffold import EXT_VERBS
    from llm_rosetta.extensions._cli import _build_parser

    parser = _build_parser(EXT_VERBS)
    actions = _subcommands(parser)
    if not rest:
        return list(actions)
    action = actions.get(rest[0])
    if action is None:
        return []
    return _option_strings(action)


def _subcommands(parser: argparse.ArgumentParser) -> dict[str, argparse.ArgumentParser]:
    """Return a parser's subcommand parsers, by name.

    ``argparse`` keeps the subcommand action in ``_actions``; that is the only
    way to read the tree without running the command's own entry point.
    """
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            return dict(action.choices)
    return {}


def _option_strings(parser: argparse.ArgumentParser) -> list[str]:
    names: list[str] = []
    for action in parser._actions:
        names.extend(action.option_strings)
    return _unique(names or ["-h", "--help"])


def _options(rest: list[str]) -> list[str]:
    """Offer the options of a terminal command; nothing else is known."""
    return [] if rest else ["-h", "--help"]


def _catalog():
    from llm_rosetta.contracts.command import command_catalog

    return command_catalog()


def _areas():
    from llm_rosetta.cli import _areas as areas

    return areas()


def _unique(words: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for word in words:
        text = str(word)
        if text and text not in seen:
            seen.add(text)
            out.append(text)
    return out


# --------------------------------------------------------------------------- #
# the ``completions`` command
# --------------------------------------------------------------------------- #


def main(argv: Sequence[str] | None = None) -> int:
    """Print or install a completion script."""
    args = list(argv or [])
    if args and args[0] in ("-h", "--help"):
        print(_HELP, end="")
        return 0
    install = bool(args) and args[0] == _INSTALL
    if install:
        args = args[1:]
    if len(args) > 1:
        print(f"{PROG} completions: too many arguments", file=sys.stderr)
        print(f"usage: {PROG} completions [install] [bash|zsh|fish]", file=sys.stderr)
        return 2
    shell = args[0] if args else _detect_shell()
    if shell not in SHELLS:
        found = os.environ.get("SHELL") or "unknown"
        print(
            f"{PROG} completions: cannot pick a shell from $SHELL ({found}); "
            f"name one of: {', '.join(SHELLS)}",
            file=sys.stderr,
        )
        return 2
    script = _SCRIPTS[shell]
    if install:
        return _install(shell, script)
    sys.stdout.write(script)
    return 0


def _detect_shell() -> str:
    return Path(os.environ.get("SHELL", "")).name


def _install(shell: str, script: str) -> int:
    path, activation = _install_target(shell)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(script, encoding="utf-8")
        path.chmod(stat.S_IRUSR | stat.S_IWUSR | stat.S_IRGRP | stat.S_IROTH)
    except OSError as exc:
        print(f"{PROG} completions: cannot write {path}: {exc}", file=sys.stderr)
        return 1
    print(f"Installed {shell} completion at {path}")
    if activation:
        print(activation)
    return 0


def _install_target(shell: str) -> tuple[Path, str]:
    home = Path.home()
    if shell == "bash":
        data = Path(os.environ.get("XDG_DATA_HOME") or home / ".local/share")
        return (
            data / "bash-completion/completions/llm-rosetta",
            "Open a new shell; bash-completion loads this file automatically. "
            'Without bash-completion, add: eval "$(llm-rosetta completions bash)"',
        )
    if shell == "zsh":
        return (
            home / ".zsh/completions/_llm-rosetta",
            "Add this to ~/.zshrc before compinit runs:\n"
            "  fpath=(~/.zsh/completions $fpath)\n"
            "  autoload -Uz compinit && compinit",
        )
    config = Path(os.environ.get("XDG_CONFIG_HOME") or home / ".config")
    return (
        config / "fish/completions/llm-rosetta.fish",
        "Open a new fish shell; fish loads this file automatically.",
    )


if __name__ == "__main__":
    raise SystemExit(main())
