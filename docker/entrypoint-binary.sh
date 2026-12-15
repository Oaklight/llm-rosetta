#!/bin/sh

# The config volume; the variable lets a test point the script elsewhere.
CONFIG_DIR=${CONFIG_DIR:-/config}
mkdir -p "$CONFIG_DIR" 2>/dev/null || true

# One ROOT: the volume holds config.jsonc, extensions, tools, data, state and
# cache.  A command run with `docker exec` does not pass through this script,
# so the image also sets LLM_ROSETTA_HOME=/config.
# Values from the environment are data, not shell expressions. Expand a
# leading home shorthand and anchor relative paths before building PATH.
# Match getpwnam by name (getent also accepts numeric uids). Minimal images
# without getent use their local account database.
account_home() {
	if [ "${1#-}" = "$1" ] && command -v getent >/dev/null 2>&1; then
		getent passwd "$1"
	else
		cat /etc/passwd
	fi | ACCOUNT="$1" awk -F: '$1 == ENVIRON["ACCOUNT"] { print $6; exit }'
}
tilde_home() {
	if [ -n "${HOME+x}" ]; then
		case "$HOME" in
		'') printf '/\n'; return 0 ;;
		~*) return 2 ;;
		esac
		printf '%s\n' "$HOME"
		return 0
	fi
	if command -v getent >/dev/null 2>&1; then
		getent passwd "$(id -u)" | awk -F: '{ print $6; exit }' | awk 'NF { print; found=1 } END { exit !found }'
	else
		cat /etc/passwd | UID_NOW="$(id -u)" awk -F: '$3 == ENVIRON["UID_NOW"] { print $6; exit }' | awk 'NF { print; found=1 } END { exit !found }'
	fi
}
absolute_path() {
	case "$1" in
	\~)
		home=$(tilde_home) || { printf 'error: could not determine home directory for current user\n' >&2; return 1; }
		case "$home" in
		/*) printf '%s\n' "${home%/}" ;;
		*) absolute_path "$home" ;;
		esac
		;;
	\~/*)
		home=$(tilde_home) || { printf 'error: could not determine home directory for current user\n' >&2; return 1; }
		case "$home" in
		/*) printf '%s/%s\n' "${home%/}" "${1#\~/}" ;;
		*) absolute_path "$home/${1#\~/}" ;;
		esac
		;;
	\~*)
		name=${1%%/*}
		home=$(account_home "${name#\~}")
		if [ -z "$home" ]; then
			printf 'error: could not determine home directory for %s\n' "$name" >&2
			return 1
		fi
		case "$1" in
		"$name" | "$name/") printf '%s\n' "$home" ;;
		*) printf '%s/%s\n' "${home%/}" "${1#*/}" ;;
		esac
		;;
	/*) printf '%s\n' "$1" ;;
	*)
		# Match os.path.abspath for a relative override: start at the physical
		# cwd, but fold its components without looking them up on disk.
		path=$(pwd -P) || return 1
		rest=$1/
		while [ -n "$rest" ]; do
			part=${rest%%/*}
			rest=${rest#*/}
			case "$part" in
			'' | .) ;;
			..) path=${path%/*} ;;
			*) path=${path%/}/$part ;;
			esac
		done
		printf '%s\n' "${path:-/}"
		;;
	esac
}
LLM_ROSETTA_HOME=$(absolute_path "${LLM_ROSETTA_HOME:-$CONFIG_DIR}") || exit 1
export LLM_ROSETTA_HOME

# Create and check the default extensions directory under the resolved root.
if [ -z "${LLM_ROSETTA_EXTENSIONS_DIR:-}" ]; then
	LLM_ROSETTA_EXTENSIONS_DIR=${LLM_ROSETTA_HOME%/}/extensions
	if ! mkdir -p "$LLM_ROSETTA_EXTENSIONS_DIR" 2>/dev/null || [ ! -w "$LLM_ROSETTA_EXTENSIONS_DIR" ]; then
		echo "error: cannot use $LLM_ROSETTA_EXTENSIONS_DIR for installed extensions as uid $(id -u); the mounted directory must be writable by that uid (chown it on the host, or set PUID/PGID to its owner), or set LLM_ROSETTA_EXTENSIONS_DIR" >&2
		exit 1
	fi
else
	LLM_ROSETTA_EXTENSIONS_DIR=$(absolute_path "$LLM_ROSETTA_EXTENSIONS_DIR") || exit 1
fi
export LLM_ROSETTA_EXTENSIONS_DIR

# Prepend the tool links so a CLI installed after startup is found on PATH.
LLM_ROSETTA_TOOLS_DIR=$(absolute_path "${LLM_ROSETTA_TOOLS_DIR:-${LLM_ROSETTA_HOME%/}/tools}") || exit 1
export LLM_ROSETTA_TOOLS_DIR
PATH=${LLM_ROSETTA_TOOLS_DIR%/}/bin:$PATH
export PATH

if [ "${1#-}" != "$1" ]; then
	set -- /usr/local/bin/llm-rosetta-gateway "$@"
fi

# Whether this invocation starts the server: the default CMD, an argument list
# that holds only options, and an explicit `serve` (also `gateway serve`).  Every
# other command (init, add, ext, gateway usage, a shell) is a one-off and must
# not write a config template or tell the operator to restart the container.
starts_server() {
	case "$1" in
		llm-rosetta-gateway | */llm-rosetta-gateway) bare_serves=1 ;;
		llm-rosetta | */llm-rosetta) bare_serves=0 ;;
		*) return 1 ;;
	esac
	shift
	first=""
	second=""
	while [ "$#" -gt 0 ] && [ -z "$second" ]; do
		case "$1" in
			--config | -c | --host | --port | --socket | -S | --tls-cert | --tls-key | --proxy | --data-dir | --log-level)
				[ "$#" -gt 1 ] && shift
				;;
			-*) ;;
			*)
				if [ -z "$first" ]; then first=$1; else second=$1; fi
				;;
		esac
		shift
	done
	case "$first" in
		"") [ "$bare_serves" = 1 ] ;;
		serve) return 0 ;;
		gateway) [ "$second" = serve ] ;;
		*) return 1 ;;
	esac
}

if starts_server "$@" && [ ! -f "$CONFIG_DIR/config.jsonc" ]; then
	echo "No config.jsonc found in $CONFIG_DIR, generating template..."
	/usr/local/bin/llm-rosetta-gateway --config "$CONFIG_DIR/config.jsonc" init
	echo "Edit $CONFIG_DIR/config.jsonc with your API keys and restart the container."
fi

exec "$@"
