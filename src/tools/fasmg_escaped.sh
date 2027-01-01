#!/bin/sh
# ce-libify emits C string escapes that fasmg stores as plain text, which
# adds about 5 KB. Decode them before its only assembly pass.
set -e
case "$1" in
    *.asm) "${PYTHON:-python3}" "$(dirname "$0")/fix_libify_asm.py" "$1" ;;
esac
exec "${FASMG:-fasmg}" "$@"
