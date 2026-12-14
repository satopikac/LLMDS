set -eu
root=$HOME/LLMDS/results
mkdir -p "$root/.gpu_claims"
slot="$root/.gpu_claims/1"
marker="llmds-xid-$$"
cleanup() { if test "$(cat "$slot" 2>/dev/null || true)" = "$marker"; then rm -f -- "$slot"; fi; }
trap cleanup EXIT
trap "exit 0" INT TERM
while ! flock -n "$root/llm/paired/followup.lock" true; do
  printf "%s\n" "$marker" > "$slot"
  sleep 20
done

