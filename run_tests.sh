#!/usr/bin/env bash
# Every suite, one process each. Exits non-zero if any fails.
#   bash run_tests.sh            # everything
#   bash run_tests.sh --list     # names only
#   bash run_tests.sh --only 'test_model*'
set -uo pipefail
cd "$(dirname "$0")"
ONLY="*"
while [ $# -gt 0 ]; do
  case "$1" in
    --only) ONLY="${2:-*}"; shift 2 ;;
    --only=*) ONLY="${1#--only=}"; shift ;;
    --list) ls tests/test_*.py | sed 's|tests/||;s|\.py$||'; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
fail=0; ran=0; start=$(date +%s)
for t in tests/test_*.py; do
  name="$(basename "$t" .py)"
  case "$name" in $ONLY) ;; *) continue ;; esac
  ran=$((ran+1)); t0=$(date +%s)
  out=$(timeout 600 python3 "$t" 2>&1); rc=$?
  dt=$(( $(date +%s) - t0 ))
  summary=$(echo "$out" | grep -oE '[0-9]+/[0-9]+ passed' | tail -1)
  if [ $rc -eq 0 ]; then printf "%-22s OK    %-18s %3ss\n" "$name" "${summary:-done}" "$dt"
  else printf "%-22s FAIL  %-18s %3ss\n" "$name" "rc=$rc" "$dt"; echo "$out" | tail -6 | sed 's/^/      /'; fail=1; fi
done
echo
echo "wall clock: $(( $(date +%s) - start ))s for $ran suite(s)"
[ $ran -eq 0 ] && { echo "no suite matched --only '$ONLY'"; exit 2; }
[ $fail -eq 0 ] && echo "all suites passed" || echo "SOME SUITES FAILED"
exit $fail
