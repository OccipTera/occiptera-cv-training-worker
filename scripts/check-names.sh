#!/usr/bin/env bash
# The leftover check of #335: no "foundry" (any case) in a tracked file unless a line of .naming-allowlist allows it.
#
#   bash scripts/check-names.sh              check this repository
#   bash scripts/check-names.sh --self-test  prove the check itself fails when it should
#
# .naming-allowlist: one extended regular expression per line, matched against "path:line:text" (the output of git grep -n);
# "#" starts a comment, and every entry carries its reason and the phase that removes it. Anchor an entry on a file and a token,
# never on a whole folder or a bare "foundry". A pull request can edit its own allowlist: the owner's review of it is the real control.
set -euo pipefail

check() {
  local allow="$1" pat hits left rc
  pat=$(mktemp)
  trap 'rm -f "$pat"' RETURN
  if [ -f "$allow" ]; then
    grep -v -E '^[[:space:]]*(#|$)' "$allow" | sed -E 's/[[:space:]]+#.*$//' > "$pat" || true
  fi
  rc=0; grep -E -f "$pat" /dev/null || rc=$?
  [ "$rc" -le 1 ] || { echo "::error::invalid pattern in $allow"; return 1; }
  if [ -s "$pat" ] && echo '' | grep -q -E -f "$pat"; then echo "::error::a pattern in $allow matches everything"; return 1; fi
  rc=0; hits=$(git grep -n -I -i foundry -- . ":(exclude)$allow" ":(exclude)scripts/check-names.sh") || rc=$?
  [ "$rc" -le 1 ] || { echo "::error::git grep failed"; return 1; }
  left=$(printf '%s\n' "$hits" | grep -v -E -f "$pat" | grep -v '^$' || true)
  if [ -n "$left" ]; then echo "$left"; echo "::error::'foundry' outside $allow"; return 1; fi
  echo "names: ok"
}

self_test() {
  local here work failed=0
  here=$(pwd); work=$(mktemp -d)
  trap 'cd "$here"; rm -rf "$work"' RETURN
  cd "$work"; git init -q .
  printf 'nothing here\n' > ok.txt; git add ok.txt
  expect_fail() { if (check .naming-allowlist >/dev/null 2>&1); then echo "self-test: '$1' passed but must fail"; failed=1; else echo "self-test: '$1' fails, as it must"; fi; }
  expect_pass() { if (check .naming-allowlist >/dev/null 2>&1); then echo "self-test: '$1' passes, as it must"; else echo "self-test: '$1' failed but must pass"; failed=1; fi; }
  : > .naming-allowlist; expect_pass "a clean tree"
  printf 'a line that says Foundry\n' > leftover.txt; git add leftover.txt
  expect_fail "a planted leftover"
  printf '(\n' > .naming-allowlist; expect_fail "a broken pattern"
  printf '.*\n' > .naming-allowlist; expect_fail "a pattern that matches everything"
  printf '^leftover\\.txt:[0-9]+:.*Foundry\n' > .naming-allowlist; expect_pass "an anchored allowance"
  return "$failed"
}

if [ "${1:-}" = "--self-test" ]; then self_test; else check .naming-allowlist; fi
