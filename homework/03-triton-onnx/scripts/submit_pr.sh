#!/usr/bin/env bash
# Run explicitly after the real Docker benchmark, from the hw03 branch.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
if [[ $# -ne 1 || -z "$1" ]]; then
  echo "Usage: bash scripts/submit_pr.sh 'GROUP'" >&2
  exit 1
fi
group="$1"
.venv/bin/python verify_submission.py
repo_root="$(git rev-parse --show-toplevel)"
if [[ "$(git branch --show-current)" != hw03 ]]; then
  echo 'Switch to hw03 before submitting.' >&2
  exit 1
fi
if ! git diff --cached --quiet; then
  echo 'Existing staged changes found; review/commit them before running this script.' >&2
  exit 1
fi
gh auth status
project_path="$(realpath --relative-to="$repo_root" "$PWD")"
git -C "$repo_root" add -- "$project_path"
# Stop if weights were already tracked or bypassed ignore rules.
if git -C "$repo_root" ls-files -- "$project_path" | grep -Eq '\.(onnx|safetensors|bin)$|/artifacts/'; then
  echo 'Weights or ONNX are tracked. Remove them from the index before submitting.' >&2
  exit 1
fi
if ! git diff --cached --quiet; then
  git commit -m 'HW03: text embeddings with ONNX and Triton'
fi
git push -u origin hw03
pr_url="$(gh pr list --repo ekolodin/mlops --head apoip:hw03 --state open --json url --jq '.[0].url // empty')"
if [[ -z "$pr_url" ]]; then
  pr_url="$(gh pr create --repo ekolodin/mlops --base main --head apoip:hw03 \
    --title "HW03: Рубанская Аполлинария, $group" --body-file report/PR_BODY.md)"
  if [[ "$(gh pr view "$pr_url" --json reviewRequests --jq '.reviewRequests | length')" == 0 ]]; then
    review_body="$(mktemp)"
    printf '@ekolodin Прошу проверить ДЗ-3. Команды и результаты в report/README.md.\n' > "$review_body"
    gh pr comment "$pr_url" --body-file "$review_body"
    rm -- "$review_body"
  fi
fi
printf '%s\n' "$pr_url"
