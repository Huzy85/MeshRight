#!/usr/bin/env bash
# Run the tests in small batches and stop at the first batch that fails.
#
#   tools/check.sh          the normal tests
#   tools/check.sh --all    also the slow tests (they download real models) and
#                           the browser tests (need: pip install -e ".[dev,ui]"
#                           and: playwright install chromium)
#
# Set MESHRIGHT_TEST_MODELS to a folder of your own STL files to include them.
set -u
cd "$(dirname "$0")/.."

python="${PYTHON:-}"
if [ -z "$python" ]; then
  if [ -x .venv/bin/python ]; then python=.venv/bin/python; else python=python3; fi
fi

marker=()
skip_browser=1
if [ "${1:-}" = "--all" ]; then
  marker=(-m "slow or not slow")
  skip_browser=0
fi

files=()
for file in tests/test_*.py; do
  if [ "$skip_browser" = 1 ] && [ "$file" = tests/test_ui_browser.py ]; then continue; fi
  files+=("$file")
done

size=5
total=${#files[@]}
batches=$(( (total + size - 1) / size ))
started=$(date +%s)
for (( i = 0; i < total; i += size )); do
  batch=("${files[@]:i:size}")
  echo "== batch $(( i / size + 1 )) of $batches: ${batch[*]}"
  "$python" -m pytest -q -p no:cacheprovider "${marker[@]}" "${batch[@]}"
  code=$?
  # 5 means no test in the batch was selected, which is not a failure
  if [ "$code" != 0 ] && [ "$code" != 5 ]; then
    echo "== FAILED in batch $(( i / size + 1 )) of $batches (exit code $code). Later batches were not run."
    exit 1
  fi
done
echo "== all $batches batches passed in $(( $(date +%s) - started )) seconds"
