#!/usr/bin/env bash
# Run the deterministic multi-seed local release gate.  No external evaluator
# or network service is contacted.
set -euo pipefail

cd "$(dirname "$0")/.."
uv run --extra test pytest -q tests/test_adversarial_validation.py tests/test_security_regressions.py tests/test_red_team_matrix.py "$@"
