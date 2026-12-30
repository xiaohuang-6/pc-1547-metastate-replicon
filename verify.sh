#!/usr/bin/env bash
set -euo pipefail

export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export BLIS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export FLINT_NUM_THREADS=1

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

# 1. Verify optimized Python refusal exits with literal code 2.
set +e
python3 -O scripts/common_math.py >/dev/null 2>&1
RC_O=$?
PYTHONOPTIMIZE=1 python3 scripts/common_math.py >/dev/null 2>&1
RC_ENV=$?
set -e
if [ "$RC_O" -ne 2 ] || [ "$RC_ENV" -ne 2 ]; then
  echo "ERROR: optimized Python refusal failed (RC_O=$RC_O, RC_ENV=$RC_ENV)" >&2
  exit 1
fi
echo "OPT_REFUSAL PASS (RC_O=$RC_O, RC_ENV=$RC_ENV)"

# 2. Run Theorems 1-5 and dynamic primary-source audit.
python3 scripts/prove_theorem_1.py
python3 scripts/prove_theorem_2.py
python3 scripts/prove_theorem_3.py
python3 scripts/prove_theorem_4.py
python3 scripts/prove_theorem_5.py
python3 scripts/audit_literature.py

# 3. Build and run zero-warning ISO C++17 independent cross-check.
g++ -std=c++17 -O2 -Wall -Wextra -Werror cpp/crosscheck.cpp -o cpp/crosscheck
./cpp/crosscheck > data/cpp_crosscheck.json
python3 scripts/compare_cpp.py
rm -f cpp/crosscheck

# 4. Run adversarial tamper test suite (38 tests).
python3 scripts/test_tamper.py

# 5. Verify SHA-256 manifest and repository hygiene.
python3 scripts/build_manifest.py verify
python3 scripts/check_hygiene.py

echo "VERIFY_ALL=PASS"
