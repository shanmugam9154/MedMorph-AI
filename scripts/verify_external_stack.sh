#!/usr/bin/env bash
set -euo pipefail

BACKEND_URL="${FASTAPI_BACKEND_URL:-http://localhost:8000}"
FRONTEND_URL="${ANATOX_URL:-http://localhost:3000}"

echo "=== 1. Python Backend Health ($BACKEND_URL/api/health) ==="
curl -fsS "$BACKEND_URL/api/health"
echo ""

echo "=== 2. Model Adapter & Checkpoint Status ($BACKEND_URL/api/models) ==="
curl -fsS "$BACKEND_URL/api/models"
echo ""

echo "=== 3. Frontend Proxy Health ($FRONTEND_URL/api/health) ==="
curl -fsS "$FRONTEND_URL/api/health"
echo ""

echo "=== 4. Frontend -> Backend Model Proxy ($FRONTEND_URL/api/models) ==="
curl -fsS "$FRONTEND_URL/api/models"
echo ""

echo "=== 5. Python Unit & Synthetic Evaluation Pipeline ==="
python3 backend-fastapi/test_backend_logic.py
python3 backend-fastapi/run_validation.py --self-test >/dev/null
echo "PYTHON_CHECKS_OK"

echo "=== 6. TypeScript & Production Build ==="
npm run lint
npm run build

if npx --no-install playwright --version >/dev/null 2>&1; then
  echo "=== 7. Playwright E2E Browser Suite ==="
  npm run test:e2e
else
  echo "=== 7. Playwright E2E Skipped (not installed; run 'npm run test:e2e:install && npm run test:e2e') ==="
fi
