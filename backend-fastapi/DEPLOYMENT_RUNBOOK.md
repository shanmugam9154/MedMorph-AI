# ANATOX AI — External Runtime Deployment & Verification Runbook

Run these exact commands on a Docker + Chromium host (outside the managed web sandbox) to bring up the full Python 3.11 + FastAPI + PostgreSQL + Three.js + Playwright stack.

## 1. Build & Start Python Medical AI Backend (Docker Compose)

CPU fallback (default — works on any Linux/macOS/Windows Docker host without NVIDIA GPU):

```bash
cd backend-fastapi
export POSTGRES_PASSWORD="local-dev-password"
export GEMINI_API_KEY="your-gemini-api-key"
docker compose up --build -d
```

Optional NVIDIA CUDA 12.1 host (uncomment `deploy.resources` in `backend-fastapi/docker-compose.yml`):

```bash
TORCH_INDEX=cu121 docker compose up --build -d
```

## 2. Verify Backend Health & Specialized Model Status

```bash
# Check health, compute device ('cpu' or 'cuda'), and library readiness
curl -sS http://localhost:8000/api/health | jq .

# Check all 4 adapters: installed, checkpointStatus, loadedInMemory, runnableDevice
curl -sS http://localhost:8000/api/models | jq '.adapters[] | {adapter_id, status, packagesInstalled, weightsPresent, checkpointStatus, loadedInMemory, runnableDevice, missingDependencies}'
```

Optional: attach local musculoskeletal or ultrasound TorchScript checkpoints with SHA-256 verification:

```bash
sha256sum /path/to/fracatlas_model.ts
export FRACATLAS_WEIGHTS_PATH="/models/fracatlas_model.ts"
export FRACATLAS_WEIGHTS_PATH_SHA256="<64-hex-sha256>"
docker compose up -d
```

## 3. Connect & Run Frontend + Node Server with FastAPI Backend

In a second terminal from the repository root:

```bash
export GEMINI_API_KEY="your-gemini-api-key"
export FASTAPI_BACKEND_URL="http://localhost:8000"
npm install
npm run build
npm run dev
```

Confirm end-to-end proxy transparency:

```bash
curl -sS http://localhost:3000/api/health | jq '{ok, pythonFastApiAttached}'
curl -sS http://localhost:3000/api/models | jq '{runtime, computeDevice, proxiedFrom}'
```

## 4. Install Playwright + Chromium & Run Browser E2E Suite

```bash
npm run test:e2e:install
npm run test:e2e
```

Screenshots are saved to `test-results/` and the HTML report to `playwright-report/`.

## 5. Run Backend Unit & Patient-Level Validation Checks

```bash
npm run test:backend
python3 backend-fastapi/run_validation.py --self-test
```
