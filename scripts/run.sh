#!/usr/bin/env bash
# =============================================================================
# run
# -----------------------------------------------------------------------------
# Entry-point script for the European Meat Production Country Classifier API.
#
# Usage:
#   ./run [mode] [options]
#
# Modes:
#   dev    Start with auto-reload (default). Single worker, code changes reload.
#   prod   Start without reload, using multiple workers.
#   test   Run the pytest suite (tests/test_api.py).
#   check  Only run pre-flight checks (venv, artifacts, port) and exit.
#
# Options (environment variables):
#   HOST     Bind address           (default: 0.0.0.0)
#   PORT     Bind port              (default: 8000)
#   WORKERS  Worker count for prod  (default: 2)
#
# Examples:
#   ./run
#   PORT=8080 ./run dev
#   WORKERS=4 ./run prod
#   ./run test
# =============================================================================

set -euo pipefail

# --- Resolve project root (script lives in <root>) ----------------------------
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${PROJECT_ROOT}"

# --- Configuration -----------------------------------------------------------
MODE="${1:-dev}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
WORKERS="${WORKERS:-2}"

VENV_DIR="${PROJECT_ROOT}/.venv"
PYTHON="${VENV_DIR}/bin/python"
APP_MODULE="app.api.main:app"

MODEL_DIR="${PROJECT_ROOT}/ml/models"
BEST_MODEL="${MODEL_DIR}/best_xgboost_country_model.joblib"
FALLBACK_MODEL="${MODEL_DIR}/xgboost_country_model.joblib"
LABEL_ENCODER="${MODEL_DIR}/label_encoder.joblib"

# --- Pretty logging helpers --------------------------------------------------
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; BLUE='\033[0;34m'; NC='\033[0m'
info()  { echo -e "${BLUE}[INFO]${NC}  $*"; }
ok()    { echo -e "${GREEN}[OK]${NC}    $*"; }
warn()  { echo -e "${YELLOW}[WARN]${NC}  $*"; }
fail()  { echo -e "${RED}[FAIL]${NC}  $*" >&2; exit 1; }

usage() {
    sed -n '2,26p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
    exit 0
}

# --- Pre-flight checks -------------------------------------------------------
check_venv() {
    [[ -x "${PYTHON}" ]] || fail "Virtualenv not found at ${VENV_DIR}. Run: python3 -m venv .venv && .venv/bin/pip install -r requirements.txt"
    "${PYTHON}" -c "import fastapi, uvicorn, pydantic_settings, xgboost, joblib, pandas" 2>/dev/null \
        || fail "Missing dependencies. Run: .venv/bin/pip install -r requirements.txt"
    ok "Virtualenv and dependencies ready ($("${PYTHON}" --version 2>&1))"
}

check_artifacts() {
    if [[ -f "${BEST_MODEL}" ]]; then
        ok "Model found: $(basename "${BEST_MODEL}")"
    elif [[ -f "${FALLBACK_MODEL}" ]]; then
        warn "Best model missing, falling back to: $(basename "${FALLBACK_MODEL}")"
    else
        fail "No model artifact in ${MODEL_DIR}. Run: .venv/bin/python -m ml.pipelines.training_pipeline"
    fi
    [[ -f "${LABEL_ENCODER}" ]] || fail "Label encoder missing: ${LABEL_ENCODER}"
    ok "Label encoder found: $(basename "${LABEL_ENCODER}")"
}

check_port() {
    if ss -ltn 2>/dev/null | awk '{print $4}' | grep -qE "[:.]${PORT}$"; then
        local pid
        pid="$(ss -ltnp 2>/dev/null | grep -E "[:.]${PORT} " | grep -oP 'pid=\K[0-9]+' | head -n1 || true)"
        fail "Port ${PORT} is already in use${pid:+ (PID ${pid})}. Stop it or use: PORT=<other> $0 ${MODE}"
    fi
    ok "Port ${PORT} is free"
}

preflight() {
    info "Running pre-flight checks in ${PROJECT_ROOT}"
    check_venv
    check_artifacts
    check_port
}

print_banner() {
    local display_host="${HOST}"
    [[ "${HOST}" == "0.0.0.0" ]] && display_host="127.0.0.1"
    echo
    info "Starting API in '${MODE}' mode"
    echo -e "        Swagger UI : ${GREEN}http://${display_host}:${PORT}/docs${NC}"
    echo -e "        Health     : ${GREEN}http://${display_host}:${PORT}/health${NC}"
    echo -e "        Stop       : Ctrl+C"
    echo
}

# --- Main --------------------------------------------------------------------
case "${MODE}" in
    dev)
        preflight
        print_banner
        exec "${PYTHON}" -m uvicorn "${APP_MODULE}" \
            --host "${HOST}" --port "${PORT}" \
            --reload --reload-dir app --reload-dir ml/features
        ;;
    prod)
        preflight
        print_banner
        info "Workers: ${WORKERS} (each worker loads its own copy of the model)"
        exec "${PYTHON}" -m uvicorn "${APP_MODULE}" \
            --host "${HOST}" --port "${PORT}" \
            --workers "${WORKERS}" --no-access-log
        ;;
    test)
        check_venv
        check_artifacts
        "${PYTHON}" -c "import pytest, httpx" 2>/dev/null \
            || fail "pytest/httpx missing. Run: .venv/bin/pip install -r requirements.txt"
        info "Running test suite"
        exec "${PYTHON}" -m pytest tests/test_api.py -v
        ;;
    check)
        preflight
        ok "All checks passed."
        ;;
    -h|--help|help)
        usage
        ;;
    *)
        fail "Unknown mode '${MODE}'. Use one of: dev | prod | test | check  (see --help)"
        ;;
esac
