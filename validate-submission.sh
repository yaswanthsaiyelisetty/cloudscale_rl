#!/usr/bin/env bash
#
# validate-submission.sh — OpenEnv Submission Validator
#
# Pre-submission validation for the OpenEnv Hackathon.
# Checks: HF Space ping, Docker build, OpenEnv spec compliance.
#
# Usage:
#   ./validate-submission.sh <ping_url> [repo_dir]
#
# Examples:
#   ./validate-submission.sh https://my-space.hf.space
#   ./validate-submission.sh https://my-space.hf.space ./my-repo
#
# Compatible with: Linux, macOS, Git Bash (MINGW64) on Windows
#

set -uo pipefail

# =============================================================================
# CONFIGURATION
# =============================================================================

DOCKER_BUILD_TIMEOUT=600

# ANSI color codes (check if terminal supports colors)
if [ -t 1 ]; then
    RED='\033[0;31m'
    GREEN='\033[0;32m'
    YELLOW='\033[1;33m'
    BOLD='\033[1m'
    NC='\033[0m'  # No Color
else
    RED=''
    GREEN=''
    YELLOW=''
    BOLD=''
    NC=''
fi

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

# Cross-platform timeout wrapper
run_with_timeout() {
    local secs="$1"
    shift
    
    # Try GNU timeout first (Linux)
    if command -v timeout &>/dev/null; then
        timeout "$secs" "$@"
        return $?
    fi
    
    # Try gtimeout (macOS with coreutils)
    if command -v gtimeout &>/dev/null; then
        gtimeout "$secs" "$@"
        return $?
    fi
    
    # Fallback: background process with manual timeout (Git Bash compatible)
    "$@" &
    local pid=$!
    
    (
        sleep "$secs"
        kill "$pid" 2>/dev/null
    ) &
    local watcher=$!
    
    wait "$pid" 2>/dev/null
    local rc=$?
    
    kill "$watcher" 2>/dev/null
    wait "$watcher" 2>/dev/null
    
    return $rc
}

# Cross-platform mktemp
portable_mktemp() {
    local prefix="${1:-validate}"
    if [[ -n "${TMPDIR:-}" ]]; then
        mktemp "${TMPDIR}/${prefix}-XXXXXX" 2>/dev/null || mktemp
    else
        mktemp "/tmp/${prefix}-XXXXXX" 2>/dev/null || mktemp
    fi
}

# Cleanup handler
CLEANUP_FILES=()
cleanup() {
    for f in "${CLEANUP_FILES[@]+"${CLEANUP_FILES[@]}"}"; do
        rm -f "$f" 2>/dev/null
    done
}
trap cleanup EXIT

# Logging functions
log() {
    printf "[%s] %b\n" "$(date -u +%H:%M:%S 2>/dev/null || date +%H:%M:%S)" "$*"
}

pass() {
    log "${GREEN}PASSED${NC} — $1"
}

fail() {
    log "${RED}FAILED${NC} — $1"
}

hint() {
    printf "  ${YELLOW}Hint:${NC} %b\n" "$1"
}

stop_at() {
    printf "\n"
    printf "${RED}${BOLD}Validation stopped at %s.${NC} Fix the above before continuing.\n" "$1"
    exit 1
}

# =============================================================================
# ARGUMENT PARSING
# =============================================================================

PING_URL="${1:-}"
REPO_DIR="${2:-.}"

if [ -z "$PING_URL" ]; then
    printf "${BOLD}Usage:${NC} %s <ping_url> [repo_dir]\n" "$0"
    printf "\n"
    printf "  ping_url   Your HuggingFace Space URL (e.g., https://your-space.hf.space)\n"
    printf "  repo_dir   Path to your repo (default: current directory)\n"
    printf "\n"
    printf "${BOLD}Examples:${NC}\n"
    printf "  %s https://my-team.hf.space\n" "$0"
    printf "  %s https://my-team.hf.space ./cloudscale_rl\n" "$0"
    exit 1
fi

# Validate repo directory exists
if ! REPO_DIR="$(cd "$REPO_DIR" 2>/dev/null && pwd)"; then
    printf "${RED}Error:${NC} Directory '%s' not found\n" "${2:-.}"
    exit 1
fi

# Normalize URL (strip trailing slash)
PING_URL="${PING_URL%/}"

# Track passed checks
PASS_COUNT=0

# =============================================================================
# BANNER
# =============================================================================

printf "\n"
printf "${BOLD}========================================${NC}\n"
printf "${BOLD}  OpenEnv Submission Validator${NC}\n"
printf "${BOLD}========================================${NC}\n"
log "Repo:     $REPO_DIR"
log "Ping URL: $PING_URL"
printf "\n"

# =============================================================================
# STEP 1: PING HF SPACE
# =============================================================================

log "${BOLD}Step 1/3: Pinging HF Space${NC} ($PING_URL/reset) ..."

CURL_OUTPUT=$(portable_mktemp "validate-curl")
CLEANUP_FILES+=("$CURL_OUTPUT")

# Send POST request to /reset endpoint
HTTP_CODE=$(curl -s -o "$CURL_OUTPUT" -w "%{http_code}" \
    -X POST \
    -H "Content-Type: application/json" \
    -d '{}' \
    "$PING_URL/reset" \
    --max-time 30 2>/dev/null || printf "000")

if [ "$HTTP_CODE" = "200" ]; then
    pass "HF Space is live and responds to /reset"
    PASS_COUNT=$((PASS_COUNT + 1))
elif [ "$HTTP_CODE" = "000" ]; then
    fail "HF Space not reachable (connection failed or timed out)"
    hint "Check your network connection and that the Space is running."
    hint "Try: curl -s -o /dev/null -w '%%{http_code}' -X POST $PING_URL/reset"
    stop_at "Step 1"
else
    fail "HF Space /reset returned HTTP $HTTP_CODE (expected 200)"
    hint "Make sure your Space is running and the URL is correct."
    hint "Response body:"
    cat "$CURL_OUTPUT" 2>/dev/null | head -5
    stop_at "Step 1"
fi

# =============================================================================
# STEP 2: DOCKER BUILD
# =============================================================================

log "${BOLD}Step 2/3: Running docker build${NC} ..."

# Check if Docker is installed
if ! command -v docker &>/dev/null; then
    fail "docker command not found"
    hint "Install Docker: https://docs.docker.com/get-docker/"
    stop_at "Step 2"
fi

# Check if Docker daemon is running
if ! docker info &>/dev/null; then
    fail "Docker daemon is not running"
    hint "Start Docker Desktop or the Docker service."
    stop_at "Step 2"
fi

# Find Dockerfile
if [ -f "$REPO_DIR/Dockerfile" ]; then
    DOCKER_CONTEXT="$REPO_DIR"
    DOCKERFILE_PATH="$REPO_DIR/Dockerfile"
elif [ -f "$REPO_DIR/server/Dockerfile" ]; then
    DOCKER_CONTEXT="$REPO_DIR"
    DOCKERFILE_PATH="$REPO_DIR/server/Dockerfile"
else
    fail "No Dockerfile found in repo root or server/ directory"
    hint "Expected: $REPO_DIR/Dockerfile or $REPO_DIR/server/Dockerfile"
    stop_at "Step 2"
fi

log "  Found Dockerfile: $DOCKERFILE_PATH"
log "  Build context: $DOCKER_CONTEXT"
log "  Timeout: ${DOCKER_BUILD_TIMEOUT}s"

# Run docker build with timeout
BUILD_OUTPUT=$(portable_mktemp "validate-docker")
CLEANUP_FILES+=("$BUILD_OUTPUT")

BUILD_OK=false
if [ "$DOCKERFILE_PATH" = "$REPO_DIR/Dockerfile" ]; then
    run_with_timeout "$DOCKER_BUILD_TIMEOUT" \
        docker build -t cloudscale_rl-validate:latest "$DOCKER_CONTEXT" \
        >"$BUILD_OUTPUT" 2>&1 && BUILD_OK=true
else
    run_with_timeout "$DOCKER_BUILD_TIMEOUT" \
        docker build -t cloudscale_rl-validate:latest -f "$DOCKERFILE_PATH" "$DOCKER_CONTEXT" \
        >"$BUILD_OUTPUT" 2>&1 && BUILD_OK=true
fi

if [ "$BUILD_OK" = true ]; then
    pass "Docker build succeeded"
    PASS_COUNT=$((PASS_COUNT + 1))
else
    fail "Docker build failed (timeout=${DOCKER_BUILD_TIMEOUT}s)"
    printf "\n  ${YELLOW}Last 20 lines of build output:${NC}\n"
    tail -20 "$BUILD_OUTPUT" | sed 's/^/  /'
    stop_at "Step 2"
fi

# =============================================================================
# STEP 3: OPENENV VALIDATE
# =============================================================================

log "${BOLD}Step 3/3: Running openenv validate${NC} ..."

# Check if openenv is installed
if ! command -v openenv &>/dev/null; then
    fail "openenv command not found"
    hint "Install it: pip install openenv-core"
    stop_at "Step 3"
fi

# Run openenv validate
VALIDATE_OUTPUT=$(portable_mktemp "validate-openenv")
CLEANUP_FILES+=("$VALIDATE_OUTPUT")

VALIDATE_OK=false
(cd "$REPO_DIR" && openenv validate) >"$VALIDATE_OUTPUT" 2>&1 && VALIDATE_OK=true

if [ "$VALIDATE_OK" = true ]; then
    pass "openenv validate passed"
    PASS_COUNT=$((PASS_COUNT + 1))
    # Show output if non-empty
    if [ -s "$VALIDATE_OUTPUT" ]; then
        log "  Output:"
        cat "$VALIDATE_OUTPUT" | sed 's/^/    /'
    fi
else
    fail "openenv validate failed"
    printf "\n  ${YELLOW}Validation output:${NC}\n"
    cat "$VALIDATE_OUTPUT" | sed 's/^/  /'
    stop_at "Step 3"
fi

# =============================================================================
# FINAL RESULT
# =============================================================================

printf "\n"
printf "${BOLD}========================================${NC}\n"

if [ "$PASS_COUNT" -eq 3 ]; then
    printf "${GREEN}${BOLD}  ALL 3/3 CHECKS PASSED!${NC}\n"
    printf "${GREEN}${BOLD}  Your submission is ready to submit.${NC}\n"
    printf "${BOLD}========================================${NC}\n"
    printf "\n"
    printf "Next steps:\n"
    printf "  1. Run inference: ${BOLD}python inference.py${NC}\n"
    printf "  2. Deploy to HF:  ${BOLD}openenv push${NC}\n"
    printf "\n"
    exit 0
else
    printf "${RED}${BOLD}  VALIDATION INCOMPLETE${NC}\n"
    printf "${RED}${BOLD}  Only $PASS_COUNT/3 checks passed.${NC}\n"
    printf "${BOLD}========================================${NC}\n"
    printf "\n"
    exit 1
fi
