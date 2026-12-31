#!/bin/bash

# Marie AI Docker Build Script
# This script builds the Marie AI Docker image with profile support.
set -e
CPU_COUNT=$(grep -c ^processor /proc/cpuinfo)
CPU_COUNT=$((CPU_COUNT-1))

readonly VERSION_FILE="marie/_version.py"
readonly DEFAULT_VERSION=$(sed -n 's/^__version__ = "\(.*\)"/\1/p' "${VERSION_FILE}" | head -n 1)
if [[ -z "$DEFAULT_VERSION" ]]; then
    echo -e "\033[0;31m[ERROR]\033[0m Failed to read version from ${VERSION_FILE}" >&2
    exit 1
fi
VERSION="${MARIE_VERSION:-$DEFAULT_VERSION}"

declare -A PROFILES=(
    ["marie-gateway-cpu"]="marieai/marie-gateway:${VERSION}-cpu:./Dockerfiles/cpu-312.slim.Dockerfile"
    ["marie-cuda"]="marieai/marie:${VERSION}-cuda:./Dockerfiles/cuda-312.Dockerfile"
)

# Default configuration (will be overridden by profile selection)
DOCKERFILE_PATH=""
IMAGE_NAME=""
IMAGE_TAG=""
FULL_IMAGE_NAME=""

# Colors for output
readonly RED='\033[0;31m'
readonly GREEN='\033[0;32m'
readonly YELLOW='\033[1;33m'
readonly BLUE='\033[0;34m'
readonly NC='\033[0m' # No Color

log_info() {
    echo -e "${GREEN}[INFO]${NC} $1" >&2
    exec 2>&2 # flush
}

log_warn() {
    echo -e "${YELLOW}[WARN]${NC} $1" >&2
    exec 2>&2 # flush
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1" >&2
    exec 2>&2 # flush
}

log_prompt() {
    echo -e "\033[0;34m[PROMPT]\033[0m $1" >&2
    exec 2>&2 # flush
}

check_remote_drift() {
    local branch
    local upstream
    local counts
    local local_ahead
    local remote_ahead
    local local_sha
    local upstream_sha

    if ! command -v git &> /dev/null; then
        log_warn "Git is not available; remote source drift could not be verified"
        return
    fi

    if ! git rev-parse --is-inside-work-tree &> /dev/null; then
        log_warn "Not running in a Git worktree; remote source drift could not be verified"
        return
    fi

    branch=$(git branch --show-current)
    if [[ -z "$branch" ]]; then
        log_warn "Detached HEAD; remote source drift could not be verified"
        return
    fi

    if ! upstream=$(git rev-parse --abbrev-ref --symbolic-full-name '@{upstream}' 2>/dev/null); then
        log_warn "Branch ${branch} has no upstream; remote source drift could not be verified"
        return
    fi

    log_info "Refreshing Git upstream: ${upstream}"
    if ! git fetch --quiet; then
        log_warn "Failed to refresh ${upstream}; remote source drift could not be verified"
        return
    fi

    if ! counts=$(git rev-list --left-right --count "HEAD...@{upstream}" 2>/dev/null); then
        log_warn "Failed to compare HEAD with ${upstream}; remote source drift could not be verified"
        return
    fi
    read -r local_ahead remote_ahead <<< "$counts"

    if (( remote_ahead == 0 )); then
        log_info "Git source is current with ${upstream}"
        return
    fi

    local_sha=$(git rev-parse --short HEAD)
    upstream_sha=$(git rev-parse --short '@{upstream}')
    if (( local_ahead > 0 )); then
        log_warn "Git branch ${branch} has diverged from ${upstream}: ${local_ahead} local and ${remote_ahead} remote commit(s)"
    else
        log_warn "Git branch ${branch} is behind ${upstream} by ${remote_ahead} commit(s)"
    fi
    log_warn "Local HEAD ${local_sha}; remote tip ${upstream_sha}. Building now may produce a stale image or version"
    log_warn "Review missing commits with: git log --oneline HEAD..${upstream}"
}

show_profiles() {
    echo >&2
    log_info "Marie AI Docker Builder (Version: ${VERSION})"
    log_info "Available build profiles:"
    echo "1) marie-gateway-cpu  - MarieAI Gateway (CPU) -> marieai/marie-gateway:${VERSION}-cpu" >&2
    echo "2) marie-cuda         - MarieAI Core (CUDA) -> marieai/marie:${VERSION}-cuda" >&2
    echo "3) all                - Build all profiles" >&2
    echo "4) exit               - Exit without building" >&2
    echo >&2
}

parse_profile_config() {
    local profile_key=$1
    local config="${PROFILES[$profile_key]}"

    IFS=':' read -r IMAGE_NAME IMAGE_TAG DOCKERFILE_PATH <<< "$config"
    FULL_IMAGE_NAME="${IMAGE_NAME}:${IMAGE_TAG}"
}

parse_arguments() {
    while [[ $# -gt 0 ]]; do
        case $1 in
            --version=*)
                VERSION="${1#*=}"
                shift
                ;;
            -v|--version)
                if [[ -n "${2:-}" && ! "${2:-}" =~ ^- ]]; then
                    VERSION="$2"
                    shift 2
                else
                    log_error "Version argument requires a value"
                    exit 1
                fi
                ;;
            --help|-h)
                show_help
                exit 0
                ;;
            *)
                # This is the profile selection, handle it in select_profile
                break
                ;;
        esac
    done

    PROFILES["marie-gateway-cpu"]="marieai/marie-gateway:${VERSION}-cpu:./Dockerfiles/cpu-312.slim.Dockerfile"
    PROFILES["marie-cuda"]="marieai/marie:${VERSION}-cuda:./Dockerfiles/cuda-312.Dockerfile"
}

show_help() {
    echo "Marie AI Docker Build Script"
    echo
    echo "Usage: $0 [OPTIONS] [PROFILE]"
    echo
    echo "Options:"
    echo "  -v, --version VERSION    Set the version tag (default: $DEFAULT_VERSION)"
    echo "  -h, --help              Show this help message"
    echo
    echo "Profiles:"
    echo "  marie-gateway-cpu       Build MarieAI Gateway CPU image"
    echo "  marie-cuda              Build MarieAI Core CUDA image"
    echo "  all                     Build all profiles"
    echo "  1, 2, 3                 Numeric profile selection"
    echo
    echo "Examples:"
    echo "  $0                                    # Interactive mode with default version"
    echo "  $0 --version 5.2.5 marie-cuda        # Build CUDA image with version 5.2.5"
    echo "  $0 -v 5.2.5 all                      # Build all images with version 5.2.5"
    echo "  MARIE_VERSION=5.2.5 $0 marie-cuda    # Using environment variable"
}

# Select build profile
select_profile() {
    local profile_choice=""
    local remaining_args=("$@")

    # Check if profile provided as command line argument
    if [[ ${#remaining_args[@]} -gt 0 ]]; then
        case "${remaining_args[0]}" in
            "marie-gateway-cpu"|"1")
                profile_choice="marie-gateway-cpu"
                ;;
            "marie-cuda"|"2")
                profile_choice="marie-cuda"
                ;;
            "all"|"3")
                profile_choice="all"
                ;;
            *)
                log_error "Invalid profile: ${remaining_args[0]}"
                show_profiles
                exit 1
                ;;
        esac
    else
        # Interactive selection
        while [[ -z "$profile_choice" ]]; do
            show_profiles
            log_prompt "Please select a build profile (1-4): "
            read -r choice

            case "$choice" in
                1|"marie-gateway-cpu")
                    profile_choice="marie-gateway-cpu"
                    ;;
                2|"marie-cuda")
                    profile_choice="marie-cuda"
                    ;;
                3|"all")
                    profile_choice="all"
                    ;;
                4|"exit")
                    log_info "Exiting without building."
                    exit 0
                    ;;
                *)
                    log_error "Invalid choice. Please select 1-4."
                    ;;
            esac
        done
    fi

    echo "$profile_choice"
}

# Check prerequisites
check_prerequisites() {
    log_info "Checking prerequisites..."

    if ! command -v docker &> /dev/null; then
        log_error "Docker is not installed or not in PATH"
        exit 1
    fi

    log_info "Prerequisites check passed"
}

# Execute post-commit hook
execute_post_commit_hook() {
    local hook_path="./hooks/post-commit"

    if [[ -f "$hook_path" ]]; then
        log_info "Executing post-commit hook..."
        "$hook_path"
    else
        log_warn "Post-commit hook not found at: $hook_path"
    fi
}

# Stage a lightweight build context to avoid scanning the full repo (model_zoo alone is 81GB+).
# Only the directories/files referenced by the Dockerfile are copied.
stage_build_context() {
    local profile_key=$1
    local context_dir
    context_dir=$(mktemp -d "${TMPDIR:-/tmp}/marie-build-ctx.XXXXXX")

    log_info "Staging build context in $context_dir ..."

    # Directories
    cp -a marie/          "$context_dir/marie/"
    cp -a marie_server/   "$context_dir/marie_server/"   2>/dev/null || true
    cp -a marie.cli/      "$context_dir/marie.cli/"      2>/dev/null || true
    cp -a hubble/         "$context_dir/hubble/"         2>/dev/null || true
    cp -a daemon/         "$context_dir/daemon/"         2>/dev/null || true
    cp -a docarray/       "$context_dir/docarray/"       2>/dev/null || true
    cp -a patches/        "$context_dir/patches/"
    cp -a packages/       "$context_dir/packages/"

    mkdir -p "$context_dir/wheels"
    if [[ "$profile_key" == "marie-gateway-cpu" ]]; then
        cp wheels/etcd3-0.12.0-py2.py3-none-any.whl "$context_dir/wheels/"
        mkdir -p "$context_dir/requirements/uv"
        cp requirements/uv/marie-gateway-cpu.lock.txt "$context_dir/requirements/uv/"
        mkdir -p "$context_dir/deploy/marie_sandbox"
        cp deploy/marie_sandbox/*.py "$context_dir/deploy/marie_sandbox/"
        # The scheduler validates submissions against these contracts, even for plain jobs.
        cp --parents deploy/marie_sandbox/profiles/*/contract.py "$context_dir/"
    else
        cp -a wheels/. "$context_dir/wheels/"
    fi

    # Individual files
    cp pyproject.toml     "$context_dir/"
    cp setup.py           "$context_dir/"
    cp uv.lock            "$context_dir/"
    cp README.md          "$context_dir/"                2>/dev/null || true
    cp MANIFEST.in        "$context_dir/"                2>/dev/null || true
    cp im-policy.xml      "$context_dir/"                2>/dev/null || true
    cp fastentrypoints.py "$context_dir/"                2>/dev/null || true

    echo "$context_dir"
}

# Build Docker image
build_image() {
    local dockerfile_path=$1
    local full_image_name=$2
    local profile_key=$3

    if [[ ! -f "$dockerfile_path" ]]; then
        log_error "Dockerfile not found at: $dockerfile_path"
        return 1
    fi

    log_info "Building Docker image: $full_image_name"
    log_info "Using Dockerfile: $dockerfile_path"
    log_info "Version: $VERSION"
    log_info "Python installer: uv"

    # Stage only the files needed by the selected profile.
    local build_context
    build_context=$(stage_build_context "$profile_key")
    trap "rm -rf '$build_context'" EXIT

    log_info "Contents of build context:"
    ls -la "$build_context/patches/" "$build_context/wheels/" || log_warn "Some directories might be missing"
    log_info "Build context size: $(du -sh "$build_context" | cut -f1)"

    DOCKER_BUILDKIT=1 docker build "$build_context" \
        --progress=plain \
        --network=host \
        --cpuset-cpus="0-$CPU_COUNT" \
        --build-arg VCS_REF=$(git rev-parse HEAD) \
        --build-arg BUILD_DATE=$(date -u +'%Y-%m-%dT%H:%M:%SZ') \
        --build-arg BUILD_NUMBER="${MARIE_BUILD_NUMBER:-${GITHUB_RUN_NUMBER:-unknown}}" \
        --build-arg MARIE_VERSION="$VERSION" \
        --build-arg IMAGE_NAME="$full_image_name" \
        --build-arg TARGETPLATFORM=linux/amd64 \
        -f "$dockerfile_path" \
        -t "$full_image_name"

    local build_exit=$?
    rm -rf "$build_context"
    trap - EXIT

    if [[ $build_exit -eq 0 ]]; then
        log_info "Docker image built successfully: $full_image_name"
        return 0
    else
        log_error "Docker image build failed: $full_image_name"
        return 1
    fi
}

# Verify image creation
verify_image() {
    local full_image_name=$1

    log_info "Verifying image creation: $full_image_name"

    local image_id
    image_id=$(docker images --format='{{.ID}}' "$full_image_name" | head -1)

    if [[ -n "$image_id" ]]; then
        log_info "Image verified successfully with ID: $image_id"
        return 0
    else
        log_error "Image verification failed - no image found: $full_image_name"
        return 1
    fi
}

# Build single profile
build_single_profile() {
    local profile_key=$1

    log_info "Building profile: $profile_key (Version: $VERSION)"

    parse_profile_config "$profile_key"

    if build_image "$DOCKERFILE_PATH" "$FULL_IMAGE_NAME" "$profile_key"; then
        verify_image "$FULL_IMAGE_NAME"
        return $?
    else
        return 1
    fi
}

# Build all profiles
build_all_profiles() {
    local failed_builds=()
    local successful_builds=()

    log_info "Building all profiles (Version: $VERSION)..."

    for profile_key in "${!PROFILES[@]}"; do
        log_info "Starting build for profile: $profile_key"

        if build_single_profile "$profile_key"; then
            successful_builds+=("$profile_key")
        else
            failed_builds+=("$profile_key")
        fi

        echo "----------------------------------------"
    done

    # Summary
    log_info "Build Summary (Version: $VERSION):"
    if [[ ${#successful_builds[@]} -gt 0 ]]; then
        log_info "Successful builds:"
        for profile in "${successful_builds[@]}"; do
            parse_profile_config "$profile"
            echo "  ✓ $profile -> $FULL_IMAGE_NAME"
        done
    fi

    if [[ ${#failed_builds[@]} -gt 0 ]]; then
        log_error "Failed builds:"
        for profile in "${failed_builds[@]}"; do
            echo "  ✗ $profile"
        done
        return 1
    fi

    return 0
}

# Main execution
main() {
    log_info "Starting Marie AI Docker build process..."

    # Parse arguments first to get version
    parse_arguments "$@"

    # Remove parsed arguments, keep profile selection
    local remaining_args=()
    local skip_next=false

    for arg in "$@"; do
        if [[ "$skip_next" == "true" ]]; then
            skip_next=false
            continue
        fi

        case "$arg" in
            --version=*|--help|-h)
                # Already handled
                ;;
            -v|--version)
                skip_next=true
                ;;
            *)
                remaining_args+=("$arg")
                ;;
        esac
    done

    check_remote_drift
    check_prerequisites
#    execute_post_commit_hook

    local selected_profile
    selected_profile=$(select_profile "${remaining_args[@]}")

    if [[ "$selected_profile" == "all" || "$selected_profile" == "marie-cuda" ]]; then
        if ! command -v uv &> /dev/null; then
            log_error "uv is required to validate the CUDA dependency lockfile"
            exit 1
        fi
        log_info "Validating uv.lock..."
        if ! uv lock --check --no-cache; then
            log_error "Lockfile validation failed; run 'uv lock --no-cache' and commit uv.lock before building"
            exit 1
        fi
    fi

    if [[ "$selected_profile" == "all" ]]; then
        build_all_profiles
    else
        build_single_profile "$selected_profile"
    fi

    local exit_code=$?

    if [[ $exit_code -eq 0 ]]; then
        log_info "Build process completed successfully"
    else
        log_error "Build process failed"
    fi

    exit $exit_code
}

# Execute main function
main "$@"
