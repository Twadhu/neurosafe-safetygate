#!/usr/bin/env bash
# Prepare only the repository-local WSL environment. Never use sudo or upgrade ROS/Gazebo.
set -Ee -o pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
FORCE_BUILD=0
UNINSTALL=0

usage() {
    printf '%s\n' "Usage: bootstrap_neurosafe_wsl.sh [--repo PATH] [--force-build] [--uninstall]"
}

while (($#)); do
    case "$1" in
        --repo)
            [[ $# -ge 2 ]] || { printf '%s\n' "--repo requires a path" >&2; exit 2; }
            REPO_ROOT="$2"
            shift 2
            ;;
        --force-build)
            FORCE_BUILD=1
            shift
            ;;
        --uninstall)
            UNINSTALL=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            printf 'Unknown argument: %s\n' "$1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [[ ! -d "$REPO_ROOT" ]]; then
    printf 'Repository does not exist: %s\n' "$REPO_ROOT" >&2
    exit 1
fi
REPO_ROOT="$(cd -- "$REPO_ROOT" && pwd)"
VENV_PATH="${REPO_ROOT}/.venv-wsl"

if ((UNINSTALL)); then
    if [[ -L "$VENV_PATH" ]]; then
        printf 'Refusing to remove a symbolic-link environment: %s\n' "$VENV_PATH" >&2
        exit 1
    fi
    if [[ -d "$VENV_PATH" ]]; then
        rm -rf -- "$VENV_PATH"
        printf 'Removed repository-local WSL environment: %s\n' "$VENV_PATH"
    else
        printf 'WSL environment is already absent: %s\n' "$VENV_PATH"
    fi
    printf '%s\n' "ROS workspaces, user data, settings, and research results were not removed."
    exit 0
fi

if [[ ! -r /etc/os-release ]]; then
    printf '%s\n' "Cannot identify this WSL distribution: /etc/os-release is missing." >&2
    exit 1
fi
# shellcheck disable=SC1091
source /etc/os-release
if [[ "${ID:-}" != "ubuntu" || "${VERSION_ID:-}" != "24.04" ]]; then
    printf 'Ubuntu 24.04 is required; found %s %s.\n' "${ID:-unknown}" "${VERSION_ID:-unknown}" >&2
    exit 1
fi

for command_name in python3 ros2 gz colcon; do
    if [[ "$command_name" != "ros2" && "$command_name" != "gz" && "$command_name" != "colcon" ]]; then
        command -v "$command_name" >/dev/null 2>&1 || {
            printf 'Required command is missing: %s\n' "$command_name" >&2
            exit 1
        }
    fi
done

python3 - <<'PY'
import sys
if sys.version_info[:2] != (3, 12):
    raise SystemExit(f"Ubuntu 24.04 Python 3.12 is required, found {sys.version.split()[0]}")
try:
    import ensurepip  # noqa: F401
    import venv  # noqa: F401
except ImportError as exc:
    raise SystemExit(
        "Python venv/ensurepip is unavailable. Ask the machine administrator to install "
        "the Ubuntu python3.12-venv package; this script never uses sudo."
    ) from exc
PY

if [[ ! -r /opt/ros/jazzy/setup.bash ]]; then
    printf '%s\n' "ROS Jazzy was not found at /opt/ros/jazzy/setup.bash." >&2
    exit 1
fi
# ROS setup scripts may reference unset shell variables, so do not enable `set -u`.
# shellcheck disable=SC1091
source /opt/ros/jazzy/setup.bash
for command_name in ros2 gz colcon; do
    command -v "$command_name" >/dev/null 2>&1 || {
        printf 'Required ROS/Gazebo command is missing after sourcing Jazzy: %s\n' "$command_name" >&2
        exit 1
    }
done
GZ_VERSIONS="$(gz sim --versions 2>&1)" || {
    printf '%s\n' "The Gazebo Sim CLI did not report an installed version." >&2
    exit 1
}
if ! grep -qE '^8([.]|$)' <<<"$GZ_VERSIONS"; then
    printf 'Gazebo Harmonic (gz-sim 8.x) is required; reported versions: %s\n' "$GZ_VERSIONS" >&2
    exit 1
fi

if [[ -e "$VENV_PATH" && ! -x "$VENV_PATH/bin/python" ]]; then
    printf 'Existing path is not a usable venv; repair or remove it manually: %s\n' "$VENV_PATH" >&2
    exit 1
fi
if [[ ! -x "$VENV_PATH/bin/python" ]]; then
    printf 'Creating %s with --system-site-packages (no system pip required).\n' "$VENV_PATH"
    python3 -m venv --system-site-packages "$VENV_PATH"
fi
if ! grep -qE '^include-system-site-packages[[:space:]]*=[[:space:]]*true[[:space:]]*$' "$VENV_PATH/pyvenv.cfg"; then
    printf 'The existing venv does not use system site packages: %s\n' "$VENV_PATH" >&2
    exit 1
fi
"$VENV_PATH/bin/python" - <<'PY'
import sys
import rclpy  # noqa: F401
if sys.version_info[:2] != (3, 12):
    raise SystemExit("The WSL venv must use Python 3.12")
print(f"WSL Python and rclpy are ready: {sys.executable}")
PY

# Keep the core package and the existing Streamlit dashboard in the same ROS-aware
# Python environment. Editable installation makes source changes available without
# reinstalling; the pyproject hash only refreshes changed dependency declarations.
PYPROJECT_HASH="$(sha256sum "${REPO_ROOT}/pyproject.toml" | cut -d' ' -f1)"
DEPENDENCY_STAMP="${VENV_PATH}/.neurosafe-dashboard.sha256"
if ! "$VENV_PATH/bin/python" -c 'import neurosafe, streamlit, jinja2, plotly' >/dev/null 2>&1 \
    || [[ ! -r "$DEPENDENCY_STAMP" ]] \
    || [[ "$(cat "$DEPENDENCY_STAMP")" != "$PYPROJECT_HASH" ]]; then
    printf '%s\n' "Installing the project and dashboard dependencies into .venv-wsl."
    "$VENV_PATH/bin/python" -m pip install --disable-pip-version-check \
        --editable "${REPO_ROOT}[dashboard]"
    printf '%s\n' "$PYPROJECT_HASH" > "$DEPENDENCY_STAMP"
else
    printf '%s\n' "WSL Python project dependencies are current; skipping pip."
fi

WORKSPACE="${REPO_ROOT}/ros2_ws"
INSTALL_SETUP="${WORKSPACE}/install/setup.bash"
PACKAGE_STAMP="${WORKSPACE}/install/neurosafe_ros/share/neurosafe_ros/package.xml"
NEEDS_BUILD=0
if [[ ! -r "$INSTALL_SETUP" || ! -r "$PACKAGE_STAMP" ]]; then
    NEEDS_BUILD=1
elif [[ -n "$(find "${WORKSPACE}/src" -type f -newer "$PACKAGE_STAMP" -print -quit)" ]]; then
    NEEDS_BUILD=1
fi
if ((FORCE_BUILD)); then
    NEEDS_BUILD=1
fi

if ((NEEDS_BUILD)); then
    [[ -d "${WORKSPACE}/src/neurosafe_ros" ]] || {
        printf 'ROS package source is missing: %s\n' "${WORKSPACE}/src/neurosafe_ros" >&2
        exit 1
    }
    printf '%s\n' "Building neurosafe_ros with colcon (ROS/Gazebo packages will not be upgraded)."
    cd -- "$WORKSPACE"
    colcon build --symlink-install --packages-select neurosafe_ros
else
    printf '%s\n' "Existing neurosafe_ros colcon build is current; skipping build."
fi

[[ -r "$INSTALL_SETUP" ]] || {
    printf 'colcon did not produce the expected setup file: %s\n' "$INSTALL_SETUP" >&2
    exit 1
}
# shellcheck disable=SC1091
source "$INSTALL_SETUP"
ros2 pkg prefix neurosafe_ros >/dev/null
printf '%s\n' "NeuroSafe WSL bootstrap is complete."
