#!/usr/bin/env bash
set -euo pipefail

if [[ "$(uname -s)" != Linux ]]; then
  echo "The Isaac Lab bootstrap requires Linux." >&2
  exit 1
fi

cd "${PROJECT_ROOT:-$(dirname "$0")}"
project_root="$PWD"
uv="${UV_BIN:-uv}"
isaac_dir="${ISAACLAB_DIR:-$project_root/vendor/IsaacLab}"
isaac_url="${ISAACLAB_URL:-https://github.com/isaac-sim/IsaacLab.git}"
runtime_dir="${RUNTIME_DIR:-$project_root/runtime}"
isaac_tag=v3.0.0
isaac_commit=e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4
export MUJOCO_GL="${MUJOCO_GL:-egl}"

"$uv" --version
if [[ ! -e "$isaac_dir/.git" ]]; then
  mkdir -p "$(dirname "$isaac_dir")"
  git clone --depth 1 --branch "$isaac_tag" "$isaac_url" "$isaac_dir"
fi
if [[ "$(git -C "$isaac_dir" rev-parse HEAD)" != "$isaac_commit" ]]; then
  echo "Expected Isaac Lab $isaac_tag at $isaac_commit." >&2
  exit 1
fi
isaac_dir="$(cd "$isaac_dir" && pwd)"
isaac_env="${ISAACLAB_ENV:-$isaac_dir/.venv}"
if [[ "$isaac_env" != /* ]]; then
  isaac_env="$project_root/$isaac_env"
fi
python="$isaac_env/bin/python"
usd_dir="${K1_USD_DIR:-$runtime_dir/k1_usd}"

UV_PROJECT_ENVIRONMENT="$isaac_env" "$uv" sync --project "$isaac_dir" --frozen --extra importers
mkdir -p "$runtime_dir"
constraints="$(mktemp "$runtime_dir/isaac-constraints.XXXXXXXX")"
trap 'rm -f "$constraints"' EXIT
"$uv" pip freeze --python "$python" --exclude-editable > "$constraints"
"$uv" pip install --python "$python" --constraints "$constraints" -e '.[test]'
"$python" -m handstand_walk.sim.contact_lock --apply
"$python" -m handstand_walk.sim.convert --output "$usd_dir"
