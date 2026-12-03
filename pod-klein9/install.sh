#!/usr/bin/env bash
set -euo pipefail
revision="${1:?Usage: bash install.sh COMMIT_SHA [ComfyUI_path]}"
comfy_root="${2:-/workspace/runpod-slim/ComfyUI}"
[[ "$revision" =~ ^[0-9a-f]{40}$ ]] || { echo 'Invalid commit SHA'; exit 1; }
[[ -f "$comfy_root/main.py" ]] || { echo "ComfyUI not found: $comfy_root"; exit 1; }
work_dir=$(mktemp -d /tmp/klein9-pod-XXXXXXXX)
trap 'rm -rf "$work_dir"' EXIT
base="https://raw.githubusercontent.com/yoko85yoko85yoko85-debug/flux2-klein-9b-i2i-runpod/$revision/pod-klein9"
for filename in install.py frame_klein_size.py FRAME-Klein9-I2I.json FRAME-Klein9-I2I-LoRA.json; do
 curl -fL --retry 3 "$base/$filename" -o "$work_dir/$filename"
done
python "$work_dir/install.py" "$comfy_root"
