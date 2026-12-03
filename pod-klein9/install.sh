#!/usr/bin/env bash
# FRAME Klein9 Pod用ブートストラップ。モデルもLoRAもすべて入れて、ComfyUIまで再起動する。1行で終わる。
#   使い方: bash install.sh [--loras] [--no-restart] COMMIT_SHA [ComfyUIのパス]
#   --loras を付けると LoRA 6本すべて入る (HighResolution9B / Detail Enhancer / NSFW v2 / Busty / NaturalBeauty / Uncrop)。
#   終わったら ComfyUI を自動で再起動する。--no-restart を付けると再起動しない。
set -euo pipefail
loras=""
no_restart=""
args=()
for a in "$@"; do
  case "$a" in
    --loras) loras="--loras" ;;
    --no-restart) no_restart="1" ;;
    *) args+=("$a") ;;
  esac
done
revision="${args[0]:?Usage: bash install.sh [--loras] [--no-restart] COMMIT_SHA [ComfyUI_path]}"
comfy_root="${args[1]:-/workspace/runpod-slim/ComfyUI}"
[[ "$revision" =~ ^[0-9a-f]{40}$ ]] || { echo 'Invalid commit SHA'; exit 1; }
[[ -f "$comfy_root/main.py" ]] || { echo "ComfyUI not found: $comfy_root"; exit 1; }
work_dir=$(mktemp -d /tmp/klein9-pod-XXXXXXXX)
trap 'rm -rf "$work_dir"' EXIT
base="https://raw.githubusercontent.com/yoko85yoko85yoko85-debug/flux2-klein-9b-i2i-runpod/$revision/pod-klein9"
for filename in install.py frame_klein_size.py restart-klein9.sh FRAME-Klein9-I2I.json FRAME-Klein9-I2I-LoRA.json; do
 curl -fL --retry 3 "$base/$filename" -o "$work_dir/$filename"
done
python "$work_dir/install.py" "$comfy_root" $loras
if [ -z "$no_restart" ]; then
  echo "ComfyUIを再起動する..."
  COMFYUI_DIR="$comfy_root" bash "$work_dir/restart-klein9.sh"
fi
