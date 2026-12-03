#!/usr/bin/env bash
# ComfyUI を再起動する (Podを再起動した後もこれ1行)。
#   bash /opt/klein9/restart-klein9.sh
#   KLEIN9_PORT=18188 COMFYUI_DIR=/workspace/runpod-slim/ComfyUI bash /opt/klein9/restart-klein9.sh
# 動かし方: テンプレートの認証プロキシ(8188)の裏側 18188 で動かす。
# プロキシや /start.sh は殺さない (殺しても5秒で復活してポート争いに負けるため)。
# 18188はテンプレートの再起動対象外なので、ここで起動したComfyUIは安定する。
set -euo pipefail
KLEIN9_DIR="${KLEIN9_DIR:-/opt/klein9}"
KLEIN9_PORT="${KLEIN9_PORT:-18188}"
COMFYUI_DIR="${COMFYUI_DIR:-}"
if [ -z "$COMFYUI_DIR" ]; then
  for c in /workspace/runpod-slim/ComfyUI /workspace/ComfyUI /opt/ComfyUI "$KLEIN9_DIR/ComfyUI" /root/ComfyUI /ComfyUI; do
    if [ -f "$c/main.py" ]; then COMFYUI_DIR="$c"; break; fi
  done
  if [ -z "$COMFYUI_DIR" ]; then
    found=$(find /workspace /opt -maxdepth 3 -name main.py -path "*ComfyUI*" 2>/dev/null | head -1 || true)
    [ -n "$found" ] && COMFYUI_DIR="$(dirname "$found")"
  fi
fi
if [ -z "$COMFYUI_DIR" ] || [ ! -f "$COMFYUI_DIR/main.py" ]; then
  echo "ComfyUIが見つからない。COMFYUI_DIR を指定して再実行してください (例: COMFYUI_DIR=/workspace/ComfyUI bash $0)" >&2
  exit 1
fi
mkdir -p "$KLEIN9_DIR"
# 動いているComfyUIを止める (pidファイル優先。無ければこのComfyUIのmain.pyを持つプロセス)。
if [ -f "$KLEIN9_DIR/comfyui.pid" ]; then kill "$(cat "$KLEIN9_DIR/comfyui.pid")" 2>/dev/null || true; fi
# ブラケット表記: パターンがこのスクリプト自身のコマンドラインに一致しないようにする。
# "ComfyUI/main.py" では駄目: テンプレートは cd して "python main.py ..." と相対起動するため。
OLD_PID=$(pgrep -f "main.py.*port 1818[8]" | head -1 || true)
if [ -z "$OLD_PID" ]; then OLD_PID=$(pgrep -f "$COMFYUI_DIR/main.py" | head -1 || true); fi
if [ -n "$OLD_PID" ]; then kill "$OLD_PID" 2>/dev/null || true; fi
sleep 2
# ポートが空くのを待つ (最大30秒)。
for _ in $(seq 1 30); do
  if python3 -c "import socket,sys; s=socket.socket(); s.settimeout(1); sys.exit(0 if s.connect_ex(('127.0.0.1', $KLEIN9_PORT)) else 1)" 2>/dev/null; then break; fi
  sleep 1
done
# 起動 (venvがあればそれを使う)。ログは $KLEIN9_DIR/comfyui.log、pidは comfyui.pid。
PY="python3"
[ -x "$COMFYUI_DIR/venv/bin/python" ] && PY="$COMFYUI_DIR/venv/bin/python"
[ -x "$KLEIN9_DIR/venv/bin/python" ] && PY="$KLEIN9_DIR/venv/bin/python"
cd "$COMFYUI_DIR"
nohup "$PY" main.py --listen 0.0.0.0 --port "$KLEIN9_PORT" --disable-auto-launch --enable-cors-header > "$KLEIN9_DIR/comfyui.log" 2>&1 &
echo $! > "$KLEIN9_DIR/comfyui.pid"
echo "ComfyUIを起動した (pid $(cat "$KLEIN9_DIR/comfyui.pid"), port $KLEIN9_PORT, log $KLEIN9_DIR/comfyui.log)"
# /object_info が返るまで待つ (最大180秒)。
for _ in $(seq 1 180); do
  if python3 -c "import urllib.request,sys; urllib.request.urlopen('http://127.0.0.1:$KLEIN9_PORT/object_info', timeout=3); sys.exit(0)" 2>/dev/null; then
    echo "READY: ComfyUI on port $KLEIN9_PORT (Podの8188プロキシURLから開くこと)"
    exit 0
  fi
  sleep 1
done
echo "ComfyUIが180秒以内に READY にならない。ログを確認: $KLEIN9_DIR/comfyui.log" >&2
exit 1
