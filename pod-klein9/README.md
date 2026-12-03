# FRAME Klein9: ComfyUI Pod

対象: runpod/comfyui:2.4.1-comfyuiv0.44.0-cuda13.2。既存ComfyUIのPythonでinstall.pyを実行します。モデルとサイズ設定ノードを追加し、Python/PyTorch自体は変更しません。H3やFlashVSRはインストールしません。

## モデル

| 保存先（ComfyUI/models内） | 配布元 |
|---|---|
| diffusion_models/flux-2-klein-9b.safetensors | black-forest-labs/FLUX.2-klein-9B |
| text_encoders/qwen_3_8b_fp8mixed.safetensors | Comfy-Org/flux2-klein-9B: split_files/text_encoders |
| vae/flux2-vae.safetensors | Comfy-Org/flux2-klein-9B: split_files/vae |

9BはHugging Faceで利用条件への同意が必要な場合があります。401/403の場合はモデルページで同意後、PodのTerminalで `read -rsp 'HF token: ' HF_TOKEN; export HF_TOKEN; echo` と入力します。トークンをチャットへ送らないでください。

install.pyは配布元のコミットを解決してダウンロードし、Content-Lengthがあればサイズを確認します。モデル用の空き容量は40GB以上を推奨します。初回は大きなダウンロードになります。

## 操作

1. 導入後ComfyUIを再起動し、ブラウザを再読み込みします。ManagerのRestartを使用できます。このインストーラは共有サービスやComfyUIを自動停止しません。
2. FRAME-Klein9-I2I.jsonを開き、元画像をアップロードします。
3. サイズノード: aspect=autoなら元画像の縦横比、megapixels=1.0がアプリの標準です。16:9/9:16/1:1/4:3/3:4も指定できます。
4. プロンプトに変更内容を入力し、実行します。出力はoutput/FRAME-Klein9...pngです。

画像はLanczosで拡大縮小し、切り取らず黒い余白でサイズを合わせます。MPは1024²、32px刻み、各辺256〜2048、総画素4194304以下というアプリと同じ計算です。極端な比率や高MPでは上限エラーになります。

## LoRA

FRAME-Klein9-I2I-LoRA.jsonは2個のLoraLoaderModelOnlyを直列接続しています。最初は両方バイパス（mode=4）。LoRAをmodels/lorasへ置き、選択してCtrl+Bで有効化します。

アプリのプリセット:
- NO8D/HighResolution の HighResolution9B.safetensors、強度0.85。プロンプトへ `High Resolution` を追加。
- reverentelusarca/detail-enhancer-flux-klein-9b の klein_9b_enhancer_v2.safetensors、強度0.5。プロンプトへ `Enhance this image` を追加。

install.pyに `--loras` を渡すと、この2個もダウンロードします。任意のFLUX.2 Klein 9B対応LoRAへ変更できます。ComfyUIでの各LoRAの実生成・互換性は未検証です。アプリのようなトリガー自動挿入はありません。

## 構成と検証範囲

FLUX.2 Klein 9B（base版ではない蒸留版）、4steps、Euler、Flux2Scheduler、BasicGuider（CFGなし/1.0）、参照画像をVAEEncode→ReferenceLatentへ接続しています。一般的なdenoiseを下げるimg2imgではありません。

アプリはDiffusersでモデルとテキストエンコーダをNF4化しています。このワークフローはComfyUI標準ローダーを使い、モデルを実行時FP8、Qwen3をFP8mixedにしています。24GB GPU向けにComfyUIの自動オフロードを使いますが、最大解像度の実行可否・速度は未検証です。同一シードでもアプリとのピクセル一致は保証しません。

JSONの全配線・ノード型、Python構文、サイズ計算をCPUで確認しています。GPU生成は未検証です。0.44.0にFlux2Scheduler/EmptyFlux2LatentImage/ReferenceLatentがない場合はComfyUIの更新が必要です。
