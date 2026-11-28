# いちばんシンプルな LLM サーバーレス GPU 推論サンプル

小さな LLM ([Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)) を GPU で動かし、
HTTP API として公開するサンプルです。コードは `app.py` 1 ファイルだけで、Secret などの事前準備なしに動きます。

[HelloCloud Serverless](https://hello.ai/cloud/) (Modal SDK 互換) 向けに書いていますが、[Modal](https://modal.com) でもそのまま動きます。

## 動かし方

### 1. SDK を入れる (Python 3.10 以上)

```bash
pip install -r requirements.txt   # modal==1.6.1
```

**HelloCloud Serverless の場合**: 発行した API キーと API サーバーの URL を環境変数に設定します。

```bash
export MODAL_SERVER_URL=<HelloCloud Serverless の API サーバーの URL>
export MODAL_TOKEN_ID=<API キーの ID>
export MODAL_TOKEN_SECRET=<API キーのシークレット>
```

**Modal の場合**: `modal setup` でログインします (`MODAL_SERVER_URL` は設定しません)。

### 2. 試す (一時起動)

```bash
modal run app.py
modal run app.py --prompt "富士山の高さは?"
```

初回だけイメージをビルドします (PyTorch の取得と、モデルの重み約 3GB の同梱)。
回答、生成速度、HTTP エンドポイントの URL を表示して終了します。

### 3. API として公開する (常設デプロイ)

```bash
modal deploy app.py
```

表示された URL に `POST /generate` します。

```bash
export LLM_API_URL=<表示された URL>
curl -sS -X POST "$LLM_API_URL/generate" \
  -H "Content-Type: application/json" \
  -d '{"prompt": "サーバーレス GPU とは何か、3 行で説明してください。"}'
```

5 分アイドルが続くと 0 台まで縮退するので、その間は GPU 課金が発生しません。
0 台からの最初のリクエストは、コンテナの起動とモデルの読み込みを待つぶん遅くなります。
止めるときは `modal app stop simple-llm` です。

## API

### `POST /generate` (JSON)

| フィールド | 型 | 既定値 | 説明 |
| --- | --- | --- | --- |
| `prompt` | string | 必須 | ユーザーの入力 |
| `system` | string | なし | システムプロンプト |
| `max_tokens` | int | 256 | 生成するトークン数の上限 (最大 1024) |
| `temperature` | float | 0.7 | 0 にすると毎回同じ出力 (サンプリングなし) |

レスポンス:

```json
{"text": "富士山の高さは約3,776メートルです。", "tokens": 14, "tokens_per_second": 52.3}
```

`tokens_per_second` の値は例です。`GET /health` は `{"status": "ok", "model": "..."}` を返します。

## 注意

シンプルさを優先して **API に認証を付けていません**。URL を知っていれば誰でも呼べるので、試し終わったら
`modal app stop simple-llm` で止めてください。同時に動く GPU は 1 台まで (`max_containers=1`) にしています。
Bearer トークンで保護する書き方は
[GroundingDINO + DINOv2 のサンプル](https://github.com/hellocloud-public/demo-serverless-GroundingDINO_and_DINOv2) を参照してください。

## カスタマイズ

| 変えたいもの | 変更箇所 |
| --- | --- |
| モデル | `MODEL_ID`。Hugging Face のチャットモデルなら同じコードで動きます (例: `Qwen/Qwen2.5-7B-Instruct`) |
| GPU | `GPU_TYPE=L4 modal deploy app.py` のように環境変数で指定 (既定は `RTX-PRO-6000`) |
| スケーリング | `scaledown_window` (アイドル停止までの秒数)、`max_containers` |

RTX PRO 6000 は Blackwell 世代のため、CUDA 12.8 以降向けの PyTorch が必要です。
PyTorch のバージョンを変える場合も index URL は `cu128` 以降のままにしてください。

## ライセンス

`Qwen/Qwen2.5-1.5B-Instruct` は Apache-2.0 です。モデルを変える場合は、そのモデルのライセンスを確認してください。
