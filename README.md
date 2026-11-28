# シンプルな LLM サーバーレス GPU 推論サンプル

小さな LLM ([Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)) を GPU で動かして HTTP API にするサンプルです。コードは `app.py` だけです。

[HelloCloud Serverless](https://hello.ai/cloud/) (Modal SDK 互換) 向けですが、[Modal](https://modal.com) でもそのまま動きます。

## 動かし方

```bash
pip install -r requirements.txt

# HelloCloud Serverless の場合 (Modal の場合は代わりに modal setup)
export MODAL_SERVER_URL=<API サーバーの URL>
export MODAL_TOKEN_ID=<API キーの ID>
export MODAL_TOKEN_SECRET=<API キーのシークレット>

modal run app.py --prompt "富士山の高さは?"   # 試す
modal deploy app.py                          # API として公開する
```

デプロイで表示された URL を呼びます。

```bash
curl -X POST "<表示された URL>/generate" \
  -H "Content-Type: application/json" \
  -d '{"prompt": "富士山の高さは?"}'
```

```json
{"text": "富士山の高さは約3,776メートルです。", "tokens": 14, "tokens_per_second": 52.3}
```

`system`、`max_tokens`、`temperature` も指定できます。

## 注意

API に認証はありません。試し終わったら `modal app stop simple-llm` で止めてください。
