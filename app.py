"""
いちばんシンプルな LLM 推論 API のサンプル (このファイル 1 つで動きます)。

HelloCloud Serverless (Modal SDK 互換) 向けに書いていますが、Modal でもそのまま動きます。

  モデル        Qwen/Qwen2.5-1.5B-Instruct (約 3GB、Apache-2.0。重みはイメージに同梱)
  GPU          NVIDIA RTX PRO 6000 x1 (環境変数 GPU_TYPE で変更可)
  API          POST /generate (JSON)
  スケーリング   5 分アイドルで 0 台

使い方:
  modal run app.py                           # 一時起動して 1 問だけ聞く
  modal run app.py --prompt "富士山の高さは?"
  modal deploy app.py                        # 常設デプロイ。表示された URL に POST /generate
"""

import os
import time

import modal

APP_NAME = "simple-llm"
MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
GPU = os.environ.get("GPU_TYPE", "RTX-PRO-6000")
MAX_TOKENS_LIMIT = 1024  # 1 リクエストで生成できるトークン数の上限


# ---------------------------------------------------------------------------
# 推論ロジック (Modal に依存しない部分)
# ---------------------------------------------------------------------------
def load_llm(device: str) -> dict:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    return {
        "tokenizer": AutoTokenizer.from_pretrained(MODEL_ID),
        "model": AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=dtype).to(device).eval(),
    }


def generate(llm: dict, prompt: str, system: str = "", max_tokens: int = 256, temperature: float = 0.7) -> dict:
    import torch

    tokenizer, model = llm["tokenizer"], llm["model"]
    messages = [{"role": "system", "content": system}] if system else []
    messages.append({"role": "user", "content": prompt})
    inputs = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
    ).to(model.device)

    sampling = {"do_sample": True, "temperature": temperature} if temperature > 0 else {"do_sample": False}
    started = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=max(1, min(max_tokens, MAX_TOKENS_LIMIT)), **sampling)
    elapsed = time.perf_counter() - started

    new_tokens = output[0, inputs["input_ids"].shape[1] :]
    return {
        "text": tokenizer.decode(new_tokens, skip_special_tokens=True),
        "tokens": len(new_tokens),
        "tokens_per_second": round(len(new_tokens) / elapsed, 1),
    }


# ---------------------------------------------------------------------------
# コンテナイメージ (ビルド時に重みを同梱し、コールドスタート時のダウンロードをなくす)
# ---------------------------------------------------------------------------
def download_model() -> None:
    from huggingface_hub import snapshot_download

    snapshot_download(MODEL_ID)


image = (
    modal.Image.debian_slim(python_version="3.11")
    .env({"HF_HOME": "/models/hf"})
    # RTX PRO 6000 (Blackwell) は CUDA 12.8 以降向けの PyTorch が必要
    .pip_install("torch==2.8.0", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install("transformers==4.51.3", "huggingface_hub>=0.30,<1.0", "fastapi[standard]>=0.115,<1.0")
    .run_function(download_model)
    .env({"HF_HUB_OFFLINE": "1"})  # 実行時は Hub に問い合わせず同梱した重みだけを使う
)

app = modal.App(APP_NAME)

with image.imports():
    from fastapi import Body, FastAPI


# ---------------------------------------------------------------------------
# GPU 推論 API
# ---------------------------------------------------------------------------
@app.cls(
    image=image,
    gpu=GPU,
    scaledown_window=5 * 60,  # 5 分アイドルで停止 (scale-to-zero)
    max_containers=1,  # デモ用。同時に動く GPU は 1 台まで
    timeout=120,
)
class LLM:
    @modal.enter()
    def load(self) -> None:
        """コンテナ起動時に一度だけモデルを読み込む。"""
        self.llm = load_llm("cuda")

    @modal.method()
    def generate(self, prompt: str, system: str = "", max_tokens: int = 256, temperature: float = 0.7) -> dict:
        """Modal SDK から直接呼ぶ用 (HTTP を介さない)。"""
        return generate(self.llm, prompt, system, max_tokens, temperature)

    @modal.asgi_app()
    def serve(self):
        """HTTPS エンドポイント。認証はありません (README の「注意」を参照)。"""
        web = FastAPI(title="Simple LLM API")

        @web.get("/health")
        def health() -> dict:
            return {"status": "ok", "model": MODEL_ID}

        @web.post("/generate")
        def post_generate(
            prompt: str = Body(...),
            system: str = Body(""),
            max_tokens: int = Body(256),
            temperature: float = Body(0.7),
        ) -> dict:
            return generate(self.llm, prompt, system, max_tokens, temperature)

        return web


# ---------------------------------------------------------------------------
# 疎通確認 (`modal run app.py`)
# ---------------------------------------------------------------------------
@app.local_entrypoint()
def main(prompt: str = "サーバーレス GPU とは何か、3 行で説明してください。") -> None:
    llm = LLM()
    started = time.perf_counter()
    result = llm.generate.remote(prompt)
    elapsed = time.perf_counter() - started

    print(f"\n{result['text']}\n")
    print(f"{result['tokens']} tokens, {result['tokens_per_second']} tokens/s, 往復 {elapsed:.1f}s (コールドスタート込み)")
    print(f"HTTP endpoint (POST /generate): {llm.serve.get_web_url()}")
