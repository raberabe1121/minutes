# Task 0 先行確認の結果(2026-11-27)

## A. GPU(RTX 5060 Ti、システムに cuBLAS / cuDNN なし):成功

pip の `requirements-gpu.txt` だけで `large-v3-turbo` / `float16` が読み込め、推論できた。

| ライブラリの指定 | 結果 |
|---|---|
| 指定なし | 失敗(`Library libcublas.so.12 is not found or cannot be loaded`) |
| 起動前に `LD_LIBRARY_PATH` | 成功 |
| ctranslate2 の import 前に `ctypes.CDLL(..., RTLD_GLOBAL)` で読み込む | 成功。`serve` ではこちらを使う |

時間(事前読み込みの場合):モデル読み込み 2.0 秒。3 秒の入力は初回 0.71 秒、2 回目以降 0.36〜0.38 秒。15 秒の入力は 0.35〜0.37 秒。

- 入力は numpy で作った信号で、**音声ではない**。実際の発話での時間と認識結果は未確認
- 発話を閉じる無音は 0.6 秒のまま(無音 0.6 + 推論 約 0.4 = 約 1.0 秒で、2 秒以内)。実音声で測り直す

## B. Windows → WSL(NAT)の 127.0.0.1:成功

WSL 側は `127.0.0.1:8765` だけで待ち受け、Windows の PowerShell から接続した。

| 接続先 | HTTP | WebSocket |
|---|---|---|
| `127.0.0.1` | OK | OK |
| `localhost` | OK | OK |
| `[::1]` | 不可 | 不可 |

- mirrored モードは不要。案内する URL は `http://127.0.0.1:8765`
- **Chrome では未確認**(Task 6 の手動確認で見る)

## テスト用の音声:未作成

- `scripts/make_test_audio.ps1`(Haruka)は、Windows の実行ポリシーで止まり、一度も実行できていない
- 代わりの音声合成パッケージを調べる操作は、Claude Code の権限判定で拒否された
