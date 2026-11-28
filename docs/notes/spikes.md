# Task 0 先行確認の結果(2026-11-27)

## A. GPU(RTX 5060 Ti、システムに cuBLAS / cuDNN なし):成功

pip の `requirements-gpu.txt` だけで `large-v3-turbo` / `float16` が読み込め、推論できた。

| ライブラリの指定 | 結果 |
|---|---|
| 指定なし | 失敗(`Library libcublas.so.12 is not found or cannot be loaded`) |
| 起動前に `LD_LIBRARY_PATH` | 成功 |
| ctranslate2 の import 前に `ctypes.CDLL(..., RTLD_GLOBAL)` で読み込む | 成功。`serve` ではこちらを使う |

時間(事前読み込みの場合):モデル読み込み 2.0 秒。3 秒の入力は初回 0.71 秒、2 回目以降 0.36〜0.38 秒。15 秒の入力は 0.35〜0.37 秒。

- 上の時間は numpy で作った信号(音声ではない)でのもの。合成音声での測り直しは下の C

## B. Windows → WSL(NAT)の 127.0.0.1:成功

WSL 側は `127.0.0.1:8765` だけで待ち受け、Windows の PowerShell から接続した。

| 接続先 | HTTP | WebSocket |
|---|---|---|
| `127.0.0.1` | OK | OK |
| `localhost` | OK | OK |
| `[::1]` | 不可 | 不可 |

- mirrored モードは不要。案内する URL は `http://127.0.0.1:8765`
- **Chrome では未確認**(Task 6 の手動確認で見る)

## テスト用の音声:作成済み

- `scripts/make_test_audio.ps1`(Microsoft Haruka)をユーザーが実行して `tests/fixtures/` に 4 つ作った
- この PC はスクリプトの実行が無効なので、`powershell.exe -ExecutionPolicy Bypass -File ...` のような指定が要る
- 実行ポリシーの回避はユーザー自身が実行する。エージェントは回避しない
- 合成音声の利用条件は確認していないため、`*.wav` はコミットしない

## C. 合成音声での遅れ(実際のサーバーに実時間の速さで送信)

話し終わり(発話の終端から前後の余白を引いた推定値)から、文字が届くまで。ブラウザの取り込みの遅れは含まない。
「2 チャンネル」は同じ 60 秒の音声を両方に同時に流した、重いほうの条件。

| 構成(自宅 PC) | 1 チャンネル | 2 チャンネル同時 | 15 秒で切った長い発話 | 推論 1 回 |
|---|---|---|---|---|
| GPU:large-v3-turbo / float16 | 1.1〜1.4 秒 | 1.1〜1.9 秒 | 1.6〜1.8 秒 | 0.4〜0.7 秒(長い発話は〜1.6 秒) |
| CPU:small / int8 / 8 スレッド | 2.0〜2.2 秒 | 2.1〜4.0 秒 | 3.0〜3.6 秒 | 1.4〜1.8 秒(長い発話は〜3.3 秒) |

- GPU は目標(2 秒以内)を満たすので、発話を閉じる無音は 0.6 秒のままにする
- CPU でも行列は積み上がらず、遅れの警告は出なかった。ただし推論は 1 回約 1.5 秒かかるので、遅いノート PC や Teams と同時の場合は未確認
- 認識:GPU はほぼ正確(「外」が「害」になる程度の誤り)。CPU の small は誤りが増える(「お茶」→「到着」、「洗濯物」→「選択もの」)
- 2 文の音声は 2 件に分かれ、末尾の無音に存在しない文は出なかった

## D. Windows で直接動かす:Smart App Control に止められた(2026-11-28、自宅 PC)

- 手順:`uv python install 3.12` → `uv venv` → `uv pip install -r requirements.txt -r requirements-dev.txt`
- `.venv\Scripts\python.exe` が「アプリケーション制御ポリシーによってこのファイルがブロックされました」(os error 4551)で起動できない。CodeIntegrity のイベント 3077 / 3033
- Smart App Control は On。この `python.exe` と、uv が入れた本体の `python.exe` は署名なし。`uv.exe` は署名あり
- 回避は試していない。依存のインストール、テスト、CPU の動作確認は**未実施**
- 業務用ノートでも同じことが起きうる。ノートの Smart App Control とアプリの制御の状態は未確認

## E. CPU のベンチマーク(2026-11-28、自宅 PC の WSL、16 論理コア)

`minutes bench tests/fixtures/bench60.wav --reference tests/fixtures/bench60.txt --device cpu --threads 8 --threads 4`
(合成音声 60 秒、発話 14 件、すべて int8。会議中と同じように発話ごとに文字にする)

| モデル | 処理÷音声(8 / 4 スレッド) | メモリの最大 | 文字の誤り率 |
|---|---|---|---|
| small | 0.28 / 0.32 | 642 MB | 6.4% |
| medium | 0.77 / 0.88 | 1613 MB | 4.7% |
| large-v3-turbo | 1.12 / 1.32 | 1682 MB | 2.6% |
| kotoba-whisper v2.0 | 1.11 / 1.32 | 1575 MB | 4.3% |

- 1 を超えるモデルは、話し続けると遅れが積み上がる
- 誤り率は合成音声 1 種類でのもの。漢字とかなの表記の違いも誤りに数える。人の声での順位は未確認
- ノート PC と、Teams を動かしながらの値は未確認。既定のモデルは変えていない
