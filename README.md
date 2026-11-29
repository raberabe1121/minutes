# minutes

ビデオ会議の音声を「自分」と「相手」に分けて、この PC の中だけでリアルタイムに文字にします。画面に流しながら、会議ごとにファイルに保存します。

- 音声と文字は PC の外に送りません。通信するのは、インストールとモデルの取得(`fetch-model`)のときだけです
- サーバーは `127.0.0.1` だけで待ち受けます。外から接続できるようにする設定はありません
- 同じ PC のほかのプログラムや利用者は接続できます。ほかの人と共有する PC では使わないでください
- 文字起こしの画面を、ブラウザの翻訳機能や拡張機能で読み取らせないでください(本文が外に送られることがあります)。画面には翻訳しない指定を入れています
- 記録の保存先(`save_dir`)には、OneDrive などで同期されるフォルダを指定しないでください
- 音声そのものは、既定では保存しません
- 依存ライブラリのテレメトリは止めています。特に ONNX Runtime は、何もしないと起動時に端末とプロセスの情報を Microsoft に送るため、`minutes` が読み込み前に `ORT_DISABLE_TELEMETRY=1` を設定します。**送信が止まることを確認したのは WSL だけで、Windows では未確認です**(下の「Windows で通信を確かめる」)

仕様は [docs/spec-minutes.md](docs/spec-minutes.md) にあります。

## Windows 11(本番)

> **先に確認してください。** Windows の **Smart App Control** がオンの PC では、uv で入れた Python が「アプリケーション制御ポリシーによってこのファイルがブロックされました」で起動できないことがあります(自宅 PC で確認)。「Windows セキュリティ → アプリとブラウザー コントロール」で状態を確認できます。会社の PC では、アプリの実行が別の仕組みで制限されている場合もあります。この状態の PC では、今のところ動かす手順がありません。

Windows では、この手順の全体をまだ最後まで確認できていません(下の「確認の状況」)。

### インストール

管理者権限は要りません。コマンドは PowerShell で、リポジトリのフォルダの中で実行します。

```powershell
winget install --id=astral-sh.uv -e    # uv が入っていなければ。入れたら PowerShell を開き直す
uv python install 3.12
uv venv --python 3.12
uv pip install -r requirements.txt
uv pip install --no-deps -e .
```

仮想環境の有効化(`Activate.ps1`)は要りません。以下のように `.venv\Scripts\python` を直接使います。

### モデルの取得と起動

```powershell
.venv\Scripts\python -m minutes fetch-model --model small
.venv\Scripts\python -m minutes serve
```

Chrome で <http://127.0.0.1:8765> を開きます。モデルは `%USERPROFILE%\minutes-models\`、記録は `%USERPROFILE%\minutes-data\` に置きます。

### Windows で通信を確かめる(未実施)

Python が動くようになったら、業務の音声を流す前に確かめます。

1. 起動して、業務以外の音声で文字起こしをする。その間、別の PowerShell で `netstat -ano | findstr <サーバーのプロセス番号>` を何度か実行し、`127.0.0.1` 以外の接続先がないことを確認する
2. 終了後、`%USERPROFILE%` と `%LOCALAPPDATA%` の下に、`onnxruntime.db` を含む `.onnxruntime` フォルダが新しくできていないかを確認する

## 使い方

1. 取り込み方を選ぶ。既定は「相手 = システムの音声、自分 = ブラウザのマイク」
2. 「マイクを使う」を押して、マイクを許可する
3. 「開始」を押す。「一時停止」「終了」もある。「終了」で保存を閉じる

- **ヘッドホンを使ってください。** スピーカーの音をマイクが拾うと、相手の声が「自分」にも出ます。ブラウザのマイクはエコーを減らしますが、サーバー側のマイクは減らしません
- 「システムの音声」には、通知音や別のアプリの音も入ります
- 「ブラウザのタブ」はブラウザの会議向けです。タブを選ぶときに「タブの音声も共有する」を入れてください。Teams のデスクトップアプリの音は取れません
- 記録は会議ごとのフォルダ(開始時刻の名前)の `transcript.md` と `transcript.jsonl` です
- 処理が追いつかないときは画面に警告が出ます。音声は捨てずに順番待ちになります

## ネット接続なしで使う(モデルの持ち込み)

最初の取得のあと、モデルはオフラインで動きます。使う PC で取得できないときは、別の PC から持ち込みます。

1. ネットにつながる PC で取得する(使うモデル名を指定する)

   ```
   minutes fetch-model --model small --out <持ち出し用のフォルダ>
   ```

2. できた `<持ち出し用のフォルダ>/<モデルのフォルダ>/` を、フォルダごと使う PC にコピーする
3. `%USERPROFILE%\minutes-models\<モデルのフォルダ>\`(Linux は `~/minutes-models/<モデルのフォルダ>/`)に置く。別の場所に置くなら、設定の `model_path` にそのフォルダを指定する
4. ネットワークを切って起動し、文字が出ることを確認する

| `--model` に指定する名前 | モデルのフォルダ | 大きさの目安 |
|---|---|---|
| `small` | `small` | 0.5 GB |
| `medium` | `medium` | 1.5 GB |
| `large-v3-turbo` | `large-v3-turbo` | 1.6 GB |
| `kotoba-tech/kotoba-whisper-v2.0-faster` | `kotoba-tech--kotoba-whisper-v2.0-faster`(`/` は `--`) | 1.5 GB |

持ち込めるのはモデルだけです。Python とライブラリのインストールには、その PC のネット接続が要ります。

## WSL2(GPU)

[uv](https://docs.astral.sh/uv/) を入れてから、リポジトリのフォルダで実行します。

```bash
uv venv --python 3.12
uv pip install -r requirements.txt -r requirements-gpu.txt
uv pip install --no-deps -e .
.venv/bin/minutes fetch-model          # GPU があれば large-v3-turbo
.venv/bin/minutes serve
```

Windows の Chrome で <http://127.0.0.1:8765> を開きます。GPU がない場合は `requirements-gpu.txt` を省きます。

**WSL からは Windows の音を取れないので、「システムの音声」は使えません。** 相手の声は「ブラウザのタブ」で取ります。

## Rocky Linux 9(未確認)

実機ではまだ一度も動かしていません。

```bash
sudo dnf install python3.12 pulseaudio-utils    # pulseaudio-utils は「システムの音声」に使う
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install --no-deps -e .
.venv/bin/minutes fetch-model --model small
.venv/bin/minutes serve
```

「システムの音声」は PipeWire / PulseAudio のモニターを `parec` で取ります。

## 設定

TOML のファイルを `--config` で指定します。指定しない項目は既定のままです。知らない項目があるとエラーになります。

```toml
model = "small"
cpu_threads = 4
source_self = "server"
```

| 項目 | 既定 | 内容 |
|---|---|---|
| `language` | `"ja"` | 言語 |
| `device` | `"auto"` | `auto` / `cpu` / `cuda` |
| `model` | 自動 | GPU は `large-v3-turbo`、CPU は `small` |
| `compute_type` | 自動 | GPU は `float16`、CPU は `int8` |
| `cpu_threads` | 論理コア数の半分 | 文字起こしに使うスレッド数 |
| `beam_size` | `5` | 探索の幅。小さいと速く、精度が下がることがある |
| `chunk_length` | モデルの値 | 一度に扱う音声の長さ(1〜30 秒) |
| `model_dir` | `~/minutes-models` | モデルを置くフォルダ |
| `model_path` | なし | 使うモデルのフォルダを直接指定する |
| `save_dir` | `~/minutes-data` | 記録の保存先 |
| `save_audio` | `false` | 音声も保存する |
| `source_self` | `"browser"` | `browser` / `server` / `off` |
| `source_other` | `"system"` | `system` / `tab` / `off`。システムの音声が使えない環境では `tab` になる |
| `port` | `8765` | ポート番号 |
| `close_silence_sec` | `0.6` | この長さの無音で発話を区切る |
| `padding_sec` | `0.2` | 発話の前後に残す長さ |
| `min_speech_sec` | `0.3` | これより短い音は捨てる |
| `max_utterance_sec` | `15.0` | 長い発話はこの長さで切る |
| `warn_on_sec` / `warn_off_sec` | `30` / `10` | 順番待ちの音声がこの秒数で警告を出す / 消す |

## ベンチマーク(使うモデルを決める)

```
minutes bench <音声ファイル> --reference <正解の文.txt> --device cpu --threads 4 --beam 5 --beam 1
```

Windows では `minutes` の代わりに `.venv\Scripts\python -m minutes` を使います。

- `--model` を省くと、`small`、`medium`、`large-v3-turbo`、kotoba-whisper v2.0 の 4 つを測ります。先に `fetch-model` で取得してください
- 「処理時間 ÷ 音声の長さ」が 1 を超える組は、話し続けると遅れが積み上がります。2 人が同時に話すことと、Teams の負荷を考えて、余裕を見てください
- `--reference` を指定すると文字の誤り率を出します。文字起こしの本文は表示も保存もしません
- 会議と同じ条件に近づけるには、Teams の通話(業務以外)を動かしながら実行します

## テスト

```bash
uv pip install -r requirements-dev.txt
.venv/bin/pytest                 # Windows: .venv\Scripts\python -m pytest
.venv/bin/pytest -m "not model"  # モデルを読み込むテストを除く
```

音声を取り込むテストは偽物の装置を使うので、PC の音は録音しません。

**テストの音声の決まり:** 自分で読み上げたものか、音声合成で作ったものだけを使います。手で確かめるときは、YouTube や個人の通話も使えますが、コミットしません。**業務の音声は使いません。**

合成音声は `scripts/make_test_audio.ps1`(Windows の音声合成)で `tests/fixtures/` に作ります。`*.wav` はコミットしないので、ない場合は該当するテストを飛ばします。PC の実行ポリシーによっては、そのままでは実行できません。

## 確認の状況

| 環境 | 状況 |
|---|---|
| WSL2 + GPU(Ubuntu 26.04) | 自動テストは成功(146 件、Windows 専用の 1 件はスキップ)。ネットワークを切って起動し、合成音声を文字にして保存できた。通常の状態で合成音声を流して監視した約 100 秒間、サーバーの外向きの接続はなかった。Chrome での手動確認は未完了 |
| Windows 11 の Python(自宅 PC) | 未確認(Smart App Control にブロックされ、起動できなかった) |
| Windows 11 の業務用ノート | 未確認 |
| Rocky Linux 9 | 未確認 |
