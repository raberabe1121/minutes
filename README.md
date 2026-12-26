# minutes

ビデオ会議の音声を「自分」と「相手」に分けて、この PC の中だけでリアルタイムに文字にします。画面に流しながら、会議ごとにファイルに保存します。

- 音声と文字は PC の外に送りません。通信するのは、インストールとモデルの取得(`fetch-model`)のときだけです
- サーバーは `127.0.0.1` だけで待ち受けます。外から接続できるようにする設定はありません
- 同じ PC のほかのプログラムや利用者は接続できます。ほかの人と共有する PC では使わないでください
- 文字起こしの画面を、ブラウザの翻訳機能や拡張機能で読み取らせないでください(本文が外に送られることがあります)。画面には翻訳しない指定を入れています
- 記録の保存先(`save_dir`)には、OneDrive などで同期されるフォルダを指定しないでください
- **会議の音声を、会議後の清書のために `save_dir` に保存します(既定)。** 清書が成功すると消しますが、失敗したときや途中で止めたときは残ります。大きさは 1 時間で最大約 230 MB です。保存しないようにするには、設定に `save_audio = false` と書きます(清書もしなくなります)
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
.venv\Scripts\python -m minutes fetch-model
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
- 同じ話者の発話が数秒以内(`merge_gap_sec`)に続くと、画面と `transcript.md` では 1 つの段落にまとめます。`transcript.jsonl` は発話ごとのままです。間にもう一方の話者の発話があると分かれます
- `transcript.md` をまとめるのは「終了」のときです。会議中のファイルは 1 発話 1 行で追記します
- `transcript.md` では、相づちだけの発話(「えー」「はい」など)を省きます。質問への返事の「はい」も省くので、必要なら `drop_fillers = false` にしてください。画面と `transcript.jsonl` には残ります
- 処理が追いつかないときは画面に警告が出ます。音声は捨てずに順番待ちになります

## 会議後の清書

会議中は速さのために小さいモデルを使います。「終了」を押すと、残りの文字起こしが済んだあと、大きいモデル(`large-v3-turbo`)で自動的に文字にし直します。設定は要りません。そのために会議の音声を保存し、清書が成功すると消します。

- `large-v3-turbo` が要ります。モデル名を指定しない `minutes fetch-model` で、会議中のモデルと一緒に取得します。ネットにつながらない PC では、下の「モデルの持ち込み」の手順で置きます
- 進み具合と結果は画面に出ます。画面を閉じても清書は続きますが、**サーバーは終わるまで動かしておいてください**。途中で止めると清書はできず、音声は残ります。そのときは下の `minutes refine` で実行します
- 清書中に次の会議を始めると、会議中の文字起こしを遅らせないように清書を止め、その会議のあとに初めからやり直します。会議が続くと、清書は最後の会議のあとになります
- 清書のモデルがないと、起動時にエラーになります。清書しないなら `refine_after_meeting = false` にします

### 音声を保存しない、または手動で清書する

| 設定に書く内容 | 音声の保存 | 自動の清書 |
|---|---|---|
| なし(既定) | する(清書が成功すると消す) | する |
| `save_audio = false` | **しない** | しない |
| `refine_after_meeting = false` | しない | しない |
| `save_audio = true` と `refine_after_meeting = false` | する(`refine` を実行するまで残る) | しない |

手動で清書するときや、自動の清書をやり直すときは、会議のフォルダを指定します。

```
minutes refine <会議フォルダ> --config <設定のファイル>
```

Windows の例:

```powershell
.venv\Scripts\python -m minutes refine $env:USERPROFILE\minutes-data\20261201-100000 --config minutes.toml
```

### 清書の結果と音声

- 同じフォルダに `transcript.refined.md` と `transcript.refined.jsonl` を作ります。形は会議中のものと同じです。元の `transcript.md` と `transcript.jsonl` は変えません
- 用語の辞書、文を捨てる規則、相づちの省略、段落のまとめ方は、会議中と同じ設定を使います。捨てた文は `transcript.refined.jsonl` に `"dropped"` 付きで残ります
- **成功すると、保存した音声(`self.wav`、`other.wav`、`audio.jsonl`)を消します。** 残すには `delete_audio_after_refine = false` にします
- 次のときは音声を残し、理由を表示します:清書に失敗した / 会議が「終了」で閉じられていない / 清書の文字が会議中の記録の半分より少ない / ファイルを消せなかった
- GPU がなければ CPU(int8)で動きます。自宅 PC の CPU(8 スレッド)では、話している時間の 2〜4 割の時間がかかりました(ノート PC では未確認)。メモリは約 1.7 GB 使います
- 合成音声では small の会議中の記録より誤りが減りました。ただし**用語の辞書の効き目は small より弱く**、用語は会議中の記録のほうが正しいことがあります。元の `transcript.md` も見比べてください(測った結果は [docs/notes/spikes.md](docs/notes/spikes.md) の J)
- この機能より前の版で保存した音声は、時刻の記録(`audio.jsonl`)がないので清書できません

## ネット接続なしで使う(モデルの持ち込み)

最初の取得のあと、モデルはオフラインで動きます。使う PC で取得できないときは、別の PC から持ち込みます。

1. ネットにつながる PC で取得する(使うモデル名を指定する)

   ```
   minutes fetch-model --model small --out <持ち出し用のフォルダ>
   minutes fetch-model --model large-v3-turbo --out <持ち出し用のフォルダ>    # 会議後の清書に使う
   ```

2. できた `<持ち出し用のフォルダ>/<モデルのフォルダ>/` を、フォルダごと使う PC にコピーする
3. `%USERPROFILE%\minutes-models\<モデルのフォルダ>\`(Linux は `~/minutes-models/<モデルのフォルダ>/`)に置く。別の場所に置くなら、設定の `model_dir` に、モデルのフォルダを並べた親のフォルダを指定する(`model_path` は会議中のモデルだけに効き、清書には使わない)
4. ネットワークを切って起動し、文字が出ることを確認する。清書を使うなら、業務以外の短い音声で `refine` も試す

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
.venv/bin/minutes fetch-model          # GPU があれば large-v3-turbo だけ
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
.venv/bin/minutes fetch-model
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
| `save_audio` | `true` | 音声も保存する。会議後の清書に要る。省くと `refine_after_meeting` と同じ |
| `refine_after_meeting` | `true` | 「終了」のあとに自動で清書する。省くと `save_audio` と同じ |
| `refine_model` | `"large-v3-turbo"` | 会議後の清書に使うモデル |
| `delete_audio_after_refine` | `true` | 清書が成功したら、保存した音声を消す |
| `source_self` | `"browser"` | `browser` / `server` / `off` |
| `source_other` | `"system"` | `system` / `tab` / `off`。システムの音声が使えない環境では `tab` になる |
| `port` | `8765` | ポート番号 |
| `close_silence_sec` | `0.6` | この長さの無音で発話を区切る |
| `padding_sec` | `0.2` | 発話の前後に残す長さ |
| `min_speech_sec` | `0.3` | これより短い音は捨てる |
| `max_utterance_sec` | `15.0` | 長い発話はこの長さで切る |
| `warn_on_sec` / `warn_off_sec` | `30` / `10` | 順番待ちの音声がこの秒数で警告を出す / 消す |
| `terms` | `[]` | 用語の一覧(下の「用語の辞書」) |
| `max_no_speech_prob` | `0.6` | モデルが「声ではない」と判断した度合いがこれを超える文は捨てる |
| `min_avg_logprob` | `-1.2` | モデルの自信(対数確率の平均)がこれを下回る文は捨てる。0 に近いほど多く捨てる |
| `hallucination_silence_threshold` | `0`(使わない) | faster-whisper の同名の指定(秒)。使うと単語の時刻も計算する |
| `drop_phrases` | 「ご視聴ありがとうございました」など | この文だけでできている結果は捨てる。`[]` で無効 |
| `drop_foreign_words` | `4` | `language = "ja"` のとき、日本語を含まず英単語がこの数以上ある文と、「Thank you.」「Bye.」などの短い定型文は捨てる。`0` で無効 |
| `merge_gap_sec` | `3.0` | 同じ話者の発話の間がこの秒数以内なら 1 つの段落にする。`0` で無効 |
| `drop_fillers` | `true` | `transcript.md` で相づちだけの発話を省く |
| `fillers` | 「えー」「はい」など | 相づちとみなす語。指定すると一覧を置き換える |

`drop_phrases` と `fillers` の既定の一覧は [src/minutes/config.py](src/minutes/config.py) にあります。

### 用語の辞書

```toml
terms = ["脆弱性", "OpenSSL", "原価率", "利益率", "有給休暇", "確定拠出年金", "年末調整", "VPN", "DNS"]
```

- faster-whisper の `hotwords` に渡します。長すぎる一覧は後ろが使われません(約 220 トークンまで。上の例の 9 語で 48 トークン)
- はっきりしない音では、**用語の一覧そのものが文字になって出ることがあります**。用語が 3 個以上並ぶだけの結果は捨てますが、2 個以下や、ほかの文字が混じったものは残ります。そのため、本当に用語を 3 つ以上並べて読み上げただけの発話も捨てます

### 捨てた結果

上の指定で捨てた文は、画面と `transcript.md` には出さず、`transcript.jsonl` にだけ `"dropped": "<理由>"` を付けて残します。時刻は、その文を含む発話のものです。`transcript.jsonl` を別の用途で読むときは、`dropped` がある行を除いてください。

| 理由 | 内容 | 関係する設定 |
|---|---|---|
| `no_speech_prob` | モデルが「声ではない」と判断した | `max_no_speech_prob` |
| `avg_logprob` | モデルの自信が低い | `min_avg_logprob` |
| `stock_phrase` | 定型文だけ | `drop_phrases` |
| `english` | 日本語の会議の英文 | `drop_foreign_words` |
| `term_echo` | 用語が並んでいるだけ | `terms` |

本物の発言が混じっていないかは、たとえば PowerShell で次のように確かめます(会議のフォルダで実行)。

```powershell
Select-String -Path transcript.jsonl -Pattern '"dropped"' -Encoding utf8
```

次のものは文字にならないため、`transcript.jsonl` にも残りません:区切り(VAD)が声ではないと判断した音と、faster-whisper の内部で飛ばした区間(`no_speech_prob` が 0.6 を超え、かつ自信が低いもの)。確かめるのに音声も要るときは `delete_audio_after_refine = false` にします。

- 実際にそう言った場合(会議の中の「ご視聴ありがとうございました」や、英語だけの発言)も捨てます
- 作り話の文をすべて防げるわけではありません。測った結果は [docs/notes/spikes.md](docs/notes/spikes.md) の I にあります

## ベンチマーク(使うモデルを決める)

```
minutes bench <音声ファイル> --reference <正解の文.txt> --device cpu --threads 4 --beam 5 --beam 1
```

Windows では `minutes` の代わりに `.venv\Scripts\python -m minutes` を使います。

- `--model` を省くと、`small`、`medium`、`large-v3-turbo`、kotoba-whisper v2.0 の 4 つを測ります。先に `fetch-model` で取得してください
- `--mode refine` で、清書の方式(最大 30 秒ずつまとめる)を測ります。`--mode meeting --mode refine` で両方を比べられます。省くと会議中の方式です
- 会議中の方式で、「処理時間 ÷ 音声の長さ」が 1 を超える組は、話し続けると遅れが積み上がります。2 人が同時に話すことと、Teams の負荷を考えて、余裕を見てください
- `--reference` を指定すると文字の誤り率を出します。文字起こしの本文は表示も保存もしません
- 会議と同じ条件に近づけるには、Teams の通話(業務以外)を動かしながら実行します

## 用語の辞書の効果を確かめる

`scripts/make_test_audio.ps1` で作る `tests/fixtures/terms.wav` を、辞書ありとなしで比べます。`terms.toml` には上の `terms` の行を書きます。

```
minutes bench tests/fixtures/terms.wav --reference tests/fixtures/terms.txt --model small
minutes bench tests/fixtures/terms.wav --reference tests/fixtures/terms.txt --model small --config terms.toml
```

誤り率は漢字とかな、大文字と小文字以外の表記の違いも数えます。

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
| WSL2 + GPU(Ubuntu 26.04) | 自動テストは成功(2026-12-26、280 件、Windows 専用の 1 件はスキップ)。ネットワークを切って起動し、合成音声を文字にして保存できた。通常の状態で合成音声を流して監視した約 100 秒間、サーバーの外向きの接続はなかった。会議後の清書は、合成音声の 30 分の記録で CPU だけで成功(2026-12-26)。Chrome での手動確認は未完了 |
| Windows 11 の Python(自宅 PC) | 未確認(Smart App Control にブロックされ、起動できなかった) |
| Windows 11 の業務用ノート | 未確認 |
| Rocky Linux 9 | 未確認 |
