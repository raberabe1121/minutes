# CPU 向けの、Whisper 以外の日本語モデル(調査、2026-11-29)

目的:Whisper は短い発話も 30 秒分として処理するため、CPU では余裕が出ない([spikes.md](spikes.md) の F、H)。ほかの候補があるかを調べた。**どれも、この PC では動かしていない。** 数字は公開されている値で、誤り率は [spikes.md](spikes.md) の値と比べられない(音声が違う)。

## 結論

- 試す価値はある。第三者の測定では、GPU のない 4 コアの小型 PC でも、音声の長さの 3 割前後の時間で処理できている
- 業務で使う前に、**学習データの利用条件の確認が要る**。ReazonSpeech 系のモデルは、データの利用条件とモデルの利用の関係が、読んだページには書かれていない
- この問題は、いまの候補の **kotoba-whisper v2.0 にも当てはまる**(ReazonSpeech で学習している)

## ライセンスと学習データ

| 候補 | モデルのライセンス | 学習データ | データの利用条件 |
|---|---|---|---|
| ReazonSpeech k2-v2(zipformer、約 1.6 億パラメータ) | Apache-2.0 [1] | ReazonSpeech v2.0 [1] | 下の注 |
| Parakeet-ja 0.6B(NVIDIA) | CC-BY-4.0(表示が必要)[3] | ReazonSpeech v2.0 [3] | 下の注 |
| ReazonSpeech NeMo v2(約 6.2 億) | Apache-2.0 [4] | ReazonSpeech v2.0 [4] | 下の注 |
| SenseVoice Small | 独自(FunASR Model License 1.1)[5][6] | 40 万時間以上(SenseVoice 全体の説明で、内訳は未確認)[6] | 未確認 |
| (参考)kotoba-whisper v2.0 | Apache-2.0 [7] | ReazonSpeech の `all` [7] | 下の注 |

**ReazonSpeech の注:** データのライセンスは CDLA-Sharing-1.0 で、利用者は「SOLELY FOR THE PURPOSE OF JAPANESE COPYRIGHT ACT ARTICLE 30-4」(著作権法 30 条の 4 の目的に限る)に同意する必要がある。日本のテレビ音声から作られている [2][7]。**学習したモデルを業務で使えるかは、データのページにも、モデルのページにも書かれていない。** 法律の判断はしていない。

**現在の既定の small:** 取得元の `Systran/faster-whisper-small` の表示は MIT、変換元の `openai/whisper-small` の表示は Apache-2.0(食い違いの説明はない)[14][15]。学習データは「インターネットから集めた 68 万時間の音声」で、データの利用条件の記載はない [15]。

**SenseVoice の注:** ライセンスは利用・改変・共有を認め、出所の表示を求める。商用利用の記載はない。一方で「provided for reference and learning purposes only」とも書かれている [5]。

## 動かし方

| 候補 | オフライン | テレメトリ | Windows | 固定長に伸ばすか |
|---|---|---|---|---|
| k2-v2(sherpa-onnx) | 動く(ローカルのファイルを読む)[8] | 下の注 | cp312 の wheel がある [9] | 未確認(伸ばすという記載はない。入力は約 30 秒まで)[1] |
| Parakeet-ja(sherpa-onnx、int8 625 MB)[10] | 同上 | 同上 | 同上 | 未確認 |
| SenseVoice Small(sherpa-onnx、int8 228 MB)[11] | 同上 | 同上 | 同上 | 未確認(3.2 秒の例でも処理÷音声が約 0.1 なので、伸ばしていない可能性がある)[11] |
| NeMo v2 | 未確認(sherpa-onnx 版は見つけていない) | 未確認 | 未確認 | 未確認 |

**テレメトリ(配布物の中を調べた。実行はしていない):** sherpa-onnx-core 2.0.3 に同梱の ONNX Runtime は 1.28.2。

- Linux 版:1DS(今回漏れた送信機能)の文字列はない
- Windows 版:1DS の文字列はない。ただし Windows 標準の記録の仕組み(ETW)の名前 `Microsoft.ML.ONNXRuntime` がある。OS の診断データとして送られるかは**未確認**
- 採用するなら、`tests/test_network.py` と同じ方法で、実行時の通信を確かめる

**Windows の Smart App Control:** `onnxruntime.dll` に埋め込みの署名はなかった。uv の Python と同じく、ブロックされる可能性がある(推測。未確認)。

## CPU での速さ(公開値。処理時間 ÷ 音声の長さ)

GPU のない Intel N150(4 コア)での第三者の測定 [12]:

| モデル(実行方法) | 速さ | 誤り率:Common Voice / 自分で録音 |
|---|---|---|
| k2-v2 fp32(sherpa-onnx) | 1 スレッド 0.27〜0.28、2 スレッド 0.47〜0.49、4 スレッド 1.34〜1.64 | 4.8% / 5.1% |
| Parakeet-ja Q8_0(**speech.cpp**。sherpa-onnx ではない) | 2 スレッド 0.30〜0.36 | 3.1% / 2.3% |
| NeMo v2 Q8_0(speech.cpp) | 2 スレッド 0.4〜0.48 | 3.8% / 11.3% |

- この CPU では、スレッドを増やすと k2-v2 は遅くなった
- 録音は 2 人、15 件と少ない
- 測定機のほかの条件(温度が 86 °C まで上がった)も、ページに書かれている

公式の例(測定した機械の記載なし):k2-v2 は 1 スレッドで 0.054(int8)/ 0.082 [13](ページが長く、要約でしか確認できていない)、Parakeet-ja int8 は 2 スレッドで 0.106 [10]、SenseVoice int8 は 1 スレッドで約 0.1 [11]。SenseVoice は RK3588(組み込み向け CPU)の A76 で 1 スレッド 0.099 [11]。

## 次に試すなら

1. 学習データの利用条件を、業務で使えるかの観点で確認する(使えないなら、ここで終わり)
2. 自分で読み上げた音声で、k2-v2 と Parakeet-ja の速さ・誤り率・2 秒と 14 秒の処理時間を、この PC の CPU で測る
3. 良ければ、通信の確認をしてから、`Transcriber` の差し替えを検討する

## 出典

1. https://huggingface.co/reazon-research/reazonspeech-k2-v2
2. https://huggingface.co/datasets/reazon-research/reazonspeech
3. https://huggingface.co/nvidia/parakeet-tdt_ctc-0.6b-ja
4. https://huggingface.co/reazon-research/reazonspeech-nemo-v2
5. https://raw.githubusercontent.com/modelscope/FunASR/main/MODEL_LICENSE
6. https://huggingface.co/FunAudioLLM/SenseVoiceSmall
7. https://huggingface.co/kotoba-tech/kotoba-whisper-v2.0
8. https://github.com/k2-fsa/sherpa-onnx
9. https://pypi.org/project/sherpa-onnx/
10. https://k2-fsa.github.io/sherpa/onnx/pretrained_models/offline-ctc/nemo/japanese.html
11. https://k2-fsa.github.io/sherpa/onnx/sense-voice/pretrained.html
12. https://github.com/1404423/asr-ja-bench-n150
13. https://k2-fsa.github.io/sherpa/onnx/pretrained_models/offline-transducer/zipformer-transducer-models.html
14. https://huggingface.co/Systran/faster-whisper-small
15. https://huggingface.co/openai/whisper-small
