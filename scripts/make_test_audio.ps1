# テスト用の音声を Windows の音声合成 (Microsoft Haruka) で作る。16kHz / 16bit / モノラル。
# 使い方: powershell -File scripts\make_test_audio.ps1 -OutDir tests\fixtures
param([Parameter(Mandatory = $true)][string]$OutDir)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech

$format = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000,
    [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen,
    [System.Speech.AudioFormat.AudioChannel]::Mono)

function Write-Speech([string]$Name, [string[]]$Sentences, [double]$GapSeconds) {
    $synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
    $synth.SelectVoice('Microsoft Haruka Desktop')
    $synth.SetOutputToWaveFile((Join-Path $OutDir $Name), $format)
    $prompt = New-Object System.Speech.Synthesis.PromptBuilder([System.Globalization.CultureInfo]'ja-JP')
    for ($i = 0; $i -lt $Sentences.Length; $i++) {
        if ($i -gt 0 -and $GapSeconds -gt 0) { $prompt.AppendBreak([TimeSpan]::FromSeconds($GapSeconds)) }
        $prompt.AppendText($Sentences[$i])
    }
    $synth.Speak($prompt)
    $synth.Dispose()
}

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
Write-Speech 'short.wav' @('今日はいい天気ですね。') 0
Write-Speech 'two_sentences.wav' @('今日はいい天気ですね。', '明日は図書館へ行きます。') 2.0
Write-Speech 'long.wav' @('朝起きてから窓を開けて外の空気を吸いながらゆっくりとお茶を飲みそれから近くの公園まで散歩に出かけて池のまわりを何周も歩きながら鳥の声を聞いたり花の色を眺めたりして過ごしたあとで帰り道にパン屋に寄って焼きたてのパンを買い家に戻ってからは本を読んだり音楽を聞いたり部屋の片付けをしたりしながら夕方までのんびりと時間を使いました') 0
$bench = @(
    '今日はいい天気ですね。', '朝は近くの公園まで散歩に行きました。', '池には鴨が何羽も泳いでいました。',
    '帰り道にパン屋に寄って、焼きたてのパンを買いました。', '昼ごはんのあとは、図書館で本を借りました。',
    '料理の本と、旅行の本を選びました。', '夕方からは雨が降るそうです。', '洗濯物は早めに取り込んでおきます。',
    '夜は温かいスープを作るつもりです。', '週末は友達と映画を見に行きます。', '映画のあとは、駅前の喫茶店で話をします。',
    '来月は温泉へ旅行する予定です。', '電車の時間を調べておかなければいけません。', 'お土産には、地元のお菓子を買いたいと思います。')
Write-Speech 'bench60.wav' $bench 0.8
$terms = @(
    'サーバーの脆弱性は、OpenSSL を更新して直します。', '今期は原価率が下がって、利益率が上がりました。',
    '有給休暇と年末調整の締め切りを確認してください。', '確定拠出年金の説明会があります。', 'VPN の DNS の設定を見直します。')
Write-Speech 'terms.wav' $terms 0.8
