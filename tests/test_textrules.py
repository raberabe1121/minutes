from types import SimpleNamespace as Segment

import pytest

from minutes import textrules
from minutes.config import Config


def kept(text, config=None, no_speech=0.0, logprob=-0.2):
    segment = Segment(text=text, no_speech_prob=no_speech, avg_logprob=logprob)
    return textrules.drop_reason(segment, config or Config()) is None


@pytest.mark.parametrize("text, no_speech, logprob, reason", [
    ("こんにちは", 0.0, -0.2, None),
    ("こんにちは", 0.7, -0.2, "no_speech_prob"),
    ("こんにちは", 0.0, -1.3, "avg_logprob"),
    ("ご視聴ありがとうございました", 0.0, -0.2, "stock_phrase"),
    ("Thank you.", 0.0, -0.2, "english"),
    ("I will go to the next one.", 0.0, -0.2, "english"),
    ("VPN、DNS、VPN", 0.0, -0.2, "term_echo")])
def test_each_drop_has_its_reason(text, no_speech, logprob, reason):
    segment = Segment(text=text, no_speech_prob=no_speech, avg_logprob=logprob)
    assert textrules.drop_reason(segment, Config(terms=["VPN", "DNS"])) == reason


def test_cutoffs_come_from_the_config():
    assert kept("こんにちは", no_speech=0.6, logprob=-1.2)
    assert not kept("こんにちは", no_speech=0.7)
    assert not kept("こんにちは", logprob=-1.3)
    loose = Config(max_no_speech_prob=0.9, min_avg_logprob=-2.0)
    assert kept("こんにちは", loose, no_speech=0.7, logprob=-1.5)


@pytest.mark.parametrize("text", [
    "ご視聴ありがとうございました", " ご視聴ありがとうございました。 ", "チャンネル登録をお願いします！",
    "ご視聴ありがとうございました。チャンネル登録をお願いします。",
    "字幕をご視聴頂きましてありがとうございました。", "チャンネル登録、ご視聴ください。"])
def test_stock_phrases_are_dropped(text):
    assert not kept(text)


def test_a_sentence_that_only_contains_a_stock_phrase_stays():
    assert kept("動画の最後に「ご視聴ありがとうございました」と入れます")
    assert kept("ご視聴ありがとうございました。次の議題に移ります。")
    assert kept("ご視聴ありがとうございました", Config(drop_phrases=[]))


@pytest.mark.parametrize("text", ["Thank you for watching.", "I'm going to go to the next one."])
def test_english_sentences_are_dropped_from_a_japanese_meeting(text):
    assert not kept(text)
    assert kept(text, Config(language="en"))
    assert kept(text, Config(drop_foreign_words=0))


@pytest.mark.parametrize("text", ["Thank you.", "Thanks for watching!", "you", "Bye."])
def test_short_english_stock_lines_are_dropped_from_a_japanese_meeting(text):
    assert not kept(text)
    assert kept(text, Config(language="en"))
    assert kept(text, Config(drop_foreign_words=0))


@pytest.mark.parametrize("text", ["OpenSSL", "VPN、DNS", "OK, thank you.", "OpenSSL の脆弱性です",
                                  "3.0.15", "Windows Server Update Services の件です"])
def test_short_english_and_mixed_text_stay(text):
    assert kept(text)


def test_a_bare_list_of_glossary_terms_is_an_echo_of_the_prompt():
    config = Config(terms=["有給休暇", "年末調整", "VPN", "DNS"])
    assert not kept("有給休暇, 年末調整, VPN, DNS", config)
    assert not kept("VPN、DNS、VPN。", config)
    assert kept("VPN、DNS", config)                       # two terms can well be an answer
    assert kept("有給休暇と年末調整とVPNの話です", config)
    assert kept("有給休暇, 年末調整, VPN, DNS")            # no glossary, no echo


@pytest.mark.parametrize("text", ["えー", "はい。", "はい、はい。", "えーーと…", "うん うん", "あ", "。"])
def test_fillers(text):
    assert textrules.is_filler(text, Config().fillers)


@pytest.mark.parametrize("text", ["いいえ", "了解", "OK", "反対", "はい、反対です", "ううん", "ありがとうございます"])
def test_short_answers_that_matter_are_not_fillers(text):
    assert not textrules.is_filler(text, Config().fillers)


def row(channel, start, end, text):
    return (start, end, channel, text)


def test_same_speaker_within_the_gap_becomes_one_paragraph():
    rows = [row("self", 10, 12, "あと"), row("self", 0, 2, "まず。"), row("self", 4, 6, "次に")]
    assert textrules.paragraphs(rows, 3.0) == [(0, "self", "まず。次に"), (10, "self", "あと")]
    assert textrules.paragraphs(rows, 4.0) == [(0, "self", "まず。次に あと")]


def test_the_other_speaker_in_between_splits_the_paragraph():
    rows = [row("other", 0, 9, "長い話"), row("self", 2, 3, "質問"), row("other", 9, 10, "続き")]
    assert [text for _, _, text in textrules.paragraphs(rows, 3.0)] == ["長い話", "質問", "続き"]


def test_gap_zero_turns_merging_off():
    rows = [row("self", 0, 15, "前半"), row("self", 15, 16, "後半")]
    assert len(textrules.paragraphs(rows, 0)) == 2
