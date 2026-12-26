"""Commands: serve, refine, fetch-model, bench."""
import argparse
import logging
import sys
from dataclasses import replace
from pathlib import Path

from minutes import config as cfg
from minutes.offline import apply_offline_env


def _download(model: str, folder: Path) -> None:
    from faster_whisper import download_model

    download_model(model, output_dir=str(folder))


def _has_model(config: cfg.Config, has_cuda: bool) -> bool:
    _, model, _ = cfg.resolve_model(config, has_cuda)
    if cfg.find_model(config, model) is not None:
        return True
    folder = config.model_path or cfg.model_folder(config.model_dir, model)
    print(f"モデルがありません: {folder}\n"
          f"ネットにつながる状態で `minutes fetch-model --model {model} --out {folder.parent}` を実行するか、\n"
          f"別の PC で取得した {model} のフォルダをそこに置いてください。", file=sys.stderr)
    return False


def _serve(config: cfg.Config, config_path: Path | None) -> int:
    has_cuda = config.device != "cpu" and cfg.probe_cuda()
    if not _has_model(config, has_cuda):
        return 2
    from minutes import refine, server

    # better now than after a meeting
    if config.refine_after_meeting and not _has_model(refine.model_config(config), has_cuda):
        print("このモデルは会議後の清書に使います。清書しないなら、設定に refine_after_meeting = false と書いてください"
              "(音声も保存しなくなります)。", file=sys.stderr)
        return 2
    server.serve(config, has_cuda, config_path)
    return 0


def _refine(config: cfg.Config, folder: Path) -> int:
    from minutes import refine, transcribe

    config = refine.model_config(config)
    try:
        refine.check(folder)  # before loading a large model
        has_cuda = config.device != "cpu" and cfg.probe_cuda()
        if not _has_model(config, has_cuda):
            return 2
        outcome = refine.refine(folder, config, transcribe.Transcriber(config, has_cuda))
    except Exception as error:
        # the type too: some errors have no message
        reason = str(error) if isinstance(error, refine.RefineError) else f"{type(error).__name__}: {error}"
        print(f"清書に失敗しました(音声は消していません): {reason}", file=sys.stderr)
        return 1
    print(f"清書しました: {outcome.path}")
    if outcome.audio_deleted:
        print("音声を消しました。")
    elif outcome.kept_because:
        print(f"音声を残しました: {outcome.kept_because}")
    return 0


def _bench(config: cfg.Config, args) -> int:
    from minutes import bench

    device = args.device or config.device
    if device != "cpu":
        has_cuda = cfg.probe_cuda()
        device = "cuda" if device == "cuda" or has_cuda else "cpu"
    # utf-8-sig: Notepad on Windows may add a byte order mark
    reference = args.reference.read_text("utf-8-sig") if args.reference else None
    if args.chunk_length:
        config = replace(config, chunk_length=args.chunk_length)
    combos = bench.make_combos(args.model, device, args.threads, config, args.beam, args.mode)
    rows = bench.run_bench(args.audio, combos, reference, config)
    print(bench.format_table(rows))
    return 1 if all(row.error for row in rows) else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="minutes")
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve", help="文字起こしのサーバーを起動する")
    refine = commands.add_parser("refine", help="保存した音声から、会議のあとで清書を作る")
    refine.add_argument("folder", type=Path, metavar="会議フォルダ")
    fetch = commands.add_parser("fetch-model", help="モデルをダウンロードする(通信するのはこの操作だけ)")
    fetch.add_argument("--model")
    fetch.add_argument("--out", type=Path)
    bench = commands.add_parser("bench", help="モデルごとの速さ・メモリ・誤り率を測る")
    bench.add_argument("audio", type=Path)
    bench.add_argument("--model", action="append", metavar="名前[:計算型]",
                       help="何度でも指定できる。省くと候補のすべて")
    bench.add_argument("--mode", action="append", choices=("meeting", "refine"),
                       help="会議中の方式(発話ごと)か、清書の方式(最大 30 秒ずつ)。何度でも指定できる")
    bench.add_argument("--device", choices=("cpu", "cuda"))
    bench.add_argument("--threads", action="append", type=int, help="何度でも指定できる")
    bench.add_argument("--beam", action="append", type=int, help="探索の幅。何度でも指定できる")
    bench.add_argument("--chunk-length", type=int, choices=range(1, 31), metavar="秒")
    bench.add_argument("--reference", type=Path, help="正解の文のファイル。指定すると誤り率を出す")
    for command in (serve, refine, fetch, bench):
        command.add_argument("--config", type=Path)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    apply_offline_env(offline=args.command != "fetch-model")
    config = cfg.load_config(args.config)
    if args.command == "serve":
        return _serve(config, args.config)
    if args.command == "refine":
        return _refine(config, args.folder)
    if args.command == "bench":
        return _bench(config, args)

    models = [args.model]
    if not args.model:  # all that serve needs
        models = [cfg.resolve_model(config, config.device != "cpu" and cfg.probe_cuda())[1]]
        if config.refine_after_meeting and config.refine_model not in models:
            models.append(config.refine_model)
    for model in models:
        folder = cfg.model_folder(args.out or config.model_dir, model)
        _download(model, folder)
        print(f"保存しました: {folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
