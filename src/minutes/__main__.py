"""Commands: serve, fetch-model, bench."""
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


def _serve(config: cfg.Config) -> int:
    has_cuda = config.device != "cpu" and cfg.probe_cuda()
    _, model, _ = cfg.resolve_model(config, has_cuda)
    if cfg.find_model(config, model) is None:
        folder = config.model_path or cfg.model_folder(config.model_dir, model)
        print(f"モデルがありません: {folder}\n"
              f"ネットにつながる状態で `minutes fetch-model --model {model} --out {folder.parent}` を実行するか、\n"
              f"別の PC で取得した {model} のフォルダをそこに置いてください。", file=sys.stderr)
        return 2
    from minutes import server

    server.serve(config, has_cuda)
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
    combos = bench.make_combos(args.model, device, args.threads, config, args.beam)
    rows = bench.run_bench(args.audio, combos, reference, config)
    print(bench.format_table(rows))
    return 1 if all(row.error for row in rows) else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="minutes")
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve", help="文字起こしのサーバーを起動する")
    fetch = commands.add_parser("fetch-model", help="モデルをダウンロードする(通信するのはこの操作だけ)")
    fetch.add_argument("--model")
    fetch.add_argument("--out", type=Path)
    bench = commands.add_parser("bench", help="モデルごとの速さ・メモリ・誤り率を測る")
    bench.add_argument("audio", type=Path)
    bench.add_argument("--model", action="append", metavar="名前[:計算型]",
                       help="何度でも指定できる。省くと候補のすべて")
    bench.add_argument("--device", choices=("cpu", "cuda"))
    bench.add_argument("--threads", action="append", type=int, help="何度でも指定できる")
    bench.add_argument("--beam", action="append", type=int, help="探索の幅。何度でも指定できる")
    bench.add_argument("--chunk-length", type=int, choices=range(1, 31), metavar="秒")
    bench.add_argument("--reference", type=Path, help="正解の文のファイル。指定すると誤り率を出す")
    for command in (serve, fetch, bench):
        command.add_argument("--config", type=Path)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    apply_offline_env(offline=args.command != "fetch-model")
    config = cfg.load_config(args.config)
    if args.command == "serve":
        return _serve(config)
    if args.command == "bench":
        return _bench(config, args)

    model = args.model or cfg.resolve_model(config, config.device != "cpu" and cfg.probe_cuda())[1]
    folder = cfg.model_folder(args.out or config.model_dir, model)
    _download(model, folder)
    print(f"保存しました: {folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
