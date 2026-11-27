"""Commands: serve, fetch-model."""
import argparse
import logging
import sys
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="minutes")
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve", help="文字起こしのサーバーを起動する")
    fetch = commands.add_parser("fetch-model", help="モデルをダウンロードする(通信するのはこの操作だけ)")
    fetch.add_argument("--model")
    fetch.add_argument("--out", type=Path)
    for command in (serve, fetch):
        command.add_argument("--config", type=Path)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    apply_offline_env(offline=args.command != "fetch-model")
    config = cfg.load_config(args.config)
    if args.command == "serve":
        return _serve(config)

    model = args.model or cfg.resolve_model(config, config.device != "cpu" and cfg.probe_cuda())[1]
    folder = cfg.model_folder(args.out or config.model_dir, model)
    _download(model, folder)
    print(f"保存しました: {folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
