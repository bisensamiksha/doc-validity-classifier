"""Command-line entry point: `ai-doc-classifier <command>`."""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence

from ai_doc_classifier import __version__
from ai_doc_classifier.config import load_config

VALID_CONFIG = "configs/valid.toml"
FORGERY_CONFIG = "configs/forgery.toml"


def _valid(name: str):
    def run(args: argparse.Namespace) -> None:
        import importlib

        mod = importlib.import_module(f"ai_doc_classifier.pipeline.{name}")
        kwargs = {"epochs": args.epochs} if name == "finetune" else {}
        mod.run(load_config(args.config), **kwargs)

    return run


def _forgery(name: str):
    def run(args: argparse.Namespace) -> None:
        import importlib

        mod = importlib.import_module(f"ai_doc_classifier.forgery.{name}")
        kwargs = {"stage": args.stage} if name == "tiles" else {}
        mod.run(load_config(args.config), **kwargs)

    return run


def _predict(args: argparse.Namespace) -> None:
    from ai_doc_classifier.pipeline.predict import predict_images

    cfg = load_config(args.config)
    for r in predict_images(cfg.file("model", "file"), args.images, args.threshold):
        print(
            f"{r['label']:8s} score={r['score']:.3f} threshold={r['threshold']:.3f}  {r['image']}"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ai-doc-classifier",
        description="Classify ownership documents as valid or invalid.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("-q", "--quiet", action="store_true", help="only log warnings")
    sub = parser.add_subparsers(dest="command", required=True, metavar="<command>")

    def add(name: str, help_: str, default_config: str = VALID_CONFIG, **kw):
        p = sub.add_parser(name, help=help_, description=help_)
        p.add_argument(
            "--config", default=default_config, help="config file (default: %(default)s)"
        )
        return p

    add("manifest", "1. Build the manifest: labels, customers, split and folds.").set_defaults(
        func=_valid("manifest")
    )
    add("features", "2. Compute tabular features and frozen DiT embeddings.").set_defaults(
        func=_valid("features")
    )
    add("evaluate", "3. Cross-validate simple models and score the test documents.").set_defaults(
        func=_valid("evaluate")
    )
    p = add("finetune", "4. Fine-tune the last DiT blocks for valid or invalid.")
    p.add_argument("--epochs", type=int, default=None, help="override the epochs in the config")
    p.set_defaults(func=_valid("finetune"))
    add("compare", "5. Compare our models with the incumbent check.").set_defaults(
        func=_valid("compare")
    )
    add("train", "6. Fit and save the model used by `predict`.").set_defaults(func=_valid("train"))
    p = add("predict", "7. Score images with the saved model.")
    p.add_argument("images", nargs="+", help="image files")
    p.add_argument(
        "--threshold",
        default="balanced",
        help="'balanced', 'match_incumbent' or a number (default: %(default)s)",
    )
    p.set_defaults(func=_predict)

    fg = sub.add_parser("forgery", help="Forgery study (spec 001): a negative finding.")
    fsub = fg.add_subparsers(dest="step", required=True, metavar="<step>")
    steps = {
        "manifest": "Build the forged-vs-real manifest.",
        "features": "Tabular features and DiT embeddings.",
        "tiles": "Tile features (use --stage forensic, then --stage dit).",
        "evaluate": "Grouped cross-validation of simple models.",
        "anomaly": "Autoencoder and Deep SAD on frozen embeddings.",
    }
    for name, text in steps.items():
        p = fsub.add_parser(name, help=text, description=text)
        p.add_argument(
            "--config", default=FORGERY_CONFIG, help="config file (default: %(default)s)"
        )
        if name == "tiles":
            p.add_argument("--stage", choices=["forensic", "dit"], default="forensic")
        p.set_defaults(func=_forgery(name))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO,
        format="%(asctime)s %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stderr,
    )
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
