# NeuroForge AI
# Maintainer: Shahab Baloochi
"""Command-line entry points for the frozen evaluation protocol."""
import argparse
import json
from pathlib import Path

from .experiment_freeze import build_freeze
from .experiment_provenance import canonical_digest


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write(path, payload):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("freeze", "evaluate"):
        command = commands.add_parser(name)
        command.add_argument("manifest")
        command.add_argument("validation", nargs="+", help="One report or three reports for seeds 42, 43, 44")
        command.add_argument("--source-revision", required=True)
        command.add_argument("--output-json", required=True)
        if name == "evaluate":
            command.add_argument("--freeze", required=True)
            command.add_argument("--expected-digest", required=True)
            command.add_argument("--root", required=True)
            command.add_argument("--model-directory")
            command.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    manifest = _read(args.manifest)
    reports = [_read(path) for path in args.validation]
    if len(reports) not in (1, 3):
        parser.error("Provide one or three validation reports")
    if len(reports) == 3:
        from .multiseed_selection import build_multiseed_freeze, evaluate_multiseed
        if args.command == "freeze":
            record = build_multiseed_freeze(manifest, reports, args.source_revision)
            _write(args.output_json, record)
            print(canonical_digest(record))
        else:
            if Path(args.output_json).exists():
                raise FileExistsError(args.output_json)
            result = evaluate_multiseed(
                manifest, reports, _read(args.freeze), args.expected_digest,
                args.source_revision, args.root, model_directory=args.model_directory,
                device=args.device,
            )
            _write(args.output_json, result)
        return
    report = reports[0]
    if args.command == "freeze":
        record = build_freeze(manifest, report, args.source_revision)
        _write(args.output_json, record)
        print(canonical_digest(record))
    else:
        from .heldout_evaluation import evaluate_frozen
        if Path(args.output_json).exists():
            raise FileExistsError(args.output_json)
        result = evaluate_frozen(
            manifest, report, _read(args.freeze), args.expected_digest,
            args.source_revision, args.root, model_directory=args.model_directory,
            device=args.device,
        )
        _write(args.output_json, result)


if __name__ == "__main__":
    main()
