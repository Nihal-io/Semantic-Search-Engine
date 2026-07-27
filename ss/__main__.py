"""Command line entry point: ``python -m ss <directory>``."""

from __future__ import annotations

import argparse
import logging
import sys
import threading
import webbrowser
from pathlib import Path

from . import __version__
from .config import IndexConfig
from .library import Library


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ss",
        description="Semantic photo search over a local folder.",
    )
    parser.add_argument(
        "directory", nargs="?", default=".", help="folder of photos to search"
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--no-browser", action="store_true", help="do not open a browser window"
    )
    parser.add_argument(
        "--index-only",
        action="store_true",
        help="build the index and exit, without starting the server",
    )
    parser.add_argument(
        "--query",
        metavar="TEXT",
        help="run one search, print the results, and exit",
    )
    parser.add_argument(
        "--detector",
        choices=["yunet", "opencv", "ssd", "mtcnn", "retinaface"],
        help="face detector; retinaface is far more accurate and far slower",
    )
    parser.add_argument("--reindex", action="store_true", help="rebuild from scratch")
    parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument("--version", action="version", version=f"ss {__version__}")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    # These two are chatty at INFO and drown out our own progress lines.
    logging.getLogger("PIL").setLevel(logging.WARNING)
    logging.getLogger("deepface").setLevel(logging.WARNING)

    root = Path(args.directory).expanduser().resolve()
    if not root.is_dir():
        print(f"error: {root} is not a directory", file=sys.stderr)
        return 2

    config = IndexConfig()
    if args.detector:
        config = IndexConfig(**{**vars(config), "face_detector": args.detector})

    if args.reindex:
        from .config import Paths

        Library._reset_sidecar(Paths.for_root(root))

    library = Library.open(root, config)
    print(f"library: {root}")
    print(f"sidecar: {library.paths.sidecar}")

    if args.query is not None:
        library.index_now()
        return _print_search(library, args.query)

    if args.index_only:
        stats = library.index_now()
        print(f"\n{library.progress.message}")
        print(f"took {stats.seconds:.1f}s")
        return 0 if library.progress.state != "error" else 1

    return _serve(library, args)


def _print_search(library: Library, query: str) -> int:
    result = library.search(query, limit=20)
    parsed = result["parsed"]

    print(f"\nquery   : {query!r}")
    print(f"people  : {parsed['people'] or '-'}")
    print(f"scene   : {parsed['scene'] or '-'}")
    print(f"engaged : {', '.join(result['engaged']) or '-'}")
    if result["note"]:
        print(f"note    : {result['note']}")

    if not result["results"]:
        print("\nno matches")
        return 0

    print(f"\n{len(result['results'])} results:")
    for i, hit in enumerate(result["results"], 1):
        matched = "+".join(hit["matched"])
        print(f"  {i:3d}. {hit['score']:.5f}  [{matched:11s}]  {hit['relpath']}")
    return 0


def _serve(library: Library, args) -> int:
    import uvicorn

    from .server import create_app

    url = f"http://{args.host}:{args.port}"
    print(f"serving : {url}\n")

    if not args.no_browser:
        # Fires after uvicorn has had a moment to bind the port.
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()

    uvicorn.run(
        create_app(library),
        host=args.host,
        port=args.port,
        log_level="warning",
        access_log=False,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
