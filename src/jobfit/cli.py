"""`jobfit run | show | approve | reject | resume`"""

import argparse
import logging
import re
import sys
from pathlib import Path

from .service import RunConflict, RunFailed, RunNotFound, Service


def _print_review(view: dict) -> None:
    requirements = {r["id"]: r for r in view["requirements"]}
    print(f"\nRun {view['thread_id']} ({view['status']})\n")
    for match in view["matches"]:
        requirement = requirements[match["requirement_id"]]
        note = "" if requirement["grounded"] else " [reworded by the model]"
        print(f"  [{match['status']:^7}] {requirement['text']}{note}")
        for item in match["evidence"]:
            print(f"             line {item['line_id']}: {item['quote']}")
    print("\nSuggested wording changes:")
    for item in view["suggestions"]:
        print(f"  {item['id']}. {item['original']}\n     -> {item['suggested']}")
    if not view["suggestions"]:
        print("  none")
    if view["rejected"]:
        print(f"\n{len(view['rejected'])} suggestion(s) blocked by the no-invention guard.")


def _parse_ids(text: str) -> list[int]:
    return [int(part) for part in re.split(r"[,\s]+", text.strip()) if part]


def _ask(view: dict) -> tuple[bool, list[int]] | None:
    """Prompt on a terminal. Returns None to leave the run paused."""
    try:
        if input("\nApprove the final report? [y/N/later] ").strip().lower() != "y":
            return None if input("Reject this run? [y/N] ").strip().lower() != "y" else (False, [])
        if not view["suggestions"]:
            return True, []
        answer = input("Wording changes to include (e.g. 1,2 / all / empty for none): ").strip()
        if answer.lower() == "all":
            return True, [s["id"] for s in view["suggestions"]]
        return True, _parse_ids(answer)
    except (EOFError, KeyboardInterrupt):
        return None


def _finish(view: dict, out: Path | None) -> None:
    if view["status"] == "rejected":
        print("Rejected. No report was produced.")
        return
    if out:
        out.write_text(view["report"], encoding="utf-8")
        print(f"Report written to {out}")
    else:
        print("\n" + view["report"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="jobfit", description=__doc__)
    parser.add_argument("-v", "--verbose", action="store_true", help="print trace events")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="analyse a posting and a CV (plain text files)")
    run.add_argument("--job", type=Path, required=True)
    run.add_argument("--cv", type=Path, required=True)
    run.add_argument("--out", type=Path)
    run.add_argument("--no-prompt", action="store_true", help="pause at approval and exit")
    commands.add_parser("show", help="show a stored run").add_argument("thread_id")
    approve = commands.add_parser("approve", help="approve a paused run")
    approve.add_argument("thread_id")
    approve.add_argument("--accept", default="", help="suggestion ids, e.g. 1,2")
    approve.add_argument("--out", type=Path)
    commands.add_parser("reject", help="reject a paused run").add_argument("thread_id")
    commands.add_parser("resume", help="continue a failed run").add_argument("thread_id")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    if args.verbose:
        logging.getLogger("jobfit").setLevel(logging.INFO)

    try:
        service = Service()
        if args.command == "run":
            job = args.job.read_text(encoding="utf-8")
            view = service.start(job, args.cv.read_text(encoding="utf-8"))
            _print_review(view)
            decision = None if args.no_prompt or not sys.stdin.isatty() else _ask(view)
            if decision is None:
                print(f"\nPaused. Resume: jobfit approve {view['thread_id']} --accept <ids>")
                return 0
            _finish(service.decide(view["thread_id"], *decision), args.out)
        elif args.command == "show":
            view = service.get(args.thread_id)
            _print_review(view)
            if view["report"]:
                print("\n" + view["report"])
        elif args.command == "resume":
            _print_review(service.resume(args.thread_id))
        elif args.command == "approve":
            view = service.decide(args.thread_id, True, _parse_ids(args.accept))
            _finish(view, args.out)
        else:
            _finish(service.decide(args.thread_id, False, []), None)
    except RunNotFound as error:
        print(f"error: no run with id {error}", file=sys.stderr)
        return 1
    except (RunConflict, RunFailed, ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
