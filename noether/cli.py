"""``noether`` command line."""

from __future__ import annotations

import argparse
import importlib.util
import os
import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

from . import __version__, lean_eval
from .api import KernelSpec, registry
from .check import Checker
from .report import Status
from .errors import LeanNotFound, NoetherError
from .lean.project import (
    LibraryDiff,
    default_root,
    find_lake,
    outdated_library,
    packaged_lean,
    sync_library,
)
from .report import exit_code, github_annotations, ledger_from, render, render_markdown
from .validate import ops_used, untested_primitives, validate


def _load(paths: Sequence[str]) -> list[KernelSpec]:
    """Import the given files/packages so their decorators run."""
    targets: list[Path] = []
    for raw in paths or ["."]:
        p = Path(raw)
        if p.is_dir():
            targets.extend(
                sorted(
                    q
                    for q in p.rglob("*.py")
                    if not q.name.startswith("_") and ".lake" not in q.parts
                )
            )
        elif p.suffix == ".py":
            targets.append(p)
        else:
            raise NoetherError(f"don't know how to load {raw!r}")

    root = str(Path.cwd())
    if root not in sys.path:
        sys.path.insert(0, root)
    import jax

    # A target file may switch on `jax_enable_x64` at import; that must not leak into the files
    # loaded after it. Each kernel records the setting it was defined under.
    x64 = jax.config.jax_enable_x64
    for path in targets:
        jax.config.update("jax_enable_x64", x64)
        spec = importlib.util.spec_from_file_location(
            f"_noether_target_{path.stem}", path
        )
        if spec is None or spec.loader is None:
            continue
        module = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(module)
        except Exception as exc:  # noqa: BLE001 - a bad target file is user error
            print(f"warning: could not import {path}: {exc}", file=sys.stderr)
    jax.config.update("jax_enable_x64", x64)
    return registry()


# --------------------------------------------------------------------------


def _library_warning(github: bool) -> None:
    """Warn when the project's copy of the Lean library is not the installed noether's."""
    try:
        diff: LibraryDiff | None = outdated_library(default_root())
    except NoetherError:
        return
    if diff is None:
        return
    n = len(diff.changed) + len(diff.missing)
    msg = (
        f"lean/ holds a different version of Noether's library than noether {__version__} "
        f"({n} file(s) differ). Run `noether init` to update it."
    )
    print(f"warning: {msg}", file=sys.stderr)
    if github:
        print(f"::warning title=noether library out of date::{msg}")


def cmd_check(args) -> int:
    _library_warning(args.github)
    kernels = _load(args.paths)
    if not kernels:
        print("no @prove-decorated kernels found", file=sys.stderr)
        return 1
    checker = Checker.create(use_cache=not args.no_cache)
    results = checker.check(kernels, emit_only=False, verbose=args.verbose)
    print(render(results, verbose=args.verbose))
    ledger = ledger_from(results)
    if args.ledger:
        print()
        print(ledger.render())
    if args.github:
        for line in github_annotations(results, str(Path.cwd())):
            print(line)
        summary = os.environ.get("GITHUB_STEP_SUMMARY")
        if summary:
            with open(summary, "a") as fh:
                fh.write(render_markdown(results, ledger))
    return exit_code(results)


def _print_drift(path: Path, text: str, limit: int = 120) -> None:
    """The committed module against what Noether generates now, as a unified diff: on a CI
    runner, the only place the regenerated text can be seen."""
    import difflib

    name = os.path.relpath(path)
    old = path.read_text().splitlines(keepends=True) if path.exists() else []
    diff = list(difflib.unified_diff(old, text.splitlines(keepends=True), f"{name} (committed)", f"{name} (generated)"))
    for line in diff[:limit]:
        print(line, end="" if line.endswith("\n") else "\n")
    if len(diff) > limit:
        print(f"... {len(diff) - limit} more diff line(s)")


def cmd_emit(args) -> int:
    kernels = _load(args.paths)
    checker = Checker.create(use_cache=False, frozen=args.check)
    results = checker.check(kernels, emit_only=True, verbose=args.verbose)
    if args.check:
        # A kernel that could not be generated is not checked: saying it matches would hide it.
        errors = [r for r in results if r.status == Status.ERROR]
        for r in errors:
            print(f"{r.kernel}: {r.property_name}: not generated: {r.detail}")
        if errors and not checker.drifted:
            return 1
        if not checker.drifted:
            print(f"the generated statements of {len(kernels)} kernel(s) match the committed ones")
            return 0
        print("these generated modules differ from the committed ones:")
        for path in checker.drifted:
            print(f"  {os.path.relpath(path)}")
        for path in checker.drifted:
            print()
            _print_drift(path, checker.regenerated.get(path, ""))
        print(
            "What the kernels prove has changed. Run `noether emit` on the same paths, "
            "review the diff, and commit it."
        )
        return 1
    seen = {r.lean_file for r in results if r.lean_file}
    for f in sorted(x for x in seen if x):
        print(f)
    if args.show:
        for f in sorted(x for x in seen if x):
            print()
            print(Path(f).read_text())
    # A kernel that could not be lowered has no module: say so, and fail, or a CI step that
    # emits would pass on a kernel `noether check` refuses.
    errors = [r for r in results if r.status == Status.ERROR]
    for r in errors:
        print(f"{r.kernel}: {r.property_name}: not generated: {r.detail}", file=sys.stderr)
    return 1 if errors else 0


def cmd_status(args) -> int:
    kernels = _load(args.paths)
    checker = Checker.create(use_cache=True)
    results = checker.check(kernels, emit_only=args.emit_only)
    print(render(results))
    print()
    ledger = ledger_from(results)
    covered: set[str] = set()
    for kernel in kernels:
        try:
            for ob in kernel.build_obligations():
                covered |= ops_used(ob.func)
        except NoetherError:
            pass
    ledger.untested_primitives = untested_primitives(sorted(covered))
    ledger.lean_untested = sorted(lean_eval.plan(_obligations(kernels)).skipped)
    print(ledger.render())
    return exit_code(results)


def cmd_validate(args) -> int:
    kernels = _load(args.paths)
    failures = 0
    for kernel in kernels:
        import jax

        with jax.enable_x64(kernel.x64):
            report = validate(kernel.fn, kernel.specs, seed=args.seed)
        mark = "✓" if report.ok else "✗"
        print(
            f"  {mark} {report.kernel:<24} {report.trials} trials, "
            f"max relative error {report.max_error:.3g}"
        )
        if not report.ok:
            failures += 1
            print(f"      {report.detail}")
    print()
    print(
        "The IR lowering agrees with JAX."
        if not failures
        else f"{failures} kernel(s) disagree with JAX -- this is a Noether bug."
    )
    if not args.no_lean:
        failures += _validate_lean(kernels)
    return 1 if failures else 0


def _obligations(kernels: Sequence[KernelSpec]) -> list:
    import jax

    out = []
    for kernel in kernels:
        try:
            with jax.enable_x64(kernel.x64):
                out.extend(kernel.build_obligations())
        except NoetherError:
            pass
    return out


def _validate_lean(kernels: Sequence[KernelSpec]) -> int:
    """Evaluate each operation's Lean definition against the NumPy model; the number of
    operations whose Lean definition disagrees."""
    from .lean.driver import LeanDriver
    from .lean.project import LeanProject, default_root

    print()
    found = lean_eval.plan(_obligations(kernels))
    if not LeanDriver.available():
        print("Lean not available: the Lean definitions were not evaluated.")
        return 0
    project = LeanProject(default_root())
    path = project.root / ".lake" / "noether" / "LeanEval.lean"
    path.parent.mkdir(parents=True, exist_ok=True)
    outcomes = lean_eval.run(found.cases, LeanDriver(project), path)
    mark = {lean_eval.AGREES: "✓", lean_eval.DISAGREES: "✗", lean_eval.INCONCLUSIVE: "?"}
    for o in outcomes:
        print(f"  {mark[o.status]} {o.label}")
        if o.detail:
            print(f"      {o.detail}")
    for op, why in sorted(found.skipped.items()):
        print(f"  - {op}: not evaluated ({why})")
    bad = sorted({o.op for o in outcomes if o.status == lean_eval.DISAGREES})
    unsure = sorted({o.op for o in outcomes if o.status == lean_eval.INCONCLUSIVE})
    print()
    if bad:
        print(
            f"The Lean definitions of {', '.join(bad)} disagree with JAX: theorems that use "
            "them are about a different program. This is a Noether bug."
        )
    else:
        agreed = sum(o.status == lean_eval.AGREES for o in outcomes)
        print(f"The Lean definitions agree with JAX on {agreed} operation instance(s).")
    if unsure:
        print(f"Lean could not evaluate {', '.join(unsure)}; those definitions are untested.")
    return len(bad)


def cmd_init(args) -> int:
    root = Path(args.directory or ".").resolve() / "lean"
    packaged = packaged_lean()
    if root.exists():
        diff = sync_library(packaged, root)
        if diff.outdated:
            print(f"updated Noether's library in {root} to noether {__version__}:")
            for f in diff.changed:
                print(f"  changed  {f}")
            for f in diff.missing:
                print(f"  added    {f}")
        else:
            print(f"Noether's library in {root} is up to date")
        if diff.extra:
            print("these files are not part of this noether's library and were left alone:")
            for f in diff.extra:
                print(f"  {f}")
    else:
        shutil.copytree(
            packaged,
            root,
            ignore=shutil.ignore_patterns(".lake", "*.olean", "Generated", "Proofs"),
        )
        print(f"created {root}")
    try:
        lake = find_lake()
    except LeanNotFound as exc:
        print(exc)
        return 1
    print("fetching Mathlib (this is the slow part; it is cached afterwards)")
    subprocess.run([lake, "update", "-R"], cwd=root, check=False)
    subprocess.run([lake, "exe", "cache", "get"], cwd=root, check=False)
    proc = subprocess.run([lake, "build", "Noether"], cwd=root, check=False)
    return proc.returncode


def cmd_ops(args) -> int:
    from .ir.registry import all_ops

    print("IR operations (Noether's trusted computing base):")
    for name, op in sorted(all_ops().items()):
        guards = " [side condition]" if op.guards else ""
        print(f"  {name:<16} {op.kind:<12}{guards}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="noether",
        description="Prove mathematical properties of JAX code through Lean 4.",
    )
    parser.add_argument("--version", action="version", version=f"noether {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_paths(p):
        p.add_argument("paths", nargs="*", help="files or directories to scan")
        p.add_argument("-v", "--verbose", action="store_true")
        return p

    c = add_paths(sub.add_parser("check", help="prove the declared properties"))
    c.add_argument("--no-cache", action="store_true")
    c.add_argument("--ledger", action="store_true", help="print the trust ledger")
    c.add_argument(
        "--github",
        action="store_true",
        help="for GitHub Actions: annotate each failing kernel, and write the results and "
        "the ledger to the job summary",
    )
    c.set_defaults(func=cmd_check)

    e = add_paths(sub.add_parser("emit", help="write Lean without building it"))
    e.add_argument("--show", action="store_true", help="print the generated Lean")
    e.add_argument(
        "--check",
        action="store_true",
        help="write nothing; exit 1 if a generated module differs from the one on disk",
    )
    e.set_defaults(func=cmd_emit)

    s = add_paths(sub.add_parser("status", help="results plus the full trust ledger"))
    s.add_argument("--emit-only", action="store_true")
    s.set_defaults(func=cmd_status)

    v = add_paths(
        sub.add_parser(
            "validate",
            help="differentially test the IR lowering and the Lean definitions against JAX",
        )
    )
    v.add_argument("--seed", type=int, default=0)
    v.add_argument(
        "--no-lean",
        action="store_true",
        help="skip evaluating the Lean definitions against the NumPy model",
    )
    v.set_defaults(func=cmd_validate)

    i = sub.add_parser(
        "init",
        help="create the Lean project, or update its copy of Noether's library, and build it",
    )
    i.add_argument("directory", nargs="?")
    i.set_defaults(func=cmd_init)

    o = sub.add_parser("ops", help="list translatable operations")
    o.set_defaults(func=cmd_ops)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except NoetherError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
