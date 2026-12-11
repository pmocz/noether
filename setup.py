"""Ships the Lean project inside the wheel as `noether/_lean`, which `noether init` copies.

The project lives at `lean/` in the repository, outside the Python package, so only
`build_py` can put it in the wheel. Generated statements, hand proofs and the Lake build
directory stay out: `noether init` gives each user project its own.
"""

import shutil
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py

HERE = Path(__file__).resolve().parent
TOP_FILES = ("lakefile.toml", "lean-toolchain", "lake-manifest.json", "Noether.lean")
SKIP = ("Generated", "Proofs")


def lean_files(root: Path) -> list[Path]:
    files = [root / f for f in TOP_FILES if (root / f).exists()]
    files += sorted(
        p
        for p in (root / "Noether").rglob("*.lean")
        if not set(SKIP) & set(p.relative_to(root / "Noether").parts[:1])
    )
    return files


class BuildPyWithLean(build_py):
    def run(self):
        super().run()
        source = HERE / "lean"
        target = Path(self.build_lib) / "noether" / "_lean"
        if target.exists():
            shutil.rmtree(target)
        for f in lean_files(source):
            dest = target / f.relative_to(source)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dest)


setup(cmdclass={"build_py": BuildPyWithLean})
