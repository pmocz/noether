"""Asking Lean which axioms each proof rests on.

Mathlib's proofs use three: `propext`, `Classical.choice` and `Quot.sound`. A proof can rest on
others without saying so, through a lemma it uses: `native_decide` runs a check as compiled code
and records the outcome as an axiom, which trusts Lean's compiler as well as its kernel. Lean
knows the whole list for every theorem, so it is asked, and the ledger reports what is left.
"""

from __future__ import annotations

from collections.abc import Sequence

STANDARD = frozenset({"propext", "Classical.choice", "Quot.sound"})

#: What a proof that is not finished rests on.
SORRY = "sorryAx"

_TAG = "noether-axioms"


def query(names: Sequence[str]) -> str:
    """Lean that logs the axioms of each theorem, to go at the end of the module they are in.
    A theorem that Lean rejected may not exist; it is left out, as its own error says enough."""
    listed = ", ".join(f"`Noether.Generated.{n}" for n in names)
    return f"""
open Lean Elab Command in
run_cmd do
  let names : List Name := [{listed}]
  for n in names do
    if (← getEnv).contains n then
      let axioms ← liftCoreM (collectAxioms n)
      let shown := axioms.toList.map fun a => (privateToUserName a.eraseMacroScopes).toString
      logInfo m!"{_TAG} {{n.getString!}}: {{" ".intercalate shown}}"
"""


def read(messages: Sequence[str]) -> dict[str, tuple[str, ...]]:
    """The non-standard axioms of each theorem, by its name, from what `query` logged."""
    out = {}
    for message in messages:
        tag, _, rest = message.strip().partition(" ")
        if tag == _TAG:
            name, _, axioms = rest.partition(":")
            out[name] = tuple(sorted(set(axioms.split()) - STANDARD))
    return out


def describe(axiom: str) -> str:
    """An axiom for the ledger. `native_decide` names its axioms after the lemma it is in."""
    lemma, native, _ = axiom.partition("._native.native_decide.")
    if native:
        return f"native_decide in {lemma} (trusts Lean's compiler)"
    if axiom in ("Lean.ofReduceBool", "Lean.ofReduceNat", "Lean.trustCompiler"):
        return f"{axiom} (trusts Lean's compiler)"
    return axiom
