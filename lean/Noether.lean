import Noether.Index
import Noether.Tensor
import Noether.Eval
import Noether.Lemmas.Sum
import Noether.Lemmas.Positivity
import Noether.Lemmas.Convex
import Noether.Lemmas.Activation
import Noether.Lemmas.Moments
import Noether.Lemmas.Linear
import Noether.Lemmas.Softmax
import Noether.Lemmas.Step
import Noether.Lemmas.Energy
import Noether.Lemmas.Reflect
import Noether.Scan
import Noether.Axis
import Noether.Optics
import Noether.Transfer
import Noether.Stage
import Noether.Tactic.Attr
import Noether.Tactic.StepAttr
import Noether.Tactic.Step
import Noether.Tactic.Auto
import Noether.Tactic.Deriv
import Noether.Library.Leapfrog
import Noether.Library.Accuracy
import Noether.Library.Crown
import Noether.Library.NeuralLimiterShape
import Noether.Library.Pinn
import Noether.Library.Pinn2D
import Noether.Library.GradShafranov
import Noether.Library.NeuralNBody
import Noether.Float.Format
import Noether.Float.Error
import Noether.Float.Mirror

/-!
# Noether

The Lean side of the Noether library: a real-valued tensor model, the lemmas
that make numerical-kernel properties provable, and the `noether_auto` tactic.

Generated obligations live in `Noether/Generated/` and import this module.
Hand-written proofs live in `Noether/Proofs/` and are never overwritten. `Noether/Library/`
holds theorems about numerical schemes in general, stated on Mathlib's matrices, which a code's
tests make apply by checking their hypotheses on the operators it assembles.

**Modelling assumption.**  Every float in the source program is modelled as a
real number.  Theorems proved here say nothing about rounding, overflow, or the
non-associativity of floating-point summation.  See `DESIGN.md` section 2.
-/
