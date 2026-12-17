/-!
# Reassigning four first actions inside a PIVOT2 cell

Row i receives the first action chosen in column j. The payoff u i j includes
the *receiving* case's own continuation rule. The entries are arbitrary integers
in a common unit, so any rational matrix is covered by clearing denominators.
Column indices remain distinct even when two selected actions coincide.
-/

namespace Pivot

abbrev I := Fin 4
abbrev Assignment := I × I × I × I
abbrev Matrix := I → I → Int

def all24 : List Assignment :=
  [(0, 1, 2, 3), (0, 1, 3, 2), (0, 2, 1, 3), (0, 2, 3, 1), (0, 3, 1, 2), (0, 3, 2, 1),
   (1, 0, 2, 3), (1, 0, 3, 2), (1, 2, 0, 3), (1, 2, 3, 0), (1, 3, 0, 2), (1, 3, 2, 0),
   (2, 0, 1, 3), (2, 0, 3, 1), (2, 1, 0, 3), (2, 1, 3, 0), (2, 3, 0, 1), (2, 3, 1, 0),
   (3, 0, 1, 2), (3, 0, 2, 1), (3, 1, 0, 2), (3, 1, 2, 0), (3, 2, 0, 1), (3, 2, 1, 0)]

theorem numberOfAssignments : all24.length = 24 := by decide

set_option maxHeartbeats 2000000 in
set_option maxRecDepth 8192 in
/-- Each assignment of four different donors occurs exactly once. -/
theorem exhaustive : ∀ a b c d : I,
    all24.count (a,b,c,d) =
      if a ≠ b ∧ a ≠ c ∧ a ≠ d ∧ b ≠ c ∧ b ≠ d ∧ c ≠ d
      then 1 else 0 := by decide

def score (u : Matrix) (p : Assignment) : Int :=
  u 0 p.1 + u 1 p.2.1 + u 2 p.2.2.1 + u 3 p.2.2.2

def col (u : Matrix) (j : I) : Int := u 0 j + u 1 j + u 2 j + u 3 j

def total (u : Matrix) : Int := col u 0 + col u 1 + col u 2 + col u 3

set_option maxHeartbeats 2000000 in
set_option maxRecDepth 8192 in
/-- Averaging four-case utility over the 24 permutations equals the
    mean across all 16 donor/receiver pairs, after clearing denominators. -/
theorem shuffle (u : Matrix) :
    (all24.map (score u)).sum = 6 * total u := by
  simp only [all24, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil,
    score, total, col]
  omega

/-- Unscaled sum of the four observed utilities. -/
def observed (u : Matrix) : Int := score u (0,1,2,3)

/-- Regret and gain below are expressed in units of 1/16 of the input unit.
    The integer z denotes the utility of the free clairvoyant reference. -/
def regret16 (z : Int) (u : Matrix) : Int := 16 * z - 4 * observed u
def shuffled16 (z : Int) (u : Matrix) : Int := 16 * z - total u
def gain16 (u : Matrix) : Int := 4 * observed u - total u

theorem gap (z : Int) (c t : Matrix) :
    regret16 z c - regret16 z t =
      (shuffled16 z c - shuffled16 z t) - (gain16 c - gain16 t) := by
  unfold regret16 shuffled16 gain16
  omega

end Pivot
