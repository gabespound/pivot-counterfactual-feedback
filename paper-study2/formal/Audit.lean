import Assignment
import Certificate

/-!
# Arithmetic bridge from saved utility and logit bits to the certificate

Cases arrive grouped by seed, workload block and GPU. Each row is ordered
by semantic action. Ties among logit maximizers use the supplied hash ranks.
-/

open Pivot

def ensure (ok : Bool) (msg : String) : IO Unit := do
  unless ok do throw (IO.userError msg)

def parseRow (line : String) : IO (Array Nat) := do
  let fields := line.splitOn " "
  ensure (fields.length == 28) "Expected 28 columns"
  let ns ← fields.mapM fun s => do
    match s.toNat? with
    | some n => pure n
    | none => throw (IO.userError "Non-numeric field")
  return ns.toArray

/-- Decode a nonnegative binary64 payoff as an exact multiple of 2^(-56). -/
def units (bits : Nat) : IO Int := do
  if bits == 0 then return 0
  ensure (bits ≤ 1023 * 2^52) "Expected a utility in [0,1]"
  let exp := bits / 2^52
  ensure (0 < exp) "Positive subnormal payoff cannot be represented"
  let sig := 2^52 + bits % 2^52
  -- value = sig × 2^(exp - 1023 - 52), expressed here in units of 2^(-56).
  if exp ≥ 1019 then return Int.ofNat (sig * 2^(exp - 1019))
  let den := 2^(1019 - exp)
  ensure (sig % den == 0) "Nonintegral payoff numerator"
  return Int.ofNat (sig / den)

/-- On finite IEEE binary64 values the magnitude bits are monotone in the
    absolute value. Negating the magnitude on negative inputs orders scores
    exactly and gives both encodings of zero the same rank. -/
def rankKey (bits : Nat) : IO Int := do
  let mag := bits % 2^63
  ensure (bits < 2^64 && mag < 2047 * 2^52) "Invalid logit"
  return if bits ≥ 2^63 then -(Int.ofNat mag) else Int.ofNat mag

def winner (r : Array Nat) (offset : Nat) : IO Nat := do
  let mut best := 0
  let mut value ← rankKey r[offset]!
  for k in [1:6] do
    let v ← rankKey r[offset+k]!
    if v > value || (v == value && r[4+k]! < r[4+best]!) then
      best := k
      value := v
  return best

def audit (path : System.FilePath) : IO Unit := do
  let rows ← IO.FS.lines path
  ensure (rows.size == matchedCells * 4) "Incomplete grid"
  let strata := seeds.length * blocks.length
  ensure (strata > 0 && matchedCells % strata == 0) "Unbalanced grid"
  let devices := matchedCells / strata
  let mut db := Array.replicate blocks.length (0 : Int)
  let mut ds := Array.replicate seeds.length (0 : Int)
  let mut hb := Array.replicate blocks.length (0 : Int)
  let mut cf := (0 : Int)
  let mut term := (0 : Int)
  let mut gain := (0 : Int)
  for cell in [:matchedCells] do
    let s := cell / (blocks.length * devices)
    let b := cell / devices % blocks.length
    let g := cell % devices
    let mut utility : Array (Array Int) := #[]
    let mut chosenC : Array Nat := #[]
    let mut chosenT : Array Nat := #[]
    for i in [:4] do
      let r ← parseRow rows[4*cell+i]!
      ensure (r[0]! == s && r[1]! == b && r[2]! == g && r[3]! == i) "Unexpected case order"
      ensure ((r.extract 4 10).toList.eraseDups.length == 6) "Duplicate tie key"
      utility := utility.push (← (r.extract 10 16).mapM units)
      chosenC := chosenC.push (← winner r 16)
      chosenT := chosenT.push (← winner r 22)
    let c : Matrix := fun i j => utility[i.val]![chosenC[j.val]!]!
    let t : Matrix := fun i j => utility[i.val]![chosenT[j.val]!]!
    for u in [c,t] do
      ensure ((all24.map (score u)).sum == 6 * total u) "Shuffle check failed"
    let x := regret16 (2^56) c
    let y := regret16 (2^56) t
    let h := shuffled16 (2^56) c - shuffled16 (2^56) t
    let a := gain16 c - gain16 t
    ensure (x - y == h - a) "Gap identity failed"
    cf := cf + x
    term := term + y
    gain := gain + a
    db := db.modify b (· + (x - y))
    ds := ds.modify s (· + (x - y))
    hb := hb.modify b (· + h)
  ensure (db.toList == blocks && ds.toList == seeds) "Observed vector mismatch"
  ensure (hb.toList == shuffledBlocks) "Shuffled vector mismatch"
  ensure (cf == cfTotal && term == terminalTotal) "Arm totals differ"
  ensure (gain == shuffledBlocks.sum - blocks.sum) "Gain mismatch"
  IO.println s!"Checked {rows.size} matched rows, {rows.size * 2} choices, {rows.size / 4} paired cells."
  IO.println s!"D = {denominator}, CF = {cf}, terminal = {term}"
  IO.println s!"Observed = {cf-term}, shuffled = {hb.toList.sum}, assignment gain = {gain}"
  IO.println "Exact audit passed."

def main (args : List String) : IO Unit := do
  match args with
  | [path] => audit path
  | _ => throw (IO.userError "Use lean --run Audit.lean RECORDS")
