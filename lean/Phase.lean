import Mathlib.Topology.Instances.Real.Lemmas
import Mathlib.Tactic.Linarith
import Mathlib.Data.ZMod.Basic
import Mathlib.GroupTheory.OrderOfElement
import Mathlib.Analysis.SpecialFunctions.Log.Basic

open Filter Topology
namespace Phase
variable {X Y : Type} [TopologicalSpace X]

def Wins (s : X → Y → ℝ) (δ : ℝ) (x : X) (a : Y) : Prop :=
  ∀ b, b ≠ a → s x b + δ ≤ s x a

theorem collision {s : X → Y → ℝ} {δ : ℝ} (hd : 0 < δ)
    (hc : ∀ y, Continuous (fun x => s x y))
    {x : X} {u v : ℕ → X} {a b : Y}
    (hu : Tendsto u atTop (𝓝 x)) (hv : Tendsto v atTop (𝓝 x))
    (ha : ∀ᶠ n in atTop, Wins s δ (u n) a)
    (hb : ∀ᶠ n in atTop, Wins s δ (v n) b) : a = b := by
  by_contra h
  have u1 := ((hc b).continuousAt.tendsto.comp hu).add_const δ
  have u2 := (hc a).continuousAt.tendsto.comp hu
  have v1 := ((hc a).continuousAt.tendsto.comp hv).add_const δ
  have v2 := (hc b).continuousAt.tendsto.comp hv
  have h₁ : s x b + δ ≤ s x a :=
    le_of_tendsto_of_tendsto u1 u2 (ha.mono fun _ H => H b (Ne.symm h))
  have h₂ : s x a + δ ≤ s x b :=
    le_of_tendsto_of_tendsto v1 v2 (hb.mono fun _ H => H a h)
  linarith

variable {A : Type}
def total (m : A → ℕ) (w : List A) := (w.map m).sum

/-- A shared limiting input after appending neutral words. -/
def Coalesce (f : List A → X) (y : List A → Y) (u v : List A) : Prop :=
  ∃ (x : X) (p q : ℕ → List A),
    Tendsto (fun n => f (p n)) atTop (𝓝 x) ∧
    Tendsto (fun n => f (q n)) atTop (𝓝 x) ∧
    (∀ᶠ n in atTop, 3 ≤ (p n).length ∧ y (p n) = y u) ∧
    (∀ᶠ n in atTop, 3 ≤ (q n).length ∧ y (q n) = y v)

theorem sameLabel {f : List A → X} {y : List A → Y} {s : X → Y → ℝ}
    {δ : ℝ} (hd : 0 < δ) (hc : ∀ b, Continuous fun x => s x b)
    (hw : ∀ w : List A, 3 ≤ w.length → Wins s δ (f w) (y w))
    {u v : List A} (h : Coalesce f y u v) : y u = y v := by
  obtain ⟨x, p, q, hp, hq, ep, eq⟩ := h
  refine collision hd hc hp hq ?_ ?_
  · exact ep.mono fun n H => H.2 ▸ hw (p n) H.1
  · exact eq.mono fun n H => H.2 ▸ hw (q n) H.1

theorem factors {f : List A → X} {y : List A → Y} {s : X → Y → ℝ}
    {δ : ℝ} (hd : 0 < δ) (hc : ∀ b, Continuous fun x => s x b)
    (hw : ∀ w : List A, 3 ≤ w.length → Wins s δ (f w) (y w))
    (m : A → ℕ) (period : ℕ)
    (pad : ∀ u v, total m u % period = total m v % period → Coalesce f y u v) :
    ∃ d : ℕ → Y, ∀ w, d (total m w % period) = y w := by
  classical
  let reachable := fun i => ∃ w, total m w % period = i
  refine ⟨fun i => if h : reachable i then y h.choose else y [], ?_⟩
  intro w
  have h : reachable (total m w % period) := ⟨w, rfl⟩
  simp only [dif_pos h]
  exact sameLabel hd hc hw (pad _ _ h.choose_spec)

variable {G : Type} [Group G]

/-- Group targets that identify reflected phases have exponent at most two. -/
theorem symmetricSquare (y : List A → G)
    (mul : ∀ u v, y (u ++ v) = y u * y v)
    (m : A → ℕ)
    (reflect : ∀ u v, (total m u + total m v) % 4 = 0 → y u = y v)
    (w : List A) : y w * y w = 1 := by
  have h := reflect w (w ++ (w ++ w)) (by simp [total]; omega)
  rw [mul, mul] at h
  exact mul_left_cancel (show y w * (y w * y w) = y w * 1 by rw [← h, mul_one])

theorem commute (y : List A → G)
    (mul : ∀ u v, y (u ++ v) = y u * y v)
    (m : A → ℕ) (period : ℕ) (d : ℕ → G)
    (h : ∀ w, d (total m w % period) = y w)
    (u v : List A) : y u * y v = y v * y u := by
  rw [← mul, ← mul, ← h, ← h (v ++ u)]
  simp [total, Nat.add_comm]

/-- An inductive finite table certificate. Only reachable rows must be correct. -/
theorem tableSound (m r : A → ℕ) (k : ℕ) (_hk : 0 < k)
    (D : ℕ → ℕ) (live : ℕ → Prop)
    (base : live 0) (zero : D 0 = 0)
    (step : ∀ i, i < 12 → live i → ∀ a,
      live ((m a + i) % 12) ∧ D ((m a + i) % 12) = (r a + D i) % k)
    (w : List A) :
    live (total m w % 12) ∧ D (total m w % 12) = total r w % k := by
  induction w with
  | nil => simpa [total] using And.intro base zero
  | cons a w ih =>
    obtain ⟨hl, hs⟩ := step _ (Nat.mod_lt _ (by decide)) ih.1 a
    rw [ih.2, Nat.add_mod_mod, Nat.add_mod_mod] at hs
    rw [Nat.add_mod_mod] at hl
    simpa [total] using And.intro hl hs
end Phase

namespace Phase

/-- All twelve rotations differ. This is least period twelve. -/
def Primitive {Y : Type} (f : ℕ → Y) : Prop :=
  ∀ a b : ℕ, a < 12 → b < 12 →
    (∀ j : ℕ, j < 12 → f ((j+a)%12) = f ((j+b)%12)) → a = b

/-- A pure period-twelve trace identifies mass one among the four choices. -/
theorem anchor {Y : Type} (f g : ℕ → Y) (h : Primitive f) (m : ℕ)
    (hm : 1 ≤ m ∧ m ≤ 4)
    (trace : ∀ i : ℕ, i < 12 → f i = g ((i*m)%12)) : m = 1 := by
  have clash (p : ℕ) (hp : 0 < p ∧ p < 12)
      (same : ∀ j : ℕ, j < 12 → j*m%12 = ((j+p)%12*m)%12) : False := by
    have H := h 0 p (by decide) hp.2 (by
      intro j hj
      rw [Nat.add_zero, Nat.mod_eq_of_lt hj, trace j hj, trace _ (Nat.mod_lt _ (by decide)), same j hj])
    omega
  rcases show m = 1 ∨ m = 2 ∨ m = 3 ∨ m = 4 by omega with e | e | e | e
  · exact e
  · subst m; exact (clash 6 (by decide) (by intro j hj; omega)).elim
  · subst m; exact (clash 4 (by decide) (by intro j hj; omega)).elim
  · subst m; exact (clash 3 (by decide) (by intro j hj; omega)).elim

/-- Reading homogeneous queries and one-letter substitutions suffices. -/
theorem identify {A Y : Type} (m r : A → ℕ) (f g : ℕ → Y) (h : Primitive f)
    (hm : ∀ a, 1 ≤ m a ∧ m a ≤ 4) (hr : ∀ a, 1 ≤ r a ∧ r a ≤ 4)
    (a : A) (ha : m a = 1)
    (hom : ∀ j : ℕ, j < 12 → f ((j*m a)%12) = g ((j*r a)%12))
    (mix : ∀ b j, j < 12 → f ((j*m a + m b)%12) = g ((j*r a + r b)%12)) :
    m = r ∧ ∀ i : ℕ, i < 12 → f i = g i := by
  have tr : ∀ i : ℕ, i < 12 → f i = g ((i*r a)%12) := by
    intro i hi
    simpa only [ha, mul_one, Nat.mod_eq_of_lt hi] using hom i hi
  have he := anchor f g h (r a) (hr a) tr
  have hf : ∀ i : ℕ, i < 12 → f i = g i := by
    intro i hi
    simpa only [he, mul_one, Nat.mod_eq_of_lt hi] using tr i hi
  refine ⟨funext fun b => h _ _ (lt_of_le_of_lt (hm b).2 (by decide))
    (lt_of_le_of_lt (hr b).2 (by decide)) ?_, hf⟩
  intro j hj
  rw [hf ((j+r b)%12) (Nat.mod_lt _ (by decide))]
  simpa only [he, ha, mul_one] using mix b j hj

/-- Separation of the three phase bands for a given exponential ratio. -/
theorem bandGap (t : ℝ) (ht : 0 < t) (hu : t < 1/4) :
    (1+t)/2 < 1-t ∧ 1-t*(1-t) < 1-3*t^2 := by
  constructor
  · linarith
  · nlinarith [mul_pos ht (show 0 < 1-4*t by linarith)]

/-- The n=S=3 exceptional profile lies above the integer band. -/
theorem edgeGap (t : ℝ) (ht : 0 < t) (hu : t < 1/4) :
    1-t^2/(1+3*t^2) < 1-t^3/(1-t) := by
  apply sub_lt_sub_left
  rw [div_lt_div_iff₀ (by linarith) (by nlinarith)]
  have h : t*(1+3*t^2) < 1-t := by
    have hh : 1+3*t^2 < 2 := by nlinarith
    nlinarith
  nlinarith [mul_lt_mul_of_pos_left h (pow_pos ht 2)]

end Phase

namespace Phase

structure Record where
  modulus : ℕ
  scale : ℕ
  letters : List (ℕ × ℕ)
  target : List ℕ
  decision : List ℕ

def entry (l : List ℕ) (i : ℕ) : ℕ := l[i]?.getD 0

def valid (d : Record) : Bool :=
  decide (0 < d.modulus) &&
  decide (d.letters.length = 16) && decide (d.decision.length = 12) &&
  decide (d.target.length = d.modulus) &&
  decide (d.modulus ∣ 12) &&
  d.letters.all (fun p => (p.1 * d.scale) % d.modulus == p.2 % d.modulus) &&
  (List.range 12).all (fun i =>
    entry d.decision i == entry d.target ((i * d.scale) % d.modulus))

def Correct (d : Record) : Prop :=
  ∀ w : List (ℕ × ℕ), (∀ p ∈ w, p ∈ d.letters) →
    entry d.decision (total Prod.fst w % 12) =
      entry d.target (total Prod.snd w % d.modulus)

theorem validSound {d : Record} (h : valid d = true) : Correct d := by
  simp only [valid, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true,
    beq_iff_eq, List.mem_range] at h
  obtain ⟨⟨⟨⟨⟨⟨_,_⟩,_⟩,_⟩,dvd⟩,letters⟩,rows⟩ := h
  intro w hw
  have sum : (total Prod.fst w * d.scale) % d.modulus =
      total Prod.snd w % d.modulus := by
    induction w with
    | nil => simp [total]
    | cons p w ih =>
      have hp := letters p (hw p (by simp))
      have ht := ih (fun a ha => hw a (by simp [ha]))
      simp only [total, List.map_cons, List.sum_cons, Nat.add_mul] at *
      rw [Nat.add_mod, hp, ht, ← Nat.add_mod]
  rw [rows _ (Nat.mod_lt _ (by decide))]
  have red : Nat.ModEq d.modulus (total Prod.fst w % 12) (total Prod.fst w) :=
    (Nat.mod_modEq _ _).of_dvd dvd
  have eq : ((total Prod.fst w % 12) * d.scale) % d.modulus =
      (total Prod.fst w * d.scale) % d.modulus := red.mul_right _
  rw [eq, sum]

theorem collectionSound (ds : List Record) (h : ds.all valid = true) :
    ∀ d ∈ ds, Correct d := by
  intro d hd
  exact validSound (List.all_eq_true.mp h d hd)
end Phase

namespace Phase

/-- A uniform estimate for clipped relative log inputs.  d is a squared-distance
gap. l and u are the log errors at the peak and at this bucket. -/
theorem relativeBound {α d l u ε : ℝ} (ha : 3 ≤ α)
    (hε : 0 ≤ ε) (hl : -ε ≤ l ∧ l ≤ ε + 1/3900)
    (hu : -ε ≤ u ∧ u ≤ ε + 1/3900) :
    |(1 - 2 * min 1 (d + (l-u)/α)) - (1 - 2 * min 1 d)| ≤
      2 * (2*ε + 1/3900) / 3 := by
  have hp : 0 < α := by linarith
  have hb : 0 ≤ 2*ε + 1/3900 := by linarith
  have up : (l-u)/α ≤ (2*ε + 1/3900)/3 := by
    rw [div_le_div_iff₀ hp (by norm_num)]
    nlinarith [mul_le_mul_of_nonneg_left ha hb]
  have dn : -( (2*ε + 1/3900)/3) ≤ (l-u)/α := by
    rw [← neg_div, div_le_div_iff₀ (by norm_num) hp]
    nlinarith [mul_le_mul_of_nonneg_left ha hb]
  rw [abs_le]
  simp only [min_def]
  split_ifs <;> constructor <;> linarith

theorem robustRadius {α d l u : ℝ} (ha : 3 ≤ α)
    (hl : -(1/100) ≤ l ∧ l ≤ 1/100 + 1/3900)
    (hu : -(1/100) ≤ u ∧ u ≤ 1/100 + 1/3900) :
    |(1 - 2 * min 1 (d + (l-u)/α)) - (1 - 2 * min 1 d)| < 1/50 := by
  exact lt_of_le_of_lt (relativeBound ha (by norm_num) hl hu) (by norm_num)

/-- The twelve prototypes are pairwise distinct, even after a 1/50 perturbation. -/
def proto (i j : ℕ) : ℤ :=
  let a := (j + 3 - i/4) % 3
  match i%4 with
  | 0 => if a == 0 then 1 else -1
  | 1 => if a == 0 then 1 else if a == 1 then 0 else -1
  | 2 => if a == 2 then -1 else 1
  | _ => if a == 0 then 0 else if a == 1 then 1 else -1

theorem separated : ∀ i j : Fin 12, i ≠ j →
    ∃ b : Fin 3, 1 ≤ |proto i b - proto j b| := by
  decide +kernel

theorem disjoint {i j : Fin 12} {x : Fin 3 → ℝ}
    (hi : ∀ b : Fin 3, |x b - proto i b| ≤ 1/50)
    (hj : ∀ b : Fin 3, |x b - proto j b| ≤ 1/50) : i = j := by
  by_contra ne
  obtain ⟨b,h⟩ := separated i j ne
  have hr : (1:ℝ) ≤ |(proto i b:ℝ) - proto j b| := by exact_mod_cast h
  have hi' := abs_le.mp (hi b)
  have hj' := abs_le.mp (hj b)
  rcases le_abs.mp hr with h1 | h2 <;> linarith
end Phase

namespace Phase
/-- A symbol of role one makes a twelve-phase implementation of mod five impossible. -/
theorem noFive {A : Type} (m r : A → ℕ) (a : A) (ha : r a = 1)
    (d : ℕ → ℕ) (h : ∀ w : List A, 3 ≤ w.length →
      d (total m w % 12) = total r w % 5) : False := by
  have h₁ := h (List.replicate 12 a) (by simp)
  have h₂ := h (List.replicate 24 a) (by simp)
  simp only [total, List.map_replicate, List.sum_replicate, smul_eq_mul, ha] at h₁ h₂
  have h12 : 12 * m a % 12 = 0 := by omega
  have h24 : 24 * m a % 12 = 0 := by omega
  rw [h12] at h₁
  rw [h24] at h₂
  omega

/-- The only center to the left of position one is the three-letter edge. -/
theorem edgeOnly (n s : ℕ) (hn : 3 ≤ n) (hs : n ≤ s) (hu : s ≤ 4*n) :
    (n = 3 ∧ s = 3) ∨ (1 ≤ s / 4 ∧ s / 4 ≤ n ∧
      (s % 4 ≠ 0 → s / 4 + 1 ≤ n)) := by
  omega

/-- Unperturbed clipped relative log coordinates lie within 1/5000 of their prototype. -/
theorem unperturbedRadius {α d l u : ℝ} (ha : 3 ≤ α)
    (hl : 0 ≤ l ∧ l ≤ 1/3900) (hu : 0 ≤ u ∧ u ≤ 1/3900) :
    |(1 - 2 * min 1 (d + (l-u)/α)) - (1 - 2 * min 1 d)| < 1/5000 := by
  have hl' : -(0:ℝ) ≤ l ∧ l ≤ 0 + 1/3900 := ⟨by linarith, by linarith⟩
  have hu' : -(0:ℝ) ≤ u ∧ u ≤ 0 + 1/3900 := ⟨by linarith, by linarith⟩
  exact lt_of_le_of_lt (relativeBound ha le_rfl hl' hu') (by norm_num)

/-- Appending 4L|G|k copies of any letter preserves finite-group products and
total mass modulo 4L while ensuring length at least three. -/
theorem groupPadNeutral {A G : Type} [Group G] [Fintype G]
    (a : A → G) (m : A → ℕ) (L k : ℕ) (hL : 1 ≤ L) (hk : 1 ≤ k)
    (w : List A) (c : A) :
    let pad := List.replicate (4 * L * Fintype.card G * k) c
    ((w ++ pad).map a).prod = (w.map a).prod ∧
    total m (w ++ pad) % (4 * L) = total m w % (4 * L) ∧
    3 ≤ (w ++ pad).length := by
  intro pad
  refine ⟨?_, ?_, ?_⟩
  · have hpow : (a c) ^ (4 * L * Fintype.card G * k) = 1 := by
      have hmul : 4 * L * Fintype.card G * k = Fintype.card G * (4 * L * k) := by ring
      rw [hmul, pow_mul, pow_card_eq_one, one_pow]
    simp [pad, List.map_append, List.prod_append, List.map_replicate, List.prod_replicate, hpow]
  · have htot : total m (w ++ pad) = total m w + (4 * L) * (Fintype.card G * k * m c) := by
      simp only [pad, total, List.map_append, List.sum_append, List.map_replicate,
        List.sum_replicate, smul_eq_mul]
      ring
    rw [htot, Nat.add_mul_mod_self_left]
  · have hcard : 1 ≤ Fintype.card G := Fintype.card_pos_iff.mpr ⟨1⟩
    have h1 : 1 ≤ L * Fintype.card G := Nat.mul_pos hL hcard
    have h2 : 1 ≤ L * Fintype.card G * k := Nat.mul_pos h1 hk
    simp only [pad, List.length_append, List.length_replicate]
    have h3 : 4 * L * Fintype.card G * k = 4 * (L * Fintype.card G * k) := by ring
    omega

/-- Any group homomorphism factoring through total mass modulo period has exponent dividing period. -/
theorem periodExponent {A G : Type} [Group G] (y : List A → G)
    (mul : ∀ u v, y (u ++ v) = y u * y v)
    (one : y [] = 1)
    (m : A → ℕ) (period : ℕ) (d : ℕ → G)
    (h : ∀ w, d (total m w % period) = y w)
    (w : List A) : y w ^ period = 1 := by
  have hrep : ∀ n : ℕ, y ((List.replicate n w).flatten) = y w ^ n ∧
      total m ((List.replicate n w).flatten) = n * total m w := by
    intro n
    induction n with
    | zero => simp [one, total]
    | succ n ih =>
      constructor
      · simp only [List.replicate_succ, List.flatten_cons, mul, ih.1, pow_succ']
      · simp only [List.replicate_succ, List.flatten_cons, total, List.map_append, List.sum_append]
        change total m w + total m ((List.replicate n w).flatten) = (n + 1) * total m w
        rw [ih.2]; ring
  have h0 := h []
  rw [one] at h0
  have hp := h ((List.replicate period w).flatten)
  rw [(hrep period).1, (hrep period).2] at hp
  simp only [total, List.map_nil, List.sum_nil, Nat.zero_mod] at h0
  rw [Nat.mul_mod_right] at hp
  rw [← hp, h0]

/-- Congruence sufficiency for Theorem 4.2: compatible four-mass tables determine
binary parity through the folded phase min(S mod 4, 4 - S mod 4). -/
theorem fourMassParity {A : Type} (m r : A → ℕ) (g : ℕ)
    (hg : g = 1 ∨ g = 2)
    (hdvd : ∀ a, g ∣ m a)
    (hcong : ∀ a, (m a / g) % 2 = r a % 2)
    (w : List A) :
    let s := total m w % 4
    let folded := min s (4 - s)
    (if g = 1 then (if folded = 1 then 1 else 0)
     else (if folded = 2 then 1 else 0)) = total r w % 2 := by
  have hsum : g ∣ total m w ∧ (total m w / g) % 2 = total r w % 2 := by
    induction w with
    | nil => simp [total]
    | cons a w ih =>
      obtain ⟨k1, hk1⟩ := hdvd a
      obtain ⟨k2, hk2⟩ := ih.1
      have htot : total m (a :: w) = g * (k1 + k2) := by
        change m a + total m w = g * (k1 + k2)
        rw [hk1, hk2]; ring
      have hpos : 0 < g := by rcases hg with rfl | rfl <;> omega
      refine ⟨⟨k1 + k2, htot⟩, ?_⟩
      rw [htot, Nat.mul_div_right _ hpos]
      have ha := hcong a
      rw [hk1, Nat.mul_div_right _ hpos] at ha
      have hw := ih.2
      rw [hk2, Nat.mul_div_right _ hpos] at hw
      change (k1 + k2) % 2 = (r a + total r w) % 2
      omega
  obtain ⟨⟨k, hk⟩, hpar⟩ := hsum
  have hpos : 0 < g := by rcases hg with rfl | rfl <;> omega
  rw [hk, Nat.mul_div_right _ hpos] at hpar
  rcases hg with rfl | rfl
  · dsimp only; rw [hk]; simp only [Nat.one_mul, ↓reduceIte]; split_ifs <;> omega
  · dsimp only; rw [hk]; simp only [OfNat.ofNat_ne_one, ↓reduceIte]; split_ifs <;> omega

/-- Bayes cross-entropy lower bound under a feature collision (WS1):
for any real logit l, log(1 + exp l) + log(1 + exp(-l)) >= 2 log 2,
so any weighted collision with masses q0, q1 >= 0 incurs loss at least 2 min(q0, q1) log 2. -/
theorem collisionRiskLowerBound (l q0 q1 : ℝ) (hq0 : 0 ≤ q0) (hq1 : 0 ≤ q1) :
    2 * min q0 q1 * Real.log 2 ≤
      q0 * Real.log (1 + Real.exp l) + q1 * Real.log (1 + Real.exp (-l)) := by
  have h1 : 0 < 1 + Real.exp l := by positivity
  have h2 : 0 < 1 + Real.exp (-l) := by positivity
  have hge1 : 1 ≤ 1 + Real.exp l := by linarith [Real.exp_pos l]
  have hge2 : 1 ≤ 1 + Real.exp (-l) := by linarith [Real.exp_pos (-l)]
  have hlog1 : 0 ≤ Real.log (1 + Real.exp l) := Real.log_nonneg hge1
  have hlog2 : 0 ≤ Real.log (1 + Real.exp (-l)) := Real.log_nonneg hge2
  have hprod : (4 : ℝ) ≤ (1 + Real.exp l) * (1 + Real.exp (-l)) := by
    have hmul : Real.exp l * Real.exp (-l) = 1 := by rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]
    have hsq : 0 ≤ (Real.exp l - 1) ^ 2 := sq_nonneg _
    have ham : (2 : ℝ) ≤ Real.exp l + Real.exp (-l) := by
      have hp := Real.exp_pos l
      nlinarith [mul_le_mul_of_nonneg_left hsq (le_of_lt (Real.exp_pos (-l))), hmul]
    nlinarith [hmul]
  have hsum : 2 * Real.log 2 ≤ Real.log (1 + Real.exp l) + Real.log (1 + Real.exp (-l)) := by
    rw [← Real.log_mul (ne_of_gt h1) (ne_of_gt h2)]
    have h4 : (2 : ℝ) * Real.log 2 = Real.log 4 := by
      have : (4 : ℝ) = 2 ^ 2 := by norm_num
      rw [this, Real.log_pow]; ring
    rw [h4]
    exact Real.log_le_log (by norm_num) hprod
  have hm0 : min q0 q1 ≤ q0 := min_le_left _ _
  have hm1 : min q0 q1 ≤ q1 := min_le_right _ _
  have hmn : 0 ≤ min q0 q1 := le_min hq0 hq1
  nlinarith [mul_le_mul_of_nonneg_right hm0 hlog1, mul_le_mul_of_nonneg_right hm1 hlog2,
    mul_le_mul_of_nonneg_left hsum hmn]

/-- Reversed cross-control obstruction: with L=5 (20 phases), a symbol of role 1
rules out recognizing sums modulo 3 on all words of length at least three. -/
theorem noThreeMod20 {A : Type} (m r : A → ℕ) (a : A) (ha : r a = 1)
    (d : ℕ → ℕ) (h : ∀ w : List A, 3 ≤ w.length →
      d (total m w % 20) = total r w % 3) : False := by
  have h₁ := h (List.replicate 20 a) (by simp)
  have h₂ := h (List.replicate 40 a) (by simp)
  simp only [total, List.map_replicate, List.sum_replicate, smul_eq_mul, ha] at h₁ h₂
  have h20 : 20 * m a % 20 = 0 := by omega
  have h40 : 40 * m a % 20 = 0 := by omega
  rw [h20] at h₁
  rw [h40] at h₂
  omega

/-- Negative control obstruction for learned period selection L in {3, 5}:
neither 12 phases nor 20 phases can compute sums modulo 7 when a role-1 symbol exists. -/
theorem noSevenMod12Or20 {A : Type} (m r : A → ℕ) (a : A) (ha : r a = 1)
    (P : ℕ) (hP : P = 12 ∨ P = 20)
    (d : ℕ → ℕ) (h : ∀ w : List A, 3 ≤ w.length →
      d (total m w % P) = total r w % 7) : False := by
  rcases hP with rfl | rfl
  · have h₁ := h (List.replicate 12 a) (by simp)
    have h₂ := h (List.replicate 24 a) (by simp)
    simp only [total, List.map_replicate, List.sum_replicate, smul_eq_mul, ha] at h₁ h₂
    have h12 : 12 * m a % 12 = 0 := by omega
    have h24 : 24 * m a % 12 = 0 := by omega
    rw [h12] at h₁; rw [h24] at h₂; omega
  · have h₁ := h (List.replicate 20 a) (by simp)
    have h₂ := h (List.replicate 40 a) (by simp)
    simp only [total, List.map_replicate, List.sum_replicate, smul_eq_mul, ha] at h₁ h₂
    have h20 : 20 * m a % 20 = 0 := by omega
    have h40 : 40 * m a % 20 = 0 := by omega
    rw [h20] at h₁; rw [h40] at h₂; omega

/-- Pigeonhole palette obstruction: if a B-mass palette is applied to an alphabet
surjecting onto Fin K with B < K, two symbols with distinct roles must share a mass,
producing equal-length, equal-mass length-3 words with distinct mod-K sums. -/
theorem pigeonholeMassObstruction {A : Type} (B K : ℕ) (hBK : B < K)
    (m : A → Fin B) (r : A → Fin K) (hsurj : Function.Surjective r) :
    ∃ u v : List A, u.length = 3 ∧ v.length = 3 ∧
      total (fun a => (m a).val + 1) u = total (fun a => (m a).val + 1) v ∧
      total (fun a => (r a).val) u % K ≠ total (fun a => (r a).val) v % K := by
  choose inv hinv using hsurj
  have hlt : Fintype.card (Fin B) < Fintype.card (Fin K) := by simpa using hBK
  obtain ⟨c1, c2, hne, heq⟩ := Fintype.exists_ne_map_eq_of_card_lt (fun c : Fin K => m (inv c)) hlt
  refine ⟨[inv c1, inv c1, inv c1], [inv c1, inv c1, inv c2], rfl, rfl, ?_, ?_⟩
  · simp only [total, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, heq]
  · simp only [total, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, hinv]
    intro hsum
    have hmod : Nat.ModEq K (c1.val + (c1.val + c1.val)) (c1.val + (c1.val + c2.val)) := by
      simpa [Nat.ModEq] using hsum
    have h12 : Nat.ModEq K c1.val c2.val :=
      Nat.ModEq.add_left_cancel' c1.val (Nat.ModEq.add_left_cancel' c1.val hmod)
    rw [Nat.ModEq, Nat.mod_eq_of_lt c1.isLt, Nat.mod_eq_of_lt c2.isLt] at h12
    exact Fin.val_ne_of_ne hne h12

/-- Generalized discrete phase record for arbitrary phase count P = 4L. -/
structure RecordP where
  phases : ℕ
  modulus : ℕ
  scale : ℕ
  letters : List (ℕ × ℕ)
  target : List ℕ
  decision : List ℕ

def validP (d : RecordP) : Bool :=
  decide (0 < d.phases) &&
  decide (0 < d.modulus) &&
  decide (d.letters.length = 16) && decide (d.decision.length = d.phases) &&
  decide (d.target.length = d.modulus) &&
  decide (d.modulus ∣ d.phases) &&
  d.letters.all (fun p => (p.1 * d.scale) % d.modulus == p.2 % d.modulus) &&
  (List.range d.phases).all (fun i =>
    entry d.decision i == entry d.target ((i * d.scale) % d.modulus))

def CorrectP (d : RecordP) : Prop :=
  ∀ w : List (ℕ × ℕ), (∀ p ∈ w, p ∈ d.letters) →
    entry d.decision (total Prod.fst w % d.phases) =
      entry d.target (total Prod.snd w % d.modulus)

theorem validPSound {d : RecordP} (h : validP d = true) : CorrectP d := by
  simp only [validP, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true,
    beq_iff_eq, List.mem_range] at h
  obtain ⟨⟨⟨⟨⟨⟨⟨hP, _⟩, _⟩, _⟩, _⟩, dvd⟩, letters⟩, rows⟩ := h
  intro w hw
  have sum : (total Prod.fst w * d.scale) % d.modulus =
      total Prod.snd w % d.modulus := by
    induction w with
    | nil => simp [total]
    | cons p w ih =>
      have hp := letters p (hw p (by simp))
      have ht := ih (fun a ha => hw a (by simp [ha]))
      simp only [total, List.map_cons, List.sum_cons, Nat.add_mul] at *
      rw [Nat.add_mod, hp, ht, ← Nat.add_mod]
  rw [rows _ (Nat.mod_lt _ hP)]
  have red : Nat.ModEq d.modulus (total Prod.fst w % d.phases) (total Prod.fst w) :=
    (Nat.mod_modEq _ _).of_dvd dvd
  have eq : ((total Prod.fst w % d.phases) * d.scale) % d.modulus =
      (total Prod.fst w * d.scale) % d.modulus := red.mul_right _
  rw [eq, sum]

theorem collectionPSound (ds : List RecordP) (h : ds.all validP = true) :
    ∀ d ∈ ds, CorrectP d := by
  intro d hd
  exact validPSound (List.all_eq_true.mp h d hd)
end Phase
