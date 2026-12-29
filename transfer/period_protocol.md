# Period double dissociation, learned period selection, and pigeonhole control

Five experimental arms in `transfer/period/` test the general-$L$ capacity and
boundary theorem ($L \ge 3$), the four-mass pigeonhole obstruction, and
discrete period selection from terminal labels on words of length $3$ to $40$.

* **Paired tasks (`L3`, `L5`, `shared`, `parallel`):** five moduli
  $K \in \{2, 3, 4, 5, 7\}$, eight fresh seeds per modulus
  (`980000 + 100*K + i`, $i \in \{0,\dots,7\}$), 40 fits per arm (160 fits).
  All four arms share the exact 40 training tapes (verified by SHA-256 tape
  digests). For $K \in \{2,3,4\}$, each of the 16 opaque symbols receives a
  balanced role in $\{0,\dots,K-1\}$. For $K \in \{5,7\}$, the 16 symbols
  receive the four nonzero generators $\{1,2,3,4\}$ (four symbols each), so
  all $K$ output classes remain reachable on words of length $n \ge 3$ without
  triggering the four-mass pigeonhole obstruction ($B=4 < K$).
* **Fixed-period arms:** `L3` fixes $L=3$ (12 phases, left boundary guard) and
  `L5` fixes $L=5$ (20 phases, left boundary guard). Theorem 4.1 predicts
  $K \in \{2,3,4\}$ pass and $K \in \{5,7\}$ fail for `L3`, whereas
  $K \in \{2,4,5\}$ pass and $K \in \{3,7\}$ fail for `L5`.
* **Learned-period arms ($L \in \{3, 5\}$):**
  - `shared`: one shared mass-logit table $\eta \in \mathbb R^{16\times 4}$,
    candidate readers $\psi_3, \psi_5$, and categorical period logits
    $\gamma \in \mathbb R^2$, minimizing $\mathbb E_{L \sim q(\gamma), m \sim p(\eta)}[\mathcal L]$
    by exact joint marginalization.
  - `parallel`: non-starving parallel candidate branches $(\eta_L, \psi_L)$ for
    $L \in \{3, 5\}$ trained on the exact same terminal-label tape, with
    categorical period logits $\gamma$ minimizing $\sum_L q_L(\gamma)\mathbb E_{m\sim p(\eta_L)}[\mathcal L_L]$.
* **Pigeonhole control (`pigeonhole`):** eight $L=5$ fits (`950500..950507`) on
  five-role modulo-5 sums ($r_v \in \{0,1,2,3,4\}$), empirically confirming the
  four-mass pigeonhole obstruction ($0/8$ certified, $8/8$ short counterexamples).

Verification commands (from repository root):

~~~sh
python3 transfer/certify_period.py --numeric
python3 transfer/export_period.py
(cd transfer && shasum -a 256 -c period.sha256)
~~~
