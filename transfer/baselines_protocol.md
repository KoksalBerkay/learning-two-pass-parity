# Standard GRU and 2-Layer Causal Transformer Baselines

`transfer/baselines.py` trains standard pure-NumPy sequence baselines on the
exact same 12 binary fair-IID and 12 opaque 16-symbol advancing-support
60,000-label training tapes (1,500 Adam steps, batch size 40, lr 0.003, unit
gradient-norm clipping) used in Section 6:

* **1-layer GRU:** hidden width $h=8$ on binary parity (433 parameters) and
  $h=16$ on opaque 16-symbol parity (1,857 parameters). Evaluated on all ten
  long IID lengths ($223\text{--}3{,}584$ binary; $191\text{--}3{,}072$ opaque)
  plus exhaustive short-word counterexample checks ($n\in\{3,4,5,6\}$ binary;
  all $16^3=4{,}096$ length-3 words opaque).
* **2-layer causal Transformer:** Pre-LN, sinusoidal absolute positional
  encoding, $d=16$, 2 attention heads, $d_{\mathrm{ff}}=32$ (4,401 parameters
  binary; 4,625 opaque). Evaluated on six long IID lengths ($223\text{--}896$
  binary; $191\text{--}768$ opaque) plus the same exhaustive short-word
  counterexample checks.

Verification commands (from repository root):

~~~sh
python3 transfer/baselines.py --check
python3 transfer/baselines.py --verify-grad
~~~
