# BB84 QKD Simulator: Lossy Fiber

This simulates the BB84 quantum key distribution protocol between **Alice** and
**Bob** over a realistic optical fiber. It goes from laser pulses to a final
shared secret key. You give it a distance, and it tells you how much secret key
you get.

---

## 1. Quick start

```
python bb84_sim.py run --distance 10
```

That's it. Change `10` to any fiber length in km.

Other things to try:

```
python bb84_sim.py run --distance 50 --preset snspd       # better detectors
python bb84_sim.py run --distance 30 --pulses 2e8         # more pulses, for long distances
python bb84_sim.py sweep --max-distance 30 --plot out.png # key rate vs distance, as a graph
python bb84_sim.py run -h                                 # list every option
python tests/test_bb84.py                                 # sanity tests
```

You only need `numpy` and `matplotlib`.

---

## 2. What happens in one run

```
 Alice                 Fiber                  Bob
 ─────                 ─────                  ───
 laser pulse  ───►  photons get lost   ───►  detectors click (or don't)
 random bit         (more km = more loss)    random measurement basis
 random basis
                                                  │
              ◄──── public classical channel ────►┘
              1. Sifting:          keep only rounds where bases matched
              2. Error estimation: compare a sample to measure the error rate (QBER)
              3. Error correction: fix Bob's errors (Cascade)
              4. Verification:     check the keys now match (hash)
              5. Privacy amp.:     shrink the key to remove anything Eve might know
                                                  │
                                         final secret key
```

### Why each piece matters

* **The laser isn't a perfect single-photon source.** Each pulse holds a
  *random* number of photons (Poisson with average **μ**, e.g. 0.02). Most
  pulses are empty. A few contain 2+ photons, and those are a security hole:
  Eve can split one off (the PNS attack). The simulation therefore treats
  every multi-photon pulse as compromised.
* **Fiber loses light exponentially.** About 0.2 dB/km means roughly 1% of
  photons survive 100 km. Connectors and splices add a bit more loss.
* **Detectors are imperfect.** They:
  * miss most photons (the efficiency is 4.5% to 85%, depending on preset);
  * sometimes click with no photon at all (*dark counts*);
  * send a photon to the wrong detector a few % of the time (*misalignment*);
  * go blind for a while after each click (*dead time*);
  * sometimes click again by themselves (*afterpulsing*).
* **As distance grows, real signal shrinks but noise stays the same.**
  Eventually the dark counts dominate, the error rate climbs, and the key rate
  drops to zero. That point is the maximum distance.

---

## 3. Reading the output

```
 Detections    : 22,500   gain Q = 4.5000e-04   (theory 4.4921e-04)
```
How many pulses made Bob click. **Gain Q** = clicks per pulse sent. The theory
value is a sanity check, and the two should be close.

```
   double clicks 0, dark-only 90, afterpulse 0
   from multi-photon pulses (hidden): 309 (1.4%)
```
Where the clicks came from. The "hidden" line is something only the simulator
knows. It shows how many detections came from pulses that Eve could have
attacked.

```
 Sifted        : 11,355   sample 1,136   raw key 10,219
```
About half the clicks survive sifting (where the bases matched). About 10% of
those are revealed publicly to estimate errors and then thrown away. The rest
is the **raw key**.

```
 QBER          : est 0.0282   true 0.0381   (theory 0.0348)
```
**Quantum bit error rate**: the fraction of raw-key bits where Alice and Bob
disagree. "est" comes from the public sample. "true" is the actual value, which
only the simulator knows. Above ~11% no key is possible.

```
 Cascade       : leaked 2,705 bits, f_EC = 1.134, residual errors 0, verified=True
```
Error correction. Fixing the errors means revealing some information publicly
("leaked"). **f_EC** is how wasteful that was compared to the theoretical
minimum, where 1.0 is perfect and ~1.1–1.2 is typical.

```
 Privacy amp.  : Delta_multi <= 0.286, e1 <= 0.0533
```
The security bookkeeping. **Delta** is the worst-case fraction of the key that
came from multi-photon pulses, which Eve may know completely. **e1** is the
error-rate bound used to estimate how much Eve might know about the rest.

```
 Final key     : 2,269 bits   keys match = True
 Key rate      : 4.5380e-05 bits/pulse  = 90.76 bits/s
   theory GLLP : 5.5543e-05 bits/pulse (asymptotic)
   ideal decoy : 1.1446e-04 bits/pulse (asymptotic target)
```
The result. **GLLP** is the theoretical rate for this setup, and the
simulation lands a bit below it because of fixed overheads in a short run.
**Ideal decoy** is what decoy states should get you, which is the next step.

---

## 4. The settings that matter most

| Flag | Meaning | Effect |
|---|---|---|
| `--distance` | fiber length (km) | the main knob |
| `--mu` | average photons per pulse (`auto` = best value) | higher = more clicks, but more multi-photon pulses for Eve |
| `--pulses` | how many pulses to send | more = more key and less statistical noise; needed at long distance |
| `--preset` | `gys` (2004 benchmark), `ingaas`, `snspd` | the overall hardware quality |
| `--alpha` | fiber loss (dB/km) | ~0.2 standard, ~0.16 ultra-low-loss |
| `--eta-det` | detector efficiency | higher = more distance |
| `--dark` | dark count probability per gate | lower = more distance |
| `--ed` | misalignment error | adds directly to the QBER |
| `--dead-time`, `--afterpulse` | detector recovery effects | matter at short distance or high click rates |

If you see `Final key: 0 bits`, the distance is either beyond the maximum or
too few pulses were sent. Try `--pulses 2e8`.

---

## 5. Code map, in the order data flows

| File | What it does |
|---|---|
| `bb84_sim.py` | The command-line program you run. It parses flags, runs the simulation, prints results, and makes plots. |
| `qkd/params.py` | **All the settings** live here, grouped as Source, Fiber, Receiver and Protocol. The hardware presets are at the bottom. |
| `qkd/source.py` | Alice: random bits, random bases, and a random photon number per pulse. |
| `qkd/channel.py` | The fiber: randomly drops photons based on loss. **Eve will go here.** |
| `qkd/receiver.py` | Bob: picks a basis, works out which detectors click, and adds dark counts, dead time and afterpulses. |
| `qkd/bb84.py` | Runs the whole thing: quantum phase → sifting → QBER → Cascade → verify → privacy amp. Produces the printed summary. |
| `qkd/postprocessing.py` | The classical algorithms: Cascade error correction and Toeplitz hashing. |
| `qkd/theory.py` | The textbook formulas, used to check the simulation and to pick the best μ. |
| `tests/test_bb84.py` | Quick checks that everything behaves. |

---

## 6. What's next

* **Decoy states.** Alice randomly mixes in pulses with different μ values.
  Comparing click rates across intensities lets her detect a PNS attack and
  tighten the security bound, which roughly triples the reachable distance.
  The source already supports multiple intensities (`SourceParams.intensities`).
* **Eve's PNS attack.** Add a new class in `qkd/channel.py` that replaces the
  fiber: it keeps one photon from each multi-photon pulse and blocks
  single-photon pulses. Plug it in with `BB84Simulation(params, channel=Eve(...))`.

**References:** Gobby, Yuan & Shields, APL 84, 3762 (2004) for the `gys`
hardware numbers. Ma, Qi, Zhao & Lo, PRA 72, 012326 (2005) for the key-rate
formulas.
