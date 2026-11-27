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
python bb84_sim.py run --distance 80 --decoy             # add decoy states
python bb84_sim.py run --distance 80 --naive --eve pns   # Eve's PNS attack vs. a naive analysis
python bb84_sim.py attack --distance 80                  # PNS attack showcase (6 scenarios)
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
BB84 | 10 km fiber (2.1 dB loss) | mu = 0.0161 | 50,000,000 pulses
  QBER        3.81%
  Raw key     10,219 bits
  Secret key  2,269 bits  (keys match)
  Key rate    90.8 bits/s  (4.54e-05 bits/pulse, theory 5.55e-05)
```

* **QBER**: the error rate between Alice's and Bob's bits. Above ~11%, no key
  is possible.
* **Raw key**: the bits left after sifting and error sampling, before any
  clean-up.
* **Secret key**: what's left after error correction and privacy
  amplification. This is the real output.
* **Key rate**: secret bits per second. The simulation should land a little
  below the theory value because of fixed overheads in a short run.

Add `--verbose` (or `-v`) to see the full stage-by-stage breakdown: where the
clicks came from, the Cascade leakage, the security bounds, and the
ideal-decoy target.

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
| `--decoy` | add vacuum + weak decoy states | about 3.5× the range of no-decoy GLLP |
| `--nu`, `--decoy-probs` | weak decoy intensity (default 0.1); signal/weak/vacuum mix (default 0.8,0.1,0.1) | |
| `--naive` | INSECURE analysis that treats every pulse as a single photon | for attack demos only |
| `--eve pns` | put the photon-number-splitting eavesdropper on the line | |

If you see `Final key: 0 bits`, the distance is either beyond the maximum or
too few pulses were sent. Try `--pulses 2e8`.

---

## 5. Code map, in the order data flows

| File | What it does |
|---|---|
| `bb84_sim.py` | The command-line program you run. It parses flags, runs the simulation, prints results, and makes plots. |
| `qkd/params.py` | **All the settings** live here, grouped as Source, Fiber, Receiver and Protocol. The hardware presets are at the bottom. |
| `qkd/source.py` | Alice: random bits, random bases, and a random photon number per pulse. |
| `qkd/channel.py` | The fiber: randomly drops photons based on loss. |
| `qkd/eve.py` | Eve's photon-number-splitting attack, which replaces the fiber. |
| `qkd/decoy.py` | Decoy-state bounds on single-photon yield and error rate. |
| `qkd/receiver.py` | Bob: picks a basis, works out which detectors click, and adds dark counts, dead time and afterpulses. |
| `qkd/bb84.py` | Runs the whole thing: quantum phase → sifting → QBER → Cascade → verify → privacy amp. Produces the printed summary. |
| `qkd/postprocessing.py` | The classical algorithms: Cascade error correction and Toeplitz hashing. |
| `qkd/theory.py` | The textbook formulas, used to check the simulation and to pick the best μ. |
| `tests/test_bb84.py` | Quick checks that everything behaves. |

---

## 6. Decoy states and Eve's PNS attack

**The attack (`--eve pns`).** Eve measures how many photons are in each pulse
without disturbing the encoding. From every multi-photon pulse she keeps one
photon and sends the rest to Bob over a *lossless* line. She blocks
single-photon pulses, because she can't split them. She tunes the blocking so
that Bob's gain and QBER look exactly like an honest fiber. After the bases are
announced, she measures her photons and knows those bits perfectly, without
causing a single error.

**Defense 1, GLLP (default).** Assume the worst: every multi-photon pulse Alice
sent was detected and is known to Eve. Privacy amplification removes that
fraction. This is secure, but at long distance almost every detection *could*
be multi-photon, so the key drops to zero at about 40 km (GYS hardware).

**Defense 2, decoy states (`--decoy`).** Alice randomly sends some pulses at
other intensities: a weak decoy (ν = 0.1) and vacuum. Eve sees only the photon
count, so she can't tell decoys from signals. Her blocking is tuned for the
signal intensity, which makes the decoy gains come out wrong. From the gains
measured at each intensity, Alice and Bob bound the single-photon yield Y1 and
error rate e1, using the vacuum + weak formulas from Ma, Qi, Zhao & Lo (2005).
With no Eve, this certifies about 60% of detections as single-photon and the
range reaches about 140 km. Under a full PNS attack the certified fraction
drops to 0, so no key is produced and Eve gets nothing.

**Showcase.** `python bb84_sim.py attack --distance 80` prints:

| Analysis | With Eve | What happens |
|---|---|---|
| naive | yes | Same gain and QBER as without Eve, but Eve knows ~100% of the "secret" key |
| GLLP | yes | No key at 80 km, so nothing leaks |
| decoy | no | Secure key, ~60% certified single-photon |
| decoy | yes | Attack detected: the decoy gains show the missing single photons, so no key |

At short distance (`--distance 20`), Eve can only attack part of the traffic.
The decoy analysis certifies fewer single photons, and privacy amplification
shrinks the key to match.

The "Eve knows" numbers are hidden ground truth: Alice and Bob never see them.
They're there so you can check that each security analysis really protects the
key.

**References:** Gobby, Yuan & Shields, APL 84, 3762 (2004) for the `gys`
hardware numbers. Lo, Ma & Chen, PRL 94, 230504 (2005) for the key-rate formulas.
Ma, Qi, Zhao & Lo, PRA 72, 012326 (2005) for the vacuum + weak decoy bounds.
Brassard, Lütkenhaus, Mor & Sanders, PRL 85, 1330 (2000) for the PNS attack.
