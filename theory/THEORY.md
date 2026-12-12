# Spatiotemporal Element Theory (SET)

## 1. Philosophy — Why a New Paradigm?

### The T-1000 Inspiration
In *Terminator 2*, the T-1000 is a liquid-metal entity where **every droplet is
both memory and processor**. There is no separate "brain" and "body" — the
entire mass thinks, remembers, and acts. This project asks:

> **Can we build a computational substrate where identical elements collectively
> store and process information by exploiting time, space, and internal state
> — without a central controller?**

### What existing paradigms miss

| Paradigm | Limitation |
|---|---|
| von Neumann | Memory and processor are separated; bottleneck |
| ANN / Deep Learning | Information lives only in weights; neurons are stateless during inference |
| Spiking Neural Networks | Temporal coding exists, but topology is static; routing is fixed |
| Cellular Automata | Elements have state, but signals are synchronous and local |

**SET combines all four information channels simultaneously:**
1. Temporal coding (Δt between signals)
2. Routing order (which elements a signal visits)
3. Element internal state (each element holds a value)
4. Dynamic topology (connections can change)

---

## 2. The Element Model

### 2.1 Definition of a Spatiotemporal Element (STE)

An element `e_i` is defined by the tuple:

```
e_i = (s_i, θ_i, C_i, h_i, pos_i)
```

where:
- `s_i ∈ R`    : internal state (analog value, like a capacitor charge)
- `θ_i ∈ R`    : threshold for firing/activation
- `C_i ⊂ E`    : current set of connected elements (dynamic)
- `h_i : list` : history buffer — recent signal arrival times
- `pos_i ∈ R^d` : spatial position (2D or 3D)

### 2.2 Signal Model

A signal from element `e_j` to element `e_i` is:

```
sig(j→i) = (v_j, t_send, t_arrive, route)
```

where:
- `v_j`      : value carried (derived from sender's state)
- `t_send`   : time the signal was emitted
- `t_arrive` : time the signal arrives (= t_send + propagation_delay(j,i))
- `route`    : ordered list of elements the signal has traversed

**Propagation delay** is a function of spatial distance:
```
delay(j, i) = ||pos_j - pos_i|| / c_signal + noise
```

### 2.3 State Update Rule

When element `e_i` receives signal `sig(j→i)`:

```python
# 1. Temporal integration — timing matters
dt = t_arrive - h_i[-1]  # time since last received signal
temporal_weight = f_temporal(dt)  # e.g., exp(-dt/tau) or resonance

# 2. Route-based modulation — where the signal has been matters
route_weight = f_route(sig.route, e_i.memory)

# 3. State update
s_i += temporal_weight * route_weight * v_j

# 4. Firing condition
if s_i > θ_i:
    emit signals to C_i
    s_i *= decay_factor  # partial reset, NOT full reset
    θ_i = adapt_threshold(θ_i, firing_rate)  # homeostatic
```

Key differences from neurons:
- **No full reset** — the element retains partial state after firing
- **Route awareness** — the element knows WHERE a signal came from (path history)
- **Threshold adaptation** — prevents runaway or dead elements

### 2.4 Dynamic Topology

Connections `C_i` change based on:

```python
# Hebbian-like: strengthen/create connections between co-active elements
if e_i.fired and e_j.fired and |t_i - t_j| < window:
    if e_j not in C_i:
        C_i.add(e_j)  # new connection born
    strength(i,j) += Δw

# Pruning: remove weak/unused connections
for j in C_i:
    strength(i,j) *= decay
    if strength(i,j) < threshold:
        C_i.remove(j)
```

This is how the "liquid metal" reconfigures — connections form and dissolve
based on usage patterns, like T-1000's body reshaping.

---

## 3. Information Capacity Analysis

### 3.1 Four Channels of Information

For N elements, the theoretical information capacity comes from:

| Channel | Capacity (bits) | Description |
|---|---|---|
| **Internal State** | N × b | Each element stores b bits of analog state |
| **Temporal Coding** | O(N² × T/Δt_min) | Timing patterns between all pairs |
| **Routing Order** | O(N!) | Permutations of signal paths |
| **Topology** | O(2^(N²)) | Which connections exist |

**Combined capacity** scales super-exponentially with N, far exceeding any
single-channel encoding.

### 3.2 Practical Information Measure

We define the **Spatiotemporal Information Content (STIC)** as:

```
STIC = H(S) + H(T|S) + H(R|S,T) + H(G|S,T,R)
```

where:
- H(S) = entropy of internal states
- H(T|S) = conditional entropy of timing patterns given states
- H(R|S,T) = conditional entropy of routes given states and timing
- H(G|S,T,R) = conditional entropy of topology given everything else

---

## 4. Computation Primitives

### 4.1 Memory Storage
Information is stored as a **spatiotemporal pattern** — a specific combination
of element states, timing relationships, and connection topology. Recall is
pattern completion: a partial cue activates the full pattern.

### 4.2 Computation via Signal Routing
Different computations emerge from different routing patterns through the same
elements. The same set of 10 elements can perform AND, OR, XOR etc. depending
on which order and timing signals traverse them.

### 4.3 Self-Organization
No external controller assigns roles. Elements self-organize through:
- Activity-dependent connection changes
- Threshold adaptation
- Spatial movement (optional — elements can drift)

---

## 5. Research Questions (Phase 0)

1. **Information Capacity**: How much information can N elements actually store
   using all four channels? (vs. theoretical maximum)
2. **Computation Universality**: Can SET perform arbitrary computation?
   Is it Turing-complete?
3. **Scaling Laws**: How does capability scale with N?
4. **Robustness**: If elements are destroyed, how gracefully does the system
   degrade? (T-1000 can be damaged and still function)
5. **Efficiency**: Is SET more efficient than neural networks for certain
   tasks?
6. **Emergence**: What computational capabilities emerge spontaneously in
   large-scale SET systems?
