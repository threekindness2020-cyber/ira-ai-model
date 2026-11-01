# Architecture — the target, and what was rejected

Two halves, because they fail for different reasons: the **model** (what she is made of) and the
**harness** (what she is wrapped in). The old repo's own evidence says the harness is in better shape
than the model, so the model goes first.

---

## Part 1 — The model

### The one fact that decides the order of work

Measured 2026-10-28 and re-confirmed 2026-11-01: the committed unified checkpoint scores **5.6396**
on held-out text. The uniform floor — a model that has learned nothing — is **5.6419**. A bigram, a
table that predicts each character from the one before it, scores **2.5978**.

So the model is not "nearly working". It is at the floor, and **three nats worse than counting
adjacent pairs**. Every architectural question below is subordinate to one acceptance bar:

> **`signal_vs_bigram > 0`.** A model earns its parameters by beating a table of pairs. Until it
> does, adding capacity, sparsity or a new block type is spending on the wrong axis.

This is not a private opinion. The public post-mortems at this scale say the same thing: a 2.7B-total
MoE trained on 5.4B tokens performs like a good dense model in the 300–600M class, and its author's
own reading is that "the gap to SmolLM2-class numbers is three orders of magnitude of data, not
architecture" (NanoColibri / Hybernation write-up, Hugging Face blog, 2026-07-29). Architecture is a
multiplier on data and recipe; it is not a substitute for them.

### What the field converged on for small dense models — adopt all of it

Read from three working 2024–2026 small-model projects rather than from marketing pages
(HobbyLM architecture notes; `JohnEnev/modern-llm` V1→V3 series; Trinity-Large write-up):

| component | choice | why |
|---|---|---|
| norm | pre-norm **RMSNorm** | cheaper than LayerNorm, standard, no mean to compute |
| position | **RoPE** | relative, extrapolates, no learned table to blow up |
| FFN | **SwiGLU** | better loss per parameter than GELU at equal width |
| embeddings | **tied** input/output | saves a whole vocab×d matrix at small scale |
| attention | **GQA** (fewer KV heads than query heads) | 4–8x smaller KV cache at a small quality cost |
| attention detail | **per-head QK-norm, applied before RoPE** | removes attention logit blow-up; cheap |
| tokenizer | **byte-level BPE** | no OOV, handles Indic scripts and code |
| optimiser | **Muon on 2-D and 3-D matrices, AdamW on embeddings/head** | the recipe both Trinity and HobbyLM landed on; larger critical batch size, better sample efficiency |
| init/HP transfer | **muP** | tune on a small proxy, transfer the LR and init scales; Trinity's 17T-token run had zero loss spikes with it |

The old repo already has RoPE, RMSNorm, SwiGLU, GQA, Muon (`ira/training/muon.py`), MLA and an
ablation harness (`ira/training/ab_arch.py`). So most of this is *already there and unmeasured* —
which is a different and much cheaper problem than "we need a new architecture". Stage 3 is
therefore mostly **turning on what exists and proving it against the bar**, not writing new blocks.

### What is deliberately NOT in stage 3 — and the condition for revisiting

**Sparse MoE.** Fine-grained experts, one always-on shared expert, sigmoid gating, aux-loss-free
balancing (bias nudge per step, DeepSeek-V3 style) is genuinely the modern small-model recipe — both
HobbyLM (36 experts, top-6, first layer dense) and NanoColibri (64 experts × 512, top-2, 2048-wide
shared expert) use it. It is also the wrong next move here: a model at the uniform floor has nothing
for experts to specialise in, and MoE multiplies parameters by 4–20x to buy a loss improvement that
a working recipe would deliver for free. **Revisit when a dense model clears the bigram bar**, and
then in this order: shared expert first, then fine-grained routed experts, then balancing.

One lesson worth carrying even so, from the NanoColibri write-up: **train top-2 even if you serve
top-1**, because at top-1 the router's weight matrix gets essentially no gradient and routing freezes
at its random init.

**Mamba / SSM hybrids.** The published comparison is real — interleaving Mamba-2 with MoE reached the
same loss in 46% of the steps as vanilla Mamba, and 2.2x fewer than Mamba alone (MoE-Mamba,
2024) — and the hybrid is now mainstream (Nemotron-3: 23 Mamba-2 + 23 MoE + 6 attention layers;
Trinity: a 3:1 sliding-window/full attention pattern with NoPE on the global layers). It is also a
long-context play. This model's context is tens of tokens. **Revisit when context length is the
binding constraint**, not before.

**Differential attention, mHC residual streams, XSA.** Present in the `modern-llm` series as
experiments, with the author's own honest note that some earned their place and some did not. Treat
as ablations to run behind `ab_arch.py` once the bar is cleared, never as defaults.

### The measurement that must exist before any of it

`ira/training/diagnose.py` already answers the only question that matters — *no better than unigram /
beats unigram but loses to bigram / uses context* — and `daily_guard` was re-based onto the same
bigram on 2026-11-01, pinned to `diagnose._baselines` to 1e-9. Two things follow:

1. **No model change lands without a `signal_vs_bigram` number attached to it.**
2. **The train/held split must be from the same distribution.** `diagnose.split_corpus` exists
   because a held-out set taken as `corpus[-200_000:]` was one whole feed while training was another,
   and that domain shift was reported as a training failure for days.

---

## Part 2 — The harness

The 2026 literature has converged on a decomposition worth adopting wholesale, because it is a
checklist that can be audited rather than a vibe. From *From Model Scaling to System Scaling:
Scaling the Harness in Agentic AI* (arXiv 2605.26112, 2026-05-25), an agent is six components, and
long-horizon performance is a function of all six — model scaling improves only the first:

    P_H = Φ( R reasoning substrate, M memory, C context constructor,
              S skill routing, O orchestration, G verification & governance )

The old repo has strong `R` (35 faculties, 30 skills, emotion/reasoning engines) and weak, unnamed
`C`, `M`-trust and `G`. Mapping what exists onto that:

| component | where it is today | what changes |
|---|---|---|
| **R** reasoning | `ira/faculties/` (35), `ira/core/deliberate.py`, skills | keep. this is the strongest part and the least broken |
| **M** memory | `ira/faculties/memory.py`, `ira/substrate/store.py`, world-memory skill | keep the store, add **trust as a runtime decision** (below) |
| **C** context | implicit, scattered | make it explicit: each turn's context is the output of a selection policy, not a buffer |
| **S** skill routing | `ira/core/capabilities.py` | routing is a policy, and every skill needs a post-condition check |
| **O** orchestration | `ira/core/orchestrator.py`, `turn.py` | keep; add durable state outside the context |
| **G** verification | `run_tests.sh`, `tools/suite_run.py`, the 12:00 job | strongest in the repo already — extend it to *trajectories*, not just final answers |

### Four rules from the harness literature that the old repo does not yet follow

1. **Trust in memory is decided at retrieval, not at write.** The failure is "stale-but-confident": a
   note that was true when written, wrong after a refactor, still ranked highly by semantic search.
   Retrieval should weight a **staleness penalty against the time of last verification**, and treat
   retrieved content as a hypothesis until re-checked against the live environment
   (arXiv 2605.26112, §4.2).
2. **Memory needs a curation policy, not an append-only store.** Measured failure in a long-running
   research agent: ten accurate memories about environmental constraints caused it to conclude the
   environment was hostile and sit idle for 12 hours, when the actual fix was ten minutes of work.
   "Deletion is often cheaper than asking the agent to reason past obsolete or poorly framed
   memories." Keep metric-grounded negative results with root cause; drop vague failure summaries,
   stale constraints, and duplicates (Design principles for long-running research agents, 2026).
3. **The process that produced the work must not verify it.** Evaluation belongs outside execution;
   a supervisor runs the programmatic evaluator against the artifacts and compares the measured
   result with the claim (same source). The old pipeline already behaves this way — 10:00 generates,
   12:00 verifies — which is worth keeping deliberately rather than by accident.
4. **Tools return a typed envelope, not prose.** Success, error, data, metadata, a closed error
   vocabulary, and an explicit retryability flag — otherwise the agent turns a rate limit into a
   reasoning problem.

### What is rejected on the harness side

- **More faculties.** 35 is already more than the evidence supports using. The measured constraint on
  2026-11-01 was decision latency, not capability: four open decisions, zero answered, +1/day. A 36th
  faculty adds surface to a pipeline whose output is unconsumed.
- **A planner that commits to a plan before execution.** The survey evidence is that plan-first
  decomposition is data-efficient only when the environment is predictable enough that a plan made at
  t=0 still holds at t=n; the field's centre of mass has moved to interleaved and search-based
  planning (The Horizon Gap, arXiv 2608.06663).

---

## The order of work, in one line each

1. Model: make a **dense** model beat the bigram, using components the repo already has.
2. Harness: make **context construction** an explicit policy instead of an implicit buffer.
3. Memory: add the **staleness penalty** and a curation pass.
4. Only then: capacity (MoE), then length (Mamba hybrid), each behind `ab_arch.py` and each against
   the same bar.

## Sources actually read for this document

- NanoColibri / Hybernation: "Training a 2.7B MoE from scratch for $200, one GPU at a time", Hugging Face blog, 2026-07-29.
- HobbyLM README and `docs/ARCHITECTURE_RESEARCH.md` (small-MoE recipe, Muon, QK-norm).
- `JohnEnev/modern-llm` README (V1→V3 series: GQA, QK-Norm, Muon, EMA, differential attention).
- "Under The Hood: Trinity-Large-Thinking Dissected", Hugging Face blog, 2026-05-01 (3:1 sliding/full hybrid, NoPE on global layers, muP, Muon).
- MoE-Mamba: "Efficient Selective State Space Models with Mixture of Experts" (2024) — the 46% / 2.2x step result.
- "From Model Scaling to System Scaling: Scaling the Harness in Agentic AI", arXiv 2605.26112, 2026-05-25.
- "The Horizon Gap: Planning, Memory, Execution, Training, and Evaluation for Long-Horizon LLM Agents", arXiv 2608.06663.
- "Design principles for long-running research agents", disarray.ai, 2026.

Every architectural claim above is attributed to a source that was opened. Nothing here is copied
code — the designs are re-implemented in Ira's own modules, and any that cannot be verified against a
primary source is not built.
