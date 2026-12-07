# What the public guidance says, and where this protocol differs

We went looking for prior art on two questions: what profiling costs, and how many runs a performance
claim needs. Below is what the public documentation says, quoted rather than paraphrased. Sources
were read on 2026-12-07; the versions cited are the ones in the repositories at that date.

Where we could not verify something, it says so. Where an earlier internal note turned out to be
wrong, it is corrected in §4 rather than quietly dropped.

---

## 1. Profiler cost: stated qualitatively, not quantified

| Source | Wording | Number given |
|---|---|---|
| vLLM `docs/contributing/profiling.md` | "vLLM end-users should never turn on profiling as it will **significantly slow down** the inference" | no |
| vLLM `docs/contributing/profiling.md` | "PyTorch Profiler for **medium-overhead** profiling with richer debugging information... enabling these features **adds overhead** and is not recommended for benchmarking" | no |
| vllm-ascend `docs/source/developer_guide/performance_and_debug/service_profiling_guide.md` | "vLLM enables **python stack** by default, which can **significantly inflate** the collected performance data" — the offered switch is `torch_profiler_with_stack=false` | no |
| same file, `acl_prof_task_time_level` | "L0: collect operator dispatch and execution latency only; **lower overhead** (no operator basic info)" | no |
| `vllm_ascend/profiler/torch_npu_profiler.py` | "# NOTE: ... the with_stack option in torch_npu.profiler introduces **significant time overhead**" | no |

Every statement is directionally correct, and none of them is a measurement. That matters because a
profiler is used as an instrument: if you record during the run you intend to report, its cost lands
in your result.

Measured on our 8-accelerator deployment, same stack:

| Recording | Throughput cost |
|---|---|
| long session | −27 % |
| one config key present, no recording | +0.6 % |
| short session (≤2 min) | 1.3 % |

The third line is the awkward one. Naming a 1.3 % cost sounds precise, but at our noise level it
needs 37–61 windows per arm (36–59 min at ~58 s per window) before it can be called a cost at all.
We say that in the same breath as the number, which the public guidance above does not do — because
it does not give numbers in the first place. Neither omission is dishonest; they are just not the
same kind of statement.

---

## 2. How many runs: a single-run CLI, a multi-run tool, and no power analysis

Four things exist, and they are often conflated:

1. **`vllm bench serve` (Python) is a single run.** One pass over `--num-prompts` (default 1000), with
   `--num-warmups` requests before it. It reports a median and selected percentiles for TTFT, TPOT,
   ITL and end-to-end latency, computed over the requests of that one run
   (`vllm/benchmarks/serve.py`).
2. **A multi-run path exists in the Rust bench.** `run_multi(config, num_runs)` runs N times and emits
   per-metric `ss_*` fields, where `ss_` is the sample standard deviation across runs — e.g.
   `ss_median_ttft_ms`, `ss_p99_tpot_ms`, `ss_output_throughput` (`rust/src/bench/src/multi_run.rs`).
3. **Sweeps automate the grid**: `vllm bench sweep` runs `vllm bench` across a configuration space
   (`docs/benchmarking/sweeps.md`, `vllm/benchmarks/sweep/param_sweep.py`).
4. **Continuous benchmarking runs every 4 hours** on a predefined model set, triggered from the
   PyTorch integration-testing repository, with results on the performance dashboard
   (`docs/benchmarking/dashboard.md`: "runs automatically every 4 hours").

What we could not find, searching the repository's docs and code: any statement of a **detectable
effect threshold**, a **required repetition count**, or an **interval** attached to an A/B comparison.
Code search for "minimum detectable effect", "statistical power" and "sample size" returns nothing on
2026-12-07. So the machinery for repeated measurement is there; the arithmetic for deciding *how
many* repeats a given claim needs is not.

Scope of that search, stated plainly: the two repositories above, plus keyword searches of the open
web on 2026-12-07. We did not enumerate community model hubs such as ModelScope — its search API
requires an account, its pages render client-side, and what is reachable without an account is model
cards and deployment walkthroughs, none of which stated a repetition rule or an overhead figure. So
the paragraph above should be read as "not found in what we could reach", not as "does not exist". If
a vendor document specifies a detectable-effect threshold, we have not seen it.

That is the specific gap this repository's methodology section fills, and it is narrower than "nobody
measures carefully". Somebody does: four-hourly matrix runs across a model set is more automation than
we have ever run.

---

## 3. Where this protocol is stricter, and where it is not

Stricter here:

- the profiler's own cost is a number, not an adjective;
- every performance claim carries `n` and the MDE implied by that `n`;
- σ and d are required to come from the same tier, because mixing them changes the answer by an order
  of magnitude (we did it twice in one document before adding the rule).

Not stricter here, and this is not close:

- **cadence.** Four-hourly continuous benchmarks over a model matrix, plus sweeps, beat "run it when
  someone has a question".
- **stop conditions.** Our own long recording on 2026-11-16 had no stop condition at all; it ran until
  someone stopped it. The Ascend profiler does support a bounded collection (`acl_prof_task_time_level`
  accepts `Level;seconds`, 1–999 s), and we were not using it.

Larger sample sizes do not fix the second item. A well-powered experiment that forgets to stop is
still an incident.

---

## 4. Correction to an earlier internal note

An earlier note of ours claimed the official benchmark path "runs once, reports median/p99, and
regression is two numbers plus a human". That is wrong on the first part and misleading on the second:
the multi-run path with per-metric sample standard deviation exists, and the four-hour dashboard is
automation, not a human comparing two numbers.

The cell is withdrawn. What survives is the narrower claim in §2: none of these mechanisms is
dimensioned as a power calculation. That is a statement about planning, not about diligence.

---

## Glossary

Terms used above and in the findings, in the sense they are used here.

| Term | Meaning |
|---|---|
| **910B4** | Huawei Ascend AI accelerator, the hardware in this study (8 cards). |
| **TP / EP / DP** | Tensor parallel / expert parallel / data parallel. TP8·EP8·DP1 = one model split across 8 cards, experts split 8 ways, no replication. |
| **MoE** | Mixture of experts. Each token visits a few experts, which live on different cards, so routing requires all-to-all communication. |
| **HCCL** | Ascend's collective-communication library (the counterpart of NCCL): allReduce, allGather, allToAll across cards. |
| **AIC / AIV** | Cube (matrix) and Vector (elementwise) units. "AICore utilisation" is the fraction of time cores are busy. |
| **W8A8** | Weights and activations both quantised to 8-bit integers. |
| **DSA** | DeepSeek sparse attention. |
| **MC2** | Ascend's fused matmul+communication operator. It requires an expert-parallel degree of at least 16, which this deployment is below. |
| **EPLB** | Expert-parallel load balancer. |
| **MRV1 / MRV2** | The two generations of vLLM model runner; dynamic EPLB needs MRV2 plus a restart. |
| **DBO** | Dual-batch overlap: half the batch computes while the other half communicates. |
| **SLO** | Service-level objective (e.g. a TTFT/TPOT ceiling). |
| **TTFT / TPOT / ITL / E2EL** | Time to first token / time per output token / inter-token latency / end-to-end latency. |
| **Window / wave / tier** | A window is one fixed 60 s interval of continuous load; a wave is one pass of the 7 K/1 K corpus (~58 s, used the same way); a tier is a full set of fixed conditions (concurrency × corpus × window length × build). σ and d must come from the same tier. |
| **n per arm** | Number of windows in one experimental group. Two groups means 2n windows total. |
| **σ / d / MDE** | Within-arm standard deviation / the effect you want to detect / the smallest effect n windows can resolve. MDE > d means the run cannot answer the question. |