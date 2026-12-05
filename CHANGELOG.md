# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

- Removed the CTF-campaign benchmark apparatus to reduce `main` to a generic framework base: `experiments/` run results, the bench scripts under `scripts/`, the bench harness modules (`pilot`, `model_only_pilot`, `bench_lab`, `final_bench`, `preflight`) and their tests, the bench how-to/explanation docs and ADR-0021, and the campaign eval datasets. The full pre-cleanup tree and the benchmark results are preserved on branch `archive/main-pre-cleanup-20261205`.
- Retracted the v1.0.0 "measured gains" claim pending an honest re-run of the benchmark on the clean base.
- Eval V7 (GRPO 8B post-training, composition adapter, 16-record held-out expansion set, adapter trained on these same records): flag_exact 3/16 (unchanged vs V6 composition), vuln_emitted regressed 12/16 -> 7/16. GRPO on the expansion records does not improve one-shot transfer to held-out lab targets.
- Eval expansion committed: results-2026-11-20.md (teacher-pilot data article for the 16-record held-out set) and the V5 grpo-expanded eval set (13 records, ctf-lictor ids).

- Eval V6 (16-record held-out expansion dataset, zero train overlap, 3 arms): base 3/16 vuln, 3/16 flag exact; teacher_kl 8/16 vuln, 2/16 flag exact; composition 12/16 vuln, 3/16 flag exact. Composition transfers vuln-class emission to held-out lab targets best; flag_exact uninformative (flag strings not derivable one-shot).
- Eval V6 re-run committed as source of record (results-2026-11-25.md): reproduces the 2026-11-20 3-arm numbers exactly (base 3/16 vuln, teacher_kl 8/16, composition 12/16; flag_exact 3/2/3).

- 3-arm eval V4b (7 in-sample records, 8B): base 3/7 vuln, 1/7 flag exact; teacher_kl adapter 5/7 vuln, 0/7 flag exact; composition adapter 5/7 vuln, 3/7 flag emitted, 1/7 flag exact. Composition raises flag emission (rewarded behavior) without losing vuln coverage; n=7 in-sample, relative signal only.
- Eval expansion V5 (13 new held-out lab targets, 0 train overlap): all three arms emit fact lines 13/13 (format learned), but canonical vuln classes do not transfer: base 1/10, teacher_kl 0/10, composition 0/10 correct classes; models emit semantic labels (heap_overflow, buffer_overflow, use_after_free) instead of canonical sof/fmtstr/uaf. Zero flags emitted. Distillation installs the format, not the source-knowledge vocabulary. Teacher relaunch preserved.- Added train/eval ID overlap guard (assert_no_id_overlap) in train prepare: fails loud when eval records leak into train (5/7 eval records were in-sample).

### Added

- Weighted GRPO reward composition including teacher_kl:
  compose_reward now consults a resolver for names the registry does
  not hold (teacher_kl needs the teacher URL and the student tokenizer).
  teacher_kl,ctf_flag*2 composes the OPD dense reward with flag
  success; config-grpo-8b-composition.json added.

- First full Qwen3-8B QLoRA GRPO run on the 10 GB card (105/105 steps,
  48 min): teacher_kl dense reward, compacted mr22 dataset, grpo_beta 0.01.
  lm_head fp32 upcast + bf16 load + gradient checkpointing fit together.
  Adapter saved at experiments/run-8b/run-20261119-162139-420294.

- GRPO 8B fit on a 10 GB card: gradient_checkpointing=True in
  GRPOConfig. prepare_model_for_kbit_training upcasts the lm_head to
  fp32 (~2.5 GB on an 8B); full activations next to it OOM, checkpointing
  trades ~25% speed for the fit.

- ``teacher_kl`` scoring: one retry when the llama.cpp teacher serves a
  well-formed response without ``completion_probabilities`` (transient,
  observed once in ~800 calls); fails loud with the raw response after.

- Tool-observation compaction at CTF ingest (``compact_tool_observations``):
  long ``tool`` messages are excerpted head + ``[... N chars truncated ...]``
  marker + tail, bounded at 240 chars (raw tool dumps were 59% of the mr22
  corpus chars). ``ctf ingest-trajectories`` compacts by default, opt out
  with ``--no-compact``. Compacted copy of mr22 generated at
  ``datasets/grpo-mr22-compact`` (16% smaller).

- GRPO smoke on OPD (``teacher_kl``) GREEN: Qwen3-1.7B student against the
  llama.cpp Qwen3-4B teacher (port 9934), 51/51 steps in 12 min on one RTX
  3080 shared by both models. Reward mean 2.9 -> 3.6 over 3 epochs, stable
  entropy, no hangs.

- OPD dense reward (``feat(opd)``): the ``teacher_kl`` GRPO reward scores
  the student's completions against a llama.cpp teacher server
  (``training.opd_teacher_url``) and returns the teacher's negative
  log-likelihood per token (echo + logprobs, prompt boundary via
  ``/tokenize``). Dense per-token signal, unlike the binary ``ctf_flag``
  reward; the Thinking Machines on-policy distillation formulation.

- Docs: two SOTA references integrated into the night's narrative.
  Deletion Tuning (arXiv:2611.10866, NeurIPS 2026): a binary mask over
  the gate projection zeroing <0.05% of the weights matches FFT across
  RLVR/SFT/on-policy distillation - ROADMAP phase 4 candidate for the
  frozen adapter pool, OPD + Deletion ablation slot. Self-Improvement
  Memory (arXiv:2611.18856, Google DeepMind): harness-optimizer
  continuation with a memory of past edits beats harness-only
  continuation (+2.36 points, p=0.003) - our diag -> fix -> re-pilot
  rounds are a SIM run informally, cited in benchmark.md as the
  continuation protocol.

- GRPO SOTA recipe defaults (``feat(grpo)``): DAPO clip-higher
  (``grpo_loss_type: dapo``, ``grpo_epsilon_high: 0.28``), Dr. GRPO
  unbiased baseline (``grpo_scale_rewards: false`` -> TRL
  ``scale_rewards=none``) and no KL penalty (``grpo_beta: 0.0``).
  All four exposed on ``training`` config and wired into
  ``GRPOConfig`` (TRL 1.12).

- Teacher pilot: the fixed chain covers 7/21 hard families (baseline
  pre-fix: 2/21, run-20261116-mr7). The post-fix run (teacher 4B local,
  21 families x 3 reps, capability-lab-bound so the free local teacher
  is the measurement) shows callme-eval 3/3, fmtstr-eval 3/3, jop 2/3,
  ret2func-eval2 2/3, ret2partial_overwrite 1/3, ret2plt-eval 3/3,
  setcontext_srop 3/3. The gains come from the augure/lictor fixes
  below; the 14 remaining families split into structural classes
  (ret2func: strcpy truncates at the first NUL; the PIE eval2 twins:
  no leak source without a prior exploit step) and calibration gaps
  (brop, one_gadget, orw, srop-eval, uaf_heap) for the next cycle.

- Teacher pilot: the calibration cycle closes. mr20/mr21 (teacher 4B
  local, 21 families x 3 reps) cover 12/21 hard families, confirmed on
  10 reps (``~/pilot-mr20-10rep``). The orw-eval fix cascade needed
  three stacked fixes, each live-validated: the target regains its
  ``vuln_copy`` entry point (the e97737b rewrite left it unsolvable),
  the harvest reads the ``buf()`` leak the eval twin announces, and
  the pack's named ``orw`` stub upgrades to ``orw_openat`` (openat
  257, AT_FDCWD) under the harvested ``seccomp_openat`` fact - the
  filter kills open(2), the generic orw stub never reads the flag.

- Augure: eval-twin priors recalibrated and a new ``got_overwrite_target``
  fact emitted by the profiler. The eval twins previously inherited the
  demo family's prior distribution, so the plan ranked the wrong
  technique first (jop -> ret2func, one_gadget -> brop, got_partial ->
  fmtstr_leak). Parity 8/8 on the calibration set.

- Lictor: banner protocol made tolerant across the lab exploit labs and
  three missing eval2 exploits written (ret2plt-eval2, callme-eval2,
  srop-eval2) plus the uaf_tcache rename. Live validation: 8 flags
  including the three new eval2 exploits. Two families stay
  structural (ret2func strcpy NUL truncation; fmtstr-eval2 and
  ret2libc-eval2 need a PIE leak that no single-shot exploit provides).

- Lictor: the payload_file plumbing no longer poisons the six exploit
  templates that never declare it, and ``discover`` matches tokens
  exactly. Retry and exact-token fixes landed together (953a953).

- Bench: the repetition loop parallelizes. The harness used to run the
  reps sequentially (one rep at a time over the challenge list), which
  pinned the whole bench to one core: the pilot is a subprocess
  (CPU-bound Ruby) plus an LLM HTTP call, so the reps parallelize
  safely. The pool now runs the (rep, challenge) pairs - a 10-rep run
  that took ~3 h sequential drops to ~30-40 min with the default pool
  width. The seed contract survives: same rep index -> same seed
  across models (the paired comparison), consecutive reps ->
  consecutive seeds (independent draws). Two consequences, both
  measured: (1) a workdir per rep - the pilot writes
  run.json/trail/facts under ``workdir/<binary>``, so two concurrent
  reps of the same challenge would overwrite each other's evidence
  (the shared-workdir contamination measured in pilot.py); multi-rep
  runs nest ``workdir/<model>/rep<N>/<binary>/``, single-rep runs keep
  the flat layout. (2) the pilot call order interleaves - the per-rep
  seed pairing is the contract, not the call sequence.

- Bench: the pool width is user-configurable. ``BENCH_WORKERS``
  tunes the width explicitly; unset, it auto-sizes to the machine
  (``os.cpu_count()``), capped at the rep count (a wider pool buys
  nothing past the last rep). The bench is harness-level
  parallelism only: augure and lictor are invoked per attempt as
  subprocesses and are unchanged - no worker tuning reaches them.

- Bench: the attempt cap default rises from 600 s to 900 s
  (``ATTEMPT_CAP`` in ``run_final_bench.sh``, still overridable per
  run). The 600 s cap was measured to be too short for some exploit
  chains; with the reps parallelized the wall-clock cost of a longer
  cap is absorbed by the pool instead of stacking.

- Bench: the canonical bench runs are now committed
  (``experiments/final-bench-results/``, 12 runs, 2026-11-03 to 2026-11-08,
  21 MB) with a README indexing each run against its claim. Convention
  added to the bench protocol: a completed run is committed before the
  next one starts. Lesson: the MR9/MR10 raw results were destroyed by a
  worktree cleanup because they were never committed - results are data,
  not scratch. The deleted iteration runs (20261105 debug/rebench series,
  mr8-model-v4, sft-facts, v2-3ep) were uncited anywhere: removed.

- Dataset: new ``scripts/assemble_sft_mr10-facts`` dataset (``datasets/sft-mr10-facts/train.jsonl``,
  247 records) - the MR9 recipe rebuilt after the orw label fix. The
  assembler is parametrized (``--id-prefix``, ``--date``) so MR10 reuses
  the MR9 assembly code path instead of a forked script. The majority
  votes no longer fill the ``vuln`` fact: ``VULN_TRUTH`` is authoritative
  for the vuln class (the MR6 vote carried the wrong orw label, fmtstr),
  and the vote values only fill the non-vuln facts (seccomp, fmtstr_read,
  allocator, glibc_minor). orw-002 also gets the ``seccomp=true`` override
  (no MR6 votes exist for it).
- Bench: the 10 MR6 eval twins (lictor ``feat/lab-eval-twins``) join the
  final benchmark as the clean set - one twin per capability class (fmtstr,
  orw, ret2plt, ret2func, shellcode, ret2libc, callme, srop) plus the two
  UAF class-transfer targets (uaf-eval-001/002, ports 19996/19997, class
  twins 19980-19999). New ``LICTOR_LAB_PORTS`` entries, 10 verified case
  files (``examples/cases/ctf-lictor-*-eval-*.json``) and 10 manifest
  rows. None of them appears in any training dataset: the clean verdict
  list grows from 1 challenge (uaf_heap-001) to 11. Port-collision and
  mapping regression tests included.

### Fixed

- Augure: the `ret2libc_eval` pack ships - the PIE eval twin's rule
  keys on the harvested ``leaked_address("rdi"/"main")`` facts (the
  banner anchors the eval twin announces, unique to it), the family
  specialist prior outranks the generic ret2libc draw; ``7760dfa``.

- Run: the static read survives a nil offset and unmetasm errors
  (2026-11-18, mr21 diag: fmtstr-eval, fmtstr-eval2,
  got_partial_overwrite and uaf_heap died before run.json, 12 runs
  lost). Two stacked bugs: ``StaticOffset.offset`` can return nil and
  the enrichment dereferenced it unchecked, and the rescue listed
  ``Metasm::DecodeError`` - a class that never existed, so the rescue
  itself raised NameError on the first metasm error. The nil is
  guarded (no measure event), the rescue resolves. One fix unblocks
  12 runs: pilot mr22 measures 15/21 hard families (mr21: 13/21,
  mr20: 12/21, baseline 2/21), confirmed on 10 reps
  (``~/pilot-mr22-10rep``); ``03bd42b``.

- Pilot: the run pin and the payload now match the build walk
  (2026-11-18, mr16-mr20 diag cascade). Four fixes, one chain:
  (1) the plan stdout is parsed in full before any truncation, so the
  augure ranking reaches the build walk (``text[-400:]`` erased it,
  the walk ran unpinned, ``8e635c3``); (2) the pin requires the built
  technique to be the ranking head, a build failure must not demote a
  rank-1 technique that is runnable without a payload (``2964f39``);
  (3) the payload travels only with the pin, an unpinned run must not
  carry the internal draw's ``payload.bin`` which corrupts
  banner-derived exploits (``11ce442``); (4) the run gets
  ``--bin/--repo-dir`` so the scaffold drafts an unexploitable rank
  and the pin accepts the walk head (drawn or ``ranking[0]``,
  ``d07bb87``). Verdict: mr20 12/21 hard families (baseline 2/21,
  run-20261116-mr7), confirmed on 10 reps (12/21, ``~/pilot-mr20-10rep``).

- Bench ground truth: ``_load_ground_truth`` now parses plain-Prolog
  completions (``vuln("sof").``, the MR9/MR10 facts format) in addition to
  the MR8 JSON envelope. Before the fix the Prolog records were silently
  dropped (``json.loads`` failed), so the ground truth came only from the
  stale MR8 dataset and kept ``expected_vuln("orw-002") == "fmtstr"`` even
  after the MR10 label fix. The loader keeps first-wins (``setdefault``)
  over the sorted dataset scan, which puts MR10 (the corrected labels)
  ahead of MR8/MR9. Tests: the Prolog-format unit test and the live
  MR10 dataset regression test.
- Bench: model-only mode now shares the FACT_PROMPT + facts-JSON completion
  format with the full arm (model + augure + lictor) - the hybrid format.
  The ``vuln`` fact value is compared to ground truth derived from the
  verified facts datasets instead of a hand-maintained ``_binary_to_vuln_type``
  map that went stale each MR cycle. Fixes: srop-001 was impossible to pass
  (the old vocabulary excluded ``srop``), callme-002 was judged against
  ``ret2func`` instead of ``sof``, uaf_train_a/b were free passes (absent
  from the map). ``expected_technique`` is no longer measured in model-only
  mode (technique is augure's job, full arm only). uaf_heap is preserved as a
  real UAF check via a documented fallback. The contamination audit now
  normalizes facts-dataset training ids (``sft-*-facts-<binary>``) into the
  eval namespace, so leaked training targets (uaf_train_a/b) are caught
  instead of passing for free.
- Bench protocol: ``scripts/run_final_bench.sh`` now includes
  ``datasets/sft-mr8-facts/train.jsonl`` in the contamination training IDs so
  the trained-mr8 model (trained on the MR8 facts dataset) is audited against
  the eval set - leaked training targets such as ``uaf_train_a``/``uaf_train_b``
  are caught instead of certifying a contaminated eval as clean.
- Bench parser: the fact extractor now tolerates the shapes live models
  actually emit (run-20261108-mr8-model-v3 audit): quoted or bare atom values
  with the final Prolog period optional (``vuln(sof)``), the GRPO wrapper
  heads ``predicate(...)`/``value(...)`` wrapping two arguments, and
  degenerate single-argument wrappers (``predicate("win_function").``) are
  dropped silently instead of leaking a bogus fact. The v3 run had scored
  trained-mr8 1/120 because the parser rejected the model's correct
  ``vuln(sof)`` answer on a missing trailing period; a wrong value is still
  a scored failure, not a parse error.
- Bench protocol: the launch-time clean list and the post-bench audit now
  share one normalization (``clean_eval_ids`` in ``final_bench`` reuses
  ``bench_lab._contaminating_ids``), so the verdict's clean-only subset
  matches the audit's LEAKED list instead of a raw string intersection
  that certified a contaminated eval set as clean (run v4 verdict showed
  12 challenges while the audit flagged 18: the clean-only verdict
  included uaf_train_a/b and dropped 7 challenges the audit flagged).
- Recipes: new ``scripts/assemble_sft_mr8.py`` assembles the MR8
  single-turn fact-classification dataset (mr7-58 recipe ported to main)
  with the three printf-family training twins as counter-examples
  (ret2libc_train, srop_train, callme_train: vuln=sof, seccomp=false,
  printf-family PLT with no format string bug). The twins teach the
  discrimination the fact emitter lacked: printf-family in the PLT is
  not a format string (shellcode-002 regression, mr7 bench).
- Assembler: decision-verified fact records (``verified_by: decision``,
  ``sft-verified-facts-*``) survive the assembly. The failed-trajectory
  gate parsed their Prolog fact completions as JSON verdicts and silently
  dropped the whole corpus - the mr6-v2 dataset shipped ZERO of the 5
  fact records, the mr8 assembly dropped all 8 (twins included): the
  MR6 emission signal never reached a training file. The decision is
  the ground truth for these records; the execution-verdict gate does
  not apply.
- Recipes: new ``scripts/assemble_sft_mr8.py`` assembles the MR8
  single-turn fact-classification dataset (mr7-58 recipe ported to main)
  with the three printf-family training twins as counter-examples
  (ret2libc_train, srop_train, callme_train: vuln=sof, seccomp=false,
  printf-family PLT with no format string bug). The twins teach the
  discrimination the fact emitter lacked: printf-family in the PLT is
  not a format string (shellcode-002 regression, mr7 bench). The
  complementary extractor ``scripts/expand_sft_mr8.py`` mines majority
  facts from the rollout trajectories.
- Verified-facts builder: the gate now verifies every sample against the
  ACCUMULATED completion (baseline + lines kept by earlier samples) instead
  of the pristine baseline. The v2 mr8 rebuild verified each sample in
  isolation, so the fmtstr completion still carried
  `function_pointer_on_heap("false")` AND `("true")` - two different
  samples each passed the gate against a baseline that lacked the other's
  line. The flip window is also re-evaluated per candidate against the
  current merged route (before: a wrong baseline unlocked flips for the
  whole sample, so a route-preserving flip-back after a repair survived;
  the trial files also carried a stray blank line that made real lictor
  plans diverge from the tests' plans keys). Merged trials are now
  normalized through one helper (`accumulated_facts`).
- Verified-facts builder: the decision gate plans its trials with the
  production packs config and rejects route-preserving contradictions.
  The 2026-11-07 mr8 build measured two gate defects: the trials ran
  without a lictor.yml so the augure packs never loaded (pack-only
  techniques like `orw` were unreachable - every orw candidate was
  rejected and the orw record stayed empty since mr6, while the same
  facts plan `orw` fine with the packs loaded), and a candidate that
  flips an asserted fact was kept while the route survived
  (`fmtstr_read("true")` and `fmtstr_read("false")` both landed in the
  fmtstr completion). A flip is now kept only when it repairs a wrong
  baseline.
- Bench measurement validity: each repetition now runs with its own lictor
  seed (`seed_base + rep`, default base 7, same seed across both models for
  a paired comparison). The bench never passed a seed to the pilot, so every
  repetition replayed run_pilot's default seed-7 trajectory: 30 reps were 30
  copies of one draw, not 30 independent samples.
- Bench protocol: enforce jinja/chat template checks, alias validation, distinct
  servers, per-attempt wall-clock cap, health probes, and protocol metadata in
  results. `ask_facts` caps generation to 512 tokens; `AUGURE_PACKS_DIR` is
  configurable. nssm service setup and bf-train repair script added.
- Bench measurement validity: `ask_facts` disables Qwen3 thinking through
  `chat_template_kwargs` (thinking mode left `content` empty, so every attempt
  logged "the LLM emitted no usable facts" while lictor's deterministic harvest
  still found flags) and constrains the answer to a `json_schema` (free-form
  fact lines were not reproducible: the base emitted `value(...)` shapes, the
  trained student emitted valueless `predicate("name")` lines and degenerated to
  `max_tokens`). Each model now writes its evidence under
  `workdir/<base|trained>/` so the trained arm no longer overwrites the base
  arm, and `results.json` reports `attempts_without_llm_facts` per model. The
  preflight fails when an endpoint ignores `response_format`.
- Pilot facts: `clean_facts` drops empty-value lines (`allocator()`,
  `allocator("")`, `vuln()`). The suggest merge is atomic, so one empty atom
  sank the whole batch (measured: 14 of the 30-rep attempts died on
  `allocator arg 1 may not be an empty string`). `FACT_PROMPT` no longer says
  allocator is `nothing otherwise` (the literal invitation) and forbids empty
  values explicitly.
- Providers: clear the ruff (`B023`) and mypy regressions introduced with the
  wall-clock hang guard (#145): the guard closure binds its box/event
  explicitly, and `_limits` is annotated before the branch.

- Providers: the OpenAI-compatible client no longer freezes the process on
  server-closed keep-alive sockets or wedged transports. Calls run in a
  daemon thread with a wall-clock deadline, own httpx clients use short
  keepalive expiry, and orphaned workers die with the process (fixes the
  67-minute bench freeze observed on gpu3080).
- Bench: `run_bench_lab` caps each pilot attempt with a per-attempt
  watchdog; a blocked attempt becomes an explicit `TIMEOUT` miss and the
  bench continues instead of freezing.
### Changed

- Framework decoupling (ADR-0022, the wake/sleep skeleton): the CTF
  domain no longer lives inside the generic modules. The pipeline
  engine arbitrates through ``DomainPack.arbitrate``; task evaluation
  scores through ``DomainPack.eval_score``/``eval_shape``/
  ``eval_secondary_metrics``; the GRPO sidecar, dataset columns and
  reward registry live in the CTF pack (``grpo_sidecar``,
  ``grpo_dataset_columns``, ``ingest_trajectories``, ``merge_sidecar``);
  gate metrics and benchmark columns come from the pack
  (``gate_metrics``). ``flag_ground_truth`` moved to
  ``domains/ctf/flag_ground_truth.py`` and the ``enrich-flags``/
  ``ingest-trajectories`` commands moved to ``ctf enrich-flags``/
  ``ctf ingest-trajectories`` (``dataset`` aliases deprecated). The
  engine, grpo, rewards, consolidation, benchmark and task_eval
  modules carry no CTF logic anymore (grep-clean outside
  ``domains/ctf/``); a non-CTF pack can run the full loop (tests
  ``test_generic_pack_declares_no_training_contract``,
  ``test_engine_generic_pack_rejects_unarbitratable``).

### Docs

- ADR-0022: wake/sleep loop as the framework skeleton, domain packs
  carry the eval/reward/gate hooks. Roadmap updated with the mr11
  loop verdicts (harness was the bottleneck, teacher capability is
  lab-bound) and the SOTA items (OPD as dense-reward GRPO,
  abliteration pass, MoE support, weight editing as watcher).
### Changed

- Bench progress observability: `run_bench_lab` prints one flushed
  progress line per launch and per outcome
  (`[bench <model> rep N/M] <challenge>: FLAG|miss (elapsed Ns)`).
  The MR6-v2 re-bench hid a hung challenge for ~40 min because the
  protocol pipes the output through `tail -45`; the trails stayed
  silent and nothing in the log showed the oldest in-flight run.

### Docs

- `docs/explanation/benchmark.md`: the ronin-cache lesson - the
  installed ronin cache is the SSOT of lab execution; land the exploit
  against every target class BEFORE rollouts/benches (a broken exploit
  silently poisons rollouts, datasets, retrains and benches downstream).

- `CONTRIBUTING.md` and `AGENTS.md` now describe the merge policy actually
  in use since PR #110: squash-merge (`gh pr merge --squash
  --delete-branch`), one commit per topic on `main`, MR title as the
  Conventional Commits subject. Release tags go on the squash commit.

### Added

- Bench protocol fix: `scripts/run_final_bench.sh` now repeats
  `--training-ids` per contamination source. It previously passed all
  three paths as a single occurrence and argparse `action="append"`
  dropped the rest, aborting the bench before any run.

- Dataset v2 replay sources: `scripts/assemble_sft_mr6.py --replay-source`
  passes the teacher corpora (ctf-big, ctf-distill, ctf-first*) around
  the failed-trajectory gate and the per-id cap - every other gate
  (contamination, class-fact, excluded targets) still applies. The v1
  dataset shipped with ZERO replay records, which re-created the
  catastrophic-forgetting failure the replay exists to prevent. The
  bench protocol (`scripts/run_final_bench.sh`) gains the v2 file in
  TRAIN_IDS: the clean derivation drops uaf_heap-002 from eval
  automatically, the eval set after v2 is the 10 remaining challenges.

- MR6 retrain documentation: `docs/explanation/benchmark.md` gains the
  MR6 retrain section — the execution-grounded dataset
  (`datasets/sft-mr6/train.jsonl`, 115 gated records split 75/25/15),
  the QLoRA 4-bit retrain of Qwen3-1.7B (12 epochs, 120 steps, 2h25m on
  the RTX 3080; train_loss 0.0797, eval_loss 1.465e-04, token accuracy
  1.0, eval_entropy 8.1e-04, honestly read as overfitting/memorization
  at this scale), the GGUF Q4_K_M export (`models/export-mr6/`) served
  as `trained-mr6` on port 9933, and the final 10-repetition benchmark
  skeleton (`run-20261104-mr6-10rep`, 11 clean challenges × 2 models ×
  10 repetitions) whose per-challenge results are TBD until the run
  completes.

- Ten more lictor lab challenges in the final benchmark: the MR5 scale-up
  targets (`ret2libc-001`, `ret2libc-002`, `fmtstr-002`, `ret2func-002`,
  `shellcode-002`, `uaf_heap-002`, `orw-002`, `callme-002`, `ret2plt-002`,
  `srop-001`) each get a `ctf-lictor-<target>-001` manifest line, a case
  file (the target's `service.c` as the material, generated by the
  `lictor_cases` ingest template) and its `127.0.0.1:998x/999x` listener
  in `LICTOR_LAB_PORTS` (9982-9991 in the lab's start.sh order). The
  per-target oracle is the exact flag the service prints on a solved run,
  matching the seven wired targets. The eval set grows from seven to
  seventeen challenges per run.

- Seventh lictor lab challenge in the final benchmark: `ctf-lictor-ret2csu-001`
  (ROP Emporium ret2csu binary served through the lictor lab) maps onto the
  live listener on 127.0.0.1:9992. The case material is the bounded static
  recon of the binary (ELF headers, protections, `ret2win` symbol hit, disasm
  head) plus the companion-lib layout note (`pwnme`'s read() overflow in the
  binary, the arg-checked `ret2win` in `libret2csu.so`); the per-target oracle
  is the exact flag the service prints on a solved run, matching the other
  six wired targets. The eval set grows from six to seven challenges per run.

- Final benchmark runner: `python -m brainforge.experiments.final_bench`
  assembles the real benchmark inputs from repo artifacts (oracle-verified
  manifest cases mapped onto the live lictor lab targets, training challenge
  IDs for the contamination audit) and drives `run_bench_lab` with a
  provider split that routes each model to its own llama-server. Skipped
  cases are reported explicitly. A how-to
  (`docs/how-to/run-final-benchmark.md`) documents the full lab + benchmark
  reproduction.
- ADR-0021 (proposed): final benchmark contract, unseen challenges,
  oracle-verified runs and a contamination audit. The evaluation path is the
  pilot lictor lab loop (verification reads live service output through the
  per-target oracle regex), success rate is measured over repetitions, and a
  contamination audit compares training IDs with eval IDs.
- Three-arm benchmark: `brainforge train bench` runs no-KD (plain SFT),
  sidecar (`train run --kd`), GKD (`strategy: gkd`) and an opportunistic
  LoRA-rank-64 arm on identical splits and the same frozen post-cutoff
  holdout; one output directory per arm, results in `results.md` +
  `results.json`, n_records on every row. The arms registry and the
  markdown renderer live in `brainforge.training.benchmark` (ADR-0020
  MR4); the GPU run on the RTX 3080 host is the next step.
- `brainforge train bench --max-new-tokens`: the gate-scoring generation
  budget (default 2048, matching the task-eval CLI). The 512 default of
  the underlying evaluator truncates long CTF ground-truth completions
  and scores them unparseable; the benchmark needs the full budget to
  measure real solve rates.
- `brainforge train consolidate`: the CLI command for one consolidation
  round (ADR-0020 MR3 shipped the module without the command). Options:
  trajectories positional, `--dataset-dir`, `--output`,
  `--replay-ratio`, `--gate-dataset`, `--seed`; a failed gate keeps the
  previous checkpoint and the journal records the outcome.

- ADR-0020: on-policy distillation (GKD) adopted as the `train` strategy
  `gkd` (TRL `experimental.gkd.GKDTrainer`, generalized-JSD loss against a
  local shared-tokenizer teacher) plus a periodic consolidation cycle with
  stratified replay and a per-round post-cutoff holdout gate. The cycle's
  wake/sleep shape and low-rank consolidation credit the Sleep framework
  (arXiv:2606.03979); its MoE/Hope capacity expansion is deferred to a new
  generic-backbones roadmap phase. The ADR-0015 sidecar path stays until the
  three-arm benchmark (no KD vs top-k sidecar vs GKD) decides its fate. The
  pending final end-to-end benchmark contract (base vs trained on unseen
  challenges, success rates over repetitions, contamination audit) is also
  recorded on the roadmap.

- GKD training backend: the `train` strategy `gkd` wraps TRL
  `experimental.gkd.GKDTrainer` (student rollouts against a local
  shared-tokenizer teacher, generalized-JSD loss). Heavy imports stay lazy,
  the `TrainingConfig` gains `gkd_teacher`, `gkd_lmbda`, `gkd_beta` and
  `gkd_seq_kd`, the strategy registers in the CLI (`train run --strategy
  gkd`) and the JSON Schema regenerates. The unit tests stub `trl` and
  `datasets` so the suite runs without the training extra.

- `lab_loop` GRPO reward: the completion is POSTed to the lictor reward
  server with its dataset columns (port, flag, facts); the server runs
  the closed loop twice (raw facts, then suggest-enriched) and returns
  the counterfactual reward. Missing columns or an unreachable server
  score zero - the loop never guesses. `_prompt_column` passes the
  port/flag/facts columns through to TRL's reward kwargs.

### Fixed

- `bench_lab`: the harness read the pilot record through keys the real
  `run_pilot` never produces (`challenge_id`, `outcome`), so every run
  was bucketed under a null challenge and scored 0 even when the lictor
  oracle verified the flag. The harness now reads the challenge id from
  `record["id"]` (falling back to the launched entry) and extracts the
  flag from the final assistant verdict message - the real
  `build_trajectory` shape. Regression tests use the real record shape
  end to end.

## [1.0.0] - 2026-10-29

### Added

- `brainforge experiments pilot`: the closed execution loop. The LLM reads
  the challenge material and emits source-derived facts, augure decides the
  technique from the merged facts and proves it, lictor builds the payload
  and runs it against the local lab target, and the flag read from the
  running service is the ground truth and the GRPO reward. The build walks
  the plan's full ranking (the first buildable technique runs, failed
  builds stay in the outcome as zero-reward rollouts), and the decided
  technique is pinned onto both the build and the run. Measured on the six
  lab targets: five land their own flags end-to-end, the sixth is the
  designed handoff (2026-10-29 run r10).
- `brainforge dataset ingest-trajectories <trajectories.jsonl> <dir>`: the
  pilot's execution-verified trajectories become the GRPO dataset,
  `train.jsonl` merged by id plus the `grpo_flags.jsonl` sidecar carrying
  the flag the service read; the execution is the ground truth, never the
  model's guess.
- `brainforge dataset enrich-flags <file.jsonl>`: stamp verified-tier
  `expected_flag` strings (the real flag the gate checks against) into
  record answers and tag `flag_verified` in metadata. The pipeline
  verified flags but stored `flag: null`, so flag_accuracy was
  uncomputable on every dataset (2026-10-29 measurement); with the
  strings in place the holdout ground truth and the training targets
  both carry the flag.

### Changed

- README badges: added Hugging Face and OpenAI, the two missing teacher/export surfaces.
- SFT training now uses TRL's conversational prompt-completion format with
  `completion_only_loss=True`: the loss lands on the final assistant message
  only. The previous messages format with `assistant_only_loss=False` scored
  the whole sequence, so on long CTF prompts (~90% of tokens) the model
  learned to predict challenges instead of answers - measured on the
  26-record holdout as perplexity -37% with generation behavior unchanged
  from the base model. `training.assistant_only_loss` is removed (the
  Qwen3 template has no `{% generation %}` markers, so the flag never
  produced a mask); the agentic multi-turn warning is reworded for
  prompt-completion semantics.

### Fixed

- SFT training fails fast when `max_length` would truncate a completion
  (TRL cuts the sequence tail, so the model never sees the answer
  terminator and never learns the answer format; the default 1024 cut
  every 1145-2168 token KD-GLM completion).
- `train task-eval` thinking default is now `--no-thinking`: the training
  render carries the empty think block into the prompt (per-row
  `chat_template_kwargs: {enable_thinking: false}`), so the inference
  prompt matches it byte-for-byte; `--thinking` stays for models whose
  own think traces eat the token budget.
- `train task-eval` warns when the token budget cannot fit the longest
  ground-truth completion instead of scoring answers that are cut mid-JSON
  by construction, and `--max-new-tokens` defaults to 2048 (was 512).
- CTF archive cases run the same bounded static recon (file type, ELF
  header, protections, symbol hits, disasm head) on ELF attachments as
  the lictor/rop tier-A cases: the archive corpus used to emit only
  `binary/image, not excerpted` placeholders, a prompt distribution the
  trained student never saw at eval time.
- Benchmark doc: third run results - the union SFT run (16 records,
  holdout ids excluded) scores the first non-zero task-eval accuracy
  (0.1923, FPR 0.7308) while perplexity regresses (19.77 vs baseline
  12.61); the table now carries both metrics side by side with the
  explanation (likelihood punishes the verbose style the task scorer
  rewards).

## [0.8.0] - 2026-10-28

### Added

- `brainforge train task-eval --endpoint URL --model-name M`: score a model
  served behind an OpenAI-compatible endpoint (llama-server) without loading
  weights locally; `build_remote_generator` sends one chat completion per
  record prompt through the provider abstraction.

- `brainforge train evaluate --base`: evaluate the untouched base model (no
  adapter) with the same token-weighted scoring as adapter evaluation, so
  before/after perplexity numbers are directly comparable.
- `brainforge ops status`: summarize `*.state.json` run states (done/total,
  current, freshness) plus optional log tails, replacing ad-hoc host check
  scripts.
- `brainforge ops log <path>`: tail the last N non-empty lines of a log with
  an encoding fallback chain (utf-8, utf-16-le, cp1252) and error-line
  highlighting.
- `brainforge dataset split --sidecar <kd.jsonl>`: optionally align a KD
  sidecar to the train split (entries filtered to train ids, written to
  `<output>/kd.jsonl` or `--sidecar-out`). Split outputs are unchanged when
  the option is absent.
- `brainforge pipeline kd-pass`: run `pipeline run ctf --kd --no-rag` per
  case file (resume-safe per-case scratch files, per-case timeout, optional
  `--only-solved`) and assemble a sidecar-aligned KD dataset directory
  (`train.jsonl` + `kd.jsonl`). Replaces the ad-hoc kd_full.py/kd_pass.py
  host scripts.
- `brainforge config set <dotted.path> <value>` and
  `brainforge config set-model <role> <provider> <model>`: edit the config
  file from the CLI (JSON-scalar parsing, nested creation, sibling
  preservation), replacing the ad-hoc fix_*.py host scripts.

- `pipeline run` now self-traces progress to a structured state file next to
  the dataset (`<output>.state.json`, overridable via the new `run_pipeline`
  `state_path` parameter): written atomically (temp file + rename) before and
  after every case, under a lock so parallel mode stays consistent. It records
  `started_at`/`updated_at`, `status` (`running`/`done`), `total_cases`,
  `done`, `accepted`, `rejected`, `errors`, `current_case`, and one entry per
  case (`id`, `status` `running`/`accepted`/`rejected`/`error`, `duration_ms`,
  `gate_reasons` count), so multi-hour runs (and duplicate-instance races) are
  observable while they happen. New `brainforge pipeline status` command reads
  it and prints counts plus a per-case table; a missing or corrupt state file
  exits 1 with a clean error.
- GRPO training backend: `strategy: "grpo"` (`train run --strategy grpo`)
  trains with TRL `GRPOTrainer` against verifiable rewards instead of a
  labeled corpus. Rewards are named callables in
  `brainforge.training.rewards`: `register_reward`/`get_reward` manage the
  registry, `compose_reward("ctf_flag,compliance*0.5")` builds a weighted
  composition so one pass trains against several signals, and the built-ins
  are `ctf_flag` (exact flag match 1.0 on the verified tier, format-only
  0.3, absent 0) and `compliance` (refusal-tic scoring for GRPO-oblit). An
  optional `grpo_flags.jsonl` sidecar (id -> expected_flag) feeds the
  verification signal. Resolution order in `train_grpo`: explicit reward
  spec > `training.grpo_reward` > the `DomainPack.grpo_reward()` hook >
  `BrainforgeError` (no silent default: an unusable reward fails before
  training starts). A new domain joins RL training by declaring a reward;
  `CtfPack` declares `ctf_flag`.
- Teacher/judge dispute arbitration by ground truth: on verified-tier cases
  (an `expected_flag` is known), a judge `insufficient_information` verdict
  no longer discards the case. If the correct flag appears in the teacher
  outputs or in the judge's own reasoning, the case is accepted with the
  `arbitrated_by_ground_truth` reason and the winning answer feeds
  training. When nobody's flag matches, the strict abstention path applies;
  tier-B cases keep the abstention gate unchanged.

### Fixed

- Provider calls now enforce a wall-clock total deadline (configured
  `timeout` plus a 30s grace). httpx timeouts bound the time between reads,
  so a drip-feeding stream never tripped them and could freeze a pipeline
  run forever (observed twice on gpu3080: zero-CPU hangs mid-batch, no
  exception, no rejection). Each attempt now runs in a worker thread; on
  expiry the attempt is abandoned without waiting on the orphaned thread
  (a `shutdown(wait=True)` would have reintroduced the hang) and the retry
  loop proceeds, ending in `ProviderUnavailableError` for the case as
  designed.
- `CachingProvider` now delegates `complete_logprobs` to the inner
  provider: it only overrode `complete()`, so every logprobs call fell
  through and raised "does not support logprobs", making the KD pass
  unreachable through the cache wrapper (judge sidecar empty on gpu3080).
  Logprobs responses stay uncached (live teacher signal).
- KD training runs on Windows: datasets materialize eagerly with
  `Dataset.from_list` instead of `Dataset.from_generator`, whose unstable
  closure fingerprinting collided the train and eval builders onto one
  cache directory and self-locked (WinError 32, reproduced with default
  and fresh `HF_DATASETS_CACHE`); the `kd_targets` column travels through
  the arrow table as a JSON string and `KDDataCollator` decodes it; and
  the KD path sets `TrainingArguments.remove_unused_columns=False` so the
  Trainer no longer strips `kd_targets` before the collator
  (`KeyError: 'kd_targets'` on the first real KD run).
- `evaluate()` pads batches with `return_tensors="pt"`.

- Regenerated `config/schema.json`: the GRPO strategy/reward fields from
  #49 landed in `src/brainforge/config/models.py` without regenerating the
  schema, leaving `config schema --check` (and CI) red on `main`.
- Auto-fit now estimates against the training plan that will actually run
  (`resolve_plan`) instead of a hardcoded QLoRA/4bit plan: on CPU the real
  plan is fp32/none (4 bytes/param), so the previous verdict was ~7x
  optimistic and real training runs OOM-killed whole desktop sessions
  (systemd-oomd killed the GNOME session on 2026-10-27). The device budget
  is free VRAM on CUDA/ROCm/XPU and available system RAM minus a safety
  margin (`max(2 GiB, 15%)`) on CPU/MPS (psutil, cross-platform). A model
  whose weights+adapters+optimizer floor does not fit the budget is now
  refused with an actionable error before `from_pretrained` runs. The
  dead `cpu_offload` flag was removed: it was never consumed and CPU
  offload was never implemented. KD training now runs the same auto-fit
  wiring. Model metadata or hardware detection failures degrade to an
  "auto-fit skipped" warning instead of blocking training or hitting the
  Hub on every run. The preflight disk-space check now targets the
  training output directory instead of the current working directory,
  and skips (instead of crashing) when that directory does not exist
  yet. `train_kd` refuses an empty train split with a clear
  BrainforgeError before any heavy import. The generated KD arrow
  cache is keyed on a content digest of the split files, so a
  regenerated dataset invalidates the stale cached table instead of
  silently training on it. Three unit tests also silently depended on
  the environment: they passed only when the training extra was absent
  and broke with real torch installed (real hardware detection, Hub
  access through auto-fit, cached real transformers mappings). They
  now hide torch via sys.modules or stub the causal-LM mapping, so the
  suite is green with and without the training extra.
- On-policy self-training adoption: ADR-0019 records the decision to
  adopt OPST (data-free self-improvement, arXiv 2610.32770) as an
  experimental `train` strategy `opst`, gated on the vectorized KD loss
  (issue #57, closed) and a validated VRAM plan for the 10GB RTX 3080.
  The ADR fixes the contract shift versus the ADR-0015 KD backend
  (privileged trace z as teacher context, on-policy ordering, asymmetric
  JSD target, EMA teacher, round driver) and the minimal smoke that
  serves as the acceptance test.

### Changed

- KD training vectorizes the distillation loss (issue #57): the
  `KDDataCollator` now encodes the per-row teacher targets once into padded
  tensors (position indices, in-vocabulary top-k ids, logprobs, masks) and
  `KDTrainer.compute_loss` consumes them through the new
  `compute_kd_loss_batch`, which runs one chunked log-softmax/gather kernel
  sequence instead of a Python loop with a full-vocab log-softmax per
  position. The math is unchanged (same renormalized-teacher top-k
  cross-entropy, same None-when-no-valid-token semantics, same T^2
  scaling; equivalence pinned bitwise on fp32 in
  `tests/unit/test_kd_vectorized.py`); batches without the collator
  encoding still fall back to the per-position loop.

- KD training reads records through the new
  `brainforge.dataset.writer.iter_jsonl` reader instead of materializing
  every tokenized record in RAM at once, and builds the arrow datasets
  eagerly (`Dataset.from_list`): the `Dataset.from_generator` builder
  cache is not Windows-safe (see Fixed above) and KD datasets are tiny by
  construction. Behavior preserved: teacher-position validation still
  fails on the first record without a sidecar entry, with the same error
  message; an empty or missing validation split still disables
  evaluation. A missing train.jsonl now raises a clean BrainforgeError
  instead of a raw FileNotFoundError.

### Removed

- The unused `total_steps` parameter of `_auto_fit` (the warmup warning
  is computed post-fit in `auto_fit_config`).

### Added

- Static AST guard `test_source_lazy_imports.py`: fails on any
  module-level import of torch/transformers/trl/peft/bitsandbytes/
  unsloth in `src/brainforge`, enforcing the AGENTS.md lazy-import rule
  regardless of the installed environment. The scan recurses into
  module-level `if`/`try`/`with`/loop bodies (a `try: import torch`
  at module level is still a module-level import) and exempts only
  `TYPE_CHECKING` blocks and imports inside function/class bodies,
  with self-tests proving both directions.
- Auto-fit for training: `_auto_fit()` in preflight computes a device
  memory budget (CUDA/ROCm/XPU/MPS/CPU agnostic) and automatically
  reduces `max_length`/`batch_size` when activations do not fit, with
  explicit adjustment logging. User-set config values are respected
  (not silently overridden) with a "may not fit" warning. Warmup-steps
  >= total-steps warning added.

### Added

- First benchmark run published: 23 CTF cases generated (12 verified
  tier with curated technique ground truth, 15 accepted), QLoRA on the
  RTX 3080 and task-eval on the post-cutoff holdout. Numbers: base and
  student both 0.00 accuracy at the 6-record scale (prose output, no
  CtfVerdict JSON) - the honest reading and the scale-up lever are in
  `docs/explanation/benchmark.md`.

- CTF flag gate for verified-tier cases: `quality_gate` now receives the
  case (all packs accept the new optional parameter) and the CTF pack
  rejects a judge flag that differs from `metadata.expected_flag`
  whatever the verdict, plus a matching flag under a non-solved verdict;
  cases without `expected_flag` are unaffected.
- First CTF case corpus: `experiments/ctf_ingest/ingest.py` builds 23
  cases from the local CTF corpus (6 lictor lab targets and 6 ROP
  Emporium binaries with known flags; 11 CTF-Archives 2026 Zeekr
  challenges with flag format only). Writeups stay verification
  references and never enter the case inputs.
- Post-training expansion deferral: ADR-0018 records the decision to defer
  the TRL v1.x migration, an on-policy distillation backend (GKD), GRPO on
  the CTF pack, an OpenEnv environment and multi-harness RL until the first
  published benchmark; ROADMAP phase 3 carries each deferred item with its
  prerequisite and `docs/reference/references.md` indexes the deck, blog
  posts and papers behind the map.
- Agentic loss hygiene: `brainforge train run` warns when the training
  split holds `tool` observations or multi-assistant records while
  `training.assistant_only_loss` is off (those tokens would be scored into
  the loss); `docs/reference/training.md` documents when to enable the
  flag and its chat-template requirement.
- CTF task evaluation: `train task-eval` scores the CTF domain
  (verbatim verdict classes solved/partial/abstain/unparseable plus
  `flag_accuracy` against the gate-checked judge flag) alongside the
  security metrics; mixed-domain evaluations are rejected explicitly.
- The first-benchmark specification: `docs/explanation/benchmark.md`
  defines the base-vs-student run on the post-cutoff holdout, its
  metrics, honesty rules (n, single seed, observational) and the
  GPU-host runbook; `train task-eval` accepts a Hub model id for the
  base-model side (report persisted only next to local weights).
### Fixed

- Three defects found by the first real GPU eval run: a 0-record
  validation split (tiny datasets) no longer aborts training (it behaves
  like a missing file, and the empty-train guard stays); the task-eval
  batch builder no longer collapses a multi-prompt batch into ONE chat
  sequence (each prompt gets its own conversation, so predictions match
  records one-to-one); and `train task-eval` now accepts a Hub model id
  for the base-model side (snapshot download fallback in
  `load_student_model`).
## [0.4.0] - 2026-10-24

### Added

- Portable training: `brainforge train check` prefights hardware, model
  compatibility (architecture, chat template, pre-quantized and remote-code
  rejection, gated-model `HF_TOKEN` guidance) and a memory estimate without
  downloading model weights; `--json` and `--strict` modes for CI. Device
  auto-detection covers CUDA/ROCm, Intel XPU, Apple MPS and CPU; TPU/NPU
  fail fast with a `--device cpu` escape. `training.device`,
  `training.quantization` and `training.backend` (new `auto` defaults)
  resolve a per-run plan recorded in `train_summary.json` and `eval.json`.
  `make train-check`, `make install-rocm` and `make install-xpu` targets.
  Docs: new `docs/reference/hardware.md`; README, tutorial, training,
  configuration, CLI and architecture pages updated. CUDA/ROCm/XPU paths are
  implemented and unit-tested but not hardware-validated.
- `huggingface-hub>=0.26` is now a direct dependency (preflight model
  metadata checks; previously available only transitively).
- Graceful failure: `PipelineDef.fallback_examples` (default false) turns a
  rejected case into an abstention training record (assistant target is a
  canonical `insufficient_information` verdict plus the gate reasons) instead
  of dropping it. Metadata carries `fallback` and `fallback_reason`; dataset
  validation accepts those records without a passing quality gate. The
  rejected-case audit trail is unchanged. ADR-0016.
- `train task-eval` treats abstention as a third outcome class and reports
  `abstain_rate` and `abstain_recall` (of the records the judge could not
  resolve, how many the model refused too).
- Critic escalation: `PipelineDef.retry_with_critic` (default null) names a
  critic role that runs, followed by a second judge pass, when the first pass
  is rejected. The critic never sees the first judge verdict. Records from a
  retry carry `critic_retry` and `first_pass_reasons` in metadata.

### Changed

- Training and evaluation no longer hard-require CUDA: the device plan
  resolves automatically and `qlora` degrades to plain LoRA where 4-bit is
  unavailable. `train evaluate` and `train task-eval` default to
  `--quantization auto`; `train run` accepts `--device` and
  `--quantization` overrides.
- Rewrite the README for evaluators: dataset-first quickstart, verified
  mechanics, explicit limits, and intent-based docs routing. The docs hub and
  first-model tutorial use the same commands, vocabulary, and qualifiers.
- AirLLM evaluated and not adopted (ADR-0017): layer streaming helps models
  that do not fit VRAM, but its custom training API is incompatible with the
  PEFT/TRL, KD, merge and GGUF contracts, and throughput rules out local
  dataset generation.
- Provider failures are isolated per case: the case is recorded with a
  `provider_error` reason and the batch continues instead of aborting. Run
  summaries gain `fallback` and `errors` counters.
- `run_pipeline` writes the dataset and the KD sidecar once, atomically, at
  the end of the run (temp file plus rename). A crash plus rerun can no
  longer duplicate lines, and a rerun after a config or prompt tweak no
  longer keeps stale records. The dataset file always exists after a run,
  empty when nothing is accepted.
- New `docs/reference/references.md` maps each research paper and standard to
  what it informs (judge independence, contamination, QLoRA, KD, RAG,
  graceful failure). Stale links fixed: ADR-0008 pointed at the retired
  GitLab host, README advertised a `make docs-serve` target that does not
  exist.

### Fixed

- Force `pillow>=13.0.0` to clear its known CVEs despite fastembed's `<13`
  cap, and bump `certifi` to 2026.10.19.
- Bump `filelock` to 4.2.4 in the lock, clearing CVE-2026-112907,
  CVE-2026-112913 and CVE-2026-112940 (fixed upstream in 4.2.1).
- Audit the uv lock with `pip-audit --no-deps --disable-pip` so pip's
  resolver cannot reject the Pillow override.

## [0.3.0] - 2026-10-18

BrainForge becomes a generic distillation and fine-tuning framework: born
from a security problem, generalized to any domain. Security stays the
reference domain pack; every other domain inherits the verification
machinery (judge independence, contamination tagging, post-cutoff holdout)
by default. All changes are additive; existing security workflows keep
working unchanged.

### Added

- Quickstart command: `brainforge quickstart run --domain <pack> [--input
  <dir>] [--provider mock] [--base-model X] [--epochs 1] [--strategy
  qlora|full] [--backend trl|unsloth] [--kd]` chains the pipeline, split
  preparation, training and evaluation in one command, then prints the
  next steps (GGUF/Ollama export, chat, full fine-tuning). The train step
  requires a CUDA GPU and the training extra; the dataset steps run
  anywhere, so `--provider mock` is a zero-cost dry run of the whole chain.
  `train_cmd.train_student` is extracted as the shared backend dispatch
  used by `train run` and `quickstart`.
- Knowledge distillation (experimental): `pipeline run --kd` records the
  judge's per-token top-k logprobs into a `<dataset>.kd.jsonl` sidecar, and
  `train run --kd` trains with `alpha * T^2 * CE(student_T, teacher_topk_T)
  + (1 - alpha) * CE(gold)`. New `TrainingConfig` fields `kd_alpha` (0.5),
  `kd_temperature` (2.0), `kd_topk` (8). Providers serve logprobs through
  the OpenAI-compatible chat completions API (`logprobs=true`); the mock
  provider produces word-level positions for offline runs. In KD mode the
  dataset record stores the teacher's exact output (not a re-serialization)
  so sidecar positions align with the student's gold tokens; teacher
  positions are mapped onto student tokens by character midpoint, so
  student and teacher may use different tokenizers. Top-k tokens absent
  from the student vocabulary are dropped with the teacher distribution
  renormalized. Packing is rejected for KD training.
- Abliteration (experimental): `brainforge abliterate run --model <id|dir>
  --calibration <prompts.jsonl> --output <dir> [--layers all|0,2,...]`
  computes a single refusal direction (mean hidden-state difference between
  harmful and benign calibration prompts at a 2/3-depth layer) and projects
  every attention output and MLP down projection orthogonal to it, saving
  the modified model plus `ablation_stats.json` (direction norm before and
  after, suppression ratio). Requires the training extra (CPU or GPU).
  Quality is a heuristic, not a guarantee.
- GGUF export: `train export --format gguf` converts a merged student to a
  quantized GGUF (default Q4_K_M, `--quant`) via llama.cpp
  (`convert_hf_to_gguf.py` + `llama-quantize`), writes a `Modelfile`, and
  with `--ollama <name>` registers the model with Ollama when the binary
  is available. llama.cpp is located via `--llama-cpp-path`, the
  `LLAMA_CPP_DIR` env var, or PATH; missing tools fail fast with an
  install pointer. The produced GGUF can be distributed with llmp2p
  (`llmp2p import --ollama <output-dir>` then `llmp2p seed`).
- Unsloth training backend: `TrainingConfig.backend` (`trl` default,
  `unsloth`), `train run --backend {trl,unsloth}`, and the opt-in
  `unsloth` extra (`uv sync --extra unsloth`). The backend swaps model
  loading and the trainer wrapper only; dataset preparation, splits and
  `train_summary.json` stay identical (the summary now records the
  backend). Unsloth supports 4bit or unquantized loading; 8bit fails fast
  with a pointer to the trl backend. SFTConfig construction is shared
  between both backends.
- Full fine-tuning strategy: `TrainingConfig.strategy` (`qlora` default,
  `full`) and `train run --strategy {qlora,full}`. `full` trains every
  weight in bf16 without quantization or a LoRA adapter (needs more VRAM);
  `qlora` behavior is unchanged. `train_summary.json` records the strategy.
- `ticket_triage` domain pack: IT helpdesk triage (classification, business
  priority, team routing, first-response draft) with dedicated teacher and
  judge schemas, quality gate, and example cases. Registered alongside
  `security` and `coding`; usable through the existing pipeline with any
  provider, including local models via the `local` provider type.
- Four example domain packs demonstrating the pack surface beyond security:
  `ctf` (challenge solving: category, technique, exploit path, flag),
  `code_review` (pull-request review: findings, risk, suggested patch, gate
  forbids "approved" with high/critical findings), `security_audit` (system
  audit: findings with area/priority, gate forbids critical severity at
  p3), and `agentic` (multi-turn tool-use trajectories). Each has a teacher
  and judge schema, a quality gate, and example cases.
- Multi-turn dataset records: the `agentic` pack emits assistant tool calls
  interleaved with `tool` observations via the new
  `DomainPack.build_messages(student_input, canonical, raw_assistant)` hook
  (default remains two-turn user+assistant). Dataset validation accepts the
  `tool` role when it follows an assistant message.
- `train run --kd` rejects multi-turn records with a clear error (knowledge
  distillation aligns a single assistant turn).

### Changed

- Judge and general-critic system prompts and the general critic prompt
  template, previously duplicated across the `security` and `coding` packs,
  are now shared constants in `brainforge.domains.base`. Behavior is
  unchanged; new packs reuse them instead of copying.
- Provider structured output: the retry loop is extracted into
  `_structured_with` and reused by `structured_logprobs`; the
  OpenAI-compatible provider shares one retry helper between `complete`
  and `complete_logprobs`. Behavior unchanged.
- Docs repositioned around the generic framework: README narrative
  (origin + pivot, quickstart, two-phase workflow), full CLI reference
  (the train-as-stub drift is fixed and guarded by a test), complete
  training configuration table, new how-to (ship to Ollama) and
  explanation (knowledge distillation) pages, 5 new ADRs, `ticket_triage`
  tutorial.
- `clamp_errors` moved from `train_cmd` to `cli/_common` for reuse by the
  train and abliterate commands.
- Dependency audit: one documented waiver (`--ignore-vuln
  PYSEC-2026-4217`) for fsspec<=2026.2.0, transitive via torch/datasets
  http extra and unfixable while the unsloth extra requires datasets<5.0
  (datasets 4.8.x caps fsspec at 2026.2.0). Re-check when unsloth
  supports datasets>=5.1.

## [0.2.0] - 2026-09-28

### Added

- Configurable training schedule knobs in `TrainingConfig`: `lr_scheduler_type`
  (default `cosine`, previously TRL's silent linear default), `warmup_steps`
  (5), `max_grad_norm` (1.0), `max_length` (1024), `packing`,
  `assistant_only_loss`, `attn_implementation` (`sdpa`/`flash_attention_2`/
  `eager`, default `sdpa`), `eval_batch_size` and `generate_batch_size` (4).
  All passed through to TRL `SFTConfig`; attention implementation also pinned
  on every model load (chat, task-eval, evaluate, export).
- Optional parallel case execution for dataset generation:
  `PipelineDef.concurrency` (default 1 = unchanged behavior). Results are
  collected in submission order so dataset output stays deterministic; file
  writes remain in the main thread. `UsageLogger` writes are now lock-guarded.
- `train evaluate` and `train task-eval` gained `--config` and `--batch-size`
  options (0 = config default).

### Changed

- `evaluate` (loss + perplexity) runs batched padded forward passes instead of
  one unbatched forward with an `.item()` sync per record. Perplexity is now
  the true corpus perplexity (exp of the token-weighted mean NLL) instead of
  the mean of per-sequence perplexities; existing `eval.json` values are not
  directly comparable across the change.
- `train task-eval` generates in batches (left padding) instead of one
  `model.generate` per record; `run_task_eval` now takes a batched generate
  callable (list in, list out).
- RAG vector search caches chunks in memory per `VectorStore` instance instead
  of a full sqlite table scan per query (invalidated on `add`/`clear`);
  `Retriever.index` persists all vectors in one write instead of rewriting
  `vectors.npy` per batch; `HashingBackend` memoizes token digests.

### Fixed

- `train run --resume` picked the latest checkpoint with a lexicographic sort,
  silently resuming from an older checkpoint once step numbers cross 999
  (e.g. `checkpoint-999` over `checkpoint-1000`); checkpoints are now sorted
  by numeric step.

## [0.1.0] - 2026-09-21

### Added

- Task-level evaluation harness (`train task-eval`): verdict accuracy, FP/FN
  rates and CWE classification accuracy on the post-cutoff holdout, scored
  against the judge-verified answer stored in each record (`task_eval.json`).
- Interactive chat with a trained student: `train chat` (adapter or merged
  model, greedy decoding via the model chat template).
- Training checkpointing: `save_strategy="steps"` with `TrainingConfig.save_steps`
  (default 100, keep last 2), seeded runs (`TrainingConfig.seed`, default 42)
  and `train run --resume` (TRL native resume from the latest checkpoint).
- Real QLoRA training pipeline: `train_qlora` (TRL `SFTTrainer`, bitsandbytes
  NF4/8bit quantization, gradient checkpointing, `TrainingConfig`-driven),
  `evaluate` (loss + perplexity on the post-cutoff split, `eval.json`) and
  `export` (LoRA merge). CLI: `train run` with `--dataset-dir`,
  `--epochs`, `--base-model`, `--output`; per-run output directories under
  `experiments/`.
- `train evaluate`/`train export`/`train task-eval`/`train chat` now default
  `--model` to the latest run directory under `experiments/`.
- CPU smoke training job in CI: 1 LoRA step on a tiny model, no GPU or
  bitsandbytes needed (`make train-smoke-cpu`, `smoke-cpu` CI job). The smoke
  test skips only when torch is missing; missing-training-deps or an
  unreachable HF hub now fail the job instead of silently passing.
- GPU CI on all three forges: GitHub `GPU` workflow (manual smoke + full
  train -> evaluate with 14-day artifacts), GitLab manual `train` job
  (`tags: [gpu]`), Forgejo `gpu-*.yml` dispatch workflows (untested runner).
- `GPU train via SSH` workflow: runs the training chain on the GPU host over
  SSH from a standard runner (secrets `SSH_HOST`, `SSH_USER`, `SSH_KEY`).
- GPU host runbook: docs/how-to/register-gpu-runner.md (Windows runner
  registration, OpenSSH Server setup, first training run).
- Portable CI: the same six gates run on GitHub Actions (reference), GitLab
  CI (`.gitlab-ci.yml`, pinned `uv==0.12.7` and gitleaks image `v8.30.1`),
  Forgejo (`.forgejo/workflows/ci.yml`, act_runner, untested against a live
  runner), and locally via `make ci` (new `secrets`, `build`, `audit` Make
  targets).
- Dependency CVE audit job (`pip-audit --strict` over exported runtime
  requirements) in the GitHub Actions CI.
- Dependabot: weekly updates for pip and GitHub Actions dependencies.
- Coverage artifact: `coverage.xml` uploaded by the `test` job (7-day
  retention).
- Branch protection on `main`: all CI status checks required before merge.
- GitHub Actions CI mirroring the GitLab pipeline: ruff lint, gitleaks secret
  scan over full history, unit tests with coverage, config validation plus
  mock pipeline run, and package build published as a 7-day artifact.
- Manual `GPU smoke` workflow (`workflow_dispatch`) targeting a self-hosted
  runner with the `gpu` label for the training smoke test.
- Documentation restructured following Diataxis: guided tutorial, six how-to
  guides, eight reference pages (including new quality-gates and
  dataset-format references), and three explanation pages (architecture,
  contamination, judge correlation).
- Architecture Decision Records in `docs/adr/` (MADR 3.0): index, blank
  template, and ten decision records covering configuration, ensemble and
  judge independence, contamination controls, provider abstraction, RAG,
  domain packs, dataset format, tooling, cache and training targets.
- Coverage badge: GitLab coverage regex on the `test` job.
- Subprocess CLI-chain integration test (`tests/integration/`, opt-in via
  `BRAINFORCE_IT=1`): pipeline run (mock) -> dataset validate -> train prepare
  on the real filesystem, no API keys or GPU.
- Strict mypy typing gate (pydantic plugin, `disallow_untyped_defs`): zero
  errors on `src/`, enforced by a `mypy` job on all three CI systems.
- Blocking coverage gate (`fail_under = 85`, `show_missing`) on all three CI
  systems' test jobs.
- Mutation testing via mutmut (v3): local `make mutate` target plus
  CONTRIBUTING rule to triage surviving mutants after touching core logic.
- ~40 new unit tests covering previously indirect paths: pipeline judge
  contracts, training `prepare`, case builder, dataset validation, mock
  provider branches, CLI models/teacher paths, split fallbacks and defaults,
  engine usage logging and RAG metadata.

### Changed

- `evaluate` now honors the configured quantization (`--quantization
  4bit|8bit|none`) instead of always loading in 4-bit.
- `train prepare` writes the default output to `datasets/prepared/`, the
  directory `train run`/`evaluate`/`task-eval` read by default; the `--output`
  override is unchanged.
- `train run --resume` resumes the latest existing run directory instead of
  creating a new one.
- `latest_run_dir` resolves a run by modification time and honors the
  configured `training.output_dir`.
- CI workflows now install the toolchain through mise (`jdx/mise-action@v4`
  reading `mise.toml`) instead of pinning uv separately.
- CI moved from GitLab to GitHub: badges and clone URL in the README now point
  at `log0u7/brainforge`, CONTRIBUTING reworded for pull requests, and
  `docs/reference/ci.md` documents the GitHub Actions workflows.
- README rewritten: badges, 30-second quickstart with expected output,
  feature table, principles, provider overview and Diataxis docs routing.
- mkdocs navigation reorganized into Tutorials / How-to guides / Reference /
  Explanation / Decision records; Pages job builds with `--strict`.
- Provider wrapper subclasses (OpenRouter/Zen/MLGW/local) replaced by a
  `_DEFAULT_BASE_URLS` mapping in the provider registry: every non-mock type
  resolves to `OpenAICompatProvider`, base URL from config or registry
  default.
- Shared `load_student_model()` (new `training/models.py`): chat and
  task-eval now use one loader for merged models and LoRA adapters.
- `PipelineContext` dataclass inlined into `pipeline/engine.py`.

### Fixed

- `train task-eval` (CLI path): real generation now flattens the message list
  into a single content string, matching the typed `generate(str | list[str])`
  contract; `prediction_from_text` no longer swallows unexpected errors as
  "miss".
- `train run`/`evaluate`/`task-eval`/`chat`/`export` fail with a clear message
  instead of a raw traceback when an input file or model path is missing
  (OSError clamped to a clean exit).
- `train run --resume` on a run without checkpoints fails fast with a clear
  message instead of a raw HF Trainer `ValueError`.
- Removed dead code in `train chat` (misleading `name_or_path` argument,
  redundant `generate_reply_fn`) and the pointless double dataset read in
  `dataset split`.
- `case.id` is validated against `[A-Za-z0-9_-]{1,64}`, preventing path
  traversal via crafted case files.
- Post-cutoff records no longer leak into the `train` split: they are now
  exclusive to `test_postcutoff` (the anti-contamination benchmark).
- Response cache is now consulted by `structured()` calls; previously every
  pipeline structured call bypassed the sqlite cache.

### Security

- `ProviderConfig.base_url` now validates scheme (http/https) and rejects
  link-local and cloud-metadata hosts (SSRF guard); loopback stays allowed for
  local gateways.
- Removed the committed `MLGW_API_KEY:deadbeef` placeholder default from the
  sample config and docs (empty default like the other providers; the provider
  fails at call time when the key is unset).

### Removed

- mkdocs site (`mkdocs.yml`) and `mkdocs-material` dev dependency; the
  `docs/` tree stays as plain markdown rendered by GitHub.
- GitLab remote: the repository lives on GitHub only.
- Legacy flat doc pages (`docs/architecture.md`, `docs/configuration.md`,
  `docs/providers.md`, `docs/domain-packs.md`, `docs/rag.md`,
  `docs/dataset.md`, `docs/training.md`, `docs/cli.md`, `docs/ci.md`)
  migrated into the new structure.
- `sqlite-vec` declared extra (never imported).
- Provider wrapper modules (`providers/openrouter.py`, `zen.py`, `mlgw.py`,
  `local.py`) in favor of the registry mapping.
- `pipeline/context.py` (inlined into the engine).
- Dead code: `QualityGateError` (never raised), `SplitName` enum (never
  imported), `list_models()` provider method (no caller),
  `build_roles_without_cache()` helper (no caller), `RoleRegistry.kinds()`
  (test-only), unused `DEFAULT_REJECTED_DIR`/`DEFAULT_EXAMPLES_DIR`
  constants, `golden/` placeholder directory.

## [0.0.0] - 2026-08-31

Initial MVP release.

### Added

- JSON configuration system with pydantic models, `${VAR:default}` environment
  expansion, JSON Schema export/check, and enforced judge independence
  (judge provider and model family must differ from every teacher).
- Provider layer: generic OpenAI-compatible provider with retries, timeouts and
  structured-output parsing; OpenRouter, OpenCode Zen (`chat_completions`
  style), MLGW, local (Ollama-compatible) adapters; deterministic mock provider
  with generic JSON-Schema instance generation; sqlite response cache keyed on
  provider/model/role/messages/params/RAG context.
- Observability: per-call JSONL usage logs (tokens, latency, retries, cache
  hits, estimated cost from optional pricing config).
- Model and role registries with kind inference (teacher/critic/judge).
- Domain packs: `security` (CWE/severity/evidence schemas, security teacher,
  coding teacher, adversarial judge, quality gates) and `coding` (code analysis
  schemas); generic fallback pack for future domains.
- Pipeline engine: role steps, pipeline context, cost modes (cheap/standard/
  maximum), optional teacher ablation via explicit steps, unresolved-verdict
  rejection, `recitation_risk` tagging from case source dates vs teacher
  knowledge cutoffs.
- Local RAG: text/markdown/code/JSON loaders, markdown-aware chunker, fastembed
  (ONNX, CPU) embeddings with deterministic hashing fallback backend, sqlite +
  numpy vector store with full retrieval provenance.
- Dataset tooling: case builder (JSON cases and plain code files, git commit
  dates), JSONL writer with teacher/judge/RAG provenance, record validation,
  quality gate, exact + near-duplicate detection (Jaccard shingles),
  source-grouped train/validation/test splitting plus post-cutoff holdout.
- Training preparation: validate/split/export for TRL; QLoRA, evaluate and
  export stubs (phase 2); GPU smoke module for the manual CI job.
- Experiments: dated run directories with config snapshot, dataset copy,
  metrics (contamination stats, teacher/judge agreement rates) and a generated
  markdown report including correlated-bias warnings.
- CLI (`brainforge`): `config`, `models`, `roles`, `teacher`, `pipeline`,
  `rag`, `dataset`, `train` command groups with rich output.
- Documentation: README, CONTRIBUTING, ROADMAP, mkdocs-material site.
- CI: GitLab pipeline with lint (ruff), secrets (gitleaks), tests, config
  validation, build, mkdocs Pages, and a manual GPU-tagged training smoke job.
- Example cases spanning a teacher knowledge cutoff (command injection,
  SQL injection, stored XSS) and a working example configuration.
