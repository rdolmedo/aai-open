# Other benchmarks

Eval code for benchmarks outside the AAI-open index: SWE-bench Pro V2, SWE-bench Science, DeepSWE v1.1, PaperBench
(Code-Dev), Harvey LAB, HealthBench, IMO-AnswerBench and IMO-ProofBench. Terminal-Bench 2.1 runs through
`aa_evals/tb21`. No benchmark items are included; each is downloaded from its official source.

## Setup

**Agentic benchmarks** run as campaigns of `synth/controller.py`, the same harness that generates our synthetic
training traces, so train and test settings match:

- Agent: Pi 1.2.0 with its default system prompt and four tools (read, bash, edit, write).
- Sandbox: Harbor tasks in `harbor_ns` (user namespaces, no Docker).
- Context: 131,072 tokens, at most 16,384 output tokens per request.
- **Arm F** (the default): no compaction. Near the context limit the agent gets a notice to finish now.
- **Arm C** (optional): up to 2 compactions, then the same notice. It replays arm F's transcript up to the first
  notice and continues from there (`synth/branch.py`).
- Agent time limit: 6 h. Where the official limit is shorter, a snapshot taken at that limit is graded too.

**Single-turn benchmarks** (HealthBench, IMO) call the model directly. IMO uses `m5/ds/gen_flat.py`.

**Judge:** Qwen3.8-27B at medium effort, self-hosted, for every judged benchmark.

## Benchmarks

| Benchmark | Code | Items x attempts | Grading | Differences from the official setup |
|---|---|---|---|---|
| SWE-bench Pro V2 | `aa_evals/swebenchpro` | 100 of 642 x 3 | official verifier on a clean image | Pi agent; stratified subset (`subset100.txt`); 6 h limit, also scored at the official 50 min |
| SWE-bench Science | `evals2/swesci` | 119 x 4 | official verifier images | Pi agent; 6 h limit, also scored at the official 90 min; more sandbox memory and disk |
| DeepSWE v1.1 | `ev2/deepswe` | 113 x 4 (some rows x 1) | official verifier | Pi agent; headline grades all work in the tree at the official 3 h limit, the official committed-only score is reported next to it |
| PaperBench Code-Dev | `aa_evals/paperbench` | 20 x 3 | port of the official SimpleJudge (code only) | Pi agent; offline sandbox; Qwen judge |
| Harvey LAB | `aa_evals/harveylab` | 250 of 1,251 x 1 | port of Harbor rewardkit 0.1.4 | Pi agent; stratified subset; Qwen judge |
| HealthBench | `m5/healthbench/eval` | 5,000 x 1, or a fixed 1,000 subset | port of OpenAI simple-evals | Qwen judge instead of GPT-4.1 |
| IMO-AnswerBench | `m5/imobench/eval_*.py` | 399 x 4 (some rows x 2) | LLM judge, prompt from Marin | Qwen judge |
| IMO-ProofBench | `m5/imobench/pb_*.py` | 60 x 8 (some rows x 4) | LLM judge, prompt from Marin | Qwen judge |

The IMO judge prompts are the IMO-Bench paper's autograder prompts as used in
[Marin](https://github.com/marin-community/marin) (#11764, #11967). The SWE-bench Science grading follows the design
in Marin #12108 and #12109.

## Running

`campaigns/` has one arm F config per agentic benchmark (PaperBench's covers 19 papers; Robust CLIP ran separately with
the same settings). Launch one with `python -m synth.prepare CONFIG.toml --submit`, then grade the campaign directory:

    # SWE-bench Pro
    python -m aa_evals.swebenchpro.fetch_v2 --commit 66f92766bba642462d4bbe5479e83f91f9211862 --out V2
    python -m aa_evals.swebenchpro.bundle agent --v2 V2 --out BUNDLES
    python -m aa_evals.swebenchpro.grade collect --grade-dir G --model NAME --arm F=CAMPAIGN
    python -m aa_evals.swebenchpro.grade regrade --grade-dir G --v2 V2 --run-id ID
    python -m aa_evals.swebenchpro.grade score --grade-dir G

    # SWE-bench Science
    python -m evals2.swesci.prepare_tasks --release HF_DIR --out BUNDLE
    python -m evals2.swesci.grade campaigns CAMPAIGN

    # DeepSWE: see the docstrings of bundle.py, gate.py, regrade.py and summarize.py in ev2/deepswe

    # PaperBench and Harvey LAB
    python -m aa_evals.paperbench.tasks --split all --out TASKS
    python -m aa_evals.paperbench.grade --campaign CAMPAIGN --out GRADES
    python -m aa_evals.harveylab.tasks --out TASKS
    python -m aa_evals.harveylab.grade --campaign CAMPAIGN --out GRADES

    # HealthBench
    python3 -I m5/healthbench/eval/generate.py --model MODEL --run RUN
    python3 -I m5/healthbench/eval/grade.py responses --run RUN
    python3 -I m5/healthbench/eval/score.py run --run RUN

    # IMO-AnswerBench (ProofBench: pb_score.py)
    python -m m5.imobench.eval_prep ab --out ROWS.jsonl
    python -m m5.imobench.eval_gen --tasks ROWS.jsonl --out RUN --model MODEL
    python -m m5.imobench.eval_grade --run RUN

This is the code as we ran it on our HTCondor cluster. Paths, model registries and judge endpoints are ours (rewritten
to neutral paths at export) and need adapting before it runs elsewhere.
