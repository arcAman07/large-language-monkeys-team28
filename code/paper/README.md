# Paper reproduction

The default workflow reanalyzes the published attempts. It uses the pinned Monkey Business release for GSM8K, MATH, CodeContests, and MiniF2F-MATH, and the authors' pinned SWE-bench Lite evaluation summary. The four released suites contain 10,000 samples per problem and model. SWE-bench Lite covers 300 issues with up to 250 recorded attempts. The replay counts crashed attempts as failures and uses the authors' adjudication of flaky tests. [Paper](https://arxiv.org/html/2407.21787v3), [Monkey Business](https://huggingface.co/datasets/ScalingIntelligence/monkey_business), [SWE-bench Lite evaluations](https://github.com/ScalingIntelligence/swe-bench-lite-samples)

## Methods

- **Pass@k.** Average \(1-\binom{n-c}{k}/\binom{n}{k}\) across problems. The paper reports all-zero Pythia coverage on CodeContests, whose Pythia samples are absent from this release.
- **Compute estimate.** With \(P\) parameters, \(L\) layers, hidden size \(d\), and context length \(t\), use \(2(P+2Ld\,t)\) per token. Charge prompt prefill once and \(k\) expected decodes. Estimate the decode costs from 128 completions per problem and one estimated end token. `shared_flop_budgets.csv` interpolates within overlapping log-FLOP ranges.
- **Scaling and alignment.** Fit \(c(k)=\exp(a k^b)\) on up to 40 distinct log-spaced budgets and evaluate errors on a 100-point grid. For horizontal alignment, divide a model's budget by the budget needed to reach its family's best pass@1.
- **Selection.** Use 100 seeded permutations and compare nested prefixes. The plurality code groups normalized numeric and Minerva final-answer strings. The paper also uses `is_equiv` for general symbolic equivalences. Coverage and correctness of picked candidates use the released judgments. The Qwen weighted vote sums sigmoid-transformed yes/no logit margins. [Sections 2–4 and Appendix D](https://arxiv.org/html/2407.21787v3)

## Rebuild compact inputs

Run from `code/` after installing `requirements-paper.txt`.

~~~bash
mkdir -p data/raw
curl -fL 'https://huggingface.co/NousResearch/Meta-Llama-3-8B-Instruct/resolve/53346005fb0ef11d3b6a83b12c895cca40156b6c/tokenizer.json' \
  -o data/raw/llama3_tokenizer.json
python -m paper.prepare --llama-tokenizer data/raw/llama3_tokenizer.json \
  --math-cache data/raw/math --refresh
python -m paper.coverage
python -m paper.selection --math-cache data/raw/math
~~~

The full completion text is a local build input. The ZIP bundles the smaller correctness and answer-group caches.

## Original model generation and reward scoring

For math, serve the original checkpoint with vLLM's OpenAI-compatible completions endpoint. The runner uses the released prompts, temperature 0.6, top-p 1, and task stop markers. The example uses 32 attempts of at most 512 tokens. Set 10,000 attempts and 5,120,000 total decode tokens for the paper's full math generation count. The fresh MATH wrapper grades normalized final answers. The authors' grader implements symbolic equivalence. [Original sampling settings](https://arxiv.org/html/2407.21787v3#A1)

~~~bash
python -m paper.generate --backend vllm --model meta-llama/Meta-Llama-3-8B-Instruct \
  --source data/raw/math/GSM8K_Llama-3-8B-Instruct.parquet \
  --attempts 32 --decode-tokens 16384 --limit 127 --output data/raw/fresh_gsm8k
~~~

Use a separate Python 3.11 CUDA environment with `requirements-armorm.txt` to run the original pinned ArmoRM model. Its official implementation uses custom model code. Set `--samples 10000` to score the full release configuration. The original checkpoint's scoring path is supplied for CUDA. The recorded reward curves use the local Qwen checkpoint. [ArmoRM checkpoint](https://huggingface.co/RLHFlow/ArmoRM-Llama3-8B-v0.1)

~~~bash
python -m pip install -r requirements-armorm.txt
python -m paper.armorm --source data/raw/math/MATH_Llama-3-8B-Instruct.parquet \
  --samples 32 --output data/raw/armorm_math_8b.npz
python -m paper.selection --armorm data/raw/armorm_math_8b.npz --output reproduced/armorm
~~~

Use the authors' `commands.md` and pinned environments for fresh CodeContests generation, test-case evaluation, and Lean4/MiniF2F verification. For new SWE-bench rollouts, the paper used DeepSeek-Coder-V2-Instruct and Moatless Tools at `a1017b78e3e69e7d205b1a3faa83a7d19fce3fa6`. The archived coverage uses their prior unit-test evaluations. [Pinned upstream code](https://github.com/ScalingIntelligence/large_language_monkeys/tree/ed2bdb06bcfcbda1ed7d9c2bff87c2db10c3ee78), [SWE-bench logs and harness](https://github.com/ScalingIntelligence/swe-bench-lite-samples)

The [equal-dollar extension](../extensions/swe_equal_budget/) adds the latest project comparison using the same 300-issue manifest and Moatless revision. Its README covers the archived sweep and the fresh, paired GPT-4o and Claude pilot.

## Rebuild the new experiments

PRM800K provides human labels on MATH solution steps. The cohort has 48 invalid and 48 fully graded valid solutions with distinct questions and exact matching final-answer strings. The verifier receives the question and step prefix. The recorded controls use final-answer correctness and whole-solution judgments. The balanced sample supports comparisons of recall and specificity conditional on a correct final answer. [PRM800K](https://github.com/openai/prm800k/tree/7ecc794703b2877f63226f2477a49b34f9b25163)

~~~bash
curl -fL 'https://media.githubusercontent.com/media/openai/prm800k/7ecc794703b2877f63226f2477a49b34f9b25163/prm800k/data/phase2_test.jsonl' \
  -o data/raw/phase2_test.jsonl
python -m pip install -r requirements-verifier.txt
python -m extensions.steps --source data/raw/phase2_test.jsonl --score
~~~

The hosted allocation pilot supplies the authors' prompts as chat messages and compares allocations under the same planned decode allowance. The run manifest specifies the planned arms and the request log records input and output tokens. The replay uses questions with a complete set of responses across all planned arms. Supply the relevant provider key through the environment or a private `--credentials-file` for a new run.

~~~bash
python -m paper.generate --backend openai --model gpt-4o-mini-2024-07-18 \
  --source data/raw/math/GSM8K_Llama-3-8B-Instruct.parquet \
  --limit 20 --max-prompt-price 0.15 --max-completion-price 0.60 \
  --budget-usd 0.12 --output reproduced/fresh_allocation
~~~
