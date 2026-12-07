# Team 28 — Large Language Monkeys

CS 8803 Deep Reinforcement Learning · Fall 2026

The [paper implementation](paper/) reconstructs the baseline experiments. The [extensions](extensions/) test the team's proposals using the released samples, local model scores, and fresh hosted generations. [Brown et al., paper and appendix](https://arxiv.org/html/2407.21787v3)

## Reproduce the submission

From this folder, use Python 3.11. The included inputs allow CPU replay after installing dependencies.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-paper.txt
python reproduce.py --verify
```

Outputs go to `reproduced/`. Verification checks the regenerated CSVs against the saved tables with a small tolerance for floating-point differences. It checks that each expected plot is a readable PNG of the expected size. The replay uses saved judgments, model scores, and responses. The [paper instructions](paper/README.md) cover rebuilding those inputs and running the models.

Run the offline regression tests with `python -m unittest test_replay`.

## Paper experiments

| Paper experiment | Evaluation delivered |
| --- | --- |
| Coverage across benchmarks | Unbiased pass@k on all five tasks, including SWE-bench Lite with and without the 34 flaky issues. [Coverage CSV](paper/results/coverage.csv) · [Plot](paper/results/coverage.png) |
| Scaling across model sizes | All 22 released task/model combinations, including Llama, Gemma, and Pythia where the authors released judgments. [Comparison](paper/results/model_comparison.png) |
| Compute and price | Llama-3 8B and 70B at matched estimated FLOPs on four tasks. The API price table uses historical inputs from the paper. [FLOP comparison](paper/results/compute_comparison.png) · [Historical costs](paper/results/historical_api_costs.csv) |
| Scaling laws | Exponentiated power-law fits and horizontal alignment within model families on MATH. [Fits](paper/results/scaling_fits.png) · [Alignment](paper/results/curve_alignment.png) |
| Coverage and selection | 100 paired subsets for each GSM8K and MATH Llama pool. The replay also implements best-of-N and reward-weighted vote using local Qwen scores on GSM8K. [Selection results](paper/results/selection.csv) · [Plot](paper/results/selection.png) |

SWE-bench Lite reproduces **15.87% → 56.00%** from one to 250 attempts and reaches **54.14%** at 250 after excluding flaky issues. On MATH with Llama-3-8B-Instruct, coverage grows from **82.90% to 98.44%** between 100 and 10,000 attempts. Normalized plurality grows from **42.00% to 42.79%** over the same budgets.

The [original-model instructions](paper/README.md#original-model-generation-and-reward-scoring) provide the ArmoRM CUDA runner and the upstream vLLM, Lean, and Docker entry points. The saved coverage is reconstructed from the paper's judgments. Our MATH grouping approximates the original symbolic equivalence checks. Recorded Qwen results identify their checkpoint explicitly.

## Team extensions

Ideas 3 and 5 are the two evaluated final-project proposals from slide 24. The remaining rows document the other experiments and proposals discussed in the deck.

| Proposal | Recorded comparison |
| --- | --- |
| Slide 24, idea 1. Use model-written tests to select patches | Pending. The proposed experiment fixes the patch pool, ranks patches using generated tests, and uses withheld SWE-bench tests for final grading. |
| Slide 24, idea 2. Equal-dollar GPT-4o versus Claude | The archives contain **290 issues with cost records for both models**. At $0.10 per issue, GPT-4o has **46** affordable solves versus Claude's **30**. At $0.25, GPT-4o has **67** versus Claude's **79**. The fresh $12 repeated-attempt pilot awaits Voyage credentials and has no measured solve rate. [Cost sweep and pilot setup](extensions/swe_equal_budget/) |
| Slide 24, idea 3. Sample more or check better | At the 1,024-token-equivalent cap, voting scores **85.79%**, Qwen best-of-N **79.54%**, and Qwen-weighted voting **84.38%**. At equal candidate count \(k=32\), Qwen-weighted voting scores **88.98%**, ordinary vote **87.40%**, and Qwen best-of-N **75.57%**. Weighted voting at equal count charges extra judge work. [Matched caps](results/summary.csv) · [Equal counts](paper/results/selection.csv) |
| Slide 24, idea 5. Check MATH reasoning | Among PRM800K solutions with correct final answers, Qwen step checks found **25/48 faulty chains** and accepted **27/48 valid chains**. The whole-solution judge found **7/48** and accepted **43/48**. The step checker flagged the human first error first in **6/48** faulty chains. [Step results](extensions/results/steps/summary.csv) |
| Slide 24, idea 4. Forecast from the first 100 | The Llama-3-8B-Instruct MATH forecast at 10,000 was **97.16%** versus **98.44%** observed. MiniF2F was **64.56%** versus **48.46%**, a 16.09-point error before rounding. [Forecast results](extensions/results/sampling/scaling_forecast.csv) |
| Slide 20. Adaptive stopping and diversity | Stop after a three-vote lead and 75% support, with a minimum of four and a maximum of 32 attempts. GSM8K Llama-3-8B-Instruct used **10.24** attempts for **86.55%** accuracy. A fixed random mixture with the same mean count scored **85.63%**, and fixed 32 scored **86.61%**. [Adaptive results](extensions/results/sampling/adaptive.csv) · [Diversity](extensions/results/sampling/diversity.csv) |
| Slide 20. One long attempt or multiple shorter attempts | Fresh GPT-4o mini completions on 20 matched GSM8K problems. With a planned 384 decode tokens per question, \(1\times384\), \(2\times192\), and \(4\times96\) attained **100%, 95%, and 45%**. The short arm contained **52/80** unparseable completions. The usage-based list-price cost estimate was **$0.02792**. [Fresh run](extensions/results/hosted_allocation/) |

## Individual runs

~~~bash
python -m paper.coverage
python -m paper.selection
python evaluate.py
python -m extensions.steps
python -m extensions.sampling
python -m extensions.swe_equal_budget.archive
python -m paper.generate --replay --output extensions/results/hosted_allocation
~~~

The matched-budget study's [run metadata](results/run.json) records its seeds, versions, and input hashes. The [trial-level table](results/outcomes.csv) records selected answers, oracle outcomes, and actual completion counts.

## Matched-budget study setup

- **Data.** Use all 127 GSM8K questions in the authors' public Llama-3-8B-Instruct release. Draw 32 of the 10,000 completions per question uniformly without replacement with seed 28. Use 100 seeded permutations of each fixed pool, sharing each candidate order across all policies and budgets. The paper generated its completions at temperature 0.6, with five examples in the prompt and a 512-token generation limit. [Monkey Business dataset card](https://huggingface.co/datasets/ScalingIntelligence/monkey_business#dataset-creation)
- **Baseline.** Spend the cap on generating a prefix of the candidate order and choose the most frequent numeric final answer by plurality. The parser groups equivalent decimals and strips commas and dollar signs after the `####` marker. An unparseable completion consumes generation budget and casts no vote.
- **Modification.** Generate and score a smaller prefix. For each parseable completion, give Qwen only the question and proposed solution and compute the next-token logit for `Yes` minus the logit for `No`. Return the final answer of the highest-scoring candidate. For both methods the first occurrence wins a tie. A plurality vote over the checked prefix measures the effect of changing the selector while holding available solutions fixed. [Qwen checkpoint](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306)
- **Budget.** Use caps of 256, 512, and 1,024 Llama decode-token equivalents. A completed sample costs its re-tokenized length plus an estimated stop token, capped at 512. Scoring adds `0.1925 × verifier input tokens` using the nominal parameter ratio `1.54B / 8B`. The scorer charges the full question, solution, and chat prompt and skips candidates with no parseable answer. Each policy stops at the first candidate it cannot finish within the cap. The replay assumes the common generation prompt prefill is shared and omitted from the cap. [Llama 3 tokenizer](https://huggingface.co/NousResearch/Meta-Llama-3-8B-Instruct/blob/53346005fb0ef11d3b6a83b12c895cca40156b6c/tokenizer.json)
- **Metrics.** Selected-answer accuracy grades the returned number against the reference. Oracle coverage checks whether an affordable prefix contains a correct answer. No selected answer counts as incorrect. The paired 95% percentile bootstrap averages each question's 100 trials before resampling the 127 questions 5,000 times.

## Results and discussion

Plurality voting had higher selected-answer accuracy at every tested cap. The intervals below are pointwise paired 95% bootstrap intervals in percentage points. [Comparison plot](results/comparison.png)

| Budget | Mean candidates, vote / check | Plurality vote | Qwen best-of-N | Qwen minus vote (95% CI) |
| ---: | ---: | ---: | ---: | ---: |
| 256 | 2.55 / 1.56 | 77.93% | 76.43% | −1.50 pp [−2.41, −0.55] |
| 512 | 5.57 / 3.60 | 83.10% | 78.68% | −4.43 pp [−6.96, −2.12] |
| 1,024 | 11.60 / 7.68 | 85.79% | 79.54% | −6.25 pp [−9.97, −2.72] |

At the 1,024-token cap, 96.65% of voting prefixes and 95.01% of checked prefixes contained a correct answer. Voting over the checked prefix alone reached 84.68%. The smaller candidate set accounts for 1.11 points of the accuracy gap, and changing the selector on that same set accounts for 5.14 points. At the smallest cap, the Qwen selector gained 0.28 points over voting on its own prefix, while spending the whole cap on sampling gave majority voting a larger pool and a 1.50-point overall lead.

Two trials at the 1,024-token cap show where ranking helps and fails. In problem 958, Qwen picked the only candidate that recovered the true attendance of 40 by dividing 48 by 1.2. The checked prefix contained six votes for 38. In problem 1132, Qwen gave its highest score to a solution that incorrectly totaled \$5,000, \$10,000, and \$30,000 as \$50,000. Five of the seven checked candidates returned the correct \$45,000. Both examples use repeat 0 in the trial-level CSV.

Halving and doubling the verifier charge produced 1,024-token deficits of 6.07 and 6.48 points, respectively. At the 256-token cap, halving the charge reduced the deficit to 0.37 points and its confidence interval included zero. Replay these settings with `--verifier-cost 770` and `--verifier-cost 3080`.

The budget measures estimated work from parameter counts and token lengths. Actual serving costs depend on attention, batching, padding, and prompt caching. The results apply to one generator and verifier on this GSM8K subset, with confidence intervals conditional on the 32 sampled completions per problem. The project's numeric grader agreed with the released correctness flags on all 4,064 completions.

## Rebuild the sample pool and score it

This path downloads the approximately 367 MB source file, the tokenizer, and approximately 3.1 GB of Qwen weights. CPU inference works with enough memory for the model. Use Apple MPS or CUDA to speed up scoring. The archived scores were computed with PyTorch on Apple MPS in bfloat16. Rescoring on a different device or precision can change near-tied rankings.

```bash
python -m pip install -r requirements-verifier.txt
mkdir -p data/raw
curl -fL 'https://huggingface.co/datasets/ScalingIntelligence/monkey_business/resolve/main/GSM8K_Llama-3-8B-Instruct.json?download=true' -o data/raw/monkey_business.json
curl -fL 'https://huggingface.co/NousResearch/Meta-Llama-3-8B-Instruct/resolve/53346005fb0ef11d3b6a83b12c895cca40156b6c/tokenizer.json' -o data/raw/llama3_tokenizer.json

python prepare.py --source data/raw/monkey_business.json \
  --tokenizer data/raw/llama3_tokenizer.json --output data/raw/rebuilt_pool.json.gz
python score.py --pool data/raw/rebuilt_pool.json.gz --output data/raw/rebuilt_scores.json.gz
python evaluate.py --pool data/raw/rebuilt_pool.json.gz \
  --scores data/raw/rebuilt_scores.json.gz --output reproduced/full
```

Preparation verifies the SHA-256 fingerprints of the source and tokenizer. Scoring auto-selects CUDA, Apple MPS, or CPU. Use `--device cpu` to force a CPU run or reduce `--batch-size` if device memory is limited. Use `--local-files-only` when the pinned model is already cached.

The [data license notice](data/LICENSE.txt) identifies the public benchmark sources. [Monkey Business license](https://huggingface.co/datasets/ScalingIntelligence/monkey_business#license), [GSM8K license](https://github.com/openai/grade-school-math/blob/master/LICENSE), [PRM800K license](https://github.com/openai/prm800k/blob/main/LICENSE)
