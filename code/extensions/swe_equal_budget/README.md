# Equal-dollar GPT-4o versus Claude on SWE-bench Lite

This implements slide 24, idea 2. Both arms in the fresh protocol start from the same base commit per issue, use the paper's Moatless search/identify/relevance/plan/edit flow, and share a dollar cap and Voyage retrieval index. The archived results give an initial comparison across price caps on the historical data. [Paper setup](https://arxiv.org/html/2407.21787v3#A2), [Moatless source and evaluations](https://github.com/aorwall/moatless-tools/tree/a1017b78e3e69e7d205b1a3faa83a7d19fce3fa6)

The retrospective is complete. The 20-issue pilot is awaiting access to Voyage retrieval. A smoke test in a local Linux Docker VM regraded a released GPT-4o patch for `mwaskom__seaborn-3190` and resolved it with the pinned evaluator. The smoke test reused a published patch and spent $0 on model APIs. [Official smoke-test output](results/grader_smoke.json)

## Recorded results

Moatless's 2024 archives contain one released attempt per issue and per model. The GPT-4o archive reports 74 of 300 issues resolved and records $41.229290 across 299 costs. Claude 3.5 Sonnet reports 80 of 300 resolved and records $48.390852 across 291 costs. The retrospective considers the 290 issues with costs in both archives. A patch contributes a solve if its recorded cost fits the cap and its published SWE-bench result passed.

| USD cap per issue | GPT-4o affordable attempts | GPT-4o solves | Claude affordable attempts | Claude solves |
| ---: | ---: | ---: | ---: | ---: |
| 0.10 | 133 | 46 / 290 (15.86%) | 67 | 30 / 290 (10.34%) |
| 0.15 | 194 | 55 / 290 (18.97%) | 160 | 57 / 290 (19.66%) |
| 0.25 | 252 | 67 / 290 (23.10%) | 246 | 79 / 290 (27.24%) |
| 0.30 | 271 | 70 / 290 (24.14%) | 267 | 79 / 290 (27.24%) |

Summed historical costs use Moatless's `info.total_cost` field. The arms' temperatures, token limits, and prompts varied. The cap sweep measures affordability of complete recorded attempts and cannot estimate the result of early stopping or allocating leftovers to another attempt. The [paper's historical price table](../../paper/results/historical_api_costs.csv) uses the paper's rounded per-attempt estimates.

[Issue-level records](results/archive_attempts.csv) · [All caps](results/archive_caps.csv) · [Cost totals](results/archive_totals.csv) · [Plot](results/archive_caps.png)

Replay from `code/` with the dependencies in `requirements-paper.txt`.

~~~bash
python -m extensions.swe_equal_budget.archive
~~~

To recreate the compact inputs from the public archive, download and extract the [pinned Moatless source archive](https://github.com/aorwall/moatless-tools/archive/a1017b78e3e69e7d205b1a3faa83a7d19fce3fa6.tar.gz), then pass its directory with `--upstream`. The generation input includes only the issue ID, repository, base commit, and problem statement.

## Fresh pilot protocol

The approved pilot draws 20 of 300 issues by hashing the issue ID with seed 28 before any generation. The full setting uses all 300. The direct provider arms are `gpt-4o-2024-08-06` and `claude-sonnet-4-6`. The original Claude 3.5 snapshot has retired. Both arms use temperature 0.6, up to 1,000 generated tokens per model turn, and up to three independent attempts per issue. The generation harness is pinned to the paper's Moatless commit. The current runner uses the official SWE-bench Docker harness pinned to 3.0.1 for one grade per submitted patch. Grading occurs after generation. The agent never receives the reference patch, hidden test set, or intermediate grading feedback. [Claude model retirement](https://platform.claude.com/docs/en/about-claude/model-deprecations), [SWE-bench harness](https://www.swebench.com/SWE-bench/reference/harness/)

The ceiling is $12 for the two arms together, including fresh shared indexing. With existing indexes and no indexing charges in the run, the cap is $0.30 per issue per arm. When the indexes require paid embedding calls, the runner deducts the metered or held indexing spend and allocates the remainder evenly across the 40 issue–arm pairs. The generation ledger reserves dollars for each request using a conservative prompt bound and full output limit. After the response it settles at the providers' standard prices using their returned token counts, including cached tokens. Ambiguous timeouts retain their reservations. These usage-priced costs are independent of account credits, discounts, or other jobs on the account. [OpenAI rate card](https://developers.openai.com/api/docs/models/gpt-4o), [Anthropic rate card](https://platform.claude.com/docs/en/about-claude/pricing), [Voyage rates](https://docs.voyageai.com/docs/pricing)

Use Python 3.11 and Git. Start Docker for the official grader. The generation environment pins the legacy parser, HTTP clients, and agent. The grade environment is separate because the releases require different dependencies. Supply `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, and `VOYAGE_API_KEY` in the process environment or pass a private `--credentials-file` to the index and live commands. Only those variable names are read from the file.

Run the setup and pilot commands from `code/`.

~~~bash
python3.11 -m venv .venv/agent
.venv/agent/bin/pip install -r extensions/swe_equal_budget/requirements-agent.txt
python3.11 -m venv .venv/grader
.venv/grader/bin/pip install -r extensions/swe_equal_budget/requirements-grader.txt

indexes="$PWD/../runs/voyage-pilot"
run="$PWD/../runs/equal-budget-pilot"

# When matching indexes are unavailable, share one index build between arms.
# This example reserves up to $3 of the $12 for indexing.
.venv/agent/bin/python -m extensions.swe_equal_budget.indexes \
  --index-dir "$indexes" --limit 20 --seed 28 --total-usd 3

# Check the cohort, credential presence, indexes, and overall budget locally.
.venv/agent/bin/python -m extensions.swe_equal_budget.live \
  --run-dir "$run" --index-dir "$indexes" --limit 20 --seed 28 \
  --per-issue-usd 0.30 --total-usd 12 --preflight

.venv/agent/bin/python -m extensions.swe_equal_budget.live \
  --run-dir "$run" --index-dir "$indexes" --limit 20 --seed 28 \
  --per-issue-usd 0.30 --total-usd 12
.venv/grader/bin/python -m extensions.swe_equal_budget.grade --run-dir "$run"
~~~

Each issue index must use `voyage-code-2` with the files written by the pinned Moatless release. The index builder uses the notebook's embedding and FAISS configuration, rebuilding at each base commit and caching identical document embeddings across snapshots. Patched files are generated in isolated Git worktrees. The grader checks the official test-set snapshot against all 300 generation base commits before running Docker.

The run plan records the cohort, models, retrieval hashes, price card, and caps. `usage.sqlite3` and `requests.csv` include reservations, usage-based costs, provider request IDs, and token counts. `summary.csv` gives the first-attempt solve rate and oracle coverage across affordable attempts, each over the planned cohort. `issue_results.csv` records test outcomes and pending or failed evaluations. When evaluations are pending, the observed rates are lower bounds. Reusing the same run directory with the same plan preserves charges and completed attempts. Use `--resume-after-error` after reviewing an interrupted or failed attempt, which still occupies its slot. `grade --summarize-only` reads the reports already on disk.
