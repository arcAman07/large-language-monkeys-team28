# Large Language Monkeys | Team 28

CS 8803 Deep Reinforcement Learning · Fall 2026

The project implements the paper's repeated-sampling baseline and evaluates the team's proposed changes to sampling and verification. The baseline replays the authors' released judgments. The extensions use released samples, scored reasoning steps, fresh GSM8K completions, and the SWE-bench Lite run records.

- [Code, setup, and reproducibility](code/README.md)
- [Team 28 report (PDF)](output/pdf/team-28-final-report.pdf)
- [Paper reproduction and original model entry points](code/paper/README.md)
- [GPT-4o versus Claude on SWE-bench Lite](code/extensions/swe_equal_budget/README.md)

## Rebuild the reported results

Use Python 3.11 from a clone or from the delivered `team-28-code.zip`.

~~~bash
cd code
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-paper.txt
python reproduce.py
~~~

The CPU replay creates figures and result tables under `code/reproduced/` using the bundled inputs. The [extension index](code/README.md#team-extensions) maps the results to the proposals in the revised presentation.
