# Large Language Monkeys | Team 28

CS 8803 Deep Reinforcement Learning · Fall 2026

We reproduced the paper's repeated-sampling analysis from the authors' released judgments. Our two final-project experiments test whether a fixed compute budget is better spent on sampling or verification, and whether a step checker can find errors in solutions with correct final answers.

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
python reproduce.py --verify
~~~

The CPU replay rebuilds the reported tables and plots using the bundled inputs. Verification compares the tables with the saved results and checks that the regenerated plots are readable. The [experiment index](code/README.md#team-extensions) shows the setup and status of each proposal in the revised presentation.
