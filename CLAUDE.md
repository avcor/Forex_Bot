# Engineering guidelines

For everyone who changes this repo, people and AI agents alike. Read this before writing code.
Setup, branches and commits are in [CONTRIBUTING.md](CONTRIBUTING.md).

This is research software: its only product is a number we can trust. A bug here doesn't crash, it
makes a losing strategy look profitable. So: **correct before fast, plain before clever, reuse before new.**

The strategy rules live in the plan note, `Backtest Plan - RSI 2 Hills`, in the Obsidian vault.
If the code and the plan disagree, stop and ask. Never pick one silently.

Rule numbers are permanent: reviews refer to them. Add new ones at the end of a section's range, never renumber.
**(auto)** means `tool/check.sh` or a git hook enforces the rule.

## Before writing code
1. Read the code you are about to change, and the plan section it implements.
2. Search for something that already does it. A second version of the same thing is a defect, even a clean one.
3. Change only what the task asks for. Report other problems you notice; don't fix them in the same change.
4. Never guess a trading rule. If the plan doesn't cover a case, ask, then record the answer in the plan's Meta note.

## Research rules
Breaking one of these makes every result worthless.

10. **No looking ahead.** A value may use only bars that had closed by then. Something confirmed later is stored at
    the bar that confirmed it, not at the bar it describes.
11. Every function that turns bars into signals or levels has a test proving rule 10.
12. A bar is named by its **open** time and known only at its close, one timeframe later.
13. Signals use **bid** prices. Fills use the side we would really trade on.
14. All times are UTC. Trading days roll at 22:00 UTC. **(auto)** for times without a timezone.
15. Distances are in ATR and results in R, never in dollars or pips.
16. The holdout years are run once, at the end. Nothing loads them by default, and no test, chart or quick look uses them.
17. Strategy numbers live in `configs/`, and functions take them as arguments. A default in code must equal the plan's.
18. The same input gives the same output. Anything random takes a seeded generator as an argument. **(auto)** for the old
    numpy random functions.
19. Profit on real data is looked at only in a run already written in the experiment log.

## Data
30. Never repair, fill or guess data silently. Bad data stops the run and says which file and which bar.
31. A period without quotes has no bar. Count in bars, or look up by time; never assume bars are evenly spaced.
32. Market data stays out of git. Small samples for tests go in `tests/fixtures/`. **(auto)**

## Code
40. One module, one job. Modules import only from modules to their left **(auto)**:
    `data → indicators → detector → backtest → report → viz`
41. Prefer pure functions: bars in, new result out. Never change the caller's data.
42. Type every function in `src/` and `scripts/`. **(auto)**
43. Name things for what they are in trading words. No `utils`, `helper`, `manager`, `misc`.
44. No unexplained numbers. Name them, or take them from the config.
45. Comments say **why**. The code already says what. No commented-out code. **(auto)** for the second part.
46. Docstrings state what the caller must know: units, bid or ask, and which bar a value belongs to.
47. Fail loudly: raise an error that names the problem. Never catch everything and carry on. **(auto)**
48. No `print` in `src/`. Scripts may print. **(auto)**
49. Silencing a check needs the rule's name and the reason beside it. **(auto)** for the name.
50. Use whole-column pandas/numpy operations when they stay readable; a plain loop is fine when they don't.
51. Build for today's task. No options, layers or classes for a future that hasn't arrived.
52. A new dependency needs a reason in its commit message.

## Tests
60. New behaviour comes with tests; a bug fix starts with a test that fails because of the bug.
61. Check expected values worked out by hand or by a simple second method, never values copied from the code's own output.
62. Test the edges: first and last bars, equal prices, gaps, weekends, the 22:00 roll.
63. Tests need no market data, no network and no fixed order, and the whole suite stays under a minute.
64. Never weaken, skip or delete a test to make a change pass.

## Rules for AI agents
70. Say a check passed only if you ran it, on the final version, in this session.
71. Commit only when asked to. Never push, merge into `main`, rewrite shared history or use `--no-verify`.
72. Stop and ask when a trading rule is unclear, a result looks too good, or the plan and the code disagree.
73. No AI attribution in commits. **(auto)**

## When rules pull in different directions
Correct results, then the plan, then the patterns already in this repo, then simplicity, then speed.
Say which one you gave up.

## Done means
- `tool/check.sh` passes
- You re-read the whole diff, and every line belongs to the task
- No value uses a bar that hadn't closed yet, and a test proves it
- The plan note matches what the code now does
- What you didn't do or couldn't check is said openly

A rule that must always hold gets an automatic check, not just a sentence here.
