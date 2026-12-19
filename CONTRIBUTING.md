# How we work

## Set up once
```bash
uv sync
tool/git/setup.sh
```
The second command turns on the git hooks. The code rules are in [CLAUDE.md](CLAUDE.md).

## Make a change
1. Pick the ClickUp task. Copy its ID: the last part of its link, such as `14ypkw1g35h`.
2. Branch from `main`: `feature/CU-<id>-<short-name>`, `fix/CU-<id>-<short-name>`, or `chore/<short-name>` when there is
   no task. Never commit on `main`.
3. Commit in small steps. Each commit does one thing and passes every check on its own.
4. Push and open a pull request into `main`. GitHub runs the same checks.
5. Merge with a merge commit, not a squash, so the steps stay visible. Then update the ClickUp task.

People push and merge. AI agents prepare the branch and stop there.

## Commit messages
```
[CU-14ypkw1g35h] - M2.3 Find swing highs and lows

Why, in a line or two, if the title doesn't make it obvious.

ClickUp: https://app.clickup.com/t/1300400000013480/14ypkw1g35h
```
- The title starts with the task ID, or `[Setup]` for work without a task. Then a verb, like an instruction: Add, Fix, Find.
- At most 72 characters, no full stop.
- **Don't type the link.** The hook adds it, so every commit can be clicked through to its task.

To make the ID in the title clickable as well:
- **GitHub:** Settings → Autolink references → Add. Prefix `CU-`, URL
  `https://app.clickup.com/t/1300400000013480/<num>`, alphanumeric.
- **IntelliJ / PyCharm:** Settings → Version Control → Issue Navigation → Add. Issue ID `CU-([a-z0-9]+)`, link
  `https://app.clickup.com/t/1300400000013480/$1`.

## Checks
```bash
tool/check.sh
```
Runs the lock file, format, lint, type and test checks. The pre-commit hook runs it for you. If it fails, fix the cause;
don't skip the hook.

To fix formatting and simple lint problems automatically:
```bash
uv run ruff format . && uv run ruff check --fix .
```

## Reviewing
Read for what the checks can't see: does it follow the plan, could it see the future, does the test prove what it claims?
