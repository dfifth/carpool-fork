# Can Carpool tell one session's saving? Summary of a 33-round study

The question: from a single session, with no extra model call, can Carpool tell a developer how much that session saved
compared with doing the same work without Carpool? A pre-registered study tried for 33 rounds, offline on saved and
public runs and live on new tasks. This file is the summary. Every number here points to a file in
`bench/optimizer_lab/results/`.

The full record lives on the branch `session-savings-study-full` of
<https://github.com/dfifth/carpool-fork/tree/session-savings-study-full>. It holds the plan with each round's gates,
frozen before that round was scored (`bench/optimizer_lab/PLAN-baseline-estimate.md`), the long findings
(`FINDINGS-baseline-estimate.md`), the diary entries, and the code, fixtures and per-run data of all 33 rounds,
failed rounds included.

## Result: the per-session goal was not met

The goal was a statement "(S ± u)%" with a 90% range for each of dollars, total tokens and calls, printed before the
session's solo runs are known. To pass, it had to hold on at least 8 sessions from at least 4 packages the method had
never seen, with coverage of at least 85%. The median half-width had to be at most 15 points for dollars, 25 for total
tokens and 20 for calls (`results/confirm-r33.json`, key `constants`; the total-token limit is in
`results/floor-r30.json`). The live budget was USD 20 at list-price equivalent, and USD 18.67 was spent
(`results/confirm-r33-runs.json`, key `spend_usd`).

The final confirmation, round 33, used 8 sessions in four packages never used before (parsimonious, pyflakes,
transaction, zict), on `claude-sonnet-5-5` (`results/confirm-r33.json`):

| Currency | Sessions inside the range | Median half-width | Limit | Verdict |
|---|---|---|---|---|
| Calls | 7 of 8 | 21.0 points | 20 | NO GO: too wide |
| Dollars | 4 of 8 | 14.2 points | 15 | NO GO: coverage |
| Total tokens | no candidate reached a confirmation | | 25 | none |

- **Dollars.** The estimate over-claimed the saving in 6 of 8 sessions. Its bias depended on the package: coverage was
  2 of 2 sessions in parsimonious and 0 of 2 in transaction.
- **What the sessions saved, measured (descriptive).** Dollars −2.7% to +26.8%, and 5 of 8 sessions saved money.
  Calls −41.2% to +8.0%. Total tokens −52.6% to −110.0%: every grouped session used more total tokens than the solo
  runs of the same tasks, because each later call re-reads the earlier tasks' context (key `descriptive`).
- **Round 32 is invalid and was never scored.** The workspace was prepared with a relative root, so every prompt
  named a folder that did not exist from the agent's working directory (`results/confirm-r32.json`).
- **Noise does not rule the goal out.** A floor check compared the error that comes from the solo-run truth alone with
  each limit, on three task sets, and ruled out no currency (`results/floor-r30.json`, `impossible_by_floor` is empty).

## What passed its registered gates

### Round 7: what the grouped items would have cost at one call each

A grouped call pays the fixed per-call input once; one call per item would pay it once per item. That fixed input can
be read from the run's own record, or borrowed from earlier runs on the same backend, so the counterfactual in total
tokens needs no model call. On 33 saved runs in ten call-level files, with each file's measured baseline as the truth
(`results/baseline-estimate-r7.json`):

- **In-run route.** Median error 0.3%, at most 6.1%. On the Claude Code backend it was at most 0.4%. One cell of four
  (claude-lean, 6.1%) is over its 5% gate, so the registered verdict is CANDIDATE.
- **Borrowed-constant route.** On 18 runs, median error 0.1%, at most 7.6%. On the Claude Code backend it was at most
  0.1%. Registered verdict: SUPPORTED.
- **No false savings.** On the in-run route, the two runs where grouping cost more kept their sign (key `H1c`).

It is a number for the items Carpool groups, in total tokens. It is not the bill, not the cached and uncached split,
and not what an agent would have done otherwise. The code is in this PR and rebuilds the file byte for byte from
results already in the repository:

```bash
PYTHONPATH=. python -m bench.optimizer_lab.baseline_estimate_r7 --out bench/optimizer_lab/results/baseline-estimate-r7.json
```

### Rounds 5 and 6: the average saving from a randomized holdout

If a known, random share of sessions runs without Carpool, the ratio of the two arms' mean costs gives the average
saving with a range. The simulated holdouts were drawn from saved runs:

- **Round 5** (`results/baseline-estimate-r5.json`). The 90% range covered the truth in 93.2% of experiments on the
  bill and 93.3% on total tokens, across 30 non-null cells. It printed a false saving in 3.4% and 3.5% of do-nothing
  experiments. Registered verdict: SUPPORTED AND USABLE AT 24 TASKS, for tasks as alike as the fixtures'.
- **Round 6** (`results/baseline-estimate-r6.json`). Against the population truth, the range covered 91.7% to 92.0%,
  with 3.4% to 3.6% false savings. It holds only if the number is read at announced points rather than after every
  session, and if sessions where the user overrides the coin are recorded and shown.

Their code needs the round-3 live runs and a 24-task fixture, so it stays on the full-record branch. These two files
and `results/confirm-r33-runs.json` are stored without indentation; their content is unchanged.

### `carpool/saving_holdout.py`

This new module puts the holdout into code. A deterministic coin assigns each session to an arm. The module then
estimates the average saving per task, with a range from a randomization test. On real stored sessions whose saving
varies by session, the range covered 86.0% to 93.3% of cases at a nominal 90% in 24 cells
(`results/baseline-estimate-r29-real.json`).

The range is for the average over a user's sessions, not for one session. A range for one session built from the two
arms covered under 80% in 5 of 9 cells (same file), and one worked example fell outside the average range
(`results/worked-example-r26.json`). The module is not wired into the CLI and needs numpy.

## Where help would move this

- **A real randomized holdout.** Users who let a known share of their sessions run without Carpool would give the
  first real with-and-without data. `carpool/saving_holdout.py` is ready for it.
- **A dollars estimator whose bias carries across packages.**
- **A narrower calls range.** It missed the width limit by 1 point.
