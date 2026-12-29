# Results

Each file holds one version's score and its answer to every hand. `collapse.json` is the training log behind the chart
in the main README.

`untagged/` holds the second attempt at learning from rewards, scored before the check was fixed.

## What went wrong in the second attempt

Three sizes of the exploring bonus were tried for 150 steps each on 798 practice hands. The best one was then trained in
full. `explore.py` writes the `<move>` tag for the model, but the check expected the model to write it. Models that had
simply forgotten the tag scored close to zero, and the wrong bonus won:

| Bonus | Score in the check | Score if only the word counts |
| ---: | ---: | ---: |
| 0.05 (picked) | 10.8% | 51.4% |
| 0.1 | 8.5% | 51.0% |
| 0.2 | 0.0% | 52.1% |
| The fixed habit | | 46.7% |

All three had begun to look at the cards. The smallest bonus then turned into the fixed habit in the full run.

Rewards on top of the best version gave 72.7%, against 74.1% before. The two differ on 189 hands, 108 to 81, which may be
chance (p = 0.06).

`evaluate.py --tag` is the fix, and `run_more.sh` uses it.
