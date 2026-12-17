# FineBooks BHL

All 2,165 pages of `finebooks/bhl-impact-gt` (revision `b7bda5fa`), read with `reader/read.py` (reading rule on), scored with the scoring core of [finebooks/bhl-ocr-eval](https://github.com/finebooks/bhl-ocr-eval) at tag `board-2026-12-15`, unchanged. The leaderboard's own ground-truth table is not public, so ground-truth rows were rebuilt from the public dataset the way that repository's `runners/prep_sample.py` builds them.

| | CER, all pages (headline) | 95% CI (by volume) | Loops |
|---|---|---|---|
| Reading rule on | 0.0318 | 0.0234–0.0405 | 1 |
| Whole page only | 0.0387 | 0.0294–0.0481 | 28 |

42 pages were re-read line by line (`full_flagged.json`). `scores_summary.json` holds the aggregate scorecards. By book (approximate): Birds of Great Britain 1.9%, Daschitin 2.7%, Histoire naturelle des poissons 3.0%, Trudy 3.3%, Conchologia Iconica 4.4%, Piscium querelae 11.5%.

120 of these pages were used during development to compare training rounds and to set the reading rule.
