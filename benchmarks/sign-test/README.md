# Sign test

134 apothecary units (sign with its amount; a fluid "f" prefix is ignored) on 98 printed lines: 62 from the Eclectic Medical Journal vol. 52 (1892), 36 from King's American Dispensatory vol. 2. A unit counts as right only if the reader's unit, aligned in order with the label's, is identical. One line with an ambiguous sign and three doubtful units on another line are excluded (`REVIEW.json`).

- `b0.jsonl`: one row per line: id, source volume, PDF file and page, label text, units.
- `lines/`: the 36 King's crops (Internet Archive scan). The 62 EMJ 1892 crops come from a Google-digitized copy; cut them yourself from that volume using the page numbers in `b0.jsonl`.
- `score.py`: `python score.py predictions.jsonl` (rows with `id` and `prediction`).

Labels: CC-BY 4.0.
