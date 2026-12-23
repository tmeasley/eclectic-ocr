# Eclectic OCR

A 0.8B-parameter OCR reader for 19th-century medical print, built to keep the pharmacy signs that general OCR models drop or confuse: ℥ (ounce), ʒ (drachm), ℈ (scruple) and their amounts. It is a LoRA fine-tune of [OvisOCR3](https://huggingface.co/ATH-MaaS/OvisOCR3) (revision `5b25238`), made for the Eclectic School of Herbal Medicine's work on the 19th-century Eclectic medical journals.

- **Weights:** Hugging Face `eclecticherbalist/eclectic-ocr-0.8b` (CC-BY-SA 4.0; upload pending). See [MODEL_CARD.md](MODEL_CARD.md).
- **Code in this repository:** Apache-2.0 ([LICENSE](LICENSE)).
- **Sign test labels and crops:** CC-BY 4.0 ([LICENSE-DATA](LICENSE-DATA)).

## Results

| Test | Eclectic OCR v1 | Untrained OvisOCR3 |
|---|---|---|
| Sign test: 134 apothecary units on 98 lines (EMJ 1892, King's Dispensatory vol. 2) | **133 / 134** | 6 / 134 |
| FineBooks BHL, all 2,165 pages, character error rate | **0.0318** [0.0234–0.0405] | 0.0377 (leaderboard row, its own settings) |

**FineBooks BHL** ([leaderboard](https://huggingface.co/spaces/finebooks/bhl-ocr-leaderboard), tag `board-2026-12-15`): six natural-history books 1708–1913 in English, French, German and Latin. Scored with the leaderboard's own scoring code, unchanged, against ground truth rebuilt from the public dataset `finebooks/bhl-impact-gt`. This is a self-run score, not a leaderboard row: the maintainers run every ranked model themselves. At 0.0318 it would sit between LightOnOCR-3-4B (0.0307) and OvisOCR2 (0.0325), fifth of 33. Its 95% interval overlaps every row from second to about twelfth. Details: [benchmarks/finebooks/](benchmarks/finebooks/).

**Pages checked against an independent transcription** (32 pages, 435 critical units: doses, signs, numbers, negations): 3 units read differently from the transcription. All 3 are on one page, and the previous version of the reader made the same 3 readings. The transcription itself is not redistributed here.

No FineBooks page and no sign-test line was used in training. Both were used to choose, though: the sign test picked this checkpoint over the end of the same run (133 against 131), and 120 FineBooks pages were used to compare training rounds and to set the reading rule below. So 133/134 is a development score, and the FineBooks figure includes those 120 pages.

## Use

```bash
pip install kraken==7.2
pip install torch transformers==5.22.2 peft==0.21.2 accelerate "safetensors>=0.8" pillow
python -m reader.read page.png --adapter eclecticherbalist/eclectic-ocr-0.8b --out page.jsonl
```

`reader/read.py` applies the reading rule used for the results above:

1. Read the whole page (greedy decoding, up to 20,000 new tokens) with a repetition guard.
2. If the read repeated itself, hit the token cap, or is longer than the page can hold, read the page again line by line: Kraken finds the lines and the reader reads each line crop. The page's capacity is estimated from the size of its Kraken lines.
3. On line reads, once a line has produced more leader dots than it can physically hold, dots are blocked, so contents-page leaders end and the page number gets written.

Install Kraken first: it pins an older safetensors, which transformers 5.22 refuses to import with. `--no-rule` gives whole-page reads only and does not need Kraken. On FineBooks that scores 0.0387, because 28 pages loop and a looped page counts as an empty one.

The reader writes running heads and page numbers when they are printed, and marks italics as `*…*`.

## How it was trained

LoRA rank 8 on the language model's attention projections and on all 12 vision blocks (about 3.9M trained weights), one pass over 6,096 examples on a single L4 GPU (87 minutes). The checkpoint at update 1,200 of 1,388 was kept: it read the sign test best (133, against 131 at the end of the run) and the FineBooks sample as well as the end checkpoint.

| Source | Examples |
|---|---|
| Line crops from the Eclectic Medical Journal 1892 and other released volumes, Ellingwood, Felter, King's Dispensatory vol. 1 | about 4,650 lines |
| Dose-sign lines from the 1850s journals, with each ounce or drachm sign called by Thomas Easley in Print Check | 302 lines, shown twice |
| Full pages of released journal text | 358 pages |
| Blank pages (covers, endpapers, blank versos), checked by eye, answer empty | 60 pages |
| Near-blank pages with a few printed words (plate captions, imprints) | 28 pages |
| Early Modern Latin lines with long s, from [GT4HistOCR](https://zenodo.org/records/1344132) (Springmann et al. 2018, CC-BY-SA 4.0) | 400 lines |

Pages reserved for testing are refused by the training builder: the sign test volumes, the 1854–55 ounce/drachm test volume, the ad and medical-benchmark volumes, and every FineBooks page. The recipe is in [training/RECIPE.md](training/RECIPE.md).

Two other rounds were tried and dropped. Training with 120 blank pages against only 60 text pages taught the reader to return nothing on 18 of 60 FineBooks text pages. Adding 380 dot-leader lines dropped the sign test to 124–128. The leader problem was solved at read time instead (step 3 above).

## Print Check

Human review in this project is done through Print Check, a card game Thomas Easley designed: one crop per card, two to four buttons, a progress meter, and no hint of the machine's answer before the reviewer answers. Cards are only made for items the pipeline cannot settle, or for random spot checks that estimate an error rate. His Print Check calls on 1850s ounce and drachm signs became training lines. Before those lines, our readers got 61 to 82 of 210 held-out 1850s ounce and drachm signs right; with them, 202 to 203. Print Check itself will be published with the full transcription pipeline.

## Credits and AI use

**Thomas Easley** (Eclectic School of Herbal Medicine) directed the project. He assembled the Eclectic journal scans, set the goals and the tests a reader had to pass, designed Print Check and made the sign calls in it, made every decision about what to train, keep, drop and publish, and paid for the compute.

**Claude** (Anthropic), working as a coding agent, wrote the code in this repository, built the training sets, ran the training and the evaluations, and drafted this README and the model card under his direction. Commits Claude wrote carry a `Co-Authored-By: Claude` line. The page text used as training labels came from a multi-model checking pipeline, which will be described with the pipeline release.

Base model: OvisOCR3 by ATH-MaaS (Apache-2.0). Long-s lines: GT4HistOCR, Springmann, Reul, Dipper and Baiter (2018). Benchmark: FineBooks BHL OCR Leaderboard, built on IMPACT-BHL ground truth (IMPACT Centre of Competence / BHL-Europe, CC-BY 3.0).

## Citation

```
Easley, T. (2026). Eclectic OCR v1: a reader for 19th-century medical print that keeps the apothecary signs.
https://github.com/tmeasley/eclectic-ocr
```
