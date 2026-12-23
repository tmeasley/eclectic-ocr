---
license: cc-by-sa-4.0
base_model: ATH-MaaS/OvisOCR3
library_name: peft
pipeline_tag: image-to-text
language:
  - en
  - la
tags:
  - ocr
  - historical-documents
  - medical-history
  - pharmacy
  - lora
---

# Eclectic OCR v1 (eclectic-ocr-0.8b)

A LoRA adapter for [ATH-MaaS/OvisOCR3](https://huggingface.co/ATH-MaaS/OvisOCR3) at revision `5b252386ba615bd464a5a26597560eaba87dae5c`, trained to read 19th-century medical print and keep the apothecary signs ℥ ʒ ℈ with their amounts. Code, reading rule and benchmarks: https://github.com/tmeasley/eclectic-ocr

## Files

| File | SHA-256 |
|---|---|
| `adapter_model.safetensors` | `d718ea9b77361df1376d0f0bb2a48e895c52b84e7d754ed7cdf9e090535aa3a0` |
| `adapter_config.json` | `34a806233efc224bd594d4ca79740178b89d339edf9182ef2c0fe26959355449` |

Load the base model's processor (no tokenizer files ship here) with `min_pixels=128*32*32, max_pixels=2700*32*32`, then `PeftModel.from_pretrained(base, "eclecticherbalist/eclectic-ocr-0.8b")`. If you merge the adapter for vLLM, pass the pixel budget as flat `mm_processor_kwargs` (`{"min_pixels": ..., "max_pixels": ...}`). vLLM 0.22.1 ignores the nested `images_kwargs` form and then reads at a different size, which cost 3 of 134 sign units in our tests.

Prompt: `Transcribe all printed text in reading order. Preserve words, names, numbers, negation and pharmaceutical symbols. Do not explain or invent missing text. Return only the transcription.` (whole pages: "all text" in place of "all printed text"). Greedy decoding.

## Results

- Sign test, 134 units on 98 lines (EMJ 1892, King's Dispensatory vol. 2): 133/134 (untrained base: 6/134). The sign test was used to choose this checkpoint, so this is a development score.
- 210 held-out ounce/drachm signs from EMJ 1854–55, as called by Thomas Easley: 202/210.
- FineBooks BHL OCR benchmark, all 2,165 pages, with the reading rule in the repository: character error rate 0.0318 [0.0234–0.0405], self-run with the leaderboard's scoring code at tag `board-2026-12-15`.

## Limits

- Trained on English and Latin print, 1830s–1920s. French and German pages read, but were never trained on.
- It transcribes running heads, page numbers and catchwords. Italics come out as `*…*`.
- Without the reading rule, about 1.3% of book pages loop (repeated text until the token cap).
- Tables, multi-column indexes and plates with letter labels are weaker than prose.

## Licence

CC-BY-SA 4.0. Training included 400 lines from GT4HistOCR (Springmann et al. 2018, CC-BY-SA 4.0), so the adapter is released under the same terms. The base model is Apache-2.0 and is not redistributed here.

## Credits

Thomas Easley (Eclectic School of Herbal Medicine) directed the work, supplied the corpus and the sign calls, and decided what was trained and kept. Claude (Anthropic) wrote the code, built the training sets, and ran training and evaluation under his direction.
