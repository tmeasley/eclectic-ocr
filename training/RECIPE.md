# Training recipe (v1)

- Base: `ATH-MaaS/OvisOCR3` revision `5b252386ba615bd464a5a26597560eaba87dae5c`, bf16, SDPA attention.
- LoRA: r 8, alpha 16, dropout 0.05. Targets: every attention projection of the language model (`q_proj k_proj v_proj o_proj` and the linear-attention projections `in_proj_qkvz in_proj_ba in_proj_qkv in_proj_z in_proj_b in_proj_a out_proj`) and every Linear layer in all 12 vision blocks. Other vision weights frozen.
- Processor: `min_pixels=128*32*32`, `max_pixels=2700*32*32`. Prompt as in the model card. Loss on the answer tokens only.
- Batching: each full page is its own update; lines go six to an update. Groups shuffled with seed 3407. AdamW, lr 1e-4, gradient clipping at 1.0, gradient checkpointing. One pass: 1,388 updates. Hardware: one NVIDIA L4.
- Checkpoints at updates 400, 800 and 1,200, and at the end. Each checkpoint also read 20 held text pages and 10 blank pages; training would have stopped if any text page came back nearly empty. None did.
- Kept: update 1,200 (sign test 133/134; end of run 131/134).

## Data

| Part | Rows | Answer |
|---|---|---|
| Printed lines from released journal and book pages | about 4,650 | checked page text, one printed line each |
| 1850s dose-sign lines | 302, each twice | page text with every ounce or drachm sign set to Thomas Easley's Print Check call |
| Full text pages | 358 | released page text |
| Near-blank pages | 28 | the few printed words on the page |
| Blank pages | 60 | empty |
| GT4HistOCR Early Modern Latin lines containing long s | 400 | their diplomatic transcription, long s kept |

The training data is not published yet: the verified Eclectic corpus follows the School's editions first. A training builder refuses any row from a reserved volume, a reserved page, or a folder marked as benchmark data.
