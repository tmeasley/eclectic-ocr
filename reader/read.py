"""Eclectic OCR v1: read page images with the reading rule used for the published results.

1. Read the whole page (greedy, up to 20,000 new tokens) with a repetition guard.
2. Re-read the page line by line (Kraken 7.2 segmentation, then the reader on each line crop) if the whole-page read
   repeated itself, hit the token cap, or is longer than the page can hold: more than 1.5 x the page's character
   ceiling + 50, where the ceiling is the sum over Kraken lines of line width / (0.4 x line height).
   A page where Kraken finds no lines keeps its whole-page read.
3. On line reads, a leader block masks dot-only tokens once a line has run more leader dots than it can hold
   (line width / (0.25 x line height) characters), so dot leaders in contents pages end and the page number follows.

  python -m reader.read PAGE.png [PAGE2.png ...] --adapter ADAPTER_DIR_OR_HF_ID [--out out.jsonl] [--no-rule]
"""
import argparse, json, sys, time
from pathlib import Path

import torch
from PIL import Image
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor, LogitsProcessor, LogitsProcessorList, StoppingCriteria, StoppingCriteriaList

BASE, BASE_REV = 'ATH-MaaS/OvisOCR3', '5b252386ba615bd464a5a26597560eaba87dae5c'
PROMPT_LINE = ('Transcribe all printed text in reading order. Preserve words, names, numbers, negation and pharmaceutical symbols. '
               'Do not explain or invent missing text. Return only the transcription.')
PROMPT_PAGE = PROMPT_LINE.replace('all printed text', 'all text')
PAGE_CAP, LINE_CAP = 20000, 256
Image.MAX_IMAGE_PIXELS = None


class Repeats(StoppingCriteria):
    """Stops a read whose tail is one block of 1-120 tokens repeated at least 6 times over at least 150 tokens (200 for blocks of 1-2)."""
    def __init__(self, n0): self.n0, self.hit = n0, False

    def __call__(self, ids, scores, **kw):
        n = ids.shape[1] - self.n0
        if n < 200 or n % 32: return torch.tensor([False], device=ids.device)
        tail = ids[0, -720:].tolist()
        for p in range(1, 121):
            need = max(6 * p, 200 if p <= 2 else 150)
            if need > len(tail) or need > n: continue
            t = tail[-need:]
            if all(t[k] == t[k + p] for k in range(need - p)): self.hit = True; break
        return torch.tensor([self.hit], device=ids.device)


class LeaderBlock(LogitsProcessor):
    def __init__(self, tok, n0, cap, dot_ids):
        self.tok, self.n0, self.cap, self.dot_ids = tok, n0, cap, dot_ids

    def __call__(self, ids, scores):
        tail = self.tok.decode(ids[0, self.n0:][-400:], skip_special_tokens=True)
        if len(tail) - len(tail.rstrip('. ')) > self.cap: scores[:, self.dot_ids.to(scores.device)] = -float('inf')
        return scores


class Reader:
    def __init__(self, adapter, device_map='auto'):
        self.processor = AutoProcessor.from_pretrained(BASE, revision=BASE_REV, min_pixels=128 * 32 * 32, max_pixels=2700 * 32 * 32)
        model = AutoModelForImageTextToText.from_pretrained(BASE, revision=BASE_REV, dtype=torch.bfloat16, device_map=device_map, attn_implementation='sdpa')
        self.model = PeftModel.from_pretrained(model, adapter).eval()
        tok = self.processor.tokenizer
        self.dot_ids = torch.tensor([i for t, i in tok.get_vocab().items() if set(t.replace('Ġ', ' ').replace('▁', ' ')) <= {'.', ' '} and '.' in t])

    def read(self, img, prompt, limit, dotcap=None):
        msg = [{'role': 'user', 'content': [{'type': 'image', 'image': img.convert('RGB')}, {'type': 'text', 'text': prompt}]}]
        inputs = self.processor.apply_chat_template(msg, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors='pt', enable_thinking=False).to(self.model.device)
        n0 = inputs['input_ids'].shape[1]; guard = Repeats(n0)
        procs = [LeaderBlock(self.processor.tokenizer, n0, dotcap, self.dot_ids)] if dotcap else []
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=limit, do_sample=False, stopping_criteria=StoppingCriteriaList([guard]), logits_processor=LogitsProcessorList(procs))
        n = out.shape[1] - n0
        return self.processor.decode(out[0, n0:], skip_special_tokens=True), 'repeat' if guard.hit else 'length' if n >= limit else 'stop'


def segment(img):
    """Kraken 7.2 line boxes; a page is split at the gutter only on a clear empty column. Returns crops and the character ceiling."""
    import numpy as np
    from kraken.configs import SegmentationInferenceConfig
    from kraken.tasks import SegmentationTaskModel
    seg = SegmentationTaskModel.load_model(); cfg = SegmentationInferenceConfig(accelerator='cpu', device=1, batch_size=1, raise_on_error=False)
    im = img.convert('RGB'); z = 2000 / max(im.size); big = im.resize((round(im.width * z), round(im.height * z))) if z < 1 else im; sc = im.width / big.width
    px = np.asarray(big.convert('L')); h, w = px.shape; ink = (px[round(h * .13):round(h * .91)] < 145).mean(axis=0); half = max(2, round(w * .004))
    sm = np.convolve(ink, np.ones(2 * half + 1) / (2 * half + 1), mode='same'); a, b = round(w * .4), round(w * .6); g = int(a + np.argmin(sm[a:b]))
    lo, hi = sm[round(w * .1):a].mean(), sm[b:round(w * .9)].mean(); two = bool(sm[g] < 0.1 * min(lo, hi) and min(lo, hi) > 0.02)

    def boxes(s, dx):
        return [[int(min(p[0] for p in (l.boundary or l.baseline))) + dx, int(min(p[1] for p in (l.boundary or l.baseline))),
                 int(max(p[0] for p in (l.boundary or l.baseline))) + dx, int(max(p[1] for p in (l.boundary or l.baseline)))] for l in (s.lines or [])]
    L = boxes(seg.predict(big.crop((0, 0, g, big.height)), cfg), 0) + boxes(seg.predict(big.crop((g, 0, big.width, big.height)), cfg), g) if two else boxes(seg.predict(big, cfg), 0)
    crops, ceiling = [], 0.0
    for b0 in L:
        x0, y0, x1, y1 = [int(v * sc) for v in b0]; hh = max(1, y1 - y0)
        box = (max(0, x0 - 20), max(0, y0 - int(.05 * hh)), min(im.width, x1 + 20), min(im.height, y1 + int(.05 * hh)))
        if box[2] - box[0] < 8 or box[3] - box[1] < 8: continue
        crops.append(im.crop(box)); ceiling += (x1 - x0) / (0.4 * hh)
    return crops, round(ceiling)


def read_page(reader, img, rule=True):
    text, finish = reader.read(img, PROMPT_PAGE, PAGE_CAP)
    rec = {'text': text, 'finish': finish, 'read': 'whole-page'}
    if not rule: return rec
    crops, ceiling = segment(img)
    if crops and (finish != 'stop' or len(text) > 1.5 * ceiling + 50):
        lines = [reader.read(c, PROMPT_PAGE, LINE_CAP, dotcap=int(c.width / (0.25 * max(c.height, 1)))) for c in crops]
        fin = 'repeat' if any(f == 'repeat' for _, f in lines) else 'length' if any(f == 'length' for _, f in lines) else 'stop'
        rec = {'text': '\n'.join(t.strip() for t, _ in lines if t.strip()), 'finish': fin, 'read': 'segment-then-read', 'whole_page_finish': finish}
    return rec


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('pages', nargs='+'); ap.add_argument('--adapter', required=True)
    ap.add_argument('--out'); ap.add_argument('--no-rule', action='store_true'); a = ap.parse_args()
    reader = Reader(a.adapter); out = open(a.out, 'w', encoding='utf8') if a.out else sys.stdout
    for p in a.pages:
        t = time.monotonic(); r = read_page(reader, Image.open(p), rule=not a.no_rule)
        out.write(json.dumps({'page': str(p), **r, 'seconds': round(time.monotonic() - t, 1)}, ensure_ascii=False) + '\n'); out.flush()


if __name__ == '__main__':
    main()
