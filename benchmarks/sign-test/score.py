"""Score predictions on the sign test: 134 apothecary units (sign + amount) on 98 printed lines from the Eclectic Medical
Journal 1892 (62 lines) and King's American Dispensatory vol. 2 (36 lines).

A unit is a sign (℥ ʒ ℈) with its amount, fluid prefix ignored (line_labels.units). The predicted line's units are aligned to
the label's in order; a label unit counts as right only when the aligned predicted unit is identical. Units and lines
excluded in REVIEW.json are not scored. Bounds are by-page cluster bootstrap (units on one page are not independent).

  python score_b0.py PREDICTIONS.jsonl [more.jsonl ...]   (rows with id and prediction; non-B0 ids are ignored)
"""
import json, random, sys
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path
import re
UNIT = re.compile(r'(?:fl|f)?([℥ʒ℈])\s?(ss|[ivxlcj]+(?:\.?ss)?|\d+(?:\s?\d/\d|[½¼¾])?|[½¼¾])')
units = lambda t: [m.group(1) + m.group(2) for m in UNIT.finditer(t)]

R = Path(__file__).resolve().parent
B0 = {j['id']: j for j in map(json.loads, (R / 'b0.jsonl').read_text(encoding='utf8').splitlines())}
REV = json.loads((R / 'REVIEW.json').read_text(encoding='utf8'))


def score_line(truth_units, pred_units, skip=()):
    sm = SequenceMatcher(None, truth_units, pred_units, autojunk=False); hit = set()
    for a, b, n in sm.get_matching_blocks():
        hit.update(range(a, a + n))
    return [(i, u, i in hit) for i, u in enumerate(truth_units) if i not in skip]


def score(path):
    preds = {j['id']: j['prediction'] for j in map(json.loads, Path(path).read_text(encoding='utf8').splitlines()) if j['id'] in B0}
    by_page = defaultdict(lambda: [0, 0]); by_source = defaultdict(lambda: [0, 0]); sign_only = [0, 0]; misses = []
    for rid, row in B0.items():
        if rid in REV['exclude_lines'] or rid not in preds: continue
        skip = {REV['exclude_units'][rid]['index']} if rid in REV['exclude_units'] else set()
        pu = units(preds[rid])
        for i, u, ok in score_line(row['units'], pu, skip):
            by_page[row['page_key']][0] += ok; by_page[row['page_key']][1] += 1
            by_source[row['source']][0] += ok; by_source[row['source']][1] += 1
            if not ok: misses.append((rid, u, ' '.join(pu)))
        signs_t = [u[0] for k, u in enumerate(row['units']) if k not in skip]; signs_p = [u[0] for u in pu]
        s = score_line(signs_t, signs_p); sign_only[0] += sum(ok for *_, ok in s); sign_only[1] += len(s)
    pages = list(by_page.values()); right = sum(p[0] for p in pages); total = sum(p[1] for p in pages)
    rng = random.Random(7); boots = []
    for _ in range(4000):
        smp = [pages[rng.randrange(len(pages))] for _ in pages]; boots.append(sum(p[0] for p in smp) / max(1, sum(p[1] for p in smp)))
    boots.sort()
    return {'file': str(path), 'scored_lines': sum(1 for r in B0 if r in preds and r not in REV['exclude_lines']), 'units_right': right, 'units': total,
            'exact_units': round(right / max(1, total), 4), 'ci95_by_page': [round(boots[100], 4), round(boots[3899], 4)], 'pages': len(pages),
            'by_source': {k: f'{v[0]}/{v[1]}' for k, v in by_source.items()}, 'sign_sequence_right': f'{sign_only[0]}/{sign_only[1]}',
            'milestone_80pct_met': right / max(1, total) >= 0.8, 'misses_sample': misses[:15]}


if __name__ == '__main__':
    for p in sys.argv[1:]:
        print(json.dumps(score(p), ensure_ascii=False, indent=1))
