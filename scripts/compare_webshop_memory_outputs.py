#!/usr/bin/env python3
"""
Generate a CSV comparing per-task outputs with and without memory.

Writes CSV with columns:
file,reward_w/o_m,reward_with_m,steps_w/o_m,steps_with_m,similarity

Runs over:
 - /home/hongyechao/ETO/outputs/Qwen2.5-7B-Instruct/webshop
 - /home/hongyechao/ETO/outputs/Qwen2.5-7B-Instruct/webshop_memory_emb

"""
from pathlib import Path
import json
import csv


BASE = Path('/home/hongyechao/ETO')
DIR_NO_M = BASE / 'outputs' / 'Qwen2.5-7B-Instruct' / 'webshop'
DIR_WITH_M = BASE / 'outputs_2' / 'Qwen2.5-7B-Instruct' / 'webshop_memory_emb'
OUT_CSV = BASE / 'outputs' / 'Qwen2.5-7B-Instruct' / 'webshop_memory_comparison_5.csv'


def load_meta(p: Path):
    try:
        d = json.load(open(p, 'r'))
    except Exception:
        return {}
    # support files that store meta under 'meta' or top-level keys
    if isinstance(d, dict) and 'meta' in d:
        return d.get('meta') or {}
    # some files may be a saved State with different structure
    if isinstance(d, dict) and 'reward' in d and 'steps' in d:
        return d
    return {}


def main():
    files = set()
    if DIR_NO_M.exists():
        files.update([p.name for p in DIR_NO_M.iterdir() if p.suffix == '.json'])
    if DIR_WITH_M.exists():
        files.update([p.name for p in DIR_WITH_M.iterdir() if p.suffix == '.json'])

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    with open(OUT_CSV, 'w', newline='') as csvf:
        writer = csv.writer(csvf)
        writer.writerow(['file', 'reward_w/o_m', 'reward_with_m', 'steps_w/o_m', 'steps_with_m', 'similarity'])
        for fname in sorted(files):
            row = [fname]
            p_no = DIR_NO_M / fname
            p_m = DIR_WITH_M / fname

            meta_no = load_meta(p_no) if p_no.exists() else {}
            meta_m = load_meta(p_m) if p_m.exists() else {}

            # extract reward and steps
            r_no = meta_no.get('reward') if meta_no is not None else ''
            s_no = meta_no.get('steps') if meta_no is not None else ''

            r_m = meta_m.get('reward') if meta_m is not None else ''
            s_m = meta_m.get('steps') if meta_m is not None else ''

            sim = meta_m.get('memory_similarity') if meta_m is not None else ''

            writer.writerow([fname, r_no, r_m, s_no, s_m, sim])

    print(f'Wrote CSV to {OUT_CSV}')


if __name__ == '__main__':
    main()
