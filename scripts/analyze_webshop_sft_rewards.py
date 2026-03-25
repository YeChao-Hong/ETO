#!/usr/bin/env python3
"""Analyze reward distributions by message source in data/webshop_sft.json

Outputs:
 - CSV with per-source reward list: outputs/webshop_sft_reward_stats.csv
 - PNG histogram: outputs/webshop_sft_reward_hist.png

Assumptions:
 - The file `data/webshop_sft.json` contains a top-level list or dict of episodes.
 - Each episode may contain a `conversations` list where individual messages have a `source` field and may include a `reward` field.
 - If reward fields are only at episode-level, the script will also collect those and attribute them to the episode-level speaker if available.
"""
from pathlib import Path
import json
import csv
import statistics
import matplotlib.pyplot as plt


INPUT = Path('data/webshop_sft.json')
OUT_DIR = Path('outputs')
OUT_DIR.mkdir(parents=True, exist_ok=True)
CSV_OUT = OUT_DIR / 'webshop_sft_reward_stats.csv'
PNG_OUT = OUT_DIR / 'webshop_sft_reward_hist.png'


def iter_entries(data):
    """Yield tuples (source, reward) found in data structure.
    Tries multiple common layouts to be robust to format variations.
    """
    # If top-level is dict with episodes keyed, try values
    if isinstance(data, dict):
        # common case: {"episodes": [...]}
        if 'episodes' in data and isinstance(data['episodes'], list):
            for ep in data['episodes']:
                yield from iter_entries(ep)
            return
        # otherwise iterate values
        iterable = list(data.values())
    elif isinstance(data, list):
        iterable = data
    else:
        return

    for item in iterable:
        if not isinstance(item, dict):
            continue
        # 1) conversations field with per-message entries
        if 'conversations' in item and isinstance(item['conversations'], list):
            for msg in item['conversations']:
                if not isinstance(msg, dict):
                    continue
                src = msg.get('source') or msg.get('from') or msg.get('role')
                # normalize source strings
                if isinstance(src, str):
                    src = src.lower()
                reward = msg.get('reward')
                if reward is None:
                    # sometimes reward is nested under meta
                    if 'meta' in msg and isinstance(msg['meta'], dict):
                        reward = msg['meta'].get('reward')
                if reward is not None and isinstance(src, str):
                    yield src, float(reward)
        # 2) episode-level reward with an indicated author/source
        if 'source' in item and 'reward' in item:
            src = item.get('source')
            if isinstance(src, str):
                yield src.lower(), float(item['reward'])
        # 3) some records use 'meta' wrapper
        if 'meta' in item and isinstance(item['meta'], dict):
            meta = item['meta']
            # meta may include memory info and reward
            reward = meta.get('reward')
            if reward is not None:
                # attribute to a source if present in meta
                src = meta.get('source') or meta.get('memory_match_method')
                if isinstance(src, str):
                    yield src.lower(), float(reward)


def summarize(values):
    if not values:
        return {'count': 0}
    return {
        'count': len(values),
        'mean': statistics.mean(values),
        'median': statistics.median(values),
        'stdev': statistics.stdev(values) if len(values) > 1 else 0.0,
        'min': min(values),
        'max': max(values),
    }


def main():
    if not INPUT.exists():
        print('Input file not found:', INPUT)
        return

    with open(INPUT, 'r') as f:
        data = json.load(f)

    human_rewards = []
    gpt_rewards = []
    other = {}

    for src, r in iter_entries(data):
        if src is None:
            continue
        key = src.strip().lower()
        if key in ('human', 'user'):
            human_rewards.append(r)
        elif key in ('gpt', 'assistant', 'model'):
            gpt_rewards.append(r)
        else:
            other.setdefault(key, []).append(r)

    stats_h = summarize(human_rewards)
    stats_g = summarize(gpt_rewards)

    # write CSV summary
    with open(CSV_OUT, 'w', newline='') as csvf:
        writer = csv.writer(csvf)
        writer.writerow(['source', 'count', 'mean', 'median', 'stdev', 'min', 'max'])
        writer.writerow(['human', stats_h.get('count', 0), stats_h.get('mean',''), stats_h.get('median',''), stats_h.get('stdev',''), stats_h.get('min',''), stats_h.get('max','')])
        writer.writerow(['gpt', stats_g.get('count', 0), stats_g.get('mean',''), stats_g.get('median',''), stats_g.get('stdev',''), stats_g.get('min',''), stats_g.get('max','')])
        for k, vals in other.items():
            s = summarize(vals)
            writer.writerow([k, s.get('count',0), s.get('mean',''), s.get('median',''), s.get('stdev',''), s.get('min',''), s.get('max','')])

    print('Wrote summary CSV to', CSV_OUT)

    # histogram
    plt.figure(figsize=(8,6))
    bins = 30
    if human_rewards:
        plt.hist(human_rewards, bins=bins, alpha=0.6, label=f'human (n={len(human_rewards)})')
    if gpt_rewards:
        plt.hist(gpt_rewards, bins=bins, alpha=0.6, label=f'gpt (n={len(gpt_rewards)})')
    for k, vals in other.items():
        plt.hist(vals, bins=bins, alpha=0.4, label=f'{k} (n={len(vals)})')
    plt.legend()
    plt.xlabel('reward')
    plt.ylabel('count')
    plt.title('Reward distributions by source')
    plt.savefig(PNG_OUT, dpi=150, bbox_inches='tight')
    print('Wrote histogram to', PNG_OUT)


if __name__ == '__main__':
    main()
