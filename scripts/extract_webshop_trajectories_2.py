#!/usr/bin/env python3
import json
from pathlib import Path

INPUT = Path(__file__).resolve().parents[1] / 'data' / 'webshop_sft.json'
OUTPUT = Path(__file__).resolve().parents[1] / 'data' / 'webshop_sft_extracted_trial.json'


def extract_instruction(text: str) -> str:
    # Split by token marker used in the file
    parts = [p.strip() for p in text.split('[SEP]')]
    for i, p in enumerate(parts):
        if 'Instruction' in p:
            if i + 1 < len(parts):
                return parts[i + 1].strip()
    # fallback: return full text
    return text.strip()


def main():
    data = json.loads(INPUT.read_text())
    out = []
    for item in data:
        # filter by reward >= 0.75
        reward = item.get('reward')
        try:
            if reward is None or float(reward) < 1.0:
                continue
        except Exception:
            # if reward is not a number, skip
            continue
        convs = item.get('conversations', [])
        inst_idx = None
        for idx, msg in enumerate(convs):
            if msg.get('from') == 'human' and 'Instruction' in msg.get('value', ''):
                inst_idx = idx
                instruction = extract_instruction(msg.get('value', ''))
                break
        if inst_idx is None:
            # try to fallback: first human message after initial system prompt
            instruction = ''
            for msg in convs:
                if msg.get('from') == 'human' and 'Instruction' in msg.get('value', ''):
                    instruction = extract_instruction(msg.get('value', ''))
                    break

        # collect GPT messages after the instruction human message
        trajectory_msgs = []
        if inst_idx is not None:
            for m in convs[inst_idx+1:]:
                if m.get('from') == 'gpt':
                    trajectory_msgs.append(m.get('value','').strip())

        trajectory = "\n\n".join(trajectory_msgs).strip()

        out.append({
            'task': instruction,
            'trajectory': trajectory
        })

    OUTPUT.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f'Wrote {len(out)} entries to {OUTPUT}')


if __name__ == '__main__':
    main()
