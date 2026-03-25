#!/usr/bin/env python3
import json
from pathlib import Path

INPUT = Path(__file__).resolve().parents[1] / 'data' / 'webshop_sft.json'
OUTPUT = Path(__file__).resolve().parents[1] / 'data' / 'webshop_sft_filterred_v3.json'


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
        # filter by source == "gpt"
        source = item.get('source')
        if source != 'human':
            continue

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
        instruction = ''
        for idx, msg in enumerate(convs):
            if msg.get('from') == 'human' and 'Instruction' in msg.get('value', ''):
                inst_idx = idx
                instruction = extract_instruction(msg.get('value', ''))
                break

        if inst_idx is None:
            # fallback: try to find first human message that contains 'Instruction' anywhere
            for idx, msg in enumerate(convs):
                if msg.get('from') == 'human' and 'Instruction' in msg.get('value', ''):
                    inst_idx = idx
                    instruction = extract_instruction(msg.get('value', ''))
                    break

        # collect messages after the instruction human message
        # include assistant messages and human outputs.
        # Human outputs may be in the form:
        #  - "Observation: Instruction: [SEP]..." (keep as-is)
        #  - "Instruction: [SEP]..." (convert to "Observation: Instruction: [SEP]..." before keeping)
        #  - "WebShop [SEP] Instruction: [SEP]..." (convert to "Observation: WebShop [SEP] Instruction: [SEP]..." before keeping)
        trajectory_msgs = []
        if inst_idx is not None:
            # include the instruction human message itself as the first observation in the trajectory
            for m in convs[inst_idx:]:
                frm = m.get('from')
                val = m.get('value', '')
                if val is None:
                    continue
                val = val.strip()
                if not val:
                    continue

                if frm == 'gpt':
                    # keep assistant text as-is
                    trajectory_msgs.append(val)
                elif frm == 'human':
                    # If it's already an Observation, keep as-is
                    if val.startswith('Observation:'):
                        trajectory_msgs.append(val)
                        continue

                    # If it starts with WebShop or contains WebShop followed by Instruction marker,
                    # convert to start with "Observation: " then keep.
                    if val.startswith('WebShop') or val.startswith('WebShop [SEP]'):
                        trajectory_msgs.append('Observation: ' + val)
                        continue

                    # If it starts with Instruction or contains the Instruction marker, convert
                    # it to an Observation (prepend) and keep.
                    if val.startswith('Instruction') or 'Instruction' in val:
                        trajectory_msgs.append('Observation: ' + val)
                        continue

                    # Otherwise, include other human outputs as-is (to be safe / preserve content)
                    trajectory_msgs.append(val)

        trajectory = "\n\n".join(trajectory_msgs).strip()

        out.append({
            'task': instruction,
            'trajectory': trajectory,
            'reward': reward,
            'id': item.get('id')
        })

    OUTPUT.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f'Wrote {len(out)} entries to {OUTPUT}')


if __name__ == '__main__':
    main()
