# import os
# import json
# import argparse
# from pathlib import Path

# # Use workspace datatypes loader as fallback
# from eval_agent.utils.datatypes import State
import sys
from pathlib import Path

# ensure project root is on PYTHONPATH so `eval_agent` can be imported
PROJECT_ROOT = Path(__file__).resolve().parents[1]  # ../ (project root)
sys.path.insert(0, str(PROJECT_ROOT))

import os
import json
import argparse
from pathlib import Path

# Use workspace datatypes loader as fallback
from eval_agent.utils.datatypes import State

def check_dir(dirpath: str, compute_reward: bool = False) -> None:
    p = Path(dirpath)
    if not p.exists():
        print(f"Directory not found: {dirpath}")
        return

    json_files = sorted([f for f in p.glob("*.json")])
    total = 0
    success = 0
    missing_meta = []
    rewards = []
    missing_reward = []

    for jf in json_files:
        total += 1
        try:
            with open(jf, "r") as fh:
                data = json.load(fh)
        except Exception as e:
            print(f"Error loading {jf}: {e}")
            continue

        meta = data.get("meta")
        if isinstance(meta, dict) and "success" in meta:
            if bool(meta.get("success")):
                success += 1

            # Collect reward if requested
            if compute_reward:
                if "reward" in meta:
                    rewards.append(float(meta.get("reward")))
                else:
                    missing_reward.append(str(jf))
        else:
            # Fallback: try State.load_json to interpret file
            try:
                st = State.load_json(data)
                if st.success:
                    success += 1

                # Collect reward if requested
                if compute_reward:
                    if hasattr(st, 'reward') and st.reward is not None:
                        rewards.append(float(st.reward))
                    else:
                        missing_reward.append(str(jf))
            except Exception:
                missing_meta.append(str(jf))

    success_rate = (success / total) if total > 0 else 0.0
    print(f"Directory: {dirpath}")
    print(f"Total JSON files: {total}")
    print(f"Successful tasks: {success}")
    print(f"Success rate: {success_rate:.2%}")

    if compute_reward:
        if rewards:
            avg_reward = sum(rewards) / len(rewards)
            print(f"\nReward Statistics:")
            print(f"Total files with reward: {len(rewards)}")
            print(f"Average reward: {avg_reward:.4f}")
            print(f"Min reward: {min(rewards):.4f}")
            print(f"Max reward: {max(rewards):.4f}")
        else:
            print(f"\nNo reward data found in any files.")

        if missing_reward:
            print(f"\nFiles missing reward data: {len(missing_reward)}")
            if len(missing_reward) <= 10:
                for m in missing_reward:
                    print("  -", m)
            else:
                print(f"  (showing first 10 of {len(missing_reward)})")
                for m in missing_reward[:10]:
                    print("  -", m)

    if missing_meta:
        print("\nFiles missing meta/success (could not infer):")
        for m in missing_meta:
            print("  -", m)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check success rate of JSON outputs in a directory.")
    parser.add_argument(
        "--dir",
        type=str,
        default="/home/hongyechao/ETO_haiquan/outputs_haiquan/Qwen_Qwen2.5-72B-Instruct/alfworld",
        help="Directory containing output .json files",
    )
    parser.add_argument(
        "--compute_reward",
        action="store_true",
        help="Compute average reward statistics in addition to success rate",
    )
    args = parser.parse_args()
    check_dir(args.dir, compute_reward=args.compute_reward)