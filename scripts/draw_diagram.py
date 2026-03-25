import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

csv_path = Path("/home/hongyechao/ETO/outputs/Qwen2.5-7B-Instruct/webshop_memory_comparison_3.csv")
df = pd.read_csv(csv_path)

# normalize column names and compute reward difference
df = df.rename(columns=lambda c: c.strip())
if 'reward_with_m' not in df.columns or 'reward_w/o_m' not in df.columns:
    raise SystemExit("CSV must contain columns 'reward_with_m' and 'reward_w/o_m'")

df['reward_diff'] = df['reward_with_m'].astype(float) - df['reward_w/o_m'].astype(float)
x = df['similarity'].astype(float)
y = df['reward_diff'].astype(float)

plt.figure(figsize=(8,6))
plt.scatter(x, y, alpha=0.6, s=30)
# add linear trendline
m, b = np.polyfit(x, y, 1)
xs = np.linspace(x.min(), x.max(), 200)
plt.plot(xs, m*xs + b, color='C1', linestyle='--', label=f"trend slope={m:.3f}")

plt.axhline(0, color='gray', linewidth=0.8)
plt.xlabel("similarity")
plt.ylabel("reward_with_m - reward_w/o_m")
plt.title("Similarity vs Reward Difference")
plt.legend()
out_path = csv_path.parent / "webshop_similarity_vs_reward_diff.png"
plt.savefig(out_path, dpi=200, bbox_inches='tight')
print("Saved plot to:", out_path)
plt.show()