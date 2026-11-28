import sys; sys.path.insert(0, 'code')
from pricing_experiments import Prices, switching_cost

def sim(hist, h, ratio, r=0.95, blocks=10):
    prices = Prices(input_per_million=1.0, cached_per_million=ratio)  # only the ratio matters
    return switching_cost(hist, [hist // blocks] * blocks, r, prices, h)

print("=== switching premium at 200K, r=0.95, 10 blocks of 20K ===")
for ratio, label in [(0.02,'DeepSeek flash 2%'),
                     (0.0333,'DeepSeek v4-pro 3.3%'), (0.125,'Qwen 12.5%')]:
    for h in (0.90, 1.00):
        d = sim(200_000, h, ratio)
        print(f"  cached-ratio={label:22s} h={h:.2f}  incumbent=${d['incumbent_cached_cost']:.4f}  cold=${d['cold_switch_cost']:.4f}  premium={d['cold_switch_premium_pct']:.1f}%")

print("\n=== same, at 100K (the paper's current setting) for reference ===")
for ratio, label in [(0.02,'DeepSeek flash 2%')]:
    for h in (0.90, 1.00):
        d = sim(100_000, h, ratio)
        print(f"  cached-ratio={label:22s} h={h:.2f}  premium={d['cold_switch_premium_pct']:.1f}%")

print("\n=== portable saving vs cold, by r (independent of ratio/h) at 200K ===")
for r in (0.70,0.80,0.90,0.95,0.98,0.99):
    d = sim(200_000, 0.90, 0.02, r=r)
    print(f"  r={r}  saving={d['portable_vs_cold_saving_pct']:.1f}%")
