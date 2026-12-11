# Derived from receipts: manifest numbers no pod receipt stores

The two scripts here recompute manifest numbers from the committed per-item receipts one directory up, and nothing
else; each JSON here is its script's output, byte for byte. Each JSON names its input receipts with their SHA-256.
Values are written exactly as k/n, and as decimals rounded against the entry: the shipped adapter's rates and every
difference down, every other arm up.

- `sealed_dedup228_rates.json`: per arm, passing rollouts out of the 228 deduplicated items x 10 seeds (strict and
  lenient), and the shipped adapter's item-level strict wins and losses. Gives `points[2].baseline` (`0.57193`).
- `general_g1_merged_rates.json`: per arm, the G1 merged full-500 correct items (each arm's 2048-token first read with
  its K=8192 rerun items replaced by the rerun's results), and the trained-minus-bare differences on all 500 items
  and on the items capped in neither arm. Gives `points[14]` and `points[15]` and their labels' neither-capped
  differences.

From the repository root (Python 3 standard library only, no network, no GPU):

```bash
d=competition/receipts/ft_mistral_mopd/derived
python3 -I -B "$d/sealed_dedup228_rates.py" | cmp - "$d/sealed_dedup228_rates.json" && echo reproduced
python3 -I -B "$d/general_g1_merged_rates.py" | cmp - "$d/general_g1_merged_rates.json" && echo reproduced
```
