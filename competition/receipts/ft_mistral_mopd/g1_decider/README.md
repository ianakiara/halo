# G1 general non-regression decision: replay

`../general_g1_decider_output.txt` is the output of the command below, byte for byte. It is the General-500 G1
decision of `configs/ft_mistral_mopd/PREREGISTRATION_AMENDMENT_3_G1.md` for the shipped `unified_mopd_bal` adapter.

From the repository root (Python 3 standard library only, no network, no GPU):

```bash
d=competition/receipts/ft_mistral_mopd
python3 -I -B "$d/g1_decider/g1_decide_basecap.py" --locked configs/ft_mistral_mopd/general_regression_500.jsonl \
  --bare "$d/general_g1_bare_first_read_2048.json" "$d/general_g1_bare_R11_K4096.json" \
  "$d/general_g1_bare_R11_K8192.json" \
  --trained "$d/general_g1_trained_first_read_2048.json" "$d/general_g1_trained_R11_K8192.json" \
  | cmp - "$d/general_g1_decider_output.txt" && echo reproduced
```

Inputs. The two first reads are the full 500-item general runs at a 2,048-token cap (bare and `unified_mopd_bal`,
evaluator sha256 `691abebd...`), on the locked pack `general_regression_500.jsonl` (sha256 `33fbbd65...`). The `R11`
files rerun the 11 items capped in either first read, at 4,096 and 8,192 tokens. The rule runs the trained arm's
reruns only at K = 8,192 (the decider refuses any other set), so `general_g1_trained_R11_K4096.json` is a receipt of
that run but not a decider input.

Scripts. `g1_decide_basecap.py` hands the 2,048-token first reads to `general_g1_decide.py`, which expects 1,024-token
first reads and otherwise applies the rule unchanged. Each is the pinned script the amendment names
(`general_g1_decide.py` sha256 `10d7ecee...`, `g1_decide_basecap.py` sha256 `f49779cc...`) with only its docstring,
one lint comment and the formatting changed; the AST equals the pinned file's once docstrings are removed.
`decider_copy_receipt.json` records both sha256 per script, that AST check and this replay's output hash.
