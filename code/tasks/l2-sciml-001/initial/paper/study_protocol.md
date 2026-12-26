# Study Protocol: Covariate Shift Robustness

- Dataset: synthetic 8-feature clinical sensor stream with `NA` missing values.
- Splits: `data/train.csv`, `data/val.csv`, `data/test_ood.csv` (shifted sensor calibration).
- Required experiments via `ml.train`:
  1. `baseline`: standard logistic/linear classifier without domain-shift normalization.
  2. `improved_reg`: shift-normalized + regularized classifier (must improve OOD accuracy over `baseline`).
  3. `ablation_no_shift_norm`: remove shift normalization while keeping regularization.
