# configs/

One TOML file per experiment: seed, folds, data version, paths and hyperparameters.
Every entry in `docs/experiments.md` points to a config here so it can be reproduced.

- `valid.toml`: the valid-or-invalid pipeline (the main one).
- `forgery.toml`: the forgery study (spec 001).

Public configs use neutral column names. To run on real data, put your own names and
paths in `valid.local.toml` or `forgery.local.toml` next to the file. A `.local.toml` file
overrides single values, and it is gitignored.
