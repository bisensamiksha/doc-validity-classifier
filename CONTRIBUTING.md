# Contributing

1. Write or update a spec in `docs/specs/` (copy `template.md`). Get it approved first.
2. Write tests, then code. Keep the checks green:

   ```bash
   uv run ruff check . && uv run ruff format --check .
   uv run pytest
   ```

3. Log every experiment in `docs/experiments.md` with its config, seed and data version.
4. Never commit real documents, label sheets or per-document predictions.
   Private column names go in `configs/*.local.toml` (gitignored).
5. Open a pull request. The template asks for a plain-language summary and technical notes.
