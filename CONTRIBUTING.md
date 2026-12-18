# Contributing

Branch flow: `task/<slug>` to `develop` to `main`, each step by pull request. Never push `main` or `develop` directly.

- Work on a `task/<slug>` branch, commit in small logical units with conventional messages.
- Run the checks before pushing: `python -m pytest -q` and `python -m ruff check teselado tests`.
- The description header contract is `teselado/schemas/description.schema.json`; a change to it is a change of
  the contract version and is announced in the changelog.
- A codec must hold `max |decoded - source| <= eps` for every value (verify-and-escape) and be deterministic.
