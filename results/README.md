# Executed notebooks

These are the three notebooks from `../notebooks/` run end to end, with outputs
and plots intact, so the audit's evidence is readable without running anything.
GitHub renders them.

They were executed against the payload in the Kaggle layout (flat, archives
pre-extracted) from a separate working directory, which is the same execution
context Kaggle itself uses. `../verify_layouts.py` proves all four layouts pass.

Regenerate with `python run_notebooks.py`, which writes to `../executed/`.
