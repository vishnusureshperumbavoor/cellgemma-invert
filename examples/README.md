# These files are fabricated

`compounds.csv` is a real-format candidate list: the SMILES strings are real
molecules, but nothing here has been run through CellGemma.

`mock_effects.json` contains **made-up numbers**. It exists so the search,
pruning, caching and reporting code can be exercised without a GPU. The output
of

```
cellgemma-invert screen --scorer mock --mock-effects mock_effects.json ...
```

is a rehearsal, not a result. Do not present it as a prediction, a finding, or
evidence about any compound. In particular, Panobinostat scoring +1.82 for GPNMB
is a number I typed into a JSON file.
