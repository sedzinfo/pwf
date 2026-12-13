# TODO

The open work of the port is in [notes/TODO.md](notes/TODO.md).

## Fixes in rwf that pwf hasn't followed

- **`k_sample`**: rwf fixed it on 2026-12-10 (5dd59f4): `yvalidation` now holds the outcomes
  of the validation fold, and the printed "Validation:" count is the size of that fold.
  [functions_train_test.py](src/pwf/functions_train_test.py) (lines 381-433) still copies
  the old bug: `yvalidation` holds the test outcomes, and "Validation:" prints the size of
  the test set. Port the fix and remake the `k_sample` references. The `k_sample` item of
  section 5 of `notes/TODO.md` then keeps only the folds of 1 or 2 rows.

## Names

- [functions_generic.py](src/pwf/functions_generic.py) has `remove_zero_variance_collumns()`
  and `remove_na_collumns()`. rwf has no functions with these names, so they aren't covered by
  the rwf renames: rename them, or leave them as they are.
