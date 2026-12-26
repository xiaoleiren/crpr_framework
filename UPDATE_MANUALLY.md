# Manual update of main

The complete source snapshot is based on upstream main
`d1fbe3e68ef9bbd0906db1212ca9b80aaec09d1c`. No remote changes were made.

Recommended: use the accompanying patch from a clean clone, not a blind overwrite.

```sh
git switch main
git pull --ff-only origin main
git rev-parse HEAD
git apply --check /path/to/CRPR_SWEVO_revision_v2.patch
git apply /path/to/CRPR_SWEVO_revision_v2.patch
python -m pip install -r requirements.txt
python -m pytest -q
git status
git add .
git commit -m "Prepare SWEVO revision: validation and paired benchmarks"
git push origin main
```

If HEAD differs or patch check fails, inspect and merge before pushing. Alternatively
copy this ZIP's files over the repository at the verified base; do not delete
.git, local experiments, historical outputs or unrelated newer files. The ZIP
excludes caches and local scratch binaries. See SWEVO_REVISION.md and
TEST_REPORT.md before launching the expensive full experiment.
