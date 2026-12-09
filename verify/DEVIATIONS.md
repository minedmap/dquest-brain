# Deviations from prereg.lock

Every change to a locked file after locking is recorded here (date, file, old, new, reason). Locked files are never edited silently; `python -m verify` refuses to run if a locked hash does not match and no deviation lists the new hash.

| date | file | old sha256 | new sha256 | change | reason |
|---|---|---|---|---|---|
| 2026-12-09 | verify/metrics/neuropil.py (not locked) | — | — | 630→783 root mapping now read as exact int64 from the two annotation tables (same supervoxel rule) | Implementation bug, not a criteria change: `stim_groups.annotations()` returns root_783 as float64, which corrupted 18-digit IDs (MN9 …265 → …264) so 76 % of neurons had no neuropil. Found by a sanity check on the first H2b smoke run (MN9 and GRNs must map to GNG); H2b criteria, integrative list and thresholds unchanged. Smoke results before the fix are void. |
