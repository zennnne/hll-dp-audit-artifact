"""Two-pronged harness — multi-run auditing (Jagielski) · one-run auditing (ORA, Steinke)

Score functions see only the sketch state, never the hash key · the multi-run audit sweeps the full grid · ORA = a demonstration
Thresholds use sample splitting by construction — `select_distinguisher` takes only the search-set states as input
(Jagielski §4.1.1)
The randomized-response sanity gate lives in `tests/`, not here
`scorers` = distinguishers that plug into the harness (RR bit · HLL Ê · LLR on the histogram · Part B: changed registers · Ê difference · Part A scorer adapter on the last version) · `datasets` = the audit's D₀/D₁ pair, drawn with `rng_data`
`grid` = config locked before the run (+ hand-declared `Family`) + `run_point` (no I/O) · `summary` = writes a traceable CSV + config JSON
`nested_grid` = Part B (S1): config over b × T + `run_nested_point` through the same `multirun` (sits next to `grid`; not in the paper artifact)
`oracle` = `ExactLRScorer`, exact ln P₀/P₁ under the ideal-hash model — used to tell whether the audit gap comes from T or from the scorer; not a grid scorer
`ora` = one-run auditing (Steinke Alg 1) — canary mechanism (`CanaryHLL`, `CanaryRR` as a gate) + an output-only guesser + `ora` running R runs · demo, never a claim (not in the paper artifact)
"""

from dpsketch.audit.datasets import neighbouring_datasets
from dpsketch.audit.grid import Family, GridConfig, PointConfig, SummaryRow, run_point
from dpsketch.audit.multirun import Distinguisher, MultirunResult, Scorer, multirun, select_distinguisher
from dpsketch.audit.scorers import HistogramLLRScorer, HLLEstimateScorer, OutputBitScorer
from dpsketch.audit.summary import read_summary, write_summary

__all__ = [
    "Distinguisher", "Family", "GridConfig", "HistogramLLRScorer", "HLLEstimateScorer", "MultirunResult", "OutputBitScorer", "PointConfig",
    "Scorer", "SummaryRow", "multirun", "neighbouring_datasets", "read_summary", "run_point",
    "select_distinguisher", "write_summary",
]
