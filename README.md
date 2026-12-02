# No Free Leverage: Reproduction Package

Research Note 02, **Mikan Labs**, published December 2, 2026 at [datcap.io/publications](https://datcap.io/publications).

This repository contains the deterministic Python simulation code, public SEC EDGAR filing state, and verifiable reference outputs behind the figures in Research Note 02 (*No Free Leverage*). It is a modeled historical study, not an investable product, offer, forecast, or investment recommendation. No outside party has audited it.

## What is in this repository

- **`dyn/`** — the six study scripts and shared simulation modules:
  - `daily_frontier.py` — daily engine and frontier of hedged books
  - `carry_be.py` — carrying-cost breakeven analysis
  - `carry_frontier.py` — frontier under carrying costs
  - `levmap.py` — leverage map (scaling hedged books up)
  - `lev_jobs.py`, `lev_jobs2.py` — comparison with ordinary leveraged equity
  - `model.py`, `joint_opt3.py`, `opt_tail.py`, `prim.py`, `prim2.py`, `prim5.py` — shared modules
  - `daily_frontier_summary.json`, `prim4_summary.json` — derived study summaries read by downstream scripts
- **`engine/gate1.py`** — the daily margin, reserve, and forced-sale engine
- **`opt/skew_table.json`** — derived aggregate option-skew summary (`median`, `p25`, `p75`, `n` by bucket) read by `opt_tail.py`
- **`data/state_from_filings.csv`** — daily corporate balance-sheet state constructed from public SEC EDGAR filings: basic shares (`N`), Bitcoin held (`H`), debt, preferred equity, cash, and filing dates (1,120 rows, 2020-08-11 to 2026-09-16)
- **`expected_outputs/`** — reference logs and compact output files produced by the six scripts
- **`EXPECTED_HASHES.json`** — SHA-256 digests of the three omitted third-party market-data inputs and the three large regenerated output files (`48 MB` combined)
- **`SHA256SUMS.txt`** — SHA-256 checksums for every file tracked in this public repository

## Third-party market data (omitted for vendor-license compliance)

To respect third-party market-data redistribution licenses, the three raw vendor price and volatility series used in the study are **intentionally omitted** from this public repository:

- `data/gate1_historical_state_v2_canonical.csv` — daily Strategy (`MSTR`) unadjusted equity closes (Tiingo) paired with 15:59 New York Bitcoin prices (Financial Modeling Prep) and SEC filing state
- `dyn/lambda_causal_v2.json` — frozen JSON representation of the same daily equity/Bitcoin series and derived ratios
- `opt/dvol_daily.json` — daily Bitcoin implied volatility index (Deribit DVOL)

If you hold your own licenses/API access for Tiingo, Financial Modeling Prep, and Deribit, place those three input files at the paths above and verify their exact SHA-256 hashes against [`EXPECTED_HASHES.json`](./EXPECTED_HASHES.json) before running the scripts. All public SEC filing state (`data/state_from_filings.csv`), simulation code, derived summary tables, and expected reference outputs are included here as-is.

## How the figures were verified

On December 2, 2026, all six scripts were executed end-to-end from a clean reproduction copy. The generated output files (`carry_be.json`, `carry_frontier.json`, `daily_frontier.json`, `era_stats.json`, `lev_jobs_pairs.json`, and `lev_jobs_rows.json`) matched the September 2026 originals byte-for-byte, and logs matched identically aside from wall-clock elapsed time.

## Running locally

Requires Python 3.12+ with NumPy (`numpy >= 2.0`). The scripts are deterministic and use no random numbers. Once the three market-data inputs are supplied at their expected paths, run from inside `dyn/` in order:

```bash
cd dyn
python3 daily_frontier.py
python3 carry_be.py
python3 carry_frontier.py
python3 levmap.py
python3 lev_jobs.py
python3 lev_jobs2.py
```

Verify file integrity of all repository files at any time:

```bash
shasum -a 256 -c SHA256SUMS.txt
```

## Reading the outputs

Each portfolio book is written `(sold, extra, short)`: the fraction of equity sold, an additional digital-asset-per-share leg, and the size of the mNAV short. Returns are 91-day window returns. `U` is the average gain with losses floored at zero, `L` is the average loss with gains floored at zero, and `ES20` is the average loss across the worst fifth of windows.

---

*Published by **Mikan Labs** ([datcap.io](https://datcap.io)).*
