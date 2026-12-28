# Helper Scripts

Thin shell/PowerShell wrappers around the `ask-the-match` CLI for convenience.
All core logic lives in `src/ask_the_match/`.

- `fetch_smoke_subset.sh` — macOS / Linux helper to fetch a small validation subset from `SoccerNet/SN-GSR-2024` (labels + sampled frames only, avoiding multi-gigabyte zip downloads).
- `fetch_smoke_subset.ps1` — Windows PowerShell equivalent.
