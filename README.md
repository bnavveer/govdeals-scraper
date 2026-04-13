# GovDeals Scraper + LLM Price Estimator

Small Flask web app that scrapes every auction listing within a zip/radius
from the Liquidity Services Maestro search API (the one used by
govdeals.com, allsurplus.com, govplanet.com), optionally asks an LLM to
estimate resale value for each item from its short description, and
writes a CSV.

## Features

- **Zip + radius search** using the public Maestro `/search/list` API.
- **Category picker** — loads the full 3-level category tree with
  counts; select any node (parents expand to their leaves).
- **Marketplace filter** — GovDeals (GD), AllSurplus (AD), or GovPlanet
  (GI). Results are filtered client-side because the API returns
  sibling-marketplace rows regardless of `businessId`.
- **Optional LLM price estimation** — supports Anthropic Claude and
  Cohere. Defaults: `claude-haiku-4-5-20251001` / `command-a-03-2025`.
  API key is entered in the browser and POSTed to your local server
  only (never persisted to disk).
- **Live progress** via Server-Sent Events with separate scrape and
  estimation phases.
- **Sortable, filterable results table** with `estTypical − currentBid`
  margin coloring.
- **CSV export** with all scraped fields plus `estLow`, `estTypical`,
  `estHigh`, `estMargin`, `estRationale`.

## Run

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python app.py
# open http://127.0.0.1:5000
```

## Layout

- `app.py` — Flask routes (`/`, `/categories`, `/start`, `/events`,
  `/results`, `/download/<name>`).
- `scraper.py` — Maestro API client, facet tree walker, CSV writer.
- `llm.py` — batched JSON-mode estimator for Claude + Cohere.
- `templates/index.html` — single-page frontend.
