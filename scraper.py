"""GovDeals (Liquidity Services Maestro API) scraper.

Paginates the public search/list endpoint used by govdeals.com,
collecting every asset within a zip/radius filter, and writes a CSV.
"""
from __future__ import annotations

import csv
import json
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

import requests

from llm import EstimateProgress, estimate_prices

API_BASE = "https://maestro.lqdt1.com"
SEARCH_LIST_URL = f"{API_BASE}/search/list"
SEARCH_SELLER_URL = f"{API_BASE}/search/seller"

# Keys captured from the browser request. These are public (sent from the
# unauthenticated web client), but rotate them here if they stop working.
OCP_APIM_KEY = "cf620d1d8f904b5797507dc5fd1fdb80"
X_API_KEY = "af93060f-337e-428c-87b8-c74b5837d6cd"

DEFAULT_HEADERS = {
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.6",
    "Content-Type": "application/json",
    "Ocp-Apim-Subscription-Key": OCP_APIM_KEY,
    "Origin": "https://www.govdeals.com",
    "Referer": "https://www.govdeals.com/",
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/147.0.0.0 Safari/537.36"
    ),
    "x-api-key": X_API_KEY,
    "x-user-id": "-1",
    "x-user-timezone": "America/Los_Angeles",
}

BASE_CSV_FIELDS = [
    "assetId",
    "auctionId",
    "businessId",
    "assetShortDescription",
    "categoryDescription",
    "assetCategory",
    "makebrand",
    "model",
    "modelYear",
    "currentBid",
    "assetBidIncrement",
    "assetStrikePrice",
    "bidCount",
    "hasReservePrice",
    "isReserveNotMet",
    "isSoldAuction",
    "isFreeAsset",
    "auctionTypeId",
    "companyName",
    "displaySellerName",
    "locationCity",
    "locationState",
    "locationZip",
    "country",
    "proximityDistance",
    "assetAuctionStartDate",
    "assetAuctionEndDate",
    "assetAuctionEndDateUtc",
    "timeRemaining",
    "currencyCode",
    "photo",
    "listingUrl",
]
ESTIMATE_FIELDS = ["estLow", "estTypical", "estHigh", "estMargin", "estRationale"]
CSV_FIELDS = BASE_CSV_FIELDS + ESTIMATE_FIELDS


@dataclass
class ScrapeProgress:
    total: int = 0
    fetched: int = 0
    unique: int = 0
    page: int = 0
    pages: int = 0
    status: str = "idle"
    message: str = ""
    csv_path: str | None = None
    category_breakdown: dict[str, int] = field(default_factory=dict)
    business_breakdown: dict[str, int] = field(default_factory=dict)
    phase: str = "scrape"  # "scrape" | "estimate" | "done"
    estimate_done: int = 0
    estimate_total: int = 0
    estimate_errors: int = 0
    rows: list[dict[str, Any]] = field(default_factory=list)


def _build_body(
    *,
    zipcode: str,
    radius: str,
    business_id: str,
    page: int,
    display_rows: int,
    session_id: str,
    include_facets: bool,
) -> dict[str, Any]:
    return {
        "categoryIds": "",
        "businessId": business_id,
        "searchText": "*",
        "isQAL": False,
        "locationId": None,
        "model": "",
        "makebrand": "",
        "auctionTypeId": None,
        "page": page,
        "displayRows": display_rows,
        "sortField": "bestfit",
        "sortOrder": "desc",
        "sessionId": session_id,
        "requestType": "search",
        "responseStyle": "" if include_facets else "productsOnly",
        "facets": (
            [
                "categoryName",
                "auctionTypeID",
                "condition",
                "saleEventName",
                "sellerDisplayName",
                "product_pricecents",
                "isReserveMet",
                "hasBuyNowPrice",
                "isReserveNotMet",
                "sellerType",
                "warehouseId",
                "region",
                "currencyTypeCode",
                "countryDesc",
                "tierId",
            ]
            if include_facets
            else []
        ),
        "facetsFilter": [],
        "timeType": "",
        "sellerTypeId": None,
        "accountIds": [],
        "zipcode": zipcode,
        "proximityWithinDistance": radius,
    }


def _post(body: dict[str, Any], session: requests.Session) -> dict[str, Any]:
    headers = dict(DEFAULT_HEADERS)
    headers["x-api-correlation-id"] = str(uuid.uuid4())
    resp = session.post(SEARCH_LIST_URL, json=body, headers=headers, timeout=45)
    resp.raise_for_status()
    return resp.json()


def _listing_url(item: dict[str, Any]) -> str:
    bid = (item.get("businessId") or "").upper()
    aid = item.get("assetId")
    acct = item.get("accountId")
    if bid == "GD":
        return f"https://www.govdeals.com/asset/{aid}/{acct}"
    if bid == "AD":
        return f"https://www.allsurplus.com/asset/{aid}/{acct}"
    if bid == "GI":
        return f"https://www.govplanet.com/asset/{aid}/{acct}"
    return f"https://www.govdeals.com/asset/{aid}/{acct}"


def _flatten(item: dict[str, Any]) -> dict[str, Any]:
    row = {k: item.get(k, "") for k in BASE_CSV_FIELDS if k != "listingUrl"}
    row["listingUrl"] = _listing_url(item)
    for k in ESTIMATE_FIELDS:
        row[k] = ""
    return row


def fetch_categories(
    *,
    zipcode: str,
    radius: str,
    business_id: str = "GD",
) -> dict[str, Any]:
    """Return {'total': int, 'categories': [...], 'tree': {parent_name: [child_name, ...]}}.

    Walks the nested facet tree so every level shows up in the picker. The
    tree is used by the scraper to expand a parent selection into all of
    its leaf category names (which is what listings are tagged with).
    """
    session = requests.Session()
    session_id = str(uuid.uuid4())
    body = _build_body(
        zipcode=zipcode,
        radius=radius,
        business_id=business_id,
        page=1,
        display_rows=1,
        session_id=session_id,
        include_facets=True,
    )
    data = _post(body, session)
    facets = data.get("assetSearchFacets") or []

    cats: list[dict[str, Any]] = []
    seen: set[str] = set()
    tree: dict[str, list[str]] = {}

    def walk(nodes: Iterable[dict[str, Any]], parent: str | None) -> None:
        for n in nodes or []:
            if n.get("facetType") != "categoryName":
                continue
            name = n.get("value")
            if not name:
                continue
            level = int(n.get("level") or 1)
            count = int(n.get("count") or 0)
            if name not in seen:
                seen.add(name)
                cats.append({"name": name, "count": count, "level": level, "parent": parent})
            if parent is not None:
                tree.setdefault(parent, []).append(name)
            children = n.get("child") or []
            if isinstance(children, list) and children:
                walk(children, name)

    walk(facets, None)

    # Top-level sum is the overall total (counts roll up).
    total = sum(c["count"] for c in cats if c["level"] == 1)
    cats.sort(key=lambda c: (c["level"], -c["count"], c["name"]))
    return {"total": total, "categories": cats, "tree": tree}


def _expand_categories(
    selected: Iterable[str], tree: dict[str, list[str]]
) -> set[str]:
    """Expand each selected name to include every descendant in the tree."""
    out: set[str] = set()
    stack = [s for s in selected]
    while stack:
        name = stack.pop()
        if name in out:
            continue
        out.add(name)
        for child in tree.get(name, []):
            stack.append(child)
    return out


def scrape(
    *,
    zipcode: str = "90025",
    radius: str = "25",
    business_id: str = "GD",
    restrict_to_business: bool = True,
    display_rows: int = 100,
    output_path: str | Path = "govdeals_listings.csv",
    progress_cb: Callable[[ScrapeProgress], None] | None = None,
    pause_seconds: float = 0.4,
    max_pages: int = 500,
    categories: Iterable[str] | None = None,
    llm_provider: str | None = None,
    llm_api_key: str | None = None,
    llm_model: str | None = None,
    llm_batch_size: int = 10,
) -> ScrapeProgress:
    """Fetch every listing for the given zip/radius and write a CSV.

    `restrict_to_business` filters results client-side to `business_id`,
    because the API ignores the businessId field in the body and also
    returns items from sibling LSI marketplaces (AD, GI).
    """
    progress = ScrapeProgress(status="starting")
    progress.message = f"Querying zip {zipcode} within {radius} miles"

    def notify() -> None:
        if progress_cb is not None:
            progress_cb(progress)

    notify()

    session = requests.Session()
    session_id = str(uuid.uuid4())

    # First request asks for facets so we can report total + breakdowns.
    first_body = _build_body(
        zipcode=zipcode,
        radius=radius,
        business_id=business_id,
        page=1,
        display_rows=display_rows,
        session_id=session_id,
        include_facets=True,
    )
    first = _post(first_body, session)

    facets = first.get("assetSearchFacets") or []
    cat_counts = {
        f["value"]: f["count"]
        for f in facets
        if f.get("facetType") == "categoryName" and f.get("level") == 1
    }
    total_all = sum(cat_counts.values())
    progress.total = total_all
    progress.category_breakdown = cat_counts
    progress.pages = max(1, -(-total_all // display_rows))
    progress.status = "running"
    progress.message = f"Found {total_all} listings across {len(cat_counts)} top-level categories"
    notify()

    seen_ids: set[tuple[int | str, int | str]] = set()
    rows: list[dict[str, Any]] = []
    category_filter: set[str] | None = None
    if categories:
        requested = {c.strip() for c in categories if c and c.strip()}
        if requested:
            # Expand parents to include all descendant category names, since
            # listings are tagged with leaf-level categories.
            try:
                tree_data = fetch_categories(
                    zipcode=zipcode, radius=radius, business_id=business_id
                )
                category_filter = _expand_categories(requested, tree_data.get("tree") or {})
            except Exception:
                category_filter = requested

    def absorb(results: Iterable[dict[str, Any]]) -> int:
        added = 0
        for item in results:
            key = (item.get("businessId"), item.get("assetId"))
            if key in seen_ids:
                continue
            seen_ids.add(key)
            progress.business_breakdown[item.get("businessId") or "?"] = (
                progress.business_breakdown.get(item.get("businessId") or "?", 0) + 1
            )
            if restrict_to_business and (item.get("businessId") or "").upper() != business_id.upper():
                continue
            if category_filter is not None and (item.get("categoryDescription") or "") not in category_filter:
                continue
            rows.append(_flatten(item))
            added += 1
        return added

    page1_results = first.get("assetSearchResults") or []
    progress.fetched = len(page1_results)
    absorb(page1_results)
    progress.page = 1
    progress.unique = len(rows)
    filter_note = (
        f" (filtered to {len(category_filter)} categor"
        f"{'y' if len(category_filter) == 1 else 'ies'})"
        if category_filter is not None
        else ""
    )
    progress.message = f"Page 1/{progress.pages}: kept {progress.unique} rows{filter_note}"
    notify()

    page = 2
    while progress.fetched < total_all and page <= max_pages:
        time.sleep(pause_seconds)
        body = _build_body(
            zipcode=zipcode,
            radius=radius,
            business_id=business_id,
            page=page,
            display_rows=display_rows,
            session_id=session_id,
            include_facets=False,
        )
        data = _post(body, session)
        results = data.get("assetSearchResults") or []
        if not results:
            progress.message = f"No more results at page {page}; stopping"
            notify()
            break
        absorb(results)
        progress.fetched += len(results)
        progress.page = page
        progress.unique = len(rows)
        progress.message = (
            f"Page {page}/{progress.pages}: fetched {progress.fetched}/{total_all}, "
            f"kept {progress.unique} unique {business_id} listings"
        )
        notify()
        page += 1

    progress.rows = rows

    if llm_provider and llm_api_key and rows:
        progress.phase = "estimate"
        progress.estimate_total = len(rows)
        progress.message = f"Estimating prices for {len(rows)} items via {llm_provider}"
        notify()

        def _on_est(ep: EstimateProgress) -> None:
            progress.estimate_done = ep.done
            progress.estimate_total = ep.total
            progress.estimate_errors = ep.errors
            progress.message = ep.message
            notify()

        descriptions = [r.get("assetShortDescription", "") or "" for r in rows]
        try:
            estimates = estimate_prices(
                descriptions,
                provider=llm_provider,
                api_key=llm_api_key,
                model=llm_model,
                batch_size=llm_batch_size,
                progress_cb=_on_est,
            )
            for row, est in zip(rows, estimates):
                if not est:
                    continue
                row["estLow"] = round(est["estLow"], 2)
                row["estTypical"] = round(est["estTypical"], 2)
                row["estHigh"] = round(est["estHigh"], 2)
                row["estRationale"] = est["rationale"]
                try:
                    current = float(row.get("currentBid") or 0)
                    row["estMargin"] = round(float(est["estTypical"]) - current, 2)
                except (TypeError, ValueError):
                    row["estMargin"] = ""
        except Exception as exc:  # noqa: BLE001
            progress.message = f"Price estimation failed: {exc}"
            notify()

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    progress.phase = "done"
    progress.status = "complete"
    progress.csv_path = str(out_path.resolve())
    progress.rows = rows
    progress.message = f"Wrote {len(rows)} rows to {out_path.name}"
    notify()
    return progress


if __name__ == "__main__":
    def _cli(p: ScrapeProgress) -> None:
        print(json.dumps(
            {"status": p.status, "page": p.page, "unique": p.unique, "msg": p.message},
        ))

    scrape(progress_cb=_cli)
