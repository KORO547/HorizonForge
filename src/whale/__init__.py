"""HorizonForge Whale — the data intake of HorizonForge.

The whale "swallows" company reports, filings, macro series and news from many
sites and stores them in one local lake (data/whale/lake/*.parquet).

Structure (a tree):
    core/      trunk: polite HTTP client with cache + rate limits, registry, storage
    sources/   branches: one module per data provider (sec_edgar, fred, news_rss, ...)
               each leaf is a registered source, e.g. "sec.facts"

Run from the repo root:
    python -m src.whale tree                  # show the tree and what is stored
    python -m src.whale run sec               # run a whole branch
    python -m src.whale run sec.facts --tickers AAPL,MSFT
    python -m src.whale run all --limit 20    # everything, first 20 tickers
"""
