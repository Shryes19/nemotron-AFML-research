"""Build WebShop's full search index and a product subset that fits in a small machine's RAM.

WebShop's own setup loads all 1.18M products with one json.load (well over 11 GB of Python objects)
twice: to write the search documents and again in the server. This script streams the product file
instead (ijson), so neither step needs the whole file in memory:

  docs    write search_engine/resources/documents.jsonl from a stream (same text as WebShop's
          convert_product_file_format.py; the stored doc keeps only the id, which is all the
          server reads back from the index)
  subset  after the index is built: run every search query of the human demos (train + held-out,
          which also covers every candidate in the branched states) against the FULL index, keep
          each query's top SEARCH_RETURN_N products, plus every product a human goal points at and
          every product a demo clicks, and stream those products to data/items_subset.json

The server then loads only the subset but searches the full index. A search drops hits that are
not loaded, so for every demo query the result pages are the same as with all products loaded.
A query outside the demos can lose hits; the branched states only use demo actions.

  python scripts/webshop_subset.py docs   --ws ~/WebShop
  python scripts/webshop_subset.py subset --ws ~/WebShop --rows data/raw/webshop_train.jsonl data/raw/webshop_heldout.jsonl

Runs in the WebShop venv (needs ijson, pyserini).
"""
import argparse
import json
import os
import re
import sys

import ijson


def products(path):
    """WebShop's load_products filter, streamed: skip bad and repeated asins, keep the first."""
    seen = set()
    with open(path, "rb") as f:
        for p in ijson.items(f, "item", use_float=True):
            asin = p["asin"]
            if asin == "nan" or len(asin) > 10 or asin in seen:
                continue
            seen.add(asin)
            yield p


def options_text(p):
    """Same as load_products' options + convert_product_file_format's option text."""
    texts = []
    for name, contents in (p.get("customization_options") or {}).items():
        if contents is None:
            continue
        values = [c["value"].strip().replace("/", " | ").lower() for c in contents]
        texts.append(f"{name.lower()}: {', '.join(values)}")
    return ", and ".join(texts)


def docs(ws):
    out_dir = os.path.join(ws, "search_engine", "resources")
    os.makedirs(out_dir, exist_ok=True)
    tmp = os.path.join(out_dir, "documents.jsonl.part")
    n = 0
    with open(tmp, "w") as f:
        for p in products(os.path.join(ws, "data", "items_shuffle.json")):
            bullets = p["small_description"] if isinstance(p["small_description"], list) \
                else [p["small_description"]]
            contents = " ".join([p["name"], p["full_description"], bullets[0], options_text(p)]).lower()
            f.write(json.dumps({"id": p["asin"], "contents": contents}) + "\n")
            n += 1
    os.replace(tmp, os.path.join(out_dir, "documents.jsonl"))
    print("search documents:", n)


class _AllAsins(dict):
    """Stands in for product_item_dict so WebShop's own search function returns every hit's asin."""
    def __contains__(self, key):
        return True

    def __getitem__(self, key):
        return key


def subset(ws, rows_paths):
    sys.path.insert(0, ws)
    os.chdir(ws)
    from pyserini.search.lucene import LuceneSearcher
    from web_agent_site.engine.engine import get_top_n_product_from_keywords, parse_action

    queries, clicked = set(), set()
    for path in rows_paths:
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            for a in [r["a_t"]] + list(r.get("candidates") or []):
                name, arg = parse_action(a)
                if arg is None:
                    continue
                arg = arg.lower()
                if name == "search" and arg:
                    queries.add(arg)
                elif name == "click" and re.fullmatch(r"b[0-9a-z]{9}", arg):
                    clicked.add(arg.upper())
    searcher = LuceneSearcher(os.path.join(ws, "search_engine", "indexes"))
    keep = set(clicked)
    for q in sorted(queries):
        keep.update(get_top_n_product_from_keywords(q.split(" "), searcher, [], _AllAsins()))
    with open(os.path.join(ws, "data", "items_human_ins.json")) as f:
        keep.update(json.load(f).keys())
    print("demo queries: %d, clicked products: %d, products to keep: %d"
          % (len(queries), len(clicked), len(keep)))

    tmp = os.path.join(ws, "data", "items_subset.json.part")
    n = 0
    with open(tmp, "w") as f:
        f.write("[")
        for p in products(os.path.join(ws, "data", "items_shuffle.json")):
            if p["asin"] in keep:
                f.write((",\n" if n else "\n") + json.dumps(p))
                n += 1
        f.write("\n]\n")
    os.replace(tmp, os.path.join(ws, "data", "items_subset.json"))
    print("subset products written:", n)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["docs", "subset"])
    ap.add_argument("--ws", default=os.path.expanduser("~/WebShop"))
    ap.add_argument("--rows", nargs="*", default=[])
    a = ap.parse_args()
    if a.step == "docs":
        docs(a.ws)
    else:
        subset(a.ws, [os.path.abspath(p) for p in a.rows])


if __name__ == "__main__":
    main()
