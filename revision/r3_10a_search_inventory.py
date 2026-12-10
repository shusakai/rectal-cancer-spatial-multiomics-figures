"""R3-10 step A: does the material this validation needs exist in public data?

R3-9 uses public pre-treatment biopsies and paired pre/post series.  Relating
the POSTN+ CAF state *in the post-chemoradiotherapy resection specimen* to
prognosis requires one specific kind of sample set -- post-CRT rectal resection
specimens, transcriptionally profiled, with linked recurrence or survival
follow-up.  This script establishes whether such a sample set exists, by
enumerating the public record rather than by recalling individual accessions.

Method: query GEO for every human rectal / colorectal-neoadjuvant series, pull
the per-sample annotation for all of them, and classify each *sample* on two
axes -- was it taken after treatment, and does it carry a survival field with a
non-missing value.  A cohort is usable only where both hold for enough patients
to support a Cox model.

The output is the inventory itself, so the search is auditable and repeatable.

Output: results/R3-10_search_inventory.csv   one row per GEO series
        results/R3-10_search_queries.csv     queries and hit counts
"""

from __future__ import annotations

import os
import re
import sys
import time
import urllib.parse
import urllib.request

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _xenium_common import RESULTS_DIR  # noqa: E402
import config  # noqa: E402

CACHE = os.path.join(config.path("public_larc_dir", must_exist=False), "geo_sweep")
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
ACC = "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi"

QUERIES = [
    "rectal cancer",
    "rectal carcinoma",
    "rectal cancer neoadjuvant chemoradiotherapy",
    "rectal cancer chemoradiation survival",
    "rectal adenocarcinoma preoperative radiotherapy",
    "rectal cancer tumor regression grade",
    "rectal cancer surgical resection after radiotherapy",
    "rectal tumor regression",
    "rectal cancer radiotherapy",
    "colorectal cancer neoadjuvant",
    "colorectal cancer preoperative radiotherapy",
    "colorectal cancer neoadjuvant treated resection recurrence",
]

# A survival field is anything that could carry follow-up; deliberately broad,
# because the false positives are cheap to drop by eye and a missed cohort is
# not.
SURVIVAL_KEY = re.compile(
    r"surviv|recurr|relaps|\bdfs\b|\brfs\b|\bos\b|\bpfs\b|\bdfi\b|follow.?up|"
    r"death|dead|vital|censor|event|outcome|prognos|time to", re.I)
MISSING = {"", "na", "n.a.", "nan", "none", "unknown", "not available", "-",
           "n/a", "not reported", "unk"}

# Post-treatment material.  Matches the sample title, source name and the
# characteristics, because series label the timepoint in whichever of the three
# the submitter felt like using.
POST_SAMPLE = re.compile(
    r"post.?(crt|nact|treat|therap|chemo|radi|operat|surg|neoadj)|resect|"
    r"surgical (specimen|sample)|after (crt|nrt|treatment|therapy|radiat|"
    r"chemo|neoadj)|operative specimen|\bypt", re.I)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def fetch(url: str, params: dict, path: str, tries: int = 3) -> str:
    """GET with a local cache; GEO is slow and this script is re-run often."""
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return open(path, errors="ignore").read()
    q = f"{url}?{urllib.parse.urlencode(params)}"
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(q, timeout=120) as r:
                txt = r.read().decode("utf-8", "ignore")
            break
        except Exception as exc:                       # noqa: BLE001
            if attempt == tries - 1:
                raise
            log(f"  retry {attempt + 1} after {exc}")
            time.sleep(5)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        fh.write(txt)
    return txt


def search() -> tuple[list[str], pd.DataFrame]:
    uids, rows = set(), []
    for q in QUERIES:
        term = f"{q} AND gse[Entry Type] AND Homo sapiens[Organism]"
        key = re.sub(r"\W+", "_", q)
        txt = fetch(EUTILS, {"db": "gds", "term": term, "retmax": 600},
                    os.path.join(CACHE, "esearch", f"{key}.xml"))
        hits = re.findall(r"<Id>(\d+)</Id>", txt)
        uids.update(hits)
        rows.append(dict(query=q, n_hits=len(hits)))
        log(f"  {q!r}: {len(hits)} series")
    gses = sorted({"GSE" + u[3:].lstrip("0") for u in uids})
    return gses, pd.DataFrame(rows)


def classify(gse: str) -> dict:
    txt = fetch(ACC, {"acc": gse, "targ": "gsm", "form": "text",
                      "view": "brief"},
                os.path.join(CACHE, "gsm", f"{gse}.txt"))
    samples = txt.split("^SAMPLE = ")[1:]
    n_post = n_post_surv = n_surv = 0
    keys: set[str] = set()
    for s in samples:
        ch = re.findall(r"!Sample_characteristics_ch1 = ([^\n]+)", s)
        head = " ".join(re.findall(
            r"!Sample_(?:title|source_name_ch1) = ([^\n]+)", s))
        is_post = bool(POST_SAMPLE.search(head + " | " + " | ".join(ch)))
        fields = [c for c in ch if ":" in c
                  and SURVIVAL_KEY.search(c.split(":", 1)[0])]
        keys.update(c.split(":", 1)[0].strip().lower() for c in fields)
        has_surv = any(c.split(":", 1)[1].strip().lower() not in MISSING
                       for c in fields)
        n_post += is_post
        n_surv += has_surv
        n_post_surv += is_post and has_surv
    return dict(gse=gse, n_samples=len(samples), n_post=n_post,
                n_with_survival=n_surv, n_post_with_survival=n_post_surv,
                survival_fields="; ".join(sorted(keys))[:200])


def series_title(gse: str) -> str:
    txt = fetch(ACC, {"acc": gse, "targ": "self", "form": "text",
                      "view": "brief"},
                os.path.join(CACHE, "self", f"{gse}.txt"))
    m = re.search(r"!Series_title = ([^\n]+)", txt)
    return m.group(1).strip() if m else ""


def main() -> None:
    os.makedirs(CACHE, exist_ok=True)
    log("querying GEO")
    gses, queries = search()
    log(f"{len(gses)} unique series across {len(QUERIES)} queries")

    rows = []
    for i, g in enumerate(gses, 1):
        try:
            rows.append(classify(g))
        except Exception as exc:                        # noqa: BLE001
            log(f"  {g} failed: {exc}")
            continue
        if i % 25 == 0:
            log(f"  {i}/{len(gses)} classified")
    d = pd.DataFrame(rows)

    # titles only for the series that matter, to keep the request count down
    interesting = d[d.n_post_with_survival > 0].gse.tolist()
    titles = {g: series_title(g) for g in interesting}
    d["title"] = d.gse.map(titles).fillna("")
    d = d.sort_values("n_post_with_survival", ascending=False)

    d.to_csv(os.path.join(RESULTS_DIR, "R3-10_search_inventory.csv"),
             index=False)
    queries.to_csv(os.path.join(RESULTS_DIR, "R3-10_search_queries.csv"),
                   index=False)

    log(f"scanned {len(d)} series / {int(d.n_samples.sum()):,} samples")
    log("series with post-treatment samples carrying survival annotation:")
    hit = d[d.n_post_with_survival > 0]
    for _, r in hit.iterrows():
        log(f"  {r.gse:10s} n={r.n_samples:<4d} post={r.n_post:<4d} "
            f"post+surv={r.n_post_with_survival:<4d} {r.title[:70]}")
    log("done")


if __name__ == "__main__":
    main()
