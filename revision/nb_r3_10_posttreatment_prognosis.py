# %% [markdown]
# # R3-10 — Post-CRT resection specimens and prognosis in public data
#
# Asks whether public data contain post-CRT rectal resection specimens that are
# transcriptionally profiled and linked to follow-up, and relates the NR CAF
# readouts of R3-9 to outcome in the cohorts that qualify.
#
# | script | what it does |
# |---|---|
# | `r3_10a_search_inventory.py` | enumerates GEO series and classifies every sample |
# | `r3_10b_parse_posttreatment.py` | assembles the cohorts that qualify |
# | `r3_10c_posttreatment_survival.py` | Cox models on post-CRT resections, with the detectable effect size |
# | `r3_10d_posttreatment_pooled.py` | pools every post-CRT resection with any endpoint |
#
# This notebook reads the `R3-10_*.csv` tables written by these scripts.

# %%
import os
import sys

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath("__file__")) or ".")
from _xenium_common import FIGURES_DIR, RESULTS_DIR

matplotlib.rcParams.update({"figure.dpi": 120, "font.size": 9,
                            "axes.spines.top": False,
                            "axes.spines.right": False})
pd.set_option("display.width", 200)


def res(name):
    return pd.read_csv(os.path.join(RESULTS_DIR, f"R3-10_{name}.csv"))


# %% [markdown]
# ## 1. Search inventory
#
# GEO queries covering rectal and colorectal neoadjuvant series; the per-sample
# annotation is retrieved for every hit, and each sample is classified on two axes:
# taken after treatment, and carrying a survival field with a non-missing value.

# %%
inv = res("search_inventory")
q = res("search_queries")
print(f"{len(q)} queries -> {len(inv)} unique series, "
      f"{int(inv.n_samples.sum()):,} samples")
print(f"series with any post-treatment sample:      "
      f"{int((inv.n_post > 0).sum())}")
print(f"series with any survival annotation:        "
      f"{int((inv.n_with_survival > 0).sum())}")
print(f"series with BOTH in the same sample:        "
      f"{int((inv.n_post_with_survival > 0).sum())}")
inv[inv.n_post_with_survival > 0][
    ["gse", "n_samples", "n_post", "n_post_with_survival", "title"]]

# %% [markdown]
# Manual adjudication of the series that pass the automated screen
# (`R3-10_cohort_adjudication.csv`).

# %%
res("cohort_adjudication")

# %% [markdown]
# ## 2. Content of the usable cohorts

# %%
pw = res("power")
pw["endpoint"] = pw.endpoint.str.upper()
post = pw[pw.timepoint == "post"].copy()
display(post[["gse", "endpoint", "n_patients", "events",
              "HR_detectable_80pct"]])
print(f"\npost-CRT resection patients in the entire public record: "
      f"{int(post.groupby('gse').n_patients.max().sum())}")

# %% [markdown]
# `HR_detectable_80pct` is the smallest per-SD hazard ratio detectable at 80% power
# with the observed number of events, from the Schoenfeld relation
# `events = (z(1-alpha/2) + z(1-beta))^2 / log(HR)^2`.
#
# ## 3. Cox models on post-CRT resections

# %%
sv = res("survival")
p_post = sv[(sv.timepoint == "post")].copy()
p_post["HR (95% CI)"] = [f"{r.HR:.2f} ({r.HR_lower:.2f}–{r.HR_upper:.2f})"
                         for r in p_post.itertuples()]
p_post[["gse", "endpoint", "readout", "n", "events", "HR (95% CI)",
        "P_cox"]].sort_values(["endpoint", "readout"])

# %% [markdown]
# The same readouts on the pre-treatment samples of the same cohorts.

# %%
p_pre = sv[sv.timepoint == "pre"]
p_pre[["gse", "endpoint", "readout", "n", "events", "HR", "HR_lower",
       "HR_upper", "P_cox"]].round(3)

# %% [markdown]
# ## 4. Response grade in pooled post-CRT resections
#
# Every public post-CRT rectal resection with a response grade is pooled; a stratum
# enters the test with at least three patients per arm.

# %%
eff = res("pooled_effects")
meta = res("pooled_meta")
display(eff.pivot_table(index="cohort", columns="readout", values="g").round(2))
meta[["readout", "k", "n_total", "g", "ci_lo", "ci_hi", "p", "I2"]].round(3)

# %% [markdown]
# ## 5. The same cross-sectional contrast in the study cohort
#
# The identical cross-sectional test on the resection specimens of the study
# cohort, using the pseudo-bulk profiles of R3-9 step G, for which the true
# composition is known.

# %%
own = res("own_cohort_crosssection")
own[own.contrast == "NR_vs_responder"][
    ["readout", "n_nonresponder", "n_responder", "g", "auc", "p"]].round(3)

# %% [markdown]
# ## 6. Figure
#
# Writes `R3-10_posttreatment_prognosis.png`.

# %%
fig, axes = plt.subplots(2, 2, figsize=(11.0, 8.0))

# (a) the funnel of the public record
ax = axes[0, 0]
stages = ["series\nscreened", "with post-\ntreatment", "with\nsurvival",
          "both, same\nsample", "usable after\nreview"]
vals = [len(inv), int((inv.n_post > 0).sum()),
        int((inv.n_with_survival > 0).sum()),
        int((inv.n_post_with_survival > 0).sum()), 2]
bars = ax.bar(range(len(vals)), vals, color=["#c9ccd1"] * 4 + ["#c0392b"])
for i, v in enumerate(vals):
    ax.text(i, v + max(vals) * 0.02, str(v), ha="center", fontsize=8)
ax.set_xticks(range(len(stages)))
ax.set_xticklabels(stages, fontsize=7.5)
ax.set_ylabel("GEO series")
ax.set_title("a  The public record, filtered", loc="left", fontweight="bold")

# (b) events available versus events needed
ax = axes[0, 1]
lab, ev = [], []
for _, r in post.iterrows():
    lab.append(f"{r.gse}\n{r.endpoint}")
    ev.append(r.events)
ax.bar(range(len(ev)), ev, color="#c0392b", width=0.55)
for i, v in enumerate(ev):
    ax.text(i, v + 0.5, str(v), ha="center", fontsize=8, color="#c0392b")
ax.set_xticks(range(len(lab)))
ax.set_xticklabels(lab, fontsize=7.5)
ax.set_ylabel("outcome events")
ax.axhline(25, ls="--", lw=1, color="#2c3e50")
ax.text(len(ev) - 0.4, 25.6, "~25 events needed for HR 1.8/SD",
        ha="right", fontsize=7.5, color="#2c3e50")
ax.set_ylim(0, 30)
ax.set_title("b  Events in post-CRT resections", loc="left",
             fontweight="bold")

# (c) forest of the pooled post-treatment response effects
ax = axes[1, 0]
m = meta.sort_values("g")
y = np.arange(len(m))
ax.errorbar(m.g, y, xerr=[m.g - m.ci_lo, m.ci_hi - m.g], fmt="o",
            color="#2c3e50", ms=4, lw=1.1, capsize=2)
ax.axvline(0, color="#7f8c8d", lw=0.8)
ax.set_yticks(y)
ax.set_yticklabels(m.readout, fontsize=7.5)
ax.set_xlabel("Hedges' g  (non-responder − responder)")
ax.set_title("c  Public post-CRT resections, pooled (n = 55)", loc="left",
             fontweight="bold")

# (d) our own cohort, same cross-section: content vs state
ax = axes[1, 1]
o = own[own.contrast == "NR_vs_responder"].set_index("readout")
order = ["true_caf_fraction", "caf_fraction", "panCAF_score", "POSTN_CAF",
         "NR_over_pCR_CAF", "state_ratio_POSTN", "NR_CAF_of_CAF",
         "state_ratio_NR", "true_NR_CAF_of_CAF"]
order = [c for c in order if c in o.index]
vals = o.loc[order, "auc"].to_numpy()
cols = ["#c0392b" if v < 0.5 else "#2471a3" for v in vals]
ax.barh(np.arange(len(order)), vals - 0.5, left=0.5, color=cols, height=0.62)
ax.axvline(0.5, color="#2c3e50", lw=0.9)
ax.set_yticks(np.arange(len(order)))
ax.set_yticklabels(order, fontsize=7.5)
ax.set_xlim(0, 1)
ax.set_xlabel("AUC, non-responder vs responder")
# labels sit in the empty half of the panel: state bars extend right, so the
# left of those rows is free, and vice versa for the content bars
ax.text(0.04, len(order) - 1.6, "CAF state\n(with the claim)", fontsize=7.5,
        color="#2471a3", va="center")
ax.text(0.96, 1.4, "CAF content\n(against the claim)", fontsize=7.5,
        color="#c0392b", ha="right", va="center")
ax.set_title("d  Our resections, same cross-section", loc="left",
             fontweight="bold")

fig.tight_layout()
out = os.path.join(FIGURES_DIR, "R3-10_posttreatment_prognosis.png")
fig.savefig(out, dpi=300, bbox_inches="tight")
print("wrote", out)
