import argparse
import html
import io
import json
import math
import os
import pickle
import re
import warnings
import xml.etree.ElementTree as ET
from collections import Counter
from collections import defaultdict
from itertools import combinations
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import optimize, sparse, stats
from scipy.sparse.linalg import splu
from scipy.special import expit
from scipy.stats import norm
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score
from sklearn.metrics.pairwise import cosine_similarity

DATA = Path("/home/USER/projects/Thesis/repo_final_work_2026-12-23/DATA")
WORK = Path("/home/USER/projects/Thesis/repo_final_work_2026-12-23/WORK")
K = ["bill_id", "section_key"]
KEYO = ["bill_id", "section_key", "org"]
DEAD = ["hjres58-106", "hjres124-113", "hr853-106", "hr4271-106"]
VERIFIED_FINALS = {("hr3090-107", 424), ("hr133-116", 717), ("hr2471-117", 606)}
CONGRESSES = list(range(104, 119))
YEA_CODES, NAY_CODES = {1, 2, 3}, {4, 5, 6}
RW_ALPHA = 0.05
RW_BANDS = (0.10, RW_ALPHA, 0.01)
RW_DRIFT_MIN_CONGRESSES = 2
VOTE_EPS = 1e-12
VOTEVIEW = DATA / "voteview"
CLOTURE_WORDS = ["cloture", "motion to proceed"]
EXCLUDE_WORDS = ["recommit", "table", "amendment", "previous question", "instruct", "adjourn"]
PASS_WORDS = ["on passage", "passage of the bill", "on the joint resolution", "suspend the rules and pass", "concur in senate amendment", "concur in the senate amendment"]
PASSAGE_WORDS = ["on passage", "passage of the bill", "on the joint resolution", "joint resolution defeated",
                 "conference report", "overriding the veto", "over the veto", "suspend the rules and pass",
                 "concur in senate amendment", "concur in the senate amendment", "concurring in the senate"]
VOTE_PROC = re.compile(r"recommit|instruct|table|reconsider|adjourn|attendance|ruling of the chair|decision of the chair|point of order|"
                       r"committee rise|clos(e|ing) (portions|conference)|close conference|go to conference|discharge|consideration|consider the bill|"
                       r"motion to strike|motion to amend|previous question|article|motion for|motion to commit", re.I)
VOTE_CONCUR = re.compile(r"concur(?!rent)|agree(ing)?( to| with)? (the )?senate (amendment|adt|amdt)|senate (adt|amdt) to house|agree to senate", re.I)
VOTE_INITIAL = re.compile(r"^on passage|passage of the bill|suspend the rules and pass|^on the joint resolution$|joint resolution defeated", re.I)
VOTE_SM_PROC = re.compile(r"waive|table|to commit|suspend rule|instruct|insist|motion to disagree|point of order|proceed|cloture", re.I)
VOTE_SM_CONCUR = re.compile(r"concur|(agreed|agree) (to|in) (the )?house amendment|agreed to house amendment|receded", re.I)
VOTE_TITLE = re.compile(r"^(a bill|an act|a joint resolution|an original|making |a concurrent resolution)", re.I)
RULE_FREE = {"expanded", "unchanged", "reduced"}
VERSION_ORDER = ["enr", "eas", "eah", "es", "eh", "pcs", "cps", "rs", "rh", "is", "ih"]
USC_RE = re.compile(r"(\d{1,2})\s*U\.?\s*S\.?\s*C\.?\s*(?:App\.?\s*)?(?:§+\s*)?(\d+[A-Za-z0-9\-]*)", re.I)
OFTITLE_RE = re.compile(r"section\s+(\d+[A-Za-z0-9\-]*)\s+of\s+title\s+(\d{1,2})", re.I)
CAT_READER = {"bipartisan-passed": "bipartisan-passed", "contested-passed": "party-line-passed", "contested-failed": "failed"}
CAT_ORDER = ["bipartisan-passed", "contested-passed", "contested-failed"]
MINUS = "−"
ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen",
        "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
ORD = {"one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth", "nine": "ninth", "twelve": "twelfth"}
UNITS = {"chapter_1": (136, 216), "chapter_2": (217, 383), "chapter_3": (384, 913), "chapter_4": (914, 1093), "chapter_5": (1094, 1603),
         "chapter_6": (1604, 1763), "chapter_7": (1764, 2075), "chapter_8": (2076, 2498), "chapter_9": (2499, 2852), "appendix_A": (3077, 3172),
         "appendix_B": (3173, 3183), "appendix_C": (3184, 3236), "appendix_D": (3237, 3360), "appendix_E": (3361, 3835), "appendix_F": (3836, 4151),
         "appendix_G": (4152, 4293), "appendix_H": (4294, 4377), "appendix_I": (4378, 4621), "appendix_J": (4622, 4981)}
VALUES = []
RUNNING = []
DONE = {}
um = lambda s: s.replace("-", MINUS)
n0 = lambda v: f"{int(round(float(v))):,}"
f1 = lambda v: f"{v:.1f}"
f2 = lambda v: f"{v:.2f}"
pc1 = lambda v: f"{v:.1f}%"
pv3 = lambda p: "<.001" if p < 0.001 else f"{p:.3f}"


def number_words(n):
    n = int(n)
    if n < 0:
        return "minus " + number_words(-n)
    if n < 20:
        return ONES[n]
    if n < 100:
        t, o = divmod(n, 10)
        return TENS[t] + ("-" + ONES[o] if o else "")
    if n < 1000:
        h, r = divmod(n, 100)
        return ONES[h] + " hundred" + (" " + number_words(r) if r else "")
    th, r = divmod(n, 1000)
    return number_words(th) + " thousand" + (" " + number_words(r) if r else "")


def ordinal_words(n):
    w = number_words(n)
    sep = "-" if "-" in w else " "
    head, _, last = w.rpartition(sep)
    if last in ORD:
        last = ORD[last]
    elif last.endswith("y"):
        last = last[:-1] + "ieth"
    else:
        last = last + "th"
    return (head + sep if head else "") + last


def nl(v, d, sign=False):
    s = f"{abs(v):.{d}f}"
    zero = float(s) == 0
    if s.startswith("0."):
        s = s[1:]
    return (MINUS if v < 0 and not zero else ("+" if sign else "")) + s


def band(pt):
    if pd.isna(pt):
        return None
    return "supporter" if pt > 0.55 else ("opponent" if pt < 0.45 else "neutral")


def boot_draws(seed, n, B, weights=False):
    idx = np.random.default_rng(seed).integers(0, n, size=(B, n))
    return np.stack([np.bincount(r, minlength=n) for r in idx]).astype(float) if weights else idx


def unit_of(para):
    for u, (lo, hi) in UNITS.items():
        if lo <= para <= hi:
            return u
    raise ValueError(f"paragraph {para} is outside every chapter and appendix")


def out(label, value):
    m = re.match(r"\[(\d+)", label)
    para = int(m.group(1)) if m else VALUES[-1][0]
    VALUES.append((para, unit_of(para), label, str(value), RUNNING[-1] if RUNNING else ""))
    return str(value)


ARROW = chr(0x2192)
ENDASH = chr(0x2013)
HR3684 = "hr3684-117"
CH3_MEAS = ["mention", "spending", "product"]
CH3_FIVE = ["mean_voter", "compromise", "prince", "weighted_median", "scs"]
CH3_RULES = ["always_supporter", "compromise", "weighted_median", "mean_voter", "prince", "scs"]
CH3_NOTE = ["80603", "70921", "60504", "40105"]
CH3_SIGNERS = ["COINBASE, INC.", "BLOCK, INC.", "BLOCKCHAIN ASSOCIATION", "COIN CENTER", "RIBBIT CAPITAL"]
CH3_CRYPTO = ["STELLAR DEVELOPMENT FOUNDATION", "BLOCK, INC.", "BLOCKCHAIN ASSOCIATION", "CHAMBER OF DIGITAL COMMERCE", "ALGORAND INC.", "COINBASE, INC."]
CH3_CONTRACTORS = ["ASSOCIATED GENERAL CONTRACTORS OF AMERICA", "ASSOCIATED BUILDERS AND CONTRACTORS INC"]
CH3_70921_NAMED = ["GROSSMANHEINZ ON BEHALF OF INTERNATIONAL UNION OF OPERATING ENGINEERS", "AFL-CIO", "UNITED AUTOMOBILE, AEROSPACE & AGRICULTURAL IMPLEMENT WORKERS",
                   "BUSINESS ROUNDTABLE", "AMERICAN CHEMISTRY COUNCIL", "ASSOCIATED GENERAL CONTRACTORS OF AMERICA", "ASSOCIATED BUILDERS AND CONTRACTORS INC"]
CH3_70921_EXTRA = CH3_CONTRACTORS + ["AFL-CIO"]
CH3_ATR = "AMERICANS FOR TAX REFORM"
CH3_NAME_FIX = {"Afl-Cio": "AFL-CIO", "At&T": "AT&T", "Ctia": "CTIA", "Llc": "LLC", "Dba": "d.b.a.", "D.B.A": "d.b.a.", "Dca": "DCA", "Of": "of", "And": "and",
                "For": "for", "The": "the", "On": "on", "Behalf": "behalf", "Pjm": "PJM", "Bnsf": "BNSF", "Emc": "EMC", "Usa": "USA"}
CH7_SCEN_TOL = 1e-9
CH7_SCEN_SUBST = 0.01


def d2(v):
    s = f"{abs(v):.2f}"
    s = s[1:] if s.startswith("0.") else s
    return (MINUS if v < 0 and float(s) != 0 else "") + s


def d3(v):
    s = f"{abs(v):.3f}"
    s = s[1:] if s.startswith("0.") else s
    return (MINUS if v < 0 and float(s) != 0 else "") + s


def z2(v):
    return um(f"{v:.2f}")


def z3(v):
    return um(f"{v:.3f}")


def ordn(v):
    k = int(round(v))
    return f"{k}" + ("th" if 10 <= k % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(k % 10, "th"))


def nice(n):
    t = n.title().replace("(The)", "").replace("Inc.", "Inc")
    return " ".join(CH3_NAME_FIX.get(w, w) for w in t.split()).strip()


def ch3_load():
    D = {}
    D["A"] = pd.read_csv(WORK / "ch3_section_actors.csv", dtype={"section": str}, float_precision="round_trip")
    D["F"] = pd.read_csv(WORK / "ch3_section_forecasts.csv", dtype={"section": str}, float_precision="round_trip")
    D["PR"] = {m: pd.read_csv(WORK / f"predictions_actor_{m}_newstop_final.csv", float_precision="round_trip").query("bill_id == @HR3684").set_index("section_key")
               for m in CH3_MEAS}
    D["P"] = {s: pd.read_csv(WORK / f"ch3_conflict_pairs_{s}.csv") for s in ("80603", "70921", "70922", "60102", "60504", "40105")}
    D["CA"] = {s: pd.read_csv(WORK / f"ch3_conflict_actors_{s}.csv") for s in ("80603", "70921", "70922", "60102", "60504", "40105")}
    with open(WORK / "frames_actor_C2_final.pkl", "rb") as fh:
        D["FR"] = pickle.load(fh)
    return D


def ch3_act(D, sec, name):
    a = D["A"][(D["A"].section == sec) & (D["A"].client_name == name)]
    assert len(a) == 1, (sec, name)
    return a.iloc[0]


def ch3_f(D, sec, col, m="product"):
    return D["F"][(D["F"].section == sec) & (D["F"].measure == m)][col].iloc[0]


def ch3_val(D, sec, col, m="product"):
    return float(D["PR"][m].loc[f"SEC_{sec}", col])


def ch3_top(D, sec, k=1):
    return D["A"][D["A"].section == sec].sort_values("share_product", ascending=False).iloc[k - 1]


def ch3_target(D, sec):
    A = D["CA"][sec]
    t = A.would_challenge_most.value_counts()
    r = A[A.actor == t.index[0]].iloc[0]
    return dict(name=t.index[0], n=int(t.iloc[0]), others=len(A) - 1, x=float(r.x), share=float(r.share))


def ch3_two_panel(D, sec):
    P = D["P"][sec]
    c = P[P.side_i != P.side_j].copy()
    si = c.side_i == "supporter"
    c["sup"] = np.where(si, c.actor_i, c.actor_j)
    c["opp"] = np.where(si, c.actor_j, c.actor_i)
    c["es"] = np.where(si, c.eu_i_challenges_j, c.eu_j_challenges_i)
    c["eo"] = np.where(si, c.eu_j_challenges_i, c.eu_i_challenges_j)
    c["wt"] = c.share_i * c.share_j
    sa = c.es > c.eo
    return dict(pairs=len(c), conflict=int((c.relation == "conflict").sum()), supporter_ahead=int(sa.sum()), opponent_ahead=int((~sa).sum()),
                supporter_ahead_pair_share=100 * c.wt[sa].sum() / c.wt.sum(), opponent_ahead_pair_share=100 * c.wt[~sa].sum() / c.wt.sum(),
                supporters=c.sup.nunique(), opponents=c.opp.nunique())


def ch3_accuracy():
    key = pd.read_csv(WORK / "outcome_rows.csv")
    key = key[key.bill_id == HR3684][["section_key", "status"]]
    T = {}
    for m in CH3_MEAS:
        d = pd.read_csv(WORK / f"predictions_actor_{m}_newstop_final.csv", float_precision="round_trip")
        h = d[d.bill_id == HR3684].copy().sort_values("section_key").reset_index(drop=True)
        h["contested"] = h.contested.astype(str).str.lower().eq("true")
        h = h.merge(key, on="section_key", how="left", validate="1:1")
        h["rule_free"] = h.status.isin(RULE_FREE)
        h["always_supporter"] = 1.0
        for col in CH3_RULES:
            h[f"hit_{col}"] = (h[col].map(band) == h.target).astype(int)
        T[m] = h
    return T


def ch3_heavier_side(D):
    sv = pd.read_csv(WORK / "salience_measures.csv")
    v = sv[sv.bill_id == HR3684].set_index("client_name").s_P
    rows = []
    for (b, sk), (f, con) in D["FR"]["frames"].items():
        if b != HR3684 or not con:
            continue
        w = (f.c * f.client_name.map(v)).fillna(0.0)
        tot = w.sum()
        rows.append(dict(section_key=sk, opp_share=100 * w[f.x < .5].sum() / tot if tot > 0 else np.nan, outcome=D["FR"]["kmap"][b][sk]))
    d = pd.DataFrame(rows)
    h = d.dropna(subset=["opp_share"])
    oh, sh = h[h.opp_share > 50], h[h.opp_share < 50]
    return dict(n=len(d), opp=len(oh), opp_sup=int((oh.outcome == "supporter").sum()), sup=len(sh), sup_sup=int((sh.outcome == "supporter").sum()),
                win=int((oh.outcome == "opponent").sum() + (sh.outcome == "supporter").sum()))


# USED IN CHAPTER 3 SECTION Chapter 3: Case Study of H.R. 3684, the Infrastructure Investment and Jobs Act
def ch3_intro():
    out("[385] bills in the sample", number_words(len(set(pd.read_csv(WORK / "bill_list.csv").bill_id) - set(DEAD))))


# USED IN CHAPTER 3 SECTION H.R. 3684 in Numbers
def ch3_in_numbers(D):
    s = pd.read_parquet(WORK / "sections.parquet", columns=["bill_id", "version", "sec_label"])
    s = s[s.bill_id == HR3684]
    n_ih = int((s.version == "ih").sum())
    n_enr = int((s.version == "enr").sum())
    enr = (DATA / "billtext" / HR3684 / "enr.xml").read_text(encoding="utf-8", errors="replace")
    n_div = len(re.findall(r"<division[ >]", enr))
    n_title = len(re.findall(r"<title[ >]", enr))
    hf = [(k[1], f, c) for k, (f, c) in D["FR"]["frames"].items() if k[0] == HR3684]
    key = pd.read_csv(WORK / "outcome_rows.csv")
    st = key[key.bill_id == HR3684].set_index("section_key").status
    n_new = sum(st.get(sk) == "added" for sk, _, _ in hf)
    allx = pd.concat([f for _, f, _ in hf], ignore_index=True)
    n_con = sum(bool(c) for _, _, c in hf)
    out("[438] Table 3.2 Sections as introduced", n0(n_ih))
    out("[440] Table 3.2 Sections after the Senate amendment and as enacted", n0(n_enr))
    out("[442] Table 3.2 divisions and titles in the enacted law", f"{n_div} and {n_title}")
    out("[444] Table 3.2 Sections with at least one usable position", n0(len(hf)))
    out("[446] Table 3.2 Sections new after the earliest version", n0(n_new))
    out("[448] Table 3.2 actors with at least one usable position", n0(allx.client_name.nunique()))
    out("[450] Table 3.2 usable positions supporting the Section", n0((allx.x >= .5).sum()))
    out("[452] Table 3.2 usable positions opposing the Section", n0((allx.x < .5).sum()))
    out("[454] Table 3.2 Sections with a supporter and an opponent", n0(n_con))
    out("[456] Sections at introduction", n0(n_ih))
    out("[456] Sections at enactment", n0(n_enr))
    out("[456] usable Sections", n0(len(hf)))
    out("[456] Sections new after the earliest version", n0(n_new))
    out("[456] actors with usable positions", n0(allx.client_name.nunique()))
    out("[456] positions in support", n0((allx.x >= .5).sum()))
    out("[456] positions in opposition", n0((allx.x < .5).sum()))
    out("[456] usable Sections", n0(len(hf)))
    out("[456] contested Sections", n0(n_con))
    return dict(n_sec=len(hf), n_con=n_con, n_actors=allx.client_name.nunique())


def ch3_table(D, sec, i0, no):
    a = D["A"][D["A"].section == sec].sort_values("share_product", ascending=False)
    t, rest = a.head(10), a.iloc[10:]
    i = i0
    for r in t.itertuples():
        out(f"[{i}] Table 3.{no} actor", nice(r.client_name))
        out(f"[{i + 1}] Table 3.{no} {nice(r.client_name)} / position", d2(r.x))
        out(f"[{i + 2}] Table 3.{no} {nice(r.client_name)} / spending ($M)", f"{r.spend / 1e6:,.3f}")
        out(f"[{i + 3}] Table 3.{no} {nice(r.client_name)} / capability", d2(r.c))
        out(f"[{i + 4}] Table 3.{no} {nice(r.client_name)} / salience", d3(r.s_P))
        out(f"[{i + 5}] Table 3.{no} {nice(r.client_name)} / share (%)", f1(r.share_product))
        i += 6
    out(f"[{i}] Table 3.{no} remaining actors", f"{len(rest)} other actors")
    out(f"[{i + 1}] Table 3.{no} remaining actors / positions", f"{d2(rest.x.min())} to {d2(rest.x.max())}")
    out(f"[{i + 2}] Table 3.{no} remaining actors / spending ($M)", f"{rest.spend.sum() / 1e6:,.3f}")
    out(f"[{i + 3}] Table 3.{no} remaining actors / share (%)", f1(rest.share_product.sum()))


# USED IN CHAPTER 3 SECTION Section 80603: Digital-Asset Reporting
def ch3_80603(D):
    S = "80603"
    a = D["A"][D["A"].section == S]
    ch3_table(D, S, 479, 3)
    cr = a[a.client_name.isin(CH3_CRYPTO)]
    out("[544] actors with usable positions on Section 80603", number_words(len(a)))
    out("[544] lowest cryptocurrency position", d2(cr.x.min()))
    out("[544] highest cryptocurrency position", d2(cr.x.max()))
    out("[544] supporters", number_words(int((a.x >= .5).sum())))
    out("[544] opponents' share of combined-salience effective capability (percent)", f1(ch3_f(D, S, "opponent_share_weight")))
    sg = a[a.client_name.isin(CH3_SIGNERS)]
    out("[545] signers with position estimates", number_words(len(sg)))
    for nm in [n for n in CH3_SIGNERS if n in set(sg.client_name)]:
        out(f"[545] {nice(nm)} position", d2(ch3_act(D, S, nm).x))
        out(f"[545] {nice(nm)} share (percent)", f1(ch3_act(D, S, nm).share_product))
    out("[545] signers with position estimates", number_words(len(sg)))
    out("[545] signers with position estimates together, share (percent)", f1(sg.share_product.sum()))
    t3 = a[~a.client_name.isin(CH3_SIGNERS)].sort_values("share_product", ascending=False).head(3)
    out("[545] three non-signers with the largest shares together, share (percent)", f"{t3.share_product.sum():.0f}")
    out("[545] the latter three actors, combined attributed expenditure", f"${t3.spend.sum():,.0f}")
    out("[545] the latter three actors, number", number_words(len(t3)))
    out("[545] Coinbase attributed expenditure", f"${ch3_act(D, S, 'COINBASE, INC.').spend / 1e6:.1f} million")
    out("[545] of the latter three, actors with a mention share of one", number_words(int((t3.s_M == 1.0).sum())))
    ch = ch3_act(D, S, "U.S. CHAMBER OF COMMERCE")
    out("[545] U.S. Chamber of Commerce attributed expenditure", f"${ch.spend / 1e6:.2f} million")
    out("[545] U.S. Chamber of Commerce share (percent)", f1(ch.share_product))
    out("[548] three non-signers with the largest shares, number of actors", number_words(len(t3)))
    out("[548] three non-signers with the largest shares together, share (percent)", f"{t3.share_product.sum():.0f}")
    tg = ch3_target(D, S)
    out("[548] actors whose best challenge targets the most frequent target", number_words(tg["n"]))
    out("[548] most frequent target", nice(tg["name"]))
    out("[548] most frequent target, position", d2(tg["x"]))
    n_opp = sum(band(ch3_val(D, S, c, m)) == "opponent" for c in CH3_FIVE for m in CH3_MEAS)
    out("[548] opponent calls among five models and three salience measures", f"{n_opp} of {len(CH3_FIVE) * len(CH3_MEAS)}")
    out("[548] salience measures", number_words(len(CH3_MEAS)))


# USED IN CHAPTER 3 SECTION Section 70921: Domestic Sourcing
def ch3_70921(D):
    S = "70921"
    a = D["A"][D["A"].section == S]
    ch3_table(D, S, 559, 4)
    opp, sup = a[a.x < .5], a[a.x >= .5]
    out("[624] opponents", number_words(len(opp)).capitalize())
    out("[624] actors", number_words(len(a)))
    out("[624] opponents' share of effective capability (percent)", f"{ch3_f(D, S, 'opponent_share_weight'):.0f}")
    out("[624] Condorcet winner and BDM model, combined salience", f"{z2(ch3_f(D, S, 'initial'))} / {z2(ch3_f(D, S, 'dynamic'))}")
    for nm in CH3_70921_NAMED:
        out(f"[624] position of {nice(nm)}", d2(ch3_act(D, S, nm).x))
    out("[624] two contractors' associations together, share (percent)", f1(sum(ch3_act(D, S, n).share_product for n in CH3_CONTRACTORS)))
    top = a.sort_values("share_product", ascending=False).head(10).client_name.tolist()
    named = a[a.client_name.isin(top + CH3_70921_EXTRA)]
    out("[625] actors listed in Table 3.4", number_words(len(top)))
    out("[625] contractors' associations", number_words(len(CH3_CONTRACTORS)))
    out("[625] remaining actors on the bottom row", number_words(len(a) - len(named)))
    tp = ch3_two_panel(D, S)
    near = opp[(opp.x >= .35) & (opp.x <= .45)]
    out("[627] opponents with positions between .35 and .45", number_words(len(near)).capitalize())
    out("[627] opponents", number_words(len(opp)))
    out("[627] lowest of those positions", d2(near.x.min()))
    out("[627] highest of those positions", d2(near.x.max()))
    out("[627] initial forecast", d2(ch3_f(D, S, "initial")))
    out("[627] lowest supporter position", d2(sup.x.min()))
    out("[627] highest supporter position", d2(sup.x.max()))
    out("[627] position of the supporter with the largest share", d2(sup.sort_values("share_product", ascending=False).x.iloc[0]))
    out("[627] supporter-opponent pairs in predicted conflict", f"{tp['conflict']} of {tp['pairs']}")
    out("[627] pairs in which supporters expect the greater gain", tp["supporter_ahead"])
    out("[627] BDM forecast", d2(ch3_f(D, S, "dynamic")))
    tg = ch3_target(D, S)
    out("[627] actors whose best challenge targets the most frequent target", number_words(tg["n"]).capitalize())
    out("[627] other actors", number_words(tg["others"]))
    out("[627] most frequent target", nice(tg["name"]))
    out("[627] most frequent target, position", d2(tg["x"]))
    out("[627] most frequent target, share (percent)", f1(tg["share"]))
    out("[628] Condorcet winner, combined salience", d2(ch3_val(D, S, "weighted_median")))
    out("[628] BDM model, combined salience", d2(ch3_val(D, S, "scs")))
    out("[628] unweighted mean, combined salience", d2(ch3_val(D, S, "mean_voter")))
    out("[628] Achen weighted mean, combined salience", d2(ch3_val(D, S, "compromise")))
    out("[628] PRINCE, combined salience", d2(ch3_val(D, S, "prince")))
    out("[628] initial forecast calls under the three measures", "/".join(ch3_f(D, S, "initial_call", m) for m in CH3_MEAS))
    out("[628] BDM forecast under mention share", f"{d2(ch3_f(D, S, 'dynamic', 'mention'))} {ch3_f(D, S, 'dynamic_call', 'mention')}")
    out("[628] BDM forecast under spending share", f"{d2(ch3_f(D, S, 'dynamic', 'spending'))} {ch3_f(D, S, 'dynamic_call', 'spending')}")
    out("[628] Section 70922 opponents' share (percent)", f"{ch3_f(D, '70922', 'opponent_share_weight'):.0f}")
    out("[628] Section 70922 BDM forecast", f"{d2(ch3_f(D, '70922', 'dynamic'))} {ch3_f(D, '70922', 'dynamic_call')}")
    out("[629] contested Sections, all bills", n0(need("c_ctx")["full"]["n_con"]))
    out("[629] Section 70921 supporter-opponent pairs in predicted conflict", f"{tp['conflict']} of {tp['pairs']}")


# USED IN CHAPTER 3 SECTION Section 60504: Broadband Consumer Labels
def ch3_60504(D):
    S = "60504"
    a = D["A"][D["A"].section == S]
    g = D["A"][D["A"].section == "60102"]
    ch3_table(D, S, 639, 5)
    opp, sup = a[a.x < .5], a[a.x >= .5]
    out("[704] actors with usable positions", number_words(len(a)))
    out("[704] opponents", number_words(len(opp)))
    out("[704] opponents' share of effective capability (percent)", f1(ch3_f(D, S, "opponent_share_weight")))
    out("[704] lowest opponent position", d2(opp.x.min()))
    out("[704] highest opponent position", d2(opp.x.max()))
    t = ch3_top(D, S)
    out("[704] largest-share actor", nice(t.client_name))
    out("[704] largest-share actor, share (percent)", f1(t.share_product))
    out("[704] largest-share actor, attributed spending", f"${t.spend:,.0f}")
    out("[704] largest-share actor, mention share", f"{t.s_M:g}")
    att = ch3_act(D, S, "AT&T")
    out("[704] AT&T share (percent)", f1(att.share_product))
    out("[704] AT&T attributed spending", f"${att.spend / 1e6:.1f} million")
    both = g.merge(a, on="client_name", suffixes=("_g", "_l"))
    flip = both[(both.x_g >= .5) & (both.x_l < .5)]
    out("[704] actors supporting Section 60102 and opposing Section 60504", number_words(len(flip)).capitalize())
    out("[704] those actors, number", number_words(len(flip)))
    out("[704] those actors' lowest position on Section 60102", d2(flip.x_g.min()))
    out("[704] those actors' highest position on Section 60102", d2(flip.x_g.max()))
    out("[704] actors with usable positions on Section 60102", number_words(len(g)))
    out("[704] Section 60102 opponents", int((g.x < .5).sum()))
    tp = ch3_two_panel(D, S)
    out("[705] supporter-opponent pairs", tp["pairs"])
    out("[705] supporters", number_words(tp["supporters"]))
    out("[705] opponents", number_words(tp["opponents"]))
    out("[707] opponents", number_words(len(opp)))
    out("[707] lowest opponent position", d2(opp.x.min()))
    out("[707] highest opponent position", d2(opp.x.max()))
    out("[707] Cablevision position", d2(ch3_act(D, S, "CABLEVISION SYSTEMS CORPORATION").x))
    out("[707] initial forecast", d2(ch3_f(D, S, "initial")))
    out("[707] supporters", number_words(len(sup)))
    out("[707] lowest supporter position", d2(sup.x.min()))
    out("[707] highest supporter position", d2(sup.x.max()))
    out("[707] pairs in predicted conflict", f"{tp['conflict']} of {tp['pairs']}")
    out("[707] pairs in which the supporter expects the greater gain", number_words(tp["supporter_ahead"]))
    out("[707] forecast moved from", d2(ch3_f(D, S, "initial")))
    out("[707] forecast moved to", d2(ch3_f(D, S, "dynamic")))
    tg = ch3_target(D, S)
    out("[707] actors whose best challenge targets the most frequent target", number_words(tg["n"]).capitalize())
    out("[707] other actors", number_words(tg["others"]))
    out("[707] most frequent target", nice(tg["name"]))
    out("[707] most frequent target, position", d2(tg["x"]))
    out("[707] most frequent target, share (percent)", f1(tg["share"]))
    n_sup = {c: any(band(ch3_val(D, S, c, m)) == "supporter" for m in CH3_MEAS) for c in CH3_FIVE}
    out("[708] models predicting a supporter outcome under any measure", number_words(sum(n_sup.values())).capitalize())
    out("[708] models", number_words(len(CH3_FIVE)))
    out("[708] salience measures", number_words(len(CH3_MEAS)))
    out("[708] unweighted mean, combined salience", d2(ch3_val(D, S, "mean_voter")))
    out("[708] BDM model, combined salience", d2(ch3_val(D, S, "scs")))
    out("[708] other models predicting an opponent outcome, combined salience", number_words(sum(band(ch3_val(D, S, c)) == "opponent" for c in CH3_FIVE)))


# USED IN CHAPTER 3 SECTION Section 40105: Transmission Siting
def ch3_40105(D):
    S = "40105"
    a = D["A"][D["A"].section == S]
    ch3_table(D, S, 719, 6)
    sup = a[a.x >= .5]
    t1, t2 = ch3_top(D, S, 1), ch3_top(D, S, 2)
    out("[784] supporters", number_words(len(sup)))
    out("[784] actors", number_words(len(a)))
    out("[784] largest-share actor", nice(t1.client_name))
    out("[784] largest-share actor, position", d2(t1.x))
    out("[784] largest-share actor, mention share", f"{t1.s_M:g}")
    out("[784] largest-share actor, share (percent)", f1(t1.share_product))
    out("[784] second-largest actor", nice(t2.client_name))
    out("[784] second-largest actor, position", d2(t2.x))
    out("[784] second-largest actor, share (percent)", f1(t2.share_product))
    out("[784] opponents", number_words(int((a.x < .5).sum())))
    opp2 = a[a.x < .5].sort_values("share_product", ascending=False).client_name.tolist()
    for nm in opp2:
        out(f"[784] position of {nice(nm)}", d2(ch3_act(D, S, nm).x))
    out("[784] opponents together, share (percent)", f1(ch3_f(D, S, "opponent_share_weight")))
    ranks = a.sort_values("share_product", ascending=False).client_name.tolist()
    out("[784] ranks of the opponents by share", ", ".join(str(1 + ranks.index(n)) for n in opp2))
    out("[784] actors", number_words(len(a)))
    out("[785] actors listed in Table 3.6", number_words(len(ranks[:10])))
    out("[785] remaining actors on the bottom row", number_words(len(a) - len(set(ranks[:10]) | set(opp2))))
    tp = ch3_two_panel(D, S)
    out("[785] supporter-opponent pairs", tp["pairs"])
    out("[785] supporters", number_words(tp["supporters"]))
    out("[785] opponents", number_words(tp["opponents"]))
    out("[787] actors not holding supporting positions", number_words(int((a.x < .5).sum())))
    out("[787] pairs in predicted conflict", f"{tp['conflict']} of {tp['pairs']}")
    out("[787] pairs in which opponents expect the greater gain", tp["opponent_ahead"])
    out("[787] supporter-ahead share of total pair weight (percent)", f1(tp["supporter_ahead_pair_share"]))
    out("[787] initial forecast", d2(ch3_f(D, S, "initial")))
    out("[787] BDM forecast", d2(ch3_f(D, S, "dynamic")))
    tg = ch3_target(D, S)
    out("[787] actors whose best challenge targets the most frequent target", number_words(tg["n"]).capitalize())
    out("[787] other actors", number_words(tg["others"]))
    out("[787] most frequent target", nice(tg["name"]))
    out("[787] most frequent target, position", d2(tg["x"]))
    out("[787] most frequent target, share (percent)", f1(tg["share"]))
    v = [ch3_val(D, S, c) for c in CH3_FIVE]
    out("[788] models predicting a supporter outcome, combined salience", number_words(sum(band(x) == "supporter" for x in v)))
    out("[788] lowest model value", d2(min(v)))
    out("[788] highest model value", d2(max(v)))
    out("[788] BDM calls under mention and spending share", "/".join(ch3_f(D, S, "dynamic_call", m) for m in CH3_MEAS[:2]))
    out("[788] models correctly classifying, combined salience", number_words(sum(band(x) == D["PR"]["product"].loc[f"SEC_{S}", "target"] for x in v)))
    out("[789] supporters", number_words(len(sup)))
    out("[789] actors", number_words(len(a)))
    out("[789] opponents", number_words(int((a.x < .5).sum())))
    out("[790] Sections whose largest-share actor has a mention share of one", number_words(sum(ch3_top(D, s).s_M == 1.0 for s in CH3_NOTE)))
    out("[790] Sections of note", number_words(len(CH3_NOTE)))
    t8 = ch3_two_panel(D, "80603")
    out("[790] Section 80603 pairs in predicted conflict", f"{t8['conflict']} of the {t8['pairs']}")
    out("[790] other Sections with every pair in conflict", number_words(sum(ch3_two_panel(D, s)["conflict"] == ch3_two_panel(D, s)["pairs"] for s in CH3_NOTE[1:])))
    out("[790] Sections of note on which all five models were correct", ", ".join(s for s in CH3_NOTE if sum(band(ch3_val(D, s, c)) == D["PR"]["product"].loc[f"SEC_{s}", "target"] for c in CH3_FIVE) == len(CH3_FIVE)))


# USED IN CHAPTER 3 SECTION Section 40105: Transmission Siting
def ch3_whole_bill(D, T):
    hs = ch3_heavier_side(D)
    pc = T["product"][T["product"].contested]
    out("[790] contested Sections of H.R. 3684", n0(len(pc)))
    # USED IN CHAPTER 3 SECTION The Whole Bill
    out("[792] contested Sections of H.R. 3684", n0(len(pc)))
    out("[792] Sections not examined qualitatively", n0(len(pc) - len(CH3_NOTE)))
    out("[793] Sections of note on which opponents held most of the effective capability", number_words(sum(ch3_f(D, s, "opponent_share_weight") > 50 for s in CH3_NOTE)))
    out("[793] Sections of note", number_words(len(CH3_NOTE)))
    out("[793] of those, Sections with supporter outcomes", number_words(sum(ch3_f(D, s, "opponent_share_weight") > 50 and D["PR"]["product"].loc[f"SEC_{s}", "target"] == "supporter" for s in CH3_NOTE)))
    out("[793] contested Sections where opponents held more than half", hs["opp"])
    out("[793] contested Sections", hs["n"])
    out("[793] of those, supporter outcomes", hs["opp_sup"])
    out("[793] of those", hs["opp"])
    out("[793] contested Sections where supporters held more than half", hs["sup"])
    out("[793] of those, supporter outcomes", hs["sup_sup"])
    out("[793] correct classifications by the heavier side", hs["win"])
    out("[793] contested Sections", hs["n"])
    out("[793] correct classifications from always predicting support", int(pc.hit_always_supporter.sum()))
    out("[794] contested Sections with supporter outcomes", int((pc.target == "supporter").sum()))
    out("[794] contested Sections", n0(len(pc)))
    lab = {"always_supporter": "Always predict support", "scs": "BDM model", "weighted_median": "Condorcet winner", "compromise": "Achen weighted mean", "mean_voter": "Unweighted mean"}
    for i, col in zip((799, 802, 805, 808, 811), ("always_supporter", "scs", "weighted_median", "compromise", "mean_voter")):
        k = int(pc[f"hit_{col}"].sum())
        out(f"[{i}] Table 3.7 {lab[col]} correct Sections", f"{k}/{len(pc)}")
        out(f"[{i + 1}] Table 3.7 {lab[col]} accuracy", f"{100 * k / len(pc):.1f}%")
    cor = {col: int(pc[f"hit_{col}"].sum()) for col in CH3_RULES}
    out("[814] always-support correct", cor["always_supporter"])
    out("[814] contested Sections", n0(len(pc)))
    out("[814] unweighted mean correct", cor["mean_voter"])
    out("[814] Condorcet winner and Achen's weighted mean correct, each", cor["weighted_median"] if cor["weighted_median"] == cor["compromise"] else f"{cor['weighted_median']} and {cor['compromise']}")
    out("[814] BDM model correct", cor["scs"])
    out("[814] BDM fewer than the Condorcet winner", cor["weighted_median"] - cor["scs"])
    out("[814] contested Sections", n0(len(pc)))
    out("[814] new Sections", int((pc.status == "added").sum()))
    out("[814] Sections that grew enough for a supporter outcome", int(((pc.status == "expanded") & (pc.target == "supporter")).sum()))
    out("[814] Sections with a neutral outcome because the text did not change", number_words(int(((pc.status == "unchanged") & (pc.target == "neutral")).sum())))
    st = pc.set_index("section_key").status
    out("[814] Sections of note that were new", number_words(sum(st.get(f"SEC_{s}") == "added" for s in CH3_NOTE)).capitalize())
    out("[814] Sections of note where opponents held most of the effective capability", number_words(sum(ch3_f(D, s, "opponent_share_weight") > 50 for s in CH3_NOTE)))
    rf = pc[pc.rule_free]
    out("[814] contested Sections present in both versions", len(rf))
    out("[814] of those, supporter outcomes", int((rf.target == "supporter").sum()))
    acc = {m: {col: 100 * T[m][T[m].contested][f"hit_{col}"].mean() for col in CH3_RULES} for m in CH3_MEAS}
    accrf = {m: {col: 100 * T[m][T[m].contested & T[m].rule_free][f"hit_{col}"].mean() for col in CH3_RULES} for m in CH3_MEAS}
    out("[814 fn231] Condorcet accuracy on the both-version Sections, combined salience (percent)", f1(accrf["product"]["weighted_median"]))
    out("[814 fn231] Achen accuracy on the both-version Sections, combined salience (percent)", f1(accrf["product"]["compromise"]))
    out("[814 fn231] BDM accuracy on the both-version Sections, combined salience (percent)", f1(accrf["product"]["scs"]))
    out("[815] contested Sections", n0(len(pc)))
    lab8 = {"always_supporter": "Always predict support", "compromise": "Achen weighted mean", "weighted_median": "Condorcet winner", "mean_voter": "Unweighted mean", "prince": "PRINCE", "scs": "BDM model"}
    for i, col in zip((821, 825, 829, 833, 837, 841), ("always_supporter", "compromise", "weighted_median", "mean_voter", "prince", "scs")):
        for k, m in enumerate(CH3_MEAS):
            out(f"[{i + k}] Table 3.8 {lab8[col]} / {m}", f1(acc[m][col]))

    def rng(col, A):
        return max(A[m][col] for m in CH3_MEAS) - min(A[m][col] for m in CH3_MEAS)
    out("[845] largest range for always-support, Achen and unweighted mean (points)", f1(max(rng(c, acc) for c in ("always_supporter", "compromise", "mean_voter"))))
    for col, nm in (("prince", "PRINCE"), ("weighted_median", "Condorcet"), ("scs", "BDM")):
        out(f"[845] {nm} lowest accuracy", f1(min(acc[m][col] for m in CH3_MEAS)))
        out(f"[845] {nm} highest accuracy", f1(max(acc[m][col] for m in CH3_MEAS)))
    order = {m: sorted(CH3_RULES, key=lambda c: -acc[m][c]) for m in CH3_MEAS}
    out("[845] most accurate under each measure", "/".join(order[m][0] for m in CH3_MEAS))
    out("[845] two least accurate under each measure", "/".join(",".join(sorted(order[m][-2:])) for m in CH3_MEAS))
    out("[845] Sections of note where the initial forecast kept its call across measures", number_words(sum(len({ch3_f(D, s, 'initial_call', m) for m in CH3_MEAS}) == 1 for s in CH3_NOTE)))
    out("[845] Sections of note where the dynamic forecast changed its call across measures", number_words(sum(len({ch3_f(D, s, 'dynamic_call', m) for m in CH3_MEAS}) > 1 for s in CH3_NOTE)))
    out("[845] Sections of note", number_words(len(CH3_NOTE)))
    out("[845 fn232] contested Sections present in both versions", len(rf))
    out("[845 fn232] change across measures, Achen and Condorcet (points)", "/".join(f1(rng(c, accrf)) for c in ("compromise", "weighted_median")))
    out("[845 fn232] BDM lowest accuracy on these Sections", f1(min(accrf[m]["scs"] for m in CH3_MEAS)))
    out("[845 fn232] BDM highest accuracy on these Sections", f"{max(accrf[m]['scs'] for m in CH3_MEAS):g}")
    return acc


# USED IN CHAPTER 3 SECTION Predicted Conflict among Actors
def ch3_conflict(D):
    P = pd.read_csv(WORK / "ch3_pairs_combined_hr3684.csv.gz")
    P["contested"] = P.contested.astype(str).str.lower().eq("true")
    P["same_position"] = P.same_position.astype(str).str.lower().eq("true")
    S = pd.read_csv(WORK / "ch3_sections_hr3684.csv")
    C = pd.read_csv(WORK / "ch3_conflict_all_contested.csv")
    out("[847] Sections with at least two actors at different positions", int(S.usable.astype(str).str.lower().eq("true").sum()))
    res = {}
    for i, lab, m in ((855, "Contested", P.contested), (862, "One-sided", ~P.contested), (869, "All", P.contested | ~P.contested)):
        d = P[m]
        v = d.relation_tol.value_counts()
        res[lab] = dict(sections=d.section_key.nunique(), pairs=len(d), pct={k: 100 * v.get(k, 0) / len(d) for k in ("conflict", "compromise", "capitulation", "no challenge")},
                        same=int(d.same_position.sum()), diff=int((~d.same_position).sum()), diff_conflict=100 * (d[~d.same_position].relation_tol == "conflict").mean())
        out(f"[{i + 1}] Table 3.9 {lab} / Sections", res[lab]["sections"])
        out(f"[{i + 2}] Table 3.9 {lab} / pairs", n0(res[lab]["pairs"]))
        for k, c in enumerate(("conflict", "compromise", "capitulation", "no challenge")):
            out(f"[{i + 3 + k}] Table 3.9 {lab} / {c} (percent)", f1(res[lab]["pct"][c]))
    out("[877] contested Sections", res["Contested"]["sections"])
    out("[877] contested pairs in predicted conflict (percent)", f1(res["Contested"]["pct"]["conflict"]))
    out("[877] one-sided Sections", res["One-sided"]["sections"])
    out("[877] one-sided pairs in predicted conflict (percent)", f1(res["One-sided"]["pct"]["conflict"]))
    cp = C[C.measure == "product"]
    out("[877] median actor's combined salience in the typical contested Section", f"{cp.median_salience.median():.3f}")
    cc = P[(P.relation == "conflict") & (P.x_i < .5).ne(P.x_j < .5) & P.contested]
    opp_actor = np.where(cc.x_i < .5, cc.actor_i, cc.actor_j)
    atr = cc[opp_actor == CH3_ATR]
    out("[877] contested Sections opposed by Americans for Tax Reform", atr.section_key.nunique())
    out("[877] Americans for Tax Reform predicted supporter-opponent conflicts", n0(len(atr)))
    out("[878] pairs of actors on H.R. 3684", n0(res["All"]["pairs"]))
    out("[878] pairs on Section 80603", int((P.section_key == "SEC_80603").sum()))
    out("[878] contested Sections with a defined value", n0(len(cp)))
    out("[878] contested Sections of all bills", n0(int((C.measure == "mention").sum())))
    out("[878] bills", len({b for b, _ in D["FR"]["frames"]}))
    out("[878 fn234] contested Sections without two actors with defined salience at different positions", number_words(int((C.measure == "mention").sum()) - len(cp)))
    out("[879] Figure 3.6 pairs", n0(res["All"]["pairs"]))
    out("[880] pairs at the same position", n0(res["All"]["same"]))
    out("[880] pairs at different positions in the conflict quadrant (percent)", f1(res["All"]["diff_conflict"]))
    out("[880] pairs at different positions", n0(res["All"]["diff"]))
    out("[880] pairs on Section 80603", int((P.section_key == "SEC_80603").sum()))
    out("[880] share of Sections with median combined salience below 0.05 (percent)", f"{100 * (cp.median_salience < 0.05).mean():.0f}")
    out("[880] contested Sections with a defined value", n0(len(cp)))
    q = C.groupby("measure").median_salience
    for m in ("product", "spending"):
        out(f"[879] Figure 3.6 right panel {m}: Sections / median / 5th / 95th percentile", f"{q.size()[m]} / {q.median()[m]:.4f} / {q.quantile(.05)[m]:.4f} / {q.quantile(.95)[m]:.4f}")
    out("[881] contested Sections with a defined value", n0(len(cp)))
    pct = {}
    for m in ("product", "spending"):
        Dm = C[C.measure == m]
        for s in ("80603", "70921", "70922", "60504", "40105"):
            r = Dm[(Dm.bill_id == HR3684) & (Dm.section_key == f"SEC_{s}")].iloc[0]
            pct[(s, m, "all")] = 100 * (Dm.intensity < r.intensity).mean()
            pct[(s, m, "cross")] = 100 * (Dm.cross_intensity < r.cross_intensity).mean()
    out("[881] Section 80603 percentile, all pairs, combined salience", ordn(pct[("80603", "product", "all")]))
    out("[881] Section 80603 percentile, supporter-opponent pairs, combined salience", ordn(pct[("80603", "product", "cross")]))
    out("[881] Section 60504 percentile, supporter-opponent pairs, combined salience", ordn(pct[("60504", "product", "cross")]))
    out("[881] Section 80603 percentiles under spending share", f"{ordn(pct[('80603', 'spending', 'all')])} and {ordn(pct[('80603', 'spending', 'cross')])}")
    oth = [pct[(s, "spending", k)] for s in ("70921", "70922", "60504", "40105") for k in ("all", "cross")]
    out("[881] other four Sections under spending share, lowest and highest percentile", f"{ordn(min(oth))} and {ordn(max(oth))}")


# USED IN CHAPTER 3 SECTION RQ1(a). Political resources and Section outcomes
# USED IN CHAPTER 3 SECTION RQ1(a). Political resources and Section outcomes
def ch3_rq_resources_prediction(D, T, acc):
    pc = T["product"][T["product"].contested]
    rf = pc[pc.rule_free]
    out("[884] Section 80603 opponents' share (percent)", f1(ch3_f(D, "80603", "opponent_share_weight")))
    out("[885] contested Sections", n0(len(pc)))
    # USED IN CHAPTER 3 SECTION RQ1(b). Predicting outcomes in H.R. 3684
    out("[888] Section 60504 opponents' share (percent, words)", number_words(int(round(ch3_f(D, "60504", "opponent_share_weight")))))
    out("[889] BDM accuracy (percent)", f1(acc["product"]["scs"]))
    out("[889] contested Sections", n0(len(pc)))
    out("[889] unweighted mean accuracy (percent)", f1(acc["product"]["mean_voter"]))
    out("[889] always-support accuracy (percent)", f1(acc["product"]["always_supporter"]))
    out("[889] both-version contested Sections with supporter outcomes", int((rf.target == "supporter").sum()))
    out("[889] both-version contested Sections", len(rf))
    for m in CH3_MEAS:
        out(f"[889] BDM below the Condorcet winner, {m} (points)", f1(acc[m]["weighted_median"] - acc[m]["scs"]))


# USED IN CHAPTER 3 SECTION RQ3. Representation and distance from Section outcomes
# USED IN CHAPTER 3 SECTION RQ4. Missing evidence about lobbying activity
# USED IN CHAPTER 3 SECTION RQ3. Representation and distance from Section outcomes
def ch3_rq_representation(D, T, base):
    pc = T["product"][T["product"].contested]
    a = D["A"][D["A"].section == "80603"]
    opp, sup = a[a.x < .5], a[a.x >= .5]
    out("[897] Section 80603 opponents", number_words(len(opp)).capitalize())
    out("[897] Section 80603 opponents' share (percent)", f1(ch3_f(D, "80603", "opponent_share_weight")))
    out("[897] largest single actor share on Section 80603 (percent)", f1(a.share_product.max()))
    out("[897] mean distance of opponents from the outcome", d2((1.0 - opp.x).abs().mean()))
    out("[897] opponents", number_words(len(opp)))
    out("[897] mean distance of supporters from the outcome", d2((1.0 - sup.x).abs().mean()))
    out("[897] supporters", number_words(len(sup)))
    out("[898] largest single actor share on Section 60504 (percent)", f1(ch3_top(D, "60504").share_product))
    out("[898] contested Sections", n0(base["n_con"]))
    out("[898] Sections with at least one usable position", n0(base["n_sec"]))
    one = (base["n_sec"] - base["n_con"]) / base["n_sec"]
    out("[898] one-sided share of the Sections, in tenths", f"{number_words(int(round(10 * one)))} in ten")
    out("[898] Sections with at least one usable position", n0(base["n_sec"]))
    # USED IN CHAPTER 3 SECTION RQ4. Missing evidence about lobbying activity
    out("[901] actors with usable positions", n0(base["n_actors"]))
    # USED IN CHAPTER 3 SECTION Conclusions
    out("[906] contested Sections with opponent outcomes", number_words(int((pc.target == "opponent").sum())))
    out("[906] contested Sections", n0(len(pc)))
    out("[907] Sections of note on which the side with less effective capability prevailed", number_words(sum(ch3_f(D, s, "opponent_share_weight") > 50 for s in CH3_NOTE)))
    out("[907] Sections of note", number_words(len(CH3_NOTE)))
    out("[907] contested Sections where both rules choose a side", n0(need("c_ctx")["t56"]["both"]))
    out("[908] contested Sections, all bills", n0(need("c_ctx")["full"]["n_con"]))
    out("[913] bills selected", number_words(len(set(pd.read_csv(WORK / "bill_list.csv").bill_id) - set(DEAD))))


N_FEW = {"unchanged", "modified", "renumbered", "merged"}
N_MAJOR = {"modified_major", "ambiguous"}
N_STEPS = [("ih", "rh"), ("rh", "eh"), ("pcs", "eas"), ("eas", "enr")]
N_STAGE = {"ih": "introduced", "rh": "committee report", "eh": "House passage", "eas": "Senate passage", "enr": "House concurrence"}


def n_values(name, df):
    (WORK / "values").mkdir(parents=True, exist_ok=True)
    df.to_csv(WORK / "values" / name, index=False)


# USED IN CHAPTER 3 SECTION H.R. 3684 in Numbers
def n_stage_counts():
    x = stg_textlinks_all()
    x = x[x.bill_id == HR3684]
    S = pd.read_parquet(WORK / "sections.parquet", columns=["bill_id", "version", "sec_label"])
    tot = S[S.bill_id == HR3684].groupby("version").sec_label.nunique().to_dict()
    rows = [dict(stage="ih", new=tot["ih"], major=0, few=0)]
    for a, c in N_STEPS:
        g = x[(x.from_version == a) & (x.to_version == c)]
        best = g[g.sec_label_to.notna()].sort_values("cosine_link", ascending=False).drop_duplicates("sec_label_to")
        few, major = int(best.status.isin(N_FEW).sum()), int(best.status.isin(N_MAJOR).sum())
        rows.append(dict(stage=c, new=tot[c] - few - major, major=major, few=few))
    T = pd.DataFrame(rows)
    T["total"] = T.new + T.major + T.few
    n_values("figure_3_1_stages.csv", T)
    T = T.set_index("stage")
    out("[457] text similarity at or above which a Section has no or few changes", f"{STG_COS_NEAR_IDENTICAL:.2f}")
    for v, r in T.iterrows():
        for col, lab in (("new", "new"), ("major", "major changes"), ("few", "no or few changes"), ("total", "all Sections")):
            out(f"[458] Figure 3.1 {N_STAGE[v]}, {lab}", n0(r[col]))
    out("[459] Sections in the committee report", n0(T.total["rh"]))
    out("[459] committee report Sections with no or few changes", n0(T.few["rh"]))
    out("[459] Senate Sections linked to a House Section", number_words(T.major["eas"] + T.few["eas"]))
    out("[459] Senate Sections", n0(T.total["eas"]))
    out("[459] linked Senate Sections with major changes", number_words(T.major["eas"]))
    return T


# USED IN CHAPTER 6 SECTION Data and Design
def ch7_design():
    j = json.load(open(WORK / f"ch7_replay_product_{HR3684}__SEC_80603.json"))
    T = pd.read_csv(WORK / "ch7_scenarios.csv")
    out("[1624] Table 6.1 rounds inside the BDM model, actors", f"{j['n_actors_in_model']} actors")
    out("[1627] Table 6.1 input changes, scenarios", f"{int((T.family != 'baseline').sum())} scenarios")
    out("[1639] Table 6.1 position changes, actor-Section pairs", f"{n0(need('f_strategy')['n_pairs'])} actor{ENDASH}Section pairs")


# USED IN CHAPTER 6 SECTION Inside the BDM Model on Section 80603
# USED IN CHAPTER 6 SECTION Inside the BDM Model on Section 80603
def ch7_inside_bdm():
    tag = f"ch7_replay_product_{HR3684}__SEC_80603"
    j = json.load(open(WORK / f"{tag}.json"))
    P = pd.read_csv(WORK / f"{tag}_positions_by_round.csv", float_precision="round_trip")
    O = pd.read_csv(WORK / f"{tag}_offers_by_round.csv", float_precision="round_trip")
    r1 = P[P["round"] == 1]
    moved = int((r1.position_after.round(12) != r1.position_before.round(12)).sum())
    g = P.groupby("round").position_after.agg(lambda v: v.round(12).nunique())
    conv = int(g[g == 1].index.min())
    out("[1655] actors that changed position in the first round", number_words(moved))
    out("[1655] actors", number_words(len(r1)))
    out("[1655] round by which all actors held one position", ordinal_words(conv))
    out("[1655] common position", f"{P[P['round'] == conv].position_after.iloc[0]:.2f}")
    out("[1655] initial Condorcet winner", f"{j['median_history'][0]:.2f}")
    out("[1655] forecast unchanged in every round", str(len(set(np.round(j["median_history"], 12))) == 1))
    for k, v in enumerate(j["median_history"]):
        out(f"[1654] Figure 6.2 data round {k}", f"{v:.4f}")
    top = r1.sort_values("weight_cs", ascending=False).iloc[0].client_name
    o = O[(O["round"] == 1) & O.selected & (O.challenger_name == top) & (O.kind == "capitulation")].iloc[0]
    # USED IN CHAPTER 6 SECTION From Pairwise Offers to Movement
    out("[1662] Table 6.2 round", int(o["round"]))
    out("[1663] Table 6.2 selected challenge", f"{nice(o.challenger_name)} {ARROW} {nice(o.target_name)}")
    out("[1664] Table 6.2 expected utility, challenger / target", f"{z3(o.eu_challenger_to_target)} / {z3(o.eu_target_to_challenger)}")
    out("[1665] Table 6.2 target's position", f"{o.target_position_before:.2f} {ARROW} {o.proposed_position:.2f}")
    tr = P[P.client_name == o.target_name].sort_values("round")
    out("[1667] Cubavision position before", f"{o.target_position_before:.2f}")
    out("[1667] Algorand position", f"{o.proposed_position:.2f}")
    out("[1667] Cubavision never moved again", str(bool((tr[tr["round"] > 1].moved.abs() < 1e-12).all())))
    # USED IN CHAPTER 6 SECTION Conclusions
    out("[1763] starting positions on Section 80603", number_words(r1.position_before.round(12).nunique()))


def ch7_alternation(path):
    best = (0, 0)
    i = 0
    while i < len(path) - 1:
        j = i + 1
        while j < len(path) and path[j] != path[j - 1] and (j < i + 2 or path[j] == path[j - 2]):
            j += 1
        if j - i > best[1] - best[0]:
            best = (i, j)
        i += 1
    a, b = best
    return sorted(set(path[a:b])), b


# USED IN CHAPTER 6 SECTION Position, Salience, and Capability
def ch7_inputs():
    T = pd.read_csv(WORK / "ch7_scenarios.csv", float_precision="round_trip")
    PP = pd.read_csv(WORK / "ch7_scenario_perturbations.csv", float_precision="round_trip")
    A = pd.read_csv(WORK / "ch3_section_actors.csv", dtype={"section": str}, float_precision="round_trip")
    S = T[T.family != "baseline"]
    foc = S[["section_key", "focal_actor"]].drop_duplicates()
    out("[1671] scenarios", len(S))
    out("[1671] actor-Section pairs", number_words(len(foc)))
    a8 = A[A.section == "80603"].sort_values("share_product", ascending=False).reset_index(drop=True)
    a4 = A[A.section == "40105"].sort_values("share_product", ascending=False).reset_index(drop=True)
    cub = a8[a8.client_name == "CUBAVISION LLC"].iloc[0]
    nteu = a8[a8.client_name == "NATIONAL TREASURY EMPLOYEES UNION"].iloc[0]
    dom = a4[a4.client_name == "DOMINION RESOURCES"].iloc[0]
    out("[1672] Cubavision position", f"{cub.x:.2f}")
    out("[1672] NTEU position", f"{nteu.x:.2f}")
    out("[1672] Cubavision attributed spending", f"${cub.spend:,.0f}")
    out("[1672] Cubavision rank by effective capability on Section 80603", ordinal_words(int(a8.index[a8.client_name == "CUBAVISION LLC"][0]) + 1))
    out("[1672] NTEU share of effective capability (percent)", f"{nteu.share_product:.2f}")
    out("[1672] Coinbase rank by effective capability on Section 80603", ordinal_words(int(a8.index[a8.client_name == "COINBASE, INC."][0]) + 1))
    out("[1672] Dominion rank by effective capability on Section 40105", int(a4.index[a4.client_name == "DOMINION RESOURCES"][0]) + 1)
    out("[1672] Dominion position", f"{dom.x:.2f}")
    out("[1672] BDM prediction on Section 40105", f"{float(T[(T.section_key == 'SEC_40105') & (T.family == 'baseline')].forecast.iloc[0]):.2f}")
    n_un, n_help, n_hurt, n_none = int(S.unstable.sum()), int((S.effect_for_focal == "helps").sum()), int((S.effect_for_focal == "hurts").sum()), int((S.effect_for_focal == "no effect").sum())
    out("[1673] Table 6.3 scenarios", len(S))
    out("[1676] Table 6.3 final prediction unchanged", n_none)
    out("[1678] Table 6.3 changed prediction closer to the focal actor's preference", n_help)
    out("[1680] Table 6.3 changed prediction farther from that preference", n_hurt)
    out("[1682] Table 6.3 sensitive to a perturbation of the input", n_un)
    out("[1683] Table 6.3 note scenarios", len(S))
    out("[1683] Table 6.3 note first three rows sum", n_none + n_help + n_hurt)
    nd = int(S.forecast_differs_from_baseline.sum())
    out("[1684] share of BDM outputs changed (percent, nearest ten, in words)", number_words(int(round(100 * nd / len(S), -1))))
    out("[1684] support: share of BDM outputs changed (percent)", f"{100 * nd / len(S):.2f}")
    out("[1685] scenarios with a changed final prediction", f"{nd} of {len(S)} ({nd / len(S):.4f})")
    sc = int(S[S.family == "spend_capability_only"].forecast_differs_from_baseline.sum())
    out("[1685] expenditure scenarios with salience held constant that changed the prediction", "none" if sc == 0 else sc)
    mx = S[(S.family == "salience_level") & S.scenario_label.str.contains("max")]
    became = mx.forecast_differs_from_baseline.astype(bool) & ((mx.forecast - mx.focal_x_original).abs() < CH7_SCEN_SUBST)
    out("[1685] salience at the Section maximum: prediction moved to the focal actor's position (percent, in words)", number_words(int(round(100 * became.mean()))))
    dmn = S[S.focal_actor == "DOMINION RESOURCES"]
    out("[1685] Dominion changes moving the prediction away from Dominion", number_words(int((dmn.effect_for_focal == "hurts").sum())))
    out("[1685] all scenario changes", number_words(nd))
    d = S[(S.focal_actor == "DOMINION RESOURCES") & (S.family == "position")].sort_values("varied_input_value")
    trk = d[(d.forecast - d.varied_input_value).abs() <= CH7_SCEN_TOL]
    out("[1687] Dominion positions tracked by the prediction, lowest", f"{trk.varied_input_value.min():.2f}")
    out("[1687] Dominion positions tracked by the prediction, highest", f"{trk.varied_input_value.max():.2f}")
    hi = d[d.varied_input_value > float(dom.x)]
    out("[1687] predictions at higher starting positions", " or ".join(f"{v:.2f}" for v in sorted(hi.forecast.round(2).unique())))
    pp = PP[(PP.focal == "DOMINION RESOURCES") & (PP.family == "position") & (PP.status == "run")]
    big = pp[pp.jump >= CH7_SCEN_SUBST].sort_values("jump")
    big = big[big.jump >= big.jump.max() / 2]
    out("[1687] perturbations of the input that moved the final prediction", " and ".join(f"{v:.2f}" for v in big.jump))
    for r in big.itertuples():
        out(f"[1686] Figure 6.3 data long line at input {r.value:.6f}", f"{r.parent_forecast:.2f} to {r.forecast:.2f}; path {r.wm_path}")
    vals, k = ch7_alternation([float(v) for v in big.iloc[-1].wm_path.split()])
    out("[1687] values the model alternated between", " and ".join(f"{v:.2f}" for v in vals))
    out("[1687] round of the jump", k)
    for r in d.itertuples():
        out(f"[1686] Figure 6.3 data input {r.varied_input_value:.2f}", f"{r.forecast:.2f} (lower {r.perturb_minus_forecast:.6f}, higher {r.perturb_plus_forecast:.6f})")
    by = S.groupby("section_key").agg(n=("unstable", "size"), u=("unstable", "sum"))
    u8 = int(by.loc["SEC_80603", "u"])
    out("[1687] Section 80603 scenarios sensitive to the perturbation", "once" if u8 == 1 else number_words(u8))
    out("[1687] Section 80603 scenarios", number_words(int(by.loc["SEC_80603", "n"])))
    out("[1687] Section 40105 scenarios sensitive to the perturbation", number_words(int(by.loc["SEC_40105", "u"])))
    out("[1687] Section 40105 scenarios", number_words(int(by.loc["SEC_40105", "n"])))
    out("[1687] focal actors", number_words(len(foc)))
    out("[1687] Sections", number_words(foc.section_key.nunique()))
    sh = sorted({round(abs(v), 2) for v in S[S.family == "position"].position_shift_signed.dropna()})
    out("[1671 fn322] position shifts", ", ".join(f"{v:.2f}" for v in sh))
    out("[1671 fn322] expenditure multipliers", ", ".join(f"{v:g}" for v in sorted(S[S.family == "spend_consistent"].varied_input_value.unique())))


VOT_BILLSTATUS = DATA / "billstatus"
VOT_BILLSTATUS_CACHE = DATA / "billstatus_cache"
VOT_PRO = {"house_passage", "senate_passage", "senate_cloture", "house_concur_senate_amdt", "conference"}
VOT_NAMED = ["house_passage", "senate_passage", "senate_cloture", "house_concur_senate_amdt", "senate_concur", "conference"]
VOT_BILL_TITLE_PREFIXES = ("a bill", "an act", "a joint resolution", "an original bill")
VOT_AMENDMENT_DESC_PREFIXES = ("in the nature of a substitute", "to provide a substitute", "to provide a complete substitute",
                               "to improve the bill", "to ", "no statement of purpose")
VOT_BOOT_SEED, VOT_NB = 20261218, 2000


def vot_n0(x):
    return f"{int(x):,}"


def vot_pct1(x):
    return f"{100 * x:.1f}"


def vot_pct2(x):
    return f"{100 * x:.2f}%"


def vot_f3(x):
    return f"{x:.3f}"


def vot_pstars(p):
    s = "<.001" if p < 0.001 else f"{p:.3f}".lstrip("0")
    return s + ("***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "")


def vot_normbill(s):
    return re.sub(r"[^A-Z0-9]", "", str(s).upper())


def vot_bill_tokens(legislation):
    s = re.sub(r"[^A-Z0-9]", "", str(legislation).upper())
    s = re.sub(r"HJR(?!ES)", "HJRES", s)
    s = re.sub(r"SJR(?!ES)", "SJRES", s)
    s = re.sub(r"HCR(?!ES)", "HCONRES", s)
    s = re.sub(r"SCR(?!ES)", "SCONRES", s)
    return [p + n for p, n in re.findall(r"(HJRES|SJRES|HCONRES|SCONRES|HRES|SRES|HR|S)(\d+)", s)]


def vot_bill_id_from_tokens(toks, congress):
    return f"{toks[0].lower()}-{congress}" if toks else ""


def vot_vote_type(q):
    ql = str(q).lower()
    if any(p in ql for p in PASSAGE_WORDS):
        return "passage"
    if any(p in ql for p in CLOTURE_WORDS):
        return "cloture"
    if "amendment" in ql:
        return "amendment"
    return "procedural"


def vot_oc_cut(x, y):
    n = len(y)
    order = np.argsort(x, kind="mergesort")
    xs, ys = np.asarray(x)[order], np.asarray(y)[order]
    total_yea = int(ys.sum())
    cum = np.concatenate([[0], np.cumsum(ys)])
    idx = np.arange(n + 1)
    yea_left = cum
    nay_left = idx - yea_left
    yea_right = total_yea - yea_left
    nay_right = (n - idx) - yea_right
    a = nay_left + yea_right
    b = yea_left + nay_right
    if a.max() >= b.max():
        i, pol, best = int(a.argmax()), "+", int(a.max())
    else:
        i, pol, best = int(b.argmax()), "-", int(b.max())
    if i == 0:
        cut = float(xs[0] - 1e-6)
    elif i == n:
        cut = float(xs[-1] + 1e-6)
    else:
        cut = float((xs[i - 1] + xs[i]) / 2.0)
    return best, n, cut, pol


def vot_member_tables():
    hs = pd.read_csv(VOTEVIEW / "HSall_members.csv", low_memory=False)
    hs1 = hs[hs.congress.isin(CONGRESSES) & hs.chamber.isin(["House", "Senate"])].copy()
    dim1 = {c: dict(zip(g.icpsr, g.nominate_dim1)) for c, g in hs1.groupby("congress")}
    party = {c: dict(zip(g.icpsr, g.party_code)) for c, g in hs1.groupby("congress")}
    state = {c: dict(zip(g.icpsr, g.state_abbrev)) for c, g in hs1.groupby("congress")}
    pmed = hs1.groupby(["congress", "chamber", "party_code"]).nominate_dim1.median().to_dict()
    house = hs1[(hs1.chamber == "House") & (hs1.state_abbrev != "USA")]
    homog = {}
    for (c, st), g in house.groupby(["congress", "state_abbrev"]):
        homog[(c, st)] = float(g.party_code.value_counts().max() / len(g))
    homog_fb = {c: float(np.median([v for (cc, _), v in homog.items() if cc == c])) for c in CONGRESSES}
    g = hs.groupby("icpsr")["nokken_poole_dim1"]
    dsd, dn = g.std(), g.count()
    drift = {i: float(s) for i, s, n in zip(dsd.index, dsd, dn) if n >= RW_DRIFT_MIN_CONGRESSES and pd.notna(s) and s > 0}
    ch_med = {}
    for ch in ["House", "Senate"]:
        ids = set(hs1[hs1.chamber == ch].icpsr)
        vals = [drift[i] for i in ids if i in drift]
        ch_med[ch] = float(np.median(vals))
    return {"dim1": dim1, "party": party, "state": state, "pmed": pmed, "homog": homog, "homog_fb": homog_fb, "drift": drift, "ch_med": ch_med}


def vot_vote_loader():
    cache = {}

    def vg(cong, ch, rn):
        key = (cong, ch)
        if key not in cache:
            code = "H" if ch == "House" else "S"
            try:
                v = pd.read_csv(VOTEVIEW / f"{code}{cong}_votes.csv", low_memory=False, usecols=["rollnumber", "icpsr", "cast_code"])
                cache[key] = {r: g for r, g in v.groupby("rollnumber")}
            except Exception:
                cache[key] = {}
        return cache[key].get(rn)

    return vg


def vot_score_rollcall(g, cong, chamber, T):
    d1m, ptm, stm = T["dim1"].get(cong, {}), T["party"].get(cong, {}), T["state"].get(cong, {})
    icpsr = g.icpsr.to_numpy()
    y = g.cast_code.map(lambda c: 1 if c in YEA_CODES else (0 if c in NAY_CODES else np.nan)).to_numpy()
    d1 = np.array([d1m.get(i, np.nan) for i in icpsr])
    keep = ~(np.isnan(y) | np.isnan(d1))
    icpsr, y, d1 = icpsr[keep], y[keep].astype(int), d1[keep]
    n = len(y)
    if n == 0 or y.sum() == 0 or y.sum() == n:
        return None
    best, _, cut, pol = vot_oc_cut(d1, y)
    s = 1.0 if pol == "+" else -1.0
    x1 = s * (d1 - cut)
    pm = np.array([T["pmed"].get((cong, chamber, ptm.get(i)), np.nan) for i in icpsr])
    pm = np.where(np.isnan(pm), d1, pm)
    x2 = s * (pm - cut)
    h = np.array([T["homog"].get((cong, stm.get(i)), T["homog_fb"].get(cong, 1.0)) for i in icpsr])
    x3 = h * x2
    sd = np.array([T["drift"].get(i, T["ch_med"][chamber]) for i in icpsr])
    z = (d1 - cut) / sd
    p_yea_env = norm.cdf(s * z)
    p_actual = np.where(y == 1, p_yea_env, 1 - p_yea_env)
    rw_beyond_drift = p_actual < RW_ALPHA
    return {"n": n, "X": np.column_stack([x1, x2, x3]), "y": y, "rw": rw_beyond_drift, "oc_correct": int(best)}


def vot_predict(X, beta):
    eta = np.clip(np.asarray(X, float) @ beta, -30, 30)
    return 1.0 / (1.0 + np.exp(-eta))


def vot_beta():
    v = pd.read_csv(WORK / "vote_model_comparison.csv").set_index("variant").loc["V2_nominate_party"]
    return np.array([float(v.coef_x1_nominate), float(v.coef_x2_party)])


def vot_member_rows(rolls, T):
    out = []
    for cong, rc_c in rolls.groupby("congress", sort=True):
        vg = vot_vote_loader()
        for r in rc_c.itertuples():
            g = vg(int(r.congress), r.chamber, int(r.rollnumber))
            if g is None:
                out.append((r.Index, None, None))
                continue
            sc = vot_score_rollcall(g, int(r.congress), r.chamber, T)
            if sc is None:
                out.append((r.Index, None, None))
                continue
            d1m, ptm = T["dim1"].get(int(r.congress), {}), T["party"].get(int(r.congress), {})
            icpsr = g.icpsr.to_numpy()
            y_all = g.cast_code.map(lambda c: 1 if c in YEA_CODES else (0 if c in NAY_CODES else np.nan)).to_numpy()
            d1_all = np.array([d1m.get(i, np.nan) for i in icpsr])
            keep = ~(np.isnan(y_all) | np.isnan(d1_all))
            icpsr, d1 = icpsr[keep], d1_all[keep]
            best, _, cut, pol = vot_oc_cut(d1, sc["y"])
            party = np.array([ptm.get(i, np.nan) for i in icpsr])
            out.append((r.Index, sc, pd.DataFrame({"icpsr": icpsr.astype(int), "party_code": party, "nominate_dim1": d1, "yea": sc["y"].astype(int),
                                                    "cutpoint": cut, "polarity": pol})))
        del vg
    return out


def vot_hr3684_rollcalls():
    rc = pd.read_csv(VOTEVIEW / "HSall_rollcalls.csv", low_memory=False)
    num, cong = HR3684.rsplit("-", 1)
    rc = rc[(rc.congress == int(cong)) & (rc.bill_number.map(vot_normbill) == vot_normbill(num))].copy()
    return rc.sort_values(["date", "chamber", "rollnumber"]).reset_index(drop=True)


def vot_final_votes_bill():
    fv = pd.read_csv(WORK / "final_votes.csv")
    return fv[fv.bill_id == HR3684].set_index("chamber")


def vot_roll_label(r):
    return int(r.clerk_rollnumber) if r.chamber == "House" else int(r.rollnumber)


# USED IN CHAPTER 3 SECTION H.R. 3684’s Legislative History
def vot_ch3_legislative_history():
    rc = vot_hr3684_rollcalls()
    fv = vot_final_votes_bill()
    hp = rc[(rc.chamber == "House") & (rc.vote_question == "On Passage")].iloc[-1]
    sub = rc[(rc.chamber == "Senate") & (rc.vote_question == "On the Amendment") & rc.vote_result.astype(str).str.contains("Agreed")
             & rc.vote_desc.astype(str).str.lower().str.startswith("in the nature of a substitute")].iloc[-1]
    sp = rc[(rc.chamber == "Senate") & (rc.rollnumber == int(fv.loc["Senate", "rollnumber"]))].iloc[0]
    hc = rc[(rc.chamber == "House") & (rc.rollnumber == int(fv.loc["House", "rollnumber"]))].iloc[0]
    cl = rc[(rc.chamber == "Senate") & (rc.vote_question == "On Cloture on the Motion to Proceed")].sort_values(["date", "rollnumber"])
    cl_fail = cl[cl.vote_result.astype(str).str.contains("Rejected")].iloc[0]
    cl_pass = cl[cl.vote_result.astype(str).str.contains("Agreed")].iloc[-1]
    root = ET.parse(VOT_BILLSTATUS / "BILLSTATUS-117hr3684.xml").getroot().find("bill")
    law = [it.findtext("number") for it in root.find("laws").findall("item")][0]
    out("[402] House passage tally", f"{int(hp.yea_count)} to {int(hp.nay_count)}")
    out("[411] Table 3.1 House passes its version", f"{int(hp.yea_count)}–{int(hp.nay_count)}, House Roll Call {vot_roll_label(hp)}")
    out("[414] Table 3.1 Senate adopts substitute amendment", f"{int(sub.yea_count)}–{int(sub.nay_count)}, Senate Record Vote {vot_roll_label(sub)}")
    out("[420] Table 3.1 Senate passes the amended bill", f"{int(sp.yea_count)}–{int(sp.nay_count)}, Senate Record Vote {vot_roll_label(sp)}")
    out("[423] Table 3.1 House concurs in the Senate amendment", f"{int(hc.yea_count)}–{int(hc.nay_count)}, House Roll Call {vot_roll_label(hc)}")
    out("[426] Table 3.1 Enactment", f"Public Law {law}")
    out("[430] cloture on the motion to proceed, first vote", f"{int(cl_fail.yea_count)} to {int(cl_fail.nay_count)}")
    out("[430] cloture on the motion to proceed, second vote", f"{int(cl_pass.yea_count)} to {int(cl_pass.nay_count)}")
    out("[430] substitute adopted", f"{int(sub.yea_count)} to {int(sub.nay_count)}")
    out("[430] Senate passage", f"{int(sp.yea_count)} to {int(sp.nay_count)}")
    out("[430] Republicans in favor on Senate passage", number_words(int(fv.loc["Senate", "R_yea"])))
    out("[432] House concurrence", f"{int(hc.yea_count)} to {int(hc.nay_count)}")
    out("[432] Republicans voting yes on House concurrence", number_words(int(fv.loc["House", "R_yea"])))
    out("[432] Democrats voting no on House concurrence", number_words(int(fv.loc["House", "D_nay"])))
    out("[432] Public Law", law)


# USED IN CHAPTER 3 SECTION Section 60504: Broadband Consumer Labels
def vot_ch3_broadband_amendment_vote():
    rc = vot_hr3684_rollcalls()
    a = rc[(rc.chamber == "Senate") & (rc.vote_question == "On the Amendment")
           & rc.vote_desc.astype(str).str.contains("Broadband Equity, Access, and Deployment")]
    out("[631] Wicker amendment vote", "; ".join(f"{int(r.yea_count)} to {int(r.nay_count)}" for r in a.itertuples()))


def vot_amendment_list():
    root = ET.parse(VOT_BILLSTATUS / "BILLSTATUS-117hr3684.xml").getroot()

    def t(e, path):
        x = e.find(path)
        return (x.text or "").strip() if x is not None else ""

    rows = []
    for a in root.find("bill/amendments"):
        acts = [(t(i, "actionDate"), re.sub(r"\s+", " ", t(i, "text"))) for i in a.findall("actions/actions/item")]
        if not acts:
            acts = [(t(i, "actionDate"), re.sub(r"\s+", " ", t(i, "text"))) for i in a.findall("actions/item")]
        acts.sort()
        alltext = " || ".join(f"{d}: {x}" for d, x in acts)
        low = alltext.lower()
        proposed = bool(re.search(r"proposed by|offered by|amendment \(a\d+\) offered", low))
        if re.search(r"not agreed to|rejected|failed|point of order.*sustained|ruled (out of order|non-germane)|fell when", low):
            disp = "rejected or fell"
        elif re.search(r"agreed to", low):
            disp = "agreed to"
        elif re.search(r"withdrawn", low):
            disp = "withdrawn"
        elif proposed:
            disp = "proposed, no final action"
        else:
            disp = "submitted only"
        rows.append(dict(type=t(a, "type"), number=int(t(a, "number")), chamber=t(a, "chamber"), proposed=proposed, disposition=disp))
    return pd.DataFrame(rows)


# USED IN CHAPTER 3 SECTION RQ2. Congressional procedure and proposals that never reach a vote
def vot_ch3_amendments():
    A = vot_amendment_list()
    s = A[A.type == "SAMDT"]
    out("[894] Senate amendments filed", vot_n0(len(s)))
    out("[894] Senate amendments taken up", vot_n0((s.disposition != "submitted only").sum()))


# USED IN CHAPTER 3 SECTION RQ2. Congressional procedure and proposals that never reach a vote
def vot_ch3_final_rollcall_fit():
    fv = vot_final_votes_bill()
    beta = vot_beta()
    T = vot_member_tables()
    vg = vot_vote_loader()
    cong = int(HR3684.rsplit("-", 1)[1])
    res = {}
    for ch in ("House", "Senate"):
        g = vg(cong, ch, int(fv.loc[ch, "rollnumber"]))
        sc = vot_score_rollcall(g, cong, ch, T)
        p = vot_predict(sc["X"][:, [0, 1]], beta)
        y = sc["y"]
        res[ch] = (float(((p >= 0.5).astype(int) == y).mean()), float(y.mean()))
    out("[895] House concurrence votes classified correctly (percent)", vot_pct1(res["House"][0]))
    out("[895] Senate passage votes classified correctly (percent)", vot_pct1(res["Senate"][0]))
    out("[895] always yea, House (percent)", vot_pct1(res["House"][1]))
    out("[895] always yea, Senate (percent)", vot_pct1(res["Senate"][1]))


def vot_universe_rollcalls():
    aps = pd.read_csv(DATA / "aps_significant_legislation.csv", encoding="latin-1", low_memory=False)
    u = aps[(aps.congress.isin(CONGRESSES)) & (aps.include_in_analysis == 1)].copy()
    u["bill_tokens"] = u.legislation.map(vot_bill_tokens)
    u["bill_number"] = u.bill_tokens.map(lambda t: "/".join(t) if t else "")
    u["passed"] = u.passedfailedvetoed.isin(["Passed", "Overridden"])
    u["catalogue"] = "APS"
    u["bill_id"] = [vot_bill_id_from_tokens(t, c) for t, c in zip(u.bill_tokens, u.congress)]
    may = pd.read_csv(DATA / "mayhew/mayhew_crosswalk_112_118.csv")
    may = may[may.congress.isin(CONGRESSES)].copy()
    may["bill_tokens"] = [[f"{str(t).upper()}{int(n)}"] for t, n in zip(may.bill_type, may.bill_number)]
    may = may.sort_values(["bill_id"]).drop_duplicates("bill_id", keep="first")
    mrows = pd.DataFrame({
        "id": may.bill_id,
        "congress": may.congress,
        "billname": may.mayhew_entry.fillna(may.plaw_title),
        "bill_number": [t[0] for t in may.bill_tokens],
        "category": "mayhew_" + may.carrier_type.fillna("na").astype(str),
        "passedfailedvetoed": "Passed",
        "passed": True,
        "bill_tokens": may.bill_tokens.tolist(),
        "catalogue": "Mayhew",
        "bill_id": may.bill_id,
        "in_bills_csv": may.in_bills_csv,
    })
    u = pd.concat([u, mrows], ignore_index=True)
    p11 = pd.read_csv(DATA / "mayhew/mayhew_crosswalk_pre2011.csv")
    p11 = p11[(p11.match_status == "matched") & p11.bill_id.notna() & p11.congress.isin(CONGRESSES)].copy()
    p11["bill_tokens"] = [[f"{str(t).upper()}{int(n)}"] for t, n in zip(p11.bill_type, p11.bill_number)]
    p11 = p11.sort_values(["bill_id"]).drop_duplicates("bill_id", keep="first")
    prows = pd.DataFrame({
        "id": p11.bill_id,
        "congress": p11.congress,
        "billname": p11.mayhew_entry,
        "bill_number": [t[0] for t in p11.bill_tokens],
        "category": "mayhew_" + p11.carrier_type.fillna("na").astype(str),
        "passedfailedvetoed": "Passed",
        "passed": True,
        "bill_tokens": p11.bill_tokens.tolist(),
        "catalogue": "Mayhew_pre2011",
        "bill_id": p11.bill_id,
    })
    u = pd.concat([u, prows], ignore_index=True)
    u = u.drop_duplicates("bill_id", keep="first")
    rc = pd.read_csv(VOTEVIEW / "HSall_rollcalls.csv", low_memory=False)
    rc = rc[rc.congress.isin(CONGRESSES)].copy()
    rc["bn"] = rc.bill_number.map(vot_normbill)
    rc["dt"] = pd.to_datetime(rc["date"], errors="coerce")
    return u, rc


def vot_population_rollcalls(pop):
    u, rc = vot_universe_rollcalls()
    T = u.set_index("bill_id")
    rows = []
    for b in pop.itertuples():
        toks = T.loc[b.bill_id, "bill_tokens"]
        c = int(T.loc[b.bill_id, "congress"])
        brc = rc[(rc.congress == c) & (rc.bn.isin(toks))]
        for r in brc.itertuples():
            rows.append(dict(bill_id=b.bill_id, pool=b.pool, congress=c, chamber=r.chamber, rollnumber=int(r.rollnumber), clerk_rollnumber=r.clerk_rollnumber,
                             session=r.session, date=r.dt.date() if pd.notna(r.dt) else None, vote_question=r.vote_question, vote_result=r.vote_result,
                             vote_desc=r.vote_desc, cur_type=vot_vote_type(r.vote_question)))
    return pd.DataFrame(rows)


def vot_billstatus_recorded_votes():
    rows = []
    for f in sorted(VOT_BILLSTATUS_CACHE.glob("BILLSTATUS-*.xml")):
        m = re.match(r"BILLSTATUS-(\d+)([a-z]+)(\d+)\.xml", f.name)
        cong, typ, num = int(m.group(1)), m.group(2), int(m.group(3))
        bill = ET.parse(f).getroot().find("bill")
        for it in bill.find("actions").findall("item"):
            rvs = it.find("recordedVotes")
            if rvs is not None:
                for v in rvs.findall("recordedVote"):
                    rows.append(dict(bill_id=f"{typ}{num}-{cong}", congress=cong, chamber=v.findtext("chamber"), session=int(v.findtext("sessionNumber")),
                                     roll=int(v.findtext("rollNumber")), url=v.findtext("url"), text=it.findtext("text") or ""))
    return pd.DataFrame(rows)


def vot_stage_of(row):
    q = str(row.vote_question).strip()
    ql = q.lower()
    if row.chamber == "Senate" and ql == "on the motion":
        t = row.bs_text if isinstance(row.bs_text, str) else None
        if t is not None:
            tl = t.lower()
            if tl.startswith("senate disagreed to the") and "concur" in tl:
                return "concur", "billstatus"
            if VOTE_SM_PROC.search(tl.split(" by yea-nay")[0]) and not tl.startswith("senate concurred") and not tl.startswith("senate agreed"):
                if "concur" in tl and "motion by senator" in tl:
                    return "concur", "billstatus"
                return "procedural", "billstatus"
            if VOTE_SM_CONCUR.search(tl):
                return "concur", "billstatus"
            return "procedural", "billstatus"
        if VOTE_TITLE.match(str(row.vote_desc)) and "Agreed" in str(row.vote_result):
            return "concur", "heuristic_title"
        return "procedural", "heuristic_title"
    if "veto" in ql or "objections of the president" in ql:
        return "override", "question"
    if VOTE_PROC.search(ql):
        return "procedural", "question"
    if "conference report" in ql:
        return "conference", "question"
    if "cloture" in ql:
        return "cloture", "question"
    if "motion to proceed" in ql:
        return "proceed", "question"
    if VOTE_CONCUR.search(ql):
        return "concur", "question"
    if VOTE_INITIAL.search(ql):
        return "initial", "question"
    if row.bill_type in ("hres", "sres", "hconres", "sconres", "hjres", "sjres") and ql in ("on agreeing to the resolution", "on the concurrent resolution", "on the resolution"):
        return "initial", "question"
    if "amendment" in ql:
        return "amendment", "question"
    return "procedural", "question"


def vot_staged(r, bs):
    r = r.copy()
    r["d"] = pd.to_datetime(r.date)
    bs = bs.copy()
    bs["pref"] = bs.text.str.startswith("Resolving differences").astype(int) + bs.text.str.startswith("Passed/agreed").astype(int)
    bs = bs.sort_values(["pref"]).drop_duplicates(["bill_id", "congress", "chamber", "session", "roll"], keep="first")
    own = bs.rename(columns={"roll": "clerk_rollnumber", "text": "bs_text"})[["bill_id", "congress", "chamber", "session", "clerk_rollnumber", "bs_text"]]
    r = r.merge(own, on=["bill_id", "congress", "chamber", "session", "clerk_rollnumber"], how="left")
    anyb = bs.drop_duplicates(["congress", "chamber", "session", "roll"]).rename(columns={"roll": "clerk_rollnumber", "text": "bs_text_any"})
    r = r.merge(anyb[["congress", "chamber", "session", "clerk_rollnumber", "bs_text_any"]], on=["congress", "chamber", "session", "clerk_rollnumber"], how="left")
    r["bs_text"] = r.bs_text.fillna(r.bs_text_any)
    r["bill_type"] = r.bill_id.str.extract(r"^([a-z]+)")[0]
    st = [vot_stage_of(x) for x in r.itertuples()]
    r["stage"] = [s[0] for s in st]
    r["stage_src"] = [s[1] for s in st]
    return r


def vot_origin_chamber(bill_id):
    return "Senate" if bill_id.startswith("s") else "House"


# USED IN CHAPTER 6 SECTION Data and Design
def vot_ch7_table71_rollcalls():
    dev = pd.read_csv(WORK / "deviation_index.csv")
    pop = dev[dev.pool == "passed_universe"][["bill_id", "pool"]].drop_duplicates("bill_id")
    r = vot_staged(vot_population_rollcalls(pop), vot_billstatus_recorded_votes())
    r = r[r.stage.isin(["initial", "concur", "conference", "override", "cloture"])].copy()
    heur = (r.stage_src == "heuristic_title") & ~pd.Series([(b, n) in VERIFIED_FINALS for b, n in zip(r.bill_id, r.rollnumber)], index=r.index)
    r = r[~heur].copy()

    def step(x):
        if x.stage == "initial":
            return "first-chamber passage" if x.chamber == vot_origin_chamber(x.bill_id) else "second-chamber passage"
        if x.stage == "concur":
            return "vote to concur"
        if x.stage == "conference":
            return "conference report"
        return x.stage

    r["step"] = [step(x) for x in r.itertuples()]
    r = r[r.step.isin(["first-chamber passage", "second-chamber passage", "vote to concur", "conference report"])].reset_index(drop=True)
    T = vot_member_tables()
    scored = sum(1 for _, sc, _ in vot_member_rows(r, T) if sc is not None)
    out("[1636] Table 6.1 votes at legislative stages, roll calls", vot_n0(scored))


def vot_classify(chamber, q, desc, result, vt):
    ql, dl = q.lower(), (desc or "").lower().strip()
    if vt in ("passage", "cloture"):
        if "recommit" in ql:
            return "vote_type", "other", "recommit_conference_report", False
        if "question of consideration" in ql:
            return "vote_type", "other", "question_of_consideration", None
        if "veto" in ql:
            return "vote_type", "other", "veto_override", True
        if "conference report" in ql:
            return "vote_type", "conference", "suspension_agree_conference_report" if "suspend" in ql else "agree_conference_report", True
        if "concur" in ql and chamber == "House":
            return "vote_type", "house_concur_senate_amdt", "suspension_concur" if "suspend" in ql else (
                "concur_with_amendment" if "with an amendment" in ql or "with amendment" in ql else "concur"), True
        if chamber == "House" and ("on passage" in ql or "suspend the rules and pass" in ql):
            return "vote_type", "house_passage", "suspension_pass" if "suspend" in ql else "passage", True
        if chamber == "Senate" and q in ("On Passage of the Bill", "On the Joint Resolution"):
            return "vote_type", "senate_passage", "passage", True
        if chamber == "Senate" and "cloture" in ql:
            if "motion to proceed" in ql:
                det = "cloture_on_motion_to_proceed"
            elif dl.startswith(VOT_AMENDMENT_DESC_PREFIXES) and not dl.startswith(VOT_BILL_TITLE_PREFIXES):
                det = "cloture_on_amendment_or_substitute"
            else:
                det = "cloture_on_bill_or_motion"
            return "vote_type", "senate_cloture", det, True
        if chamber == "Senate" and "motion to proceed" in ql:
            return "vote_type", "senate_cloture", "motion_to_proceed", True
        return "vote_type", "other", "unlabelled_passage_or_cloture_type", None
    if chamber == "House" and (("concur" in ql and "senate" in ql) or "agreeing to senate" in ql or "agreeing to the senate amendment" in ql):
        return "concurrence_supplement", "house_concur_senate_amdt", "concur_or_agree_typed_" + vt, True
    if chamber == "House" and "objections of the president" in ql:
        return "veto_override_supplement", "other", "veto_override", True
    if chamber == "Senate" and q == "On the Motion" and result == "Motion Agreed to" and dl.startswith(VOT_BILL_TITLE_PREFIXES):
        return "senate_motion_candidate", "other", "senate_motion_bill_title_agreed_possible_concurrence", None
    return None, None, None, None


def vot_stage_member_votes():
    bl = pd.read_csv(WORK / "bill_list.csv")
    ex = bl[~bl.bill_id.isin(DEAD)][["bill_id", "congress"]].drop_duplicates("bill_id").copy()
    ex["bn"] = ex.bill_id.str.split("-").str[0].map(vot_normbill)
    rcall = pd.read_csv(VOTEVIEW / "HSall_rollcalls.csv", low_memory=False)
    rc = rcall[rcall.congress.between(104, 118) & rcall.bill_number.notna()].copy()
    rc["bn"] = rc.bill_number.map(vot_normbill)
    m = ex.merge(rc, on=["congress", "bn"], how="left")
    m = m[m.rollnumber.notna()].copy()
    m["rollnumber"] = m.rollnumber.astype(int)
    m["repo_vote_type"] = m.vote_question.map(vot_vote_type)
    fv = pd.read_csv(WORK / "final_votes.csv")
    fv = fv[fv.bill_id.isin(ex.bill_id)][["bill_id", "chamber", "rollnumber"]]
    extra = fv.merge(m[["bill_id", "chamber", "rollnumber"]], how="left", indicator=True)
    extra = extra[extra._merge == "left_only"][["bill_id", "chamber", "rollnumber"]]
    if len(extra):
        e = extra.merge(ex, on="bill_id").merge(rcall, on=["congress", "chamber", "rollnumber"], how="left")
        e = e[e.date.notna()].copy()
        e["bn"] = e.bill_id.str.split("-").str[0].map(vot_normbill)
        e["repo_vote_type"] = e.vote_question.map(vot_vote_type)
        m = pd.concat([m, e[m.columns]], ignore_index=True)
    cl = [vot_classify(c, q, d, r, vt) for c, q, d, r, vt in zip(m.chamber, m.vote_question, m.vote_desc.fillna(""), m.vote_result.fillna(""), m.repo_vote_type)]
    m["included_by"] = [c[0] for c in cl]
    m["stage_label"] = [c[1] for c in cl]
    m["stage_detail"] = [c[2] for c in cl]
    m["yea_is_pro_bill"] = [c[3] for c in cl]
    inc = m[m.included_by.notna()].copy()
    inc["is_named_stage"] = inc.stage_label.isin(VOT_NAMED)
    inc = inc.sort_values(["bill_id", "date", "chamber", "rollnumber"]).reset_index(drop=True)
    T = vot_member_tables()
    rows = []
    for idx, sc, df in vot_member_rows(inc, T):
        if sc is None:
            continue
        r = inc.loc[idx]
        df = df.assign(bill_id=r.bill_id, congress=int(r.congress), chamber=r.chamber, rollnumber=int(r.rollnumber), vote_date=r.date,
                       stage_label=r.stage_label, stage_detail=r.stage_detail, is_named_stage=bool(r.is_named_stage), yea_is_pro_bill=r.yea_is_pro_bill)
        rows.append(df)
    return pd.concat(rows, ignore_index=True)


def vot_earlier_later_pairs(mv):
    mv = mv[mv.is_named_stage & (mv.yea_is_pro_bill == True) & mv.stage_label.isin(VOT_PRO)].copy()
    st = mv.drop_duplicates(["bill_id", "chamber", "rollnumber"])[["bill_id", "congress", "chamber", "rollnumber", "vote_date", "stage_label", "stage_detail"]]
    st = st.sort_values(["bill_id", "chamber", "vote_date", "rollnumber"]).copy()
    st["prev_rollnumber"] = st.groupby(["bill_id", "chamber"]).rollnumber.shift(1)
    st["prev_date"] = st.groupby(["bill_id", "chamber"]).vote_date.shift(1)
    pr = st[st.prev_rollnumber.notna()].copy()
    pr["prev_rollnumber"] = pr.prev_rollnumber.astype(int)
    pr = pr.sort_values(["congress", "chamber", "rollnumber", "prev_date", "prev_rollnumber"]).drop_duplicates(["congress", "chamber", "rollnumber"], keep="last")
    pr["cv_group"] = pr.bill_id.replace({"s1-108": "hr1-108+s1-108", "hr1-108": "hr1-108+s1-108"})
    pr["pair_id"] = pr.bill_id + "|" + pr.chamber + "|" + pr.prev_rollnumber.astype(str) + "->" + pr.rollnumber.astype(str)
    key = ["bill_id", "chamber", "rollnumber"]
    E = mv[key + ["icpsr", "yea", "party_code", "nominate_dim1"]].rename(columns={"rollnumber": "prev_rollnumber", "yea": "y_E"})
    L = mv[key + ["icpsr", "yea"]].rename(columns={"yea": "y_L"})
    d = pr[["pair_id", "bill_id", "cv_group", "chamber", "congress", "prev_rollnumber", "rollnumber", "prev_date", "vote_date"]] \
        .merge(L, on=key).merge(E, on=["bill_id", "chamber", "prev_rollnumber", "icpsr"])
    return d.sort_values(["bill_id", "chamber", "rollnumber", "icpsr"]).reset_index(drop=True)


def vot_fit(X, y, ridge=1e-6, iters=100):
    X = np.asarray(X, float); y = np.asarray(y, float); k = X.shape[1]
    b = np.zeros(k); R = ridge * np.eye(k); R[0, 0] = 0.0
    for _ in range(iters):
        eta = np.clip(X @ b, -30, 30); p = 1 / (1 + np.exp(-eta)); w = np.maximum(p * (1 - p), 1e-10)
        g = X.T @ (y - p) - R @ b; H = (X * w[:, None]).T @ X + R
        step = np.linalg.solve(H, g)
        if np.max(np.abs(step)) > 10: step *= 10 / np.max(np.abs(step))
        b += step
        if np.max(np.abs(step)) < 1e-10: break
    return b


def vot_pred(X, b):
    return 1 / (1 + np.exp(-np.clip(np.asarray(X, float) @ b, -30, 30)))


def vot_logloss_vec(y, p, eps):
    p = np.clip(np.asarray(p, float), eps, 1 - eps)
    y = np.asarray(y, float)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def vot_boot_p(a, b, g):
    gi = pd.factorize(g)[0]; K = gi.max() + 1; ds = np.bincount(gi, a - b, K); ns = np.bincount(gi, minlength=K).astype(float)
    W = boot_draws(VOT_BOOT_SEED, K, VOT_NB, weights=True)
    x = (W @ ds) / (W @ ns)
    return float(min(1, 2 * min((x <= 0).mean(), (x >= 0).mean())))


def vot_table72():
    mv = vot_stage_member_votes()
    d = vot_earlier_later_pairs(mv)
    R = mv.drop_duplicates(["bill_id", "chamber", "rollnumber"])[["bill_id", "chamber", "rollnumber", "yea_is_pro_bill", "cutpoint", "polarity"]].copy()
    R["s_raw"] = np.where(R.polarity == "+", 1.0, np.where(R.polarity == "-", -1.0, np.nan))
    hs = pd.read_csv(VOTEVIEW / "HSall_members.csv", usecols=["congress", "chamber", "icpsr", "party_code", "nominate_dim1"], low_memory=False)
    hs = hs[hs.congress.isin(CONGRESSES) & hs.chamber.isin(["House", "Senate"])]
    pm = hs.groupby(["congress", "chamber", "party_code"]).nominate_dim1.median().to_dict()
    P = d.drop_duplicates("pair_id")[["pair_id", "bill_id", "chamber", "rollnumber", "prev_rollnumber"]]
    rows = []
    for p in P.itertuples():
        late = R[(R.bill_id == p.bill_id) & (R.chamber == p.chamber) & (R.rollnumber == p.rollnumber)].iloc[0]
        early = R[(R.bill_id == p.bill_id) & (R.chamber == p.chamber) & (R.rollnumber == p.prev_rollnumber)].iloc[0]
        flip = (early.yea_is_pro_bill is not None) and (late.yea_is_pro_bill is not None) and bool(early.yea_is_pro_bill) != bool(late.yea_is_pro_bill)
        rows.append({"pair_id": p.pair_id, "c_pair": float(early.cutpoint), "s_pair": float(early.s_raw) * (-1 if flip else 1)})
    d = d.merge(pd.DataFrame(rows), on="pair_id", how="left", validate="m:1")
    m = np.array([pm.get((int(c), ch, float(pc)), np.nan) for c, ch, pc in zip(d.congress, d.chamber, d.party_code)])
    m = np.where(np.isnan(m), d.nominate_dim1, m)
    d["x1e"] = d.s_pair * (d.nominate_dim1 - d.c_pair); d["x2e"] = d.s_pair * (m - d.c_pair)
    designs = {"EC1": lambda z: np.column_stack([np.ones(len(z)), z.x1e, z.x2e]),
               "EC2": lambda z: np.column_stack([np.ones(len(z)), z.x1e, z.x2e, 2 * z.y_E - 1])}
    y = d.y_L.to_numpy(float); g = d.cv_group.to_numpy()
    Pr = {k: np.full(len(d), np.nan) for k in designs}
    for gid in pd.unique(g):
        te = g == gid; tr = ~te
        for k, f in designs.items():
            b = vot_fit(f(d[tr]), y[tr]); Pr[k][te] = vot_pred(f(d[te]), b)
    ll = {k: vot_logloss_vec(y, v, VOTE_EPS) for k, v in Pr.items()}
    ac = {k: ((v >= .5).astype(float) == y).astype(float) for k, v in Pr.items()}
    alw = (y == 1).astype(float)
    pv = {"EC1": vot_boot_p(ac["EC1"], alw, g), "EC2": vot_boot_p(ac["EC2"], ac["EC1"], g)}
    return d, ll, ac, pv


# USED IN CHAPTER 6 SECTION Earlier Votes as Information About Later Votes
def vot_ch7_earlier_votes():
    d, ll, ac, pv = need("a_t72")
    L = {k: float(v.mean()) for k, v in ll.items()}
    A = {k: float(v.mean()) for k, v in ac.items()}
    best_ll, best_ac = min(L, key=L.get), max(A, key=A.get)
    dag = lambda k, best: "†" if k == best else ""
    out("[1703] roll-call pairs", vot_n0(d.pair_id.nunique()))
    out("[1703] bills", vot_n0(d.bill_id.nunique()))
    out("[1703] member votes", vot_n0(len(d)))
    for k, (ill, iac, ip) in (("EC1", (1709, 1710, 1711)), ("EC2", (1713, 1714, 1715))):
        out(f"[{ill}] Table 6.4 {k} log loss", vot_f3(L[k]) + dag(k, best_ll))
        out(f"[{iac}] Table 6.4 {k} accuracy", vot_pct2(A[k]) + dag(k, best_ac))
        out(f"[{ip}] Table 6.4 {k} p", vot_pstars(pv[k]))
    out("[1717] accuracy without earlier vote (percent)", vot_pct1(A["EC1"]))
    out("[1717] accuracy with earlier vote (percent)", vot_pct1(A["EC2"]))
    out("[1717] log loss without earlier vote", vot_f3(L["EC1"]))
    out("[1717] log loss with earlier vote", vot_f3(L["EC2"]))


STG_CACHE = {}
STG_BAND_HI, STG_BAND_LO = 1.05, 0.95
STG_SINGLE_STATUS, STG_SINGLE_SIDE = "single_version", "none"
STG_JAC_NOT_SAME, STG_COS_RESEMBLE, STG_COS_NEAR_IDENTICAL = 0.20, 0.50, 0.92
STG_TRACKED = ("expanded", "reduced", "unchanged")


def stg_tokenize_words(text):
    return re.findall(r"[A-Za-z0-9]+", (text or "").lower())


def stg_normalize_space(s):
    return re.sub(r"\s+", " ", (s or "")).strip()


def stg_jaccard_set(a, b):
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def stg_similarity_matrix(removed_texts, added_texts):
    nr, na = len(removed_texts), len(added_texts)
    if nr == 0 or na == 0:
        return np.zeros((nr, na))
    vec = TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2), min_df=1)
    X = vec.fit_transform(list(removed_texts) + list(added_texts))
    return cosine_similarity(X[:nr], X[nr:])


def stg_extract_usc(text):
    out = set()
    for t, s in USC_RE.findall(text):
        out.add((int(t), s))
    for s, t in OFTITLE_RE.findall(text):
        out.add((int(t), s))
    return out


def stg_wc(text):
    return len(stg_tokenize_words(text))


def stg_endpoints(versions_present):
    ranked = [v for v in VERSION_ORDER if v in versions_present]
    if not ranked:
        return None, None
    return ranked[-1], ranked[0]


def stg_pid_factory(early_usc, late_usc):
    e_t = set().union(*early_usc.values()) if early_usc else set()
    l_t = set().union(*late_usc.values()) if late_usc else set()
    shared = e_t & l_t

    def pid(uscs, k):
        if not uscs:
            return f"KEY:{k}"
        for u in uscs:
            if u in shared:
                return f"USC:{u[0]}-{u[1]}"
        return f"USC:{uscs[0][0]}-{uscs[0][1]}"
    return pid


def stg_status_of(iw, ew):
    if iw and ew:
        return ("expanded", "supporter") if ew > iw * STG_BAND_HI else ("reduced", "opponent") if ew < iw * STG_BAND_LO else ("unchanged", "neutral")
    if iw and not ew:
        return ("removed", "opponent")
    return ("added", "supporter")


def stg_nh(h):
    return " ".join(stg_tokenize_words(h or ""))


def stg_bill_rows(b, g, fix=True, extra=(), survey_added=False):
    early, late = stg_endpoints(set(g.version))
    rows = []
    if early == late:
        for k in g[g.version == late].sec_label:
            rows.append(dict(bill_id=b, section_key=k, provision_id=f"KEY:{k}", status=STG_SINGLE_STATUS, side=STG_SINGLE_SIDE, print_of_label=late))
        return rows, [], []
    ge, gl = g[g.version == early], g[g.version == late]
    e_wc = {r.sec_label: stg_wc(r.text) for r in ge.itertuples()}; l_wc = {r.sec_label: stg_wc(r.text) for r in gl.itertuples()}
    e_usc = {r.sec_label: sorted(stg_extract_usc(r.text)) for r in ge.itertuples()}; l_usc = {r.sec_label: sorted(stg_extract_usc(r.text)) for r in gl.itertuples()}
    pid = stg_pid_factory(e_usc, l_usc)
    e_ids = {k: pid(u, k) for k, u in e_usc.items()}; l_ids = {k: pid(u, k) for k, u in l_usc.items()}
    ew_, lw_ = defaultdict(float), defaultdict(float)
    for k, w in e_wc.items():
        ew_[e_ids[k]] += w
    for k, w in l_wc.items():
        lw_[l_ids[k]] += w
    base = {}
    for k in sorted(set(e_ids) | set(l_ids)):
        if k in l_ids:
            p, pr = l_ids[k], late
        else:
            p, pr = e_ids[k], early
        st, sd = stg_status_of(ew_.get(p), lw_.get(p))
        base[k] = (p, st, sd, pr)
        rows.append(dict(bill_id=b, section_key=k, provision_id=p, status=st, side=sd, print_of_label=pr))
    if not fix and not survey_added:
        return rows, [], []
    e_lab, l_lab = list(ge.sec_label), list(gl.sec_label)
    e_txt = dict(zip(ge.sec_label, ge.text)); l_txt = dict(zip(gl.sec_label, gl.text))
    e_head = {k: stg_nh(h) for k, h in zip(ge.sec_label, ge.heading)}; l_head = {k: stg_nh(h) for k, h in zip(gl.sec_label, gl.heading)}

    def by_label(k):
        return (k in l_ids and k in e_ids and l_ids[k] == f"KEY:{k}" and e_ids[k] == f"KEY:{k}" and k != "FULL_TEXT" and base[k][1] in STG_TRACKED)
    pairs = [k for k in l_lab if by_label(k)]
    jac = {k: stg_jaccard_set(stg_tokenize_words(e_txt[k]), stg_tokenize_words(l_txt[k])) for k in pairs}
    low = [k for k in pairs if jac[k] < STG_JAC_NOT_SAME]
    added = [k for k in l_lab if l_ids[k] == f"KEY:{k}" and base[k][1] == "added" and k != "FULL_TEXT"] if survey_added else []
    cand = low + [k for k in extra if k in l_ids and k not in low]
    todo = cand + [k for k in added if k not in cand]
    if not todo:
        return rows, [], []
    S = stg_similarity_matrix([e_txt[k] for k in e_lab], [l_txt[k] for k in l_lab])
    ep = {k: i for i, k in enumerate(e_lab)}; lp = {k: i for i, k in enumerate(l_lab)}
    e_hcount = pd.Series(list(e_head.values())).value_counts().to_dict(); l_hcount = pd.Series(list(l_head.values())).value_counts().to_dict()

    def not_same(k):
        return (k in low and (not l_head[k] or l_head[k] != e_head[k]) and float(S[ep[k], lp[k]]) < STG_COS_RESEMBLE)

    def free(j):
        if e_ids[j] != f"KEY:{j}":
            return False, "the counterpart is identified by a Code target"
        if j in l_ids and l_ids[j] == f"KEY:{j}" and not not_same(j):
            return False, "the counterpart's own number-mate in the latest print is the same provision"
        return True, ""

    def search(k):
        col = np.array(S[:, lp[k]], float)
        if k in ep:
            col[ep[k]] = -1.0
        order = np.argsort(-col, kind="stable")
        j1 = e_lab[order[0]] if len(order) and col[order[0]] >= 0 else None
        c1 = float(col[order[0]]) if j1 is not None else np.nan
        j2 = e_lab[order[1]] if len(order) > 1 and col[order[1]] >= 0 else None
        c2 = float(col[order[1]]) if j2 is not None else np.nan
        ev = {}
        jh = jt = None
        h = l_head[k]
        if h and l_hcount.get(h, 0) == 1 and e_hcount.get(h, 0) == 1:
            js = [j for j in e_lab if e_head[j] == h and j != k]
            if len(js) == 1:
                ev["heading_twin_cosine"] = float(S[ep[js[0]], lp[k]])
                if ev["heading_twin_cosine"] >= STG_COS_RESEMBLE:
                    jh = js[0]
        if j1 is not None and c1 >= STG_COS_NEAR_IDENTICAL and not (c2 >= STG_COS_NEAR_IDENTICAL) and int(np.argmax(S[ep[j1], :])) == lp[k]:
            jt = j1
        if jh and jt and jh != jt:
            return None, None, "ambiguous", ev
        j = jh or jt
        if j is None:
            return None, None, "no counterpart or ambiguous", ev
        ok, why = free(j)
        if not ok:
            return None, None, "ambiguous: " + why, ev
        return j, ("heading identity + text resembles (>= .50)" if jh else "text near-identical (>= .92)"), "", ev

    found = {}
    for k in todo:
        if k in low and not not_same(k):
            found[k] = (None, None, "kept", {})
        else:
            found[k] = search(k)
    taken = {}
    for k in sorted([k for k in cand if found[k][0]], key=lambda k: -float(S[ep[found[k][0]], lp[k]])):
        j = found[k][0]
        if j in taken:
            found[k] = (None, None, "ambiguous: taken", found[k][3])
        else:
            taken[j] = k
    evidence, survey = [], []
    rowidx = {r["section_key"]: r for r in rows}
    for k in todo:
        j, rule, why, ev = found[k]
        rec = dict(bill_id=b, section_key=k, decision="re-matched" if j else ("kept" if why == "kept" else "unresolved"), rule=rule or why, counterpart=j)
        if j:
            st, sd = stg_status_of(e_wc[j], l_wc[k])
            rec.update(new_status=st, new_side=sd)
        if k in cand:
            evidence.append(rec)
            if fix and j:
                rowidx[k].update(status=st, side=sd, matched_early_label=j)
                if j in rowidx and rowidx[j]["print_of_label"] == early:
                    rowidx[j]["renumbered_to"] = k
        else:
            survey.append(rec)
    return rows, evidence, survey

STG_SEC_RE = re.compile(r"^(\s*)(\x60{0,2})(SEC\.|SECTION)\s+(\d+[A-Za-z]?)\.\s*(.*)$")
STG_TAG = re.compile(r"<[^>]+>"); STG_WSP = re.compile(r"\s+")
STG_GPO_HDR = re.compile(r"(?m)^\s*\[[^\]\n]*\]\s*$")
STG_PRE = re.compile(r"<pre>(.*)</pre>", re.S)
STG_LABEL_TRUNC = 24
STG_QUOTED = {"quoted-block", "quoted-content"}
STG_GPO_LINE = re.compile(r"^\s*\[[^\]\n]*\]\s*$")
STG_W = lambda s: r"\s+".join(re.escape(x) for x in s.split())
STG_CLAUSE = re.compile(r"(?:" + STG_W("Be it enacted") + "|" + STG_W("Resolved") + r")\s+" + STG_W("by the Senate and House of Representatives of the United States of America in Congress assembled")
                        + r"(?:\s*\(\s*" + STG_W("two-thirds of each House concurring therein") + r"\s*\))?\s*,?", re.I)
STG_CAL = re.compile(r"^\s*(?:Union\s+|House\s+|Private\s+|Senate\s+)?Calendar\s+No\.\s*\d+")
STG_ATT = re.compile(r"^\s*(?:Passed\s+the\s+(?:House\s+of\s+Representatives|Senate)\b|Attest:|Speaker\s+of\s+the\s+House\s+of\s+Representatives|Vice\s+President\s+of\s+the\s+United\s+States\s+and)")
STG_RULE_LINE = re.compile(r"^[\s_\-]*[_\-]{5,}[\s_\-]*$")
STG_END_ALL = re.compile(r"^\s*<all>\s*$")
STG_BODY_TAGS = {"legis-body", "resolution-body", "preamble"}


def stg_local(tag):
    return tag.split("}")[-1]


def stg_clean(s):
    return STG_WSP.sub(" ", s).strip()


def stg_print_path(bill, version, fmt):
    return DATA / "billtext" / bill / f"{version}.{fmt}"


def stg_text_units(text):
    lines = text.split("\n")
    hdr = []
    for i, l in enumerate(lines):
        m = STG_SEC_RE.match(l)
        if m:
            if (not m.group(2)) and len(m.group(1)) <= 4:
                hdr.append((i, m.group(4), m.group(5), "upper", m.group(3) == "SECTION"))
            continue
    up = [h for h in hdr if h[3] == "upper"]
    up_bounds = [h[0] for h in up] + [len(lines)]
    legacy_wc = {}
    for k, h in enumerate(up):
        legacy_wc[h[0]] = len(stg_tokenize_words(stg_normalize_space("\n".join(lines[h[0]:up_bounds[k + 1]]))))
    bounds = [h[0] for h in hdr] + [len(lines)]
    units = []
    for k, (i, num, rest, kind, is_section_word) in enumerate(hdr):
        body = stg_normalize_space("\n".join(lines[i:bounds[k + 1]]))
        heading = stg_normalize_space(rest)
        units.append(dict(order=k, line=i, num=num, kind=kind, heading=heading, text=body, wc=len(stg_tokenize_words(body)), legacy_wc=legacy_wc.get(i)))
    return units


def stg_xml_units(xml_path):
    root = ET.parse(str(xml_path)).getroot()
    units = []

    def walk(elem):
        for child in list(elem):
            ln = stg_local(child.tag)
            if ln in STG_QUOTED:
                continue
            if ln == "section":
                enum_el = next((c for c in list(child) if stg_local(c.tag) == "enum"), None)
                if enum_el is not None:
                    enum_clean = re.sub(r"[^0-9A-Za-z]+", "", stg_normalize_space("".join(enum_el.itertext())))
                    if enum_clean:
                        header_el = next((c for c in list(child) if stg_local(c.tag) == "header"), None)
                        heading = stg_normalize_space("".join(header_el.itertext())) if header_el is not None else ""
                        text = stg_normalize_space(" ".join(child.itertext()))
                        wc = len(stg_tokenize_words(text))
                        units.append(dict(order=len(units), line=None, num=enum_clean, kind="xml", heading=heading, text=text, wc=wc, legacy_wc=wc))
            walk(child)

    walk(root)
    return units


def stg_read_units_legacy(fmt, path):
    units = None
    if fmt == "xml":
        try:
            units = stg_xml_units(Path(path))
        except Exception:
            units = None
        if units:
            return units
        units = None
    raw = Path(path).read_text(encoding="utf-8", errors="ignore")
    m = STG_PRE.search(raw)
    text = m.group(1) if m else html.unescape(STG_TAG.sub("", raw))
    units = stg_text_units(text)
    if units:
        return units
    return None


def stg_assign_keys_legacy(units):
    out, pos = {}, []
    for u in units:
        if u["legacy_wc"] is None:
            continue
        k = f"SEC_{u['num']}"
        if k not in out:
            pos.append(k)
        if k not in out or u["legacy_wc"] > out[k]["legacy_wc"]:
            out[k] = u
    return [(k, out[k]) for k in pos]


def stg_full_text_row(path):
    raw = Path(path).read_text(encoding="utf-8", errors="ignore")
    t = html.unescape(STG_TAG.sub("", raw))
    t = STG_GPO_HDR.sub("", t)
    return stg_clean(t)[:200000]


def stg_rows_for_print_legacy(bill, version, fmt, path):
    units = stg_read_units_legacy(fmt, path)
    rows = []
    if units is None:
        body = stg_full_text_row(path)
        if body:
            rows.append(dict(bill_id=bill, version=version, fmt=fmt, seq=0, sec_label="FULL_TEXT", char_len=len(body), heading=(" ".join(body.split()[:12]))[:200], text=body))
        return rows
    for seq, (label, u) in enumerate(stg_assign_keys_legacy(units)):
        body = u["text"]
        if not body:
            continue
        heading = u["heading"] or " ".join(body.split()[:12])
        rows.append(dict(bill_id=bill, version=version, fmt=fmt, seq=seq, sec_label=str(label)[:STG_LABEL_TRUNC], char_len=len(body), heading=heading[:200], text=body))
    return rows


def stg_legislative_text(fmt, path):
    path = Path(path)
    if fmt == "xml":
        try:
            root = ET.parse(path).getroot()
        except Exception:
            root = None
        if root is not None and any(stg_local(c.tag) in STG_BODY_TAGS for c in root):
            body = []
            for c in root:
                t = stg_clean("".join(c.itertext()))
                if stg_local(c.tag) in STG_BODY_TAGS:
                    body.append(t)
            return stg_clean(" ".join(body))
    raw = path.read_text(encoding="utf-8", errors="ignore")
    text = html.unescape(STG_TAG.sub("", raw))
    m = STG_CLAUSE.search(text)
    rest = text[m.end():] if m else text
    body, lines = [], rest.split("\n")
    i = 0
    while i < len(lines):
        ln = lines[i]
        if STG_CAL.match(ln) or STG_ATT.match(ln):
            break
        if STG_END_ALL.match(ln) or STG_GPO_LINE.match(ln) or STG_RULE_LINE.match(ln):
            pass
        else:
            body.append(ln)
        i += 1
    return stg_clean(" ".join(body))


def stg_bills90():
    bl = pd.read_csv(WORK / "bill_list.csv")
    return [b for b in bl.bill_id if b not in DEAD]


def stg_recut():
    return sorted(pd.read_csv(WORK / "recut_bills.csv").bill_id)


def stg_sections_raw():
    if "sec_raw" not in STG_CACHE:
        STG_CACHE["sec_raw"] = pd.read_parquet(WORK / "sections.parquet")
    return STG_CACHE["sec_raw"]


def stg_sections_final():
    if "sec_final" in STG_CACHE:
        return STG_CACHE["sec_final"]
    old = stg_sections_raw()
    aff = stg_recut()
    pm = pd.read_csv(WORK / "print_manifest.csv").set_index(["bill_id", "version"])
    ftb = sorted({b for b, g in old.groupby("bill_id") if "FULL_TEXT" in set(g[g.version.isin(stg_endpoints(set(g.version)))].sec_label) and b not in aff})
    mod = old.copy()
    hit = mod.bill_id.isin(ftb) & (mod.sec_label == "FULL_TEXT")
    mod.loc[hit, "text"] = [stg_legislative_text(f, stg_print_path(b, v, pm.loc[(b, v), "format"])) for b, v, f in zip(mod[hit].bill_id, mod[hit].version, mod[hit].fmt)]
    STG_CACHE["sec_final"] = mod
    return mod


def stg_sections_legacy_recut():
    if "sec_legacy" in STG_CACHE:
        return STG_CACHE["sec_legacy"]
    pm = pd.read_csv(WORK / "print_manifest.csv")
    rows = []
    for r in pm[pm.bill_id.isin(stg_recut())].itertuples():
        rows.extend(stg_rows_for_print_legacy(r.bill_id, r.version, r.format, stg_print_path(r.bill_id, r.version, r.format)))
    old = pd.DataFrame(rows)
    STG_CACHE["sec_legacy"] = old
    return old


def stg_renumbering_lists():
    if "renum_lists" in STG_CACHE:
        return STG_CACHE["renum_lists"]
    sec = stg_sections_raw(); aff = stg_recut(); bills = stg_bills90(); legacy = stg_sections_legacy_recut()
    s184 = set()
    for b in aff:
        _, e, _ = stg_bill_rows(b, legacy[legacy.bill_id == b], fix=True, survey_added=True)
        s184 |= {(x["bill_id"], x["section_key"]) for x in e}
    scr_c = set()
    for b in aff:
        _, e, _ = stg_bill_rows(b, sec[sec.bill_id == b], fix=True)
        scr_c |= {(x["bill_id"], x["section_key"]) for x in e}
    extra = {}
    for b, s in sorted((b, s) for (b, s) in s184 if (b, s) not in scr_c):
        extra.setdefault(b, []).append(s)
    m296 = {}
    for b in bills:
        g = sec[sec.bill_id == b]
        _, _, sv = stg_bill_rows(b, g, fix=True, extra=extra.get(b, ()) if b in aff else (), survey_added=True)
        for x in sv:
            if x["decision"] == "re-matched":
                m296[(b, x["section_key"])] = (x["counterpart"], x["new_status"])
    STG_CACHE["renum_lists"] = (extra, m296)
    return extra, m296

STG_MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
STG_DATE_RE = re.compile(rf"\b({STG_MONTHS})\s+(\d{{1,2}}),\s+(\d{{4}})\b")
STG_ACTION_KEYS = [
    ("introduced", r"introduced the following|introduced|Introduced in"),
    ("reported", r"Reported|reported (?:adversely|favorably|with|without|the following|an original|by)|Committed to the Committee of the Whole"),
    ("received", r"Received|Read twice|Read the first time|read twice"),
    ("calendar", r"(?i:placed on the calendar)|Ordered to be placed on the calendar"),
    ("passed", r"Resolved, That the bill|Resolved, That the joint resolution|Amendment: That the bill|Amendment: That the joint|do pass|passed the Senate|passed the House|Passed the"),
    ("referred", r"referred to the Committee|Referred to the Committee"),
]
STG_HEADER_END = re.compile(r"Be it enacted|Be it resolved|Resolved by the|Resolved,\s+That|AMENDMENT:\s+That|Strike all after the enacting clause|That the following sums", re.I)
STG_CHAMBER_LINE = re.compile(r"IN THE (?:HOUSE OF REPRESENTATIVES|SENATE OF THE UNITED STATES)", re.I)


def stg_mkdate(mm):
    import datetime as dt
    try:
        return dt.datetime.strptime(f"{mm.group(1)} {mm.group(2)} {mm.group(3)}", "%B %d %Y").date()
    except Exception:
        return None


def stg_kind(desc):
    d = desc or ""
    for k, pat in STG_ACTION_KEYS:
        if re.search(pat, d):
            return k
    return "other"


def stg_scan_text_header(head):
    head = re.sub(r"\s+", " ", head)
    m = STG_HEADER_END.search(head)
    if m:
        head = head[: m.start() + 60]
    cm = STG_CHAMBER_LINE.search(head)
    start = cm.start() if cm else 0
    acts = []
    pos = [(m.start(), stg_mkdate(m)) for m in STG_DATE_RE.finditer(head) if m.start() >= start]
    if not pos:
        pos = [(m.start(), stg_mkdate(m)) for m in STG_DATE_RE.finditer(head)]
    for i, (p, d) in enumerate(pos):
        nxt = pos[i + 1][0] if i + 1 < len(pos) else len(head)
        seg = re.sub(r"\s+", " ", head[p:nxt]).strip()
        acts.append({"date": d, "desc": seg[:300], "kind": stg_kind(seg)})
    return acts


def stg_parse_print_header(path):
    import datetime as dt
    raw = path.read_text(errors="ignore")
    if path.suffix == ".xml":
        out = {"dc_date": None, "action_dates": []}
        m = re.search(r"<dc:date>([^<]+)", raw); out["dc_date"] = m.group(1).strip() if m else None
        form = raw.split("<legis-body", 1)[0][:60000]
        form_txt = re.sub(r"<[^>]+>", " ", form)
        for mdate in re.finditer(r'<action-date[^>]*?(?:date="(\d{8})")?[^>]*>([^<]*)</action-date>\s*<action-desc>(.*?)</action-desc>', form, flags=re.S):
            d8, dtxt, desc = mdate.group(1), mdate.group(2), re.sub(r"<[^>]+>", " ", mdate.group(3))
            d = None
            if d8:
                d = dt.date(int(d8[:4]), int(d8[4:6]), int(d8[6:]))
            else:
                mm = STG_DATE_RE.search(dtxt); d = stg_mkdate(mm) if mm else None
            out["action_dates"].append({"date": d, "desc": re.sub(r"\s+", " ", desc).strip()[:300], "kind": stg_kind(desc)})
        if not out["action_dates"]:
            out["action_dates"] = stg_scan_text_header(form_txt)
        return out
    txt = re.sub(r"<[^>]+>", "", raw)
    mend = STG_HEADER_END.search(txt[:60000])
    head = txt[: mend.start() + 60] if mend else txt[:20000]
    return {"dc_date": None, "action_dates": stg_scan_text_header(head)}


def stg_version_dates(bills):
    vrows = []
    for b in bills:
        d = DATA / "billtext" / b
        if not d.exists():
            continue
        for f in sorted(d.iterdir()):
            if f.suffix not in (".xml", ".htm"):
                continue
            h = stg_parse_print_header(f)
            dates = [a for a in h["action_dates"] if a["date"]]
            rec = dict(bill_id=b, version=f.stem, dc_date=h["dc_date"], date_introduced=None, date_reported=None, date_received=None, date_calendar=None, date_passed=None, date_last=None)
            for a in dates:
                k = a["kind"]
                if k == "introduced" and rec["date_introduced"] is None: rec["date_introduced"] = a["date"]
                elif k == "referred" and rec["date_introduced"] is None: rec["date_introduced"] = a["date"]
                elif k == "reported": rec["date_reported"] = a["date"] if rec["date_reported"] is None else max(rec["date_reported"], a["date"])
                elif k == "received": rec["date_received"] = a["date"] if rec["date_received"] is None else rec["date_received"]
                elif k == "calendar": rec["date_calendar"] = a["date"]
                elif k == "passed": rec["date_passed"] = a["date"]
            if dates: rec["date_last"] = max(a["date"] for a in dates)
            if f.stem in ("rh", "rs") and rec["date_reported"] is None and dates:
                cand = max(a["date"] for a in dates)
                if rec["date_introduced"] is None or cand > rec["date_introduced"]: rec["date_reported"] = cand
            vrows.append(rec)
    V = pd.DataFrame(vrows)
    for c in [c for c in V.columns if c.startswith("date_")]:
        V[c] = [str(x) if x is not None else None for x in V[c]]
    return V


def stg_origin_chamber(bill_id):
    return "House" if bill_id.startswith("h") else "Senate"


STG_TL_ORDER_H = {"ih": 0, "rh": 1, "eh": 2, "rfs": 3, "pcs": 3, "rds": 3, "cps": 3, "eas": 4, "eah": 4, "enr": 5}
STG_TL_ORDER_S = {"is": 0, "rs": 1, "pcs": 1, "cps": 1, "rds": 1, "es": 2, "rfh": 3, "eah": 4, "eas": 4, "enr": 5}
STG_TL_STAGE = {(0, 1): "committee", (1, 2): "origin_floor", (0, 2): "origin_floor_no_report", (2, 3): "receipt_other_chamber", (3, 4): "second_chamber", (2, 4): "second_chamber", (4, 5): "resolution",
                (2, 5): "second_chamber_and_resolution", (3, 5): "second_chamber_and_resolution", (1, 5): "floor_to_enrollment_direct", (0, 5): "floor_to_enrollment_direct", (1, 3): "receipt_other_chamber",
                (1, 4): "second_chamber", (0, 3): "receipt_other_chamber", (0, 4): "second_chamber", (3, 3): "receipt_other_chamber", (1, 1): "committee_reprint", (4, 4): "second_chamber_reprint"}
STG_TL_GATE = {"calendar_no_report": 0, "committee": 1, "origin_floor": 1, "origin_floor_no_report": 1, "second_chamber": 1, "resolution": 1, "second_chamber_and_resolution": 1,
               "floor_to_enrollment_direct": 1, "receipt_other_chamber": 0, "committee_reprint": 0, "second_chamber_reprint": 0}


def stg_tl_norm(t):
    return re.sub(r"\s+", " ", (t or "")).strip()


def stg_textlinks(secs, V, bills):
    secs = secs[secs.sec_label != "FULL_TEXT"]
    rows = []
    for b in bills:
        sb = secs[secs.bill_id == b]
        if not len(sb): continue
        order = STG_TL_ORDER_H if stg_origin_chamber(b) == "House" else STG_TL_ORDER_S
        vers = [v for v in sb.version.unique() if v in order]
        vd = V[V.bill_id == b].set_index("version")
        def vkey(v):
            d = None
            if v in vd.index:
                for c in ("date_passed", "date_reported", "date_calendar", "date_received", "date_introduced", "date_last", "dc_date"):
                    if pd.notna(vd.loc[v, c]): d = str(vd.loc[v, c]); break
            return (order[v], d or "9999")
        vers = sorted(vers, key=vkey)
        texts = {v: sb[sb.version == v].sort_values("seq") for v in vers}
        kept, prev_full_n = [], None
        for v in vers:
            n = len(texts[v])
            if v in ("eas", "eah"):
                if prev_full_n is None or n < 0.8 * prev_full_n:
                    continue
            kept.append(v); prev_full_n = n
        vers = kept
        for i in range(len(vers) - 1):
            va, vb = vers[i], vers[i + 1]
            A, B = texts[va], texts[vb]
            if not len(A) or not len(B): continue
            stage = STG_TL_STAGE.get((order[va], order[vb]), f"{va}->{vb}")
            if stage == "committee" and vb in ("pcs", "cps", "rds"): stage = "calendar_no_report"
            docs = [stg_tl_norm(t) for t in A.text] + [stg_tl_norm(t) for t in B.text]
            try:
                X = TfidfVectorizer(min_df=1).fit_transform(docs)
                S = cosine_similarity(X[:len(A)], X[len(A):])
            except ValueError:
                S = np.zeros((len(A), len(B)))
            la, lb = list(A.sec_label), list(B.sec_label)
            idx_b = {l: j for j, l in enumerate(lb)}
            ta, tb = [stg_tl_norm(t) for t in A.text], [stg_tl_norm(t) for t in B.text]
            claimed = {}
            rec = []
            for ii, l in enumerate(la):
                j = idx_b.get(l)
                same_cos = float(S[ii, j]) if j is not None else np.nan
                best_j = int(np.argmax(S[ii])) if S.shape[1] else None; best = float(S[ii, best_j]) if best_j is not None else 0.0
                rec.append(dict(ii=ii, j_same=j, same_cos=same_cos, best_j=best_j, best=best, status=None, j_link=None))
            for r in rec:
                ii, j = r["ii"], r["j_same"]
                if j is not None:
                    if ta[ii] == tb[j]: r["status"], r["j_link"] = "unchanged", j
                    elif r["same_cos"] >= 0.92: r["status"], r["j_link"] = "modified", j
                    elif r["same_cos"] >= 0.50: r["status"], r["j_link"] = "modified_major", j
                    if r["j_link"] is not None: claimed[j] = ii
            pend = [r for r in rec if r["j_link"] is None]
            cand = []
            for r in pend:
                for j in range(S.shape[1]):
                    if j not in claimed and S[r["ii"], j] >= 0.92: cand.append((float(S[r["ii"], j]), r["ii"], j))
            cand.sort(reverse=True); used_i = set()
            for c, ii, j in cand:
                if ii in used_i or j in claimed: continue
                rec[ii]["status"], rec[ii]["j_link"] = "renumbered", j; claimed[j] = ii; used_i.add(ii)
            for r in rec:
                if r["j_link"] is not None: continue
                if r["best"] >= 0.92: r["status"], r["j_link"] = "merged", r["best_j"]
                elif r["best"] >= 0.80: r["status"], r["j_link"] = "ambiguous", r["best_j"]
                elif r["j_same"] is not None: r["status"] = "label_reused"
                else: r["status"] = "removed"
            for r in rec:
                ii = r["ii"]; j = r["j_link"]
                wa = len(ta[ii].split()); wb = len(tb[j].split()) if j is not None else 0
                st = r["status"]
                rows.append(dict(bill_id=b, transition=f"{va}->{vb}", stage=stage, from_version=va, to_version=vb, transition_index=i, sec_label_from=la[ii], sec_label_to=(lb[j] if j is not None else None),
                                 status=st, cosine_link=(float(S[ii, j]) if j is not None else np.nan), words_from=wa, words_to=wb,
                                 survived_strict=int(st in ("unchanged", "modified", "renumbered")), survived_broad=int(st in ("unchanged", "modified", "renumbered", "modified_major", "merged", "ambiguous")),
                                 removed=int(st in ("removed", "label_reused")), ambiguous=int(st == "ambiguous"), n_sections_from=len(la), n_sections_to=len(lb), is_gate=STG_TL_GATE.get(stage, 1)))
    Tdf = pd.DataFrame(rows)
    bt = Tdf.groupby(["bill_id", "transition"]).agg(bill_transition_broad_share=("survived_broad", "mean"), n_from=("n_sections_from", "first"), n_to=("n_sections_to", "first")).reset_index()
    bt["vehicle_swap"] = ((bt.bill_transition_broad_share < 0.10) & (bt.n_to >= 2)).astype(int)
    Tdf = Tdf.merge(bt[["bill_id", "transition", "vehicle_swap"]], on=["bill_id", "transition"], how="left")
    return Tdf

STG_ORDER_H = ["ih", "rh", "eh", "rfs", "rds", "pcs", "rs", "cps", "eas", "eah", "enr"]
STG_ORDER_S = ["is", "rs", "pcs", "cps", "es", "rfh", "rhs", "rh", "eah", "eas", "enr"]
STG_STD = {"committee": "committee-reported", "origin_floor": "first-chamber passed", "origin_floor_no_report": "first-chamber passed (no report)", "calendar_no_report": "first-chamber calendar (no report)",
           "receipt_other_chamber": "second-chamber received/calendar", "second_chamber": "second-chamber amended/passed", "second_chamber_reprint": "second-chamber reprint",
           "second_chamber_and_resolution": "second-chamber passed + resolution (one print)", "resolution": "bicameral resolution / enrolled", "second_chamber_committee": "second-chamber committee",
           "resolution_amendment_exchange": "bicameral resolution / amendment exchange", "other": "other"}


def stg_code_stage(b, a, c):
    o = stg_origin_chamber(b); eng_o = "eh" if o == "House" else "es"; eng_2 = "eas" if o == "House" else "eah"
    if c in ("rh", "rs"): return "committee"
    if c == eng_o: return "origin_floor" if a in ("rh", "rs") else "origin_floor_no_report"
    if c in ("pcs", "rfs", "rfh", "rds", "rhs", "cps"): return "receipt_other_chamber"
    if c == eng_2: return "second_chamber"
    if c in ("rs", "rh"): return "second_chamber_committee"
    if c in ("eah", "eas"): return "resolution_amendment_exchange"
    if c == "enr": return "resolution"
    return "other"


def stg_prints(sec_all, tl, pred):
    BILLS = sorted(pred.bill_id.unique())
    cat = pred.drop_duplicates("bill_id").set_index("bill_id").category
    sec = sec_all[["bill_id", "version", "sec_label", "is_canon"]]; sec = sec[sec.bill_id.isin(BILLS)]
    canon = {b: g[g.is_canon].version.iloc[0] for b, g in sec.groupby("bill_id")}
    pt = tl.drop_duplicates(["bill_id", "from_version", "to_version"]).set_index(["bill_id", "from_version", "to_version"])
    rows, trans = [], []
    for b in BILLS:
        ORD = STG_ORDER_S if b.startswith("s") else STG_ORDER_H
        vers = sorted(set(sec[sec.bill_id == b].version), key=lambda v: ORD.index(v) if v in ORD else 99)
        df = pd.DataFrame(dict(bill_id=b, version=vers))
        cv = canon[b]; ci = int(df.index[df.version == cv][0]) if (df.version == cv).any() else len(df) - 1
        df = df.iloc[:ci + 1].copy(); df["seq"] = range(len(df)); df["n_prints"] = len(df); df["category"] = cat[b]
        rows.append(df)
        for i in range(len(df) - 1):
            a, c = df.version.iloc[i], df.version.iloc[i + 1]; key = (b, a, c)
            if key in pt.index: st, vs = pt.loc[key].stage, int(pt.loc[key].vehicle_swap)
            else: st, vs = stg_code_stage(b, a, c), 0
            trans.append(dict(bill_id=b, transition_index=i, from_version=a, to_version=c, raw_stage=st, standardized_stage=STG_STD.get(st, st), panel_vehicle_swap=vs))
    return pd.concat(rows, ignore_index=True), pd.DataFrame(trans)


def stg_band(iw, ew):
    if iw and ew: return "expanded" if ew > iw * STG_BAND_HI else "reduced" if ew < iw * STG_BAND_LO else "unchanged"
    if iw and not ew: return "removed"
    return "added"


STG_CODE_A = {"expanded": 1.0, "added": 1.0, "unchanged": 0.5, "reduced": 0.0, "removed": 0.0}
STG_HIGH = {"unchanged", "modified", "modified_major", "renumbered"}; STG_UNC = {"ambiguous", "merged"}


def stg_panel(sec_all, PR, TR, panel, pred, renum, M296, EXTRA, bills=None):
    BILLS = sorted(PR.bill_id.unique()) if bills is None else bills
    sec = sec_all[["bill_id", "version", "sec_label", "heading", "text"]]; sec = sec[sec.bill_id.isin(BILLS)]
    pred = pred.set_index(["bill_id", "section_key"])
    rows, merge_rows = [], []
    for b in BILLS:
        pb = PR[PR.bill_id == b].sort_values("seq"); P = list(pb.version); NP = len(P)
        sb = sec[sec.bill_id == b]
        W = {v: {r.sec_label: stg_wc(r.text) for r in sb[sb.version == v].itertuples()} for v in P}
        U = {v: {r.sec_label: sorted(stg_extract_usc(r.text)) for r in sb[sb.version == v].itertuples()} for v in P}

        def own_rule(early, late):
            pid = stg_pid_factory(U[early], U[late]); e_ids = {k: pid(u, k) for k, u in U[early].items()}; l_ids = {k: pid(u, k) for k, u in U[late].items()}
            ew_, lw_ = defaultdict(float), defaultdict(float); ek_ = defaultdict(list)
            for k, w in W[early].items(): ew_[e_ids[k]] += w; ek_[e_ids[k]].append(k)
            for k, w in W[late].items(): lw_[l_ids[k]] += w
            return dict(l_ids=l_ids, e_ids=e_ids, ek=ek_, st_late={k: stg_band(ew_.get(l_ids[k]), lw_.get(l_ids[k])) for k in l_ids}, removed_share=(float(np.mean([not lw_.get(e_ids[k]) for k in e_ids])) if e_ids else np.nan))
        pn_all = panel[panel.bill_id == b]
        pred_map, succ_map, subst = {}, {}, {}
        for i in range(NP - 1):
            a, c = P[i], P[i + 1]; pn = pn_all[(pn_all.from_version == a) & (pn_all.to_version == c)]; own = own_rule(a, c)
            tr = TR[(TR.bill_id == b) & (TR.transition_index == i)].iloc[0]
            subst[i] = bool((own["removed_share"] == own["removed_share"] and own["removed_share"] >= .5) or tr.panel_vehicle_swap == 1)
            cand = defaultdict(list)
            for r in pn.itertuples():
                if isinstance(r.sec_label_to, str) and r.status in STG_HIGH | STG_UNC: cand[r.sec_label_to].append((r.status, r.sec_label_from, float(r.cosine_link) if pd.notna(r.cosine_link) else np.nan))
            pr = {}
            for lb in W[c]:
                cc = cand.get(lb, [])
                if cc:
                    cc = sorted(cc, key=lambda z: (-(z[0] in STG_HIGH), -(z[2] if z[2] == z[2] else 0))); st, la, cs = cc[0]
                    pr[lb] = (la, "high" if st in STG_HIGH and len(cc) == 1 else "uncertain", f"panel:{st}" + (";merged_from_%d" % len(cc) if len(cc) > 1 else "")); continue
                p = own["l_ids"][lb]; froms = own["ek"].get(p, [])
                if froms:
                    froms = sorted(froms); same = lb in froms
                    pr[lb] = (lb if same else froms[0], ("uncertain" if len(pn) else ("label_continuity_no_panel" if same else "uncertain")), ("code_bridge:" if p.startswith("USC") else "label_bridge:") + p + (";group_of_%d" % len(froms) if len(froms) > 1 else ""))
                else: pr[lb] = (None, "n/a", "added_at_print")
            su = {}
            for lb, (la, conf, note) in pr.items():
                if la is not None: su.setdefault(la, []).append((lb, conf, note))
            pred_map[i], succ_map[i] = pr, su
        canon = P[-1]; chains, reached = [], set()
        for lc in sorted(W[canon]):
            labs, conf, note, l = {canon: lc}, {}, {canon: "canonical label"}, lc
            for i in range(NP - 2, -1, -1):
                la, cf, n = pred_map[i].get(l, (None, "n/a", "added_at_print"))
                if la is None: break
                labs[P[i]] = la; conf[i] = cf; note[P[i]] = n; l = la
            chains.append(dict(anchor="canonical", chain_id=f"{b}|C:{lc}", labels=labs, conf=conf, note=note)); reached.update((v, x) for v, x in labs.items())
        for le in sorted(W[P[0]]):
            if (P[0], le) in reached or NP == 1: continue
            labs, conf, note, l = {P[0]: le}, {}, {P[0]: "earliest label"}, le
            for i in range(NP - 1):
                s = succ_map[i].get(l, [])
                if not s: break
                s = sorted(s, key=lambda z: (z[1] != "high", z[0])); lb, cf, n = s[0]; labs[P[i + 1]] = lb; conf[i] = cf; note[P[i + 1]] = n; l = lb
            if canon in labs: continue
            chains.append(dict(anchor="earliest", chain_id=f"{b}|E:{le}", labels=labs, conf=conf, note=note))
        OWN = {v: own_rule(P[0], v) for v in P[1:]}
        if renum == "A" and NP > 1:
            gb = sec[sec.bill_id == b]
            for v in P[1:]:
                g2 = gb[gb.version.isin([P[0], v])].copy(); g2["version"] = g2.version.map({P[0]: "ih", v: "enr"})
                ex = [k for k in EXTRA.get(b, ()) if OWN[v]["st_late"].get(k) == "added"]
                rr, _ev, _sv = stg_bill_rows(b, g2, fix=True, extra=ex, survey_added=True)
                got = {r["section_key"]: r for r in rr if r["print_of_label"] == "enr"}
                assert set(got) == set(OWN[v]["st_late"]), (b, v)
                for k, r in got.items():
                    if isinstance(r.get("matched_early_label"), str) and r["matched_early_label"]:
                        OWN[v]["st_late"][k] = r["status"]
                    else: assert r["status"] == OWN[v]["st_late"][k], (b, v, k, r["status"], OWN[v]["st_late"][k])
                for sv in _sv:
                    if sv["decision"] != "re-matched": continue
                    k = sv["section_key"]; assert OWN[v]["st_late"][k] == "added", (b, v, k)
                    OWN[v]["st_late"][k] = sv["new_status"]
            for (bb, k), (j, st) in M296.items():
                if bb != b: continue
                cur = OWN[canon]["st_late"][k]
                assert cur in ("added", st), (b, k, cur, st)
                OWN[canon]["st_late"][k] = st
            byid = {c_["chain_id"]: c_ for c_ in chains}; drop_ids = set()
            for c_ in chains:
                if c_["anchor"] != "canonical": continue
                lc_ = c_["labels"][canon]
                if (b, lc_) not in M296: continue
                j = M296[(b, lc_)][0]; fi = min(P.index(v_) for v_ in c_["labels"]); eid = f"{b}|E:{j}"
                if P[0] in c_["labels"]: continue
                if eid not in byid: continue
                e_ = byid[eid]; la = max(P.index(v_) for v_ in e_["labels"])
                if la >= fi: continue
                c_["labels"].update(e_["labels"]); c_["conf"].update(e_["conf"]); c_["note"].update(e_["note"])
                if la == fi - 1: c_["conf"][la] = "uncertain"
                c_["note"][P[fi]] = c_["note"].get(P[fi], "") + ";renumbered_296_A:" + j; drop_ids.add(eid)
                merge_rows.append(dict(bill_id=b, label=lc_, counterpart=j, decision="merged", counterpart_last_print=la, canonical_first_print=fi, gap_prints=fi - la - 1))
            chains = [c_ for c_ in chains if c_["chain_id"] not in drop_ids]
        meta = pb.iloc[0]
        for ch in chains:
            labs = ch["labels"]; first = next(v for v in P if v in labs); lc = labs.get(canon); bench = lc is not None and (b, lc) in pred.index
            chain_conf = "high" if all(c in ("high",) for c in ch["conf"].values()) else ("label_continuity_no_panel" if ch["conf"] and all(c in ("high", "label_continuity_no_panel") for c in ch["conf"].values()) else "uncertain")
            e_lab = labs.get(P[0]); prev = None
            for j, v in enumerate(P):
                present = v in labs; l = labs.get(v)
                trj = TR[(TR.bill_id == b) & (TR.transition_index == j - 1)]
                r = dict(bill_id=b, category=meta.category, n_prints=NP, chain_id=ch["chain_id"], anchor=ch["anchor"], canonical_key=lc, benchmark_available=bench, chain_identity_confidence=chain_conf,
                         seq=j, version=v, present=present, label=l, link_confidence_from_prior=(ch["conf"].get(j - 1) if present and j > 0 and P[j - 1] in labs else None), link_note=(ch["note"].get(v) if present else None),
                         standardized_stage_into=(trj.standardized_stage.iloc[0] if j > 0 else None), wholesale_substitution_into=(subst[j - 1] if j > 0 else None))
                if present:
                    sA = "unchanged" if j == 0 else OWN[v]["st_late"].get(l)
                    mech = "baseline" if j == 0 else ("addition" if prev is None else {"expanded": "expansion", "reduced": "contraction", "unchanged": "no_textual_change"}[stg_band(W[P[j - 1]][prev], W[v][l])])
                    r.update(status_A=sA, o_A=STG_CODE_A[sA], mechanism_from_prior=mech)
                else:
                    r.update(status_A=None, o_A=np.nan, mechanism_from_prior=("removal" if prev is not None else ("absent" if j < P.index(first) else "absent_after_removal")))
                if bench:
                    pf = pred.loc[(b, lc)]; r.update(bdm_scs=pf.scs, weighted_median=pf.weighted_median)
                rows.append(r); prev = l if present else None
    D = pd.DataFrame(rows)
    D = D.sort_values(["bill_id", "chain_id", "seq"]).reset_index(drop=True)
    prev_present = D.groupby("chain_id").present.shift(1).fillna(False).astype(bool)
    D["row_kind"] = np.select([~D.present, D.seq == 0, prev_present], ["absent", "baseline_print", "continuing"], "entry")
    return D, pd.DataFrame(merge_rows, columns=["bill_id", "label", "counterpart", "decision", "counterpart_last_print", "canonical_first_print", "gap_prints"])

STG_STAGE_ORDER = ["committee-reported", "first-chamber calendar (no report)", "first-chamber passed", "first-chamber passed (no report)",
                   "second-chamber received/calendar", "second-chamber reprint", "second-chamber amended/passed",
                   "second-chamber passed + resolution (one print)", "bicameral resolution / amendment exchange", "bicameral resolution / enrolled"]
STG_BENCH = {"BDM_product": "bdm_product"}
STG_STAGES_J6 = ["second-chamber amended/passed", "committee-reported", "first-chamber passed (no report)", "first-chamber passed", "bicameral resolution / enrolled"]
STG_PRINTS = ["ih", "rh", "eh", "pcs", "eas", "enr"]


def stg_key(pred_product):
    T = pd.read_csv(WORK / "outcome_rows.csv").set_index(K)
    rows = []
    for b, s in zip(pred_product.bill_id, pred_product.section_key):
        st = T.loc[(b, s), "status"] if (b, s) in T.index else "single_version"
        rows.append(dict(bill_id=b, section_key=s, status=st, rule_free=st in ("expanded", "unchanged", "reduced")))
    return pd.DataFrame(rows)


def stg_load(D, pred_product, key):
    P = D.rename(columns={"bdm_scs": "bdm_mention", "weighted_median": "wm_mention"})
    pp = pred_product.rename(columns={"section_key": "canonical_key", "scs": "bdm_product", "weighted_median": "wm_product"})[["bill_id", "canonical_key", "bdm_product", "wm_product"]]
    P = P.merge(pp, on=["bill_id", "canonical_key"], how="left")
    Kd = key.rename(columns={"section_key": "canonical_key"})
    P = P.merge(Kd[["bill_id", "canonical_key", "status", "rule_free"]], on=["bill_id", "canonical_key"], how="left")
    first_seq = P[P.benchmark_available & P.present].groupby("chain_id").seq.min()
    P["chain_first_seq"] = P.chain_id.map(first_seq)
    return P


def stg_prepare(P0, sample):
    P = P0.copy()
    keep = P.benchmark_available.copy()
    if sample in ("RF_key", "RF_strict", "RF_strict_noadded"):
        keep &= P.rule_free.fillna(False).astype(bool)
    if sample in ("RF_strict", "RF_strict_noadded"):
        keep &= (P.chain_first_seq == 0)
    P["benchmark_available"] = keep
    P.loc[~P.benchmark_available, ["bdm_product", "wm_product"]] = np.nan
    for b, c in STG_BENCH.items():
        P[f"D_{b}"] = (P[c] - P.o_A).abs()
        if sample == "RF_strict_noadded":
            P.loc[P.status_A == "added", f"D_{b}"] = np.nan
    P = P.sort_values(["bill_id", "chain_id", "seq"]).reset_index(drop=True)
    P["prev_present"] = P.groupby("chain_id").present.shift(1).astype("boolean").fillna(False).astype(bool)
    P["prev_label"] = P.groupby("chain_id").label.shift(1)
    for b in STG_BENCH:
        P[f"Dprev_{b}"] = P.groupby("chain_id")[f"D_{b}"].shift(1)
    return P


def stg_transitions(P):
    T = P[P.seq > 0]
    recs = []
    for (bill, seq), g in T.groupby(["bill_id", "seq"], sort=True):
        stage = g.standardized_stage_into.dropna().iloc[0] if g.standardized_stage_into.notna().any() else None
        if stage is None:
            continue
        cont = g[g.present & g.prev_present]; ent = g[g.present & ~g.prev_present]
        rec = dict(bill_id=bill, seq=int(seq), stage=stage)
        for b in STG_BENCH:
            cb = cont[cont.benchmark_available & cont[f"D_{b}"].notna() & cont[f"Dprev_{b}"].notna()]; eb = ent[ent.benchmark_available & ent[f"D_{b}"].notna()]
            rec[f"{b}__n_c"] = len(cb); rec[f"{b}__n_e"] = len(eb)
            rec[f"{b}__sum_Dc_prev"] = cb[f"Dprev_{b}"].sum(); rec[f"{b}__sum_Dc_now"] = cb[f"D_{b}"].sum(); rec[f"{b}__sum_De"] = eb[f"D_{b}"].sum()
            rec[f"{b}__n_farther"] = int((cb[f"D_{b}"] > cb[f"Dprev_{b}"]).sum()); rec[f"{b}__n_closer"] = int((cb[f"D_{b}"] < cb[f"Dprev_{b}"]).sum())
        recs.append(rec)
    return pd.DataFrame(recs)


def stg_comps(df, b):
    nc, ne = df[f"{b}__n_c"].to_numpy(float), df[f"{b}__n_e"].to_numpy(float)
    sp, sn, se = df[f"{b}__sum_Dc_prev"].to_numpy(float), df[f"{b}__sum_Dc_now"].to_numpy(float), df[f"{b}__sum_De"].to_numpy(float)
    inc = nc > 0
    mprev = np.where(inc, sp / np.where(nc > 0, nc, 1), np.nan)
    return nc, ne, sp, sn, se, inc, mprev


def stg_stats_from(nc, ne, sp, sn, se, inc, mprev):
    out = {}
    out["within_continuing_mean_change"] = (sn.sum() - sp.sum()) / nc.sum() if nc.sum() else np.nan
    w = (nc + ne)[inc]
    out["entry_gap_entrants_minus_incumbents"] = ((se[inc] - ne[inc] * mprev[inc]).sum() / ne[inc].sum()) if ne[inc].sum() else np.nan
    out["stage_level_change"] = ((sn[inc] + se[inc]) / w - mprev[inc]).dot(w) / w.sum() if w.sum() else np.nan
    out["stage_level_change__within_part"] = (sn[inc] - sp[inc]).sum() / w.sum() if w.sum() else np.nan
    out["stage_level_change__entry_part"] = (se[inc] - ne[inc] * mprev[inc]).sum() / w.sum() if w.sum() else np.nan
    out["mean_D_before"] = sp[inc].sum() / nc[inc].sum() if nc[inc].sum() else np.nan
    out["mean_D_after"] = (sn[inc] + se[inc]).sum() / w.sum() if w.sum() else np.nan
    return out


def stg_stage_table(TR, sample):
    rows = []
    for stage in STG_STAGE_ORDER + ["ALL"]:
        df = TR if stage == "ALL" else TR[TR.stage == stage]
        if df.empty:
            continue
        for b in STG_BENCH:
            c = stg_comps(df, b); st = stg_stats_from(*c)
            rows.append(dict(sample=sample, stage=stage, benchmark=b, n_bills_with_transition=int(df.bill_id.nunique()), n_transitions=len(df),
                             n_continuing_defined=int(c[0].sum()), n_entering_defined=int(c[1].sum()), **st))
    return pd.DataFrame(rows)


def stg_first_divergence(P, sample):
    P = P.copy()
    P["delta"] = np.where(P.present & P.prev_present, P["D_BDM_product"] - P["Dprev_BDM_product"], np.nan)
    C = P[(P.row_kind == "continuing") & P.benchmark_available]
    d = C[C.delta.notna()]
    inc = d[d.delta > 0].sort_values(["chain_id", "seq"]).drop_duplicates("chain_id")
    first_stage = inc.set_index("chain_id").standardized_stage_into
    out = dict(sample=sample, n_sections_with_defined_transition=int(d.chain_id.nunique()), n_sections_with_increase=len(inc))
    for s in STG_STAGES_J6:
        out[f"first_increase__{s}"] = int((first_stage == s).sum())
    return out


def stg_hr3684(P, sample):
    x = P[(P.bill_id == HR3684)]
    rows = []
    for v in STG_PRINTS:
        b = x[(x.version == v) & x.present & x.benchmark_available]
        cont = b[b.prev_present]; ent = b[~b.prev_present]
        rows.append(dict(sample=sample, print=v, n_benchmarked=len(b), n_continuing=len(cont), n_entering=len(ent) if v != "ih" else 0, mean_D_BDM=b.D_BDM_product.mean()))
    return pd.DataFrame(rows)

STG_ROUTE_FIX = {"s2038-112": "concur", "hr1559-108": "conference report"}
STG_RMAP = {"third step: vote to concur": "concur", "third step: conference report": "conference report", "no recorded third step": "none recorded", "no passage-stage roll call": "none recorded"}


def stg_normbill(s):
    return re.sub(r"[^A-Z0-9]", "", str(s).upper())


def stg_bill_tokens(legislation):
    s = re.sub(r"[^A-Z0-9]", "", str(legislation).upper())
    s = re.sub(r"HJR(?!ES)", "HJRES", s)
    s = re.sub(r"SJR(?!ES)", "SJRES", s)
    s = re.sub(r"HCR(?!ES)", "HCONRES", s)
    s = re.sub(r"SCR(?!ES)", "SCONRES", s)
    return [p + n for p, n in re.findall(r"(HJRES|SJRES|HCONRES|SCONRES|HRES|SRES|HR|S)(\d+)", s)]


def stg_passed_tokens():
    aps = pd.read_csv(DATA / "aps_significant_legislation.csv", encoding="latin-1", low_memory=False)
    a = aps[(aps.congress.isin(CONGRESSES)) & (aps.include_in_analysis == 1)].copy()
    a["bill_tokens"] = a.legislation.map(stg_bill_tokens)
    a["bill_id"] = [f"{t[0].lower()}-{c}" if t else "" for t, c in zip(a.bill_tokens, a.congress)]
    may = pd.read_csv(DATA / "mayhew/mayhew_crosswalk_112_118.csv"); may = may[may.congress.isin(CONGRESSES)].copy()
    may["bill_tokens"] = [[f"{str(t).upper()}{int(n)}"] for t, n in zip(may.bill_type, may.bill_number)]
    may = may.sort_values(["bill_id"]).drop_duplicates("bill_id", keep="first")
    m = pd.DataFrame({"bill_id": may.bill_id, "congress": may.congress, "bill_tokens": may.bill_tokens.tolist()})
    p11 = pd.read_csv(DATA / "mayhew/mayhew_crosswalk_pre2011.csv")
    p11 = p11[(p11.match_status == "matched") & p11.bill_id.notna() & p11.congress.isin(CONGRESSES)].copy()
    p11["bill_tokens"] = [[f"{str(t).upper()}{int(n)}"] for t, n in zip(p11.bill_type, p11.bill_number)]
    p11 = p11.sort_values(["bill_id"]).drop_duplicates("bill_id", keep="first")
    p = pd.DataFrame({"bill_id": p11.bill_id, "congress": p11.congress, "bill_tokens": p11.bill_tokens.tolist()})
    return pd.concat([a[["bill_id", "congress", "bill_tokens"]], m, p], ignore_index=True).drop_duplicates("bill_id", keep="first").set_index("bill_id")


def stg_rollcall_stage(row):
    q = str(row.vote_question).strip(); ql = q.lower()
    if row.chamber == "Senate" and ql == "on the motion":
        t = row.bs_text if isinstance(row.bs_text, str) else None
        if t is not None:
            tl = t.lower()
            if tl.startswith("senate disagreed to the") and "concur" in tl: return "concur", "billstatus"
            if VOTE_SM_PROC.search(tl.split(" by yea-nay")[0]) and not tl.startswith("senate concurred") and not tl.startswith("senate agreed"):
                if "concur" in tl and "motion by senator" in tl: return "concur", "billstatus"
                return "procedural", "billstatus"
            if VOTE_SM_CONCUR.search(tl): return "concur", "billstatus"
            return "procedural", "billstatus"
        if VOTE_TITLE.match(str(row.vote_desc)) and "Agreed" in str(row.vote_result): return "concur", "heuristic_title"
        return "procedural", "heuristic_title"
    if "veto" in ql or "objections of the president" in ql: return "override", "question"
    if VOTE_PROC.search(ql): return "procedural", "question"
    if "conference report" in ql: return "conference", "question"
    if "cloture" in ql: return "cloture", "question"
    if "motion to proceed" in ql: return "proceed", "question"
    if VOTE_CONCUR.search(ql): return "concur", "question"
    if VOTE_INITIAL.search(ql): return "initial", "question"
    if row.bill_type in ("hres", "sres", "hconres", "sconres", "hjres", "sjres") and ql in ("on agreeing to the resolution", "on the concurrent resolution", "on the resolution"):
        return "initial", "question"
    if "amendment" in ql: return "amendment", "question"
    return "procedural", "question"


def stg_billstatus_recorded_votes():
    rows = []
    for f in sorted((DATA / "billstatus_cache").glob("BILLSTATUS-*.xml")):
        m = re.match(r"BILLSTATUS-(\d+)([a-z]+)(\d+)\.xml", f.name)
        cong, typ, num = int(m.group(1)), m.group(2), int(m.group(3))
        bill = ET.parse(f).getroot().find("bill")
        for it in bill.find("actions").findall("item"):
            rvs = it.find("recordedVotes")
            if rvs is not None:
                for v in rvs.findall("recordedVote"):
                    rows.append(dict(bill_id=f"{typ}{num}-{cong}", congress=cong, chamber=v.findtext("chamber"), session=int(v.findtext("sessionNumber")), roll=int(v.findtext("rollNumber")), text=it.findtext("text") or ""))
    return pd.DataFrame(rows)


def stg_routes():
    if "routes" in STG_CACHE:
        return STG_CACHE["routes"]
    bl = pd.read_csv(WORK / "bill_list.csv"); bl = bl[~bl.bill_id.isin(DEAD)]
    pool = pd.read_csv(WORK / "categories.csv").set_index("bill_id").pool
    T = stg_passed_tokens()
    rc = pd.read_csv(DATA / "voteview/HSall_rollcalls.csv", low_memory=False)
    rc = rc[rc.congress.isin(CONGRESSES)].copy()
    rc["bn"] = rc.bill_number.map(stg_normbill)
    rows = []
    for b in bl.bill_id:
        if pool[b] == "passed_universe":
            toks = T.loc[b, "bill_tokens"]; c = int(T.loc[b, "congress"])
            brc = rc[(rc.congress == c) & (rc.bn.isin(toks))]
        else:
            c = int(b.rsplit("-", 1)[1])
            brc = rc[(rc.congress == c) & (rc.bn == re.sub(r"-\d+$", "", b).upper())]
        for r in brc.itertuples():
            rows.append(dict(bill_id=b, congress=c, chamber=r.chamber, rollnumber=int(r.rollnumber), clerk_rollnumber=r.clerk_rollnumber, session=r.session,
                             vote_question=r.vote_question, vote_result=r.vote_result, vote_desc=r.vote_desc))
    r = pd.DataFrame(rows)
    bs = stg_billstatus_recorded_votes()
    bs["pref"] = bs.text.str.startswith("Resolving differences").astype(int) + bs.text.str.startswith("Passed/agreed").astype(int)
    bs = bs.sort_values(["pref"]).drop_duplicates(["bill_id", "congress", "chamber", "session", "roll"], keep="first")
    own = bs.rename(columns={"roll": "clerk_rollnumber", "text": "bs_text"})[["bill_id", "congress", "chamber", "session", "clerk_rollnumber", "bs_text"]]
    r = r.merge(own, on=["bill_id", "congress", "chamber", "session", "clerk_rollnumber"], how="left")
    anyb = bs.drop_duplicates(["congress", "chamber", "session", "roll"]).rename(columns={"roll": "clerk_rollnumber", "text": "bs_text_any"})
    r = r.merge(anyb[["congress", "chamber", "session", "clerk_rollnumber", "bs_text_any"]], on=["congress", "chamber", "session", "clerk_rollnumber"], how="left")
    r["bs_text"] = r.bs_text.fillna(r.bs_text_any)
    r["bill_type"] = r.bill_id.str.extract(r"^([a-z]+)")[0]
    st = r.apply(stg_rollcall_stage, axis=1, result_type="expand"); r["stage"], r["stage_src"] = st[0], st[1]
    r = r[r.stage.isin(["initial", "concur", "conference", "override", "cloture"])].copy()
    bt = r.bs_text.fillna("").str.lower(); vd = r.vote_desc.astype(str)
    amend_cl = (r.stage == "cloture") & ((bt.str.contains(r"amendment (?:no\. |sa |numbered )|substitute amendment|cloture on amendment") & ~bt.str.contains("house amendment"))
                                        | (bt.eq("") & vd.str.match(r"(?i)(in the nature of|of a perfecting|to )")))
    heur = (r.stage_src == "heuristic_title") & ~pd.Series([(b, n) in VERIFIED_FINALS for b, n in zip(r.bill_id, r.rollnumber)], index=r.index)
    r = r[~amend_cl & ~heur]
    g = r.groupby("bill_id").agg(stages=("stage", lambda s: set(s)))
    g = g.reindex(list(bl.bill_id))

    def kind(stv):
        stv = stv if isinstance(stv, set) else set()
        if "conference" in stv: return "third step: conference report"
        if "concur" in stv: return "third step: vote to concur"
        if not stv: return "no passage-stage roll call"
        return "no recorded third step"
    RT = pd.DataFrame(dict(bill_id=list(bl.bill_id), kind=[kind(x) for x in g.stages], passed=list(~bl.draw_category.str.contains("failed"))))
    RT["route"] = RT.kind.map(STG_RMAP)
    for b, v in STG_ROUTE_FIX.items():
        RT.loc[RT.bill_id == b, "route"] = v
    STG_CACHE["routes"] = RT
    return RT


def stg_textlinks_a296(tl, PR, merges):
    T = tl.copy()
    z = merges[(merges.decision == "merged") & (merges.gap_prints == 0)]
    for r in z.itertuples():
        P = list(PR[PR.bill_id == r.bill_id].sort_values("seq").version); a, c = P[int(r.counterpart_last_print)], P[int(r.canonical_first_print)]
        ix = T.index[(T.bill_id == r.bill_id) & (T.from_version == a) & (T.to_version == c) & (T.sec_label_from == r.counterpart)]
        st = T.loc[ix, "status"].tolist()
        if len(ix) == 1 and st[0] in ("removed", "label_reused"):
            i = ix[0]; T.loc[i, ["status", "sec_label_to"]] = ["renumbered", r.label]; T.loc[i, ["removed", "survived_strict", "survived_broad"]] = [0, 1, 1]
    return T


STG_G_STMAP = [("committee", "Introduction to committee report"), ("origin_floor", "Report to first-chamber passage"), ("origin_floor_no_report", "First-chamber passage without report"),
               ("second_chamber", "Separate second-chamber transition"), ("resolution", "Bicameral resolution"), ("second_chamber_and_resolution", "Second chamber and resolution combined")]


def stg_removal_tables(T):
    G = T[T.is_gate == 1]
    g = G[G.vehicle_swap == 0].groupby("stage").agg(sections=("status", "size"), bills=("bill_id", "nunique"), removed=("removed", "mean"))
    order = ["committee", "calendar_no_report", "origin_floor", "origin_floor_no_report", "second_chamber", "resolution", "second_chamber_and_resolution", "floor_to_enrollment_direct"]
    sg_ = g.reindex([o for o in order if o in g.index]).round(3)
    stt = T[(T.is_gate == 1) & (T.vehicle_swap == 0)]
    cnt = stt.groupby("stage").agg(rem=("removed", "sum"))
    G1 = []
    for s, lab in STG_G_STMAP:
        rem = int(cnt.loc[s, "rem"])
        G1.append(dict(stage=s, transition=lab, entering_sections=f"{int(sg_.loc[s, 'sections']):,}", removed=f"{rem:,}", removal_rate=f"{100 * sg_.loc[s, 'removed']:.1f}%", bills=str(int(sg_.loc[s, "bills"]))))
    return pd.DataFrame(G1)


def stg_pred(measure):
    key = f"pred_{measure}"
    if key not in STG_CACHE:
        STG_CACHE[key] = pd.read_csv(WORK / f"predictions_actor_{measure}_newstop_final.csv")
    return STG_CACHE[key]


def stg_textlinks_all():
    if "tl" in STG_CACHE:
        return STG_CACHE["tl"]
    bills = stg_bills90()
    V = stg_version_dates(bills)
    tl = stg_textlinks(stg_sections_final(), V, bills)
    tl = pd.read_csv(io.StringIO(tl.to_csv(index=False)))
    STG_CACHE["tl"] = tl
    return tl


def stg_inventory():
    if "inv" not in STG_CACHE:
        STG_CACHE["inv"] = stg_prints(stg_sections_final(), stg_textlinks_all(), stg_pred("product"))
    return STG_CACHE["inv"]


def stg_stage_panel():
    if "panel" in STG_CACHE:
        return STG_CACHE["panel"]
    PR, TR = stg_inventory()
    extra, m296 = stg_renumbering_lists()
    D, merges = stg_panel(stg_sections_final(), PR, TR, stg_textlinks_all(), stg_pred("mention"), "A", m296, extra)
    STG_CACHE["panel"] = (D, merges)
    return D, merges


def stg_stage_results():
    if "stage_results" in STG_CACHE:
        return STG_CACHE["stage_results"]
    D, merges = stg_stage_panel()
    pp = stg_pred("product")
    P0 = stg_load(D, pp, stg_key(pp))
    res = {}
    for sample in ("full", "RF_strict"):
        P = stg_prepare(P0, sample)
        TRs = stg_transitions(P)
        res[sample] = dict(P=P, TR=TRs, ST=stg_stage_table(TRs, sample), FD=stg_first_divergence(P, sample))
    STG_CACHE["stage_results"] = res
    return res


def stg_hr3684_panel(sample="full"):
    if ("hr3684_panel", sample) in STG_CACHE:
        return STG_CACHE[("hr3684_panel", sample)]
    if "hr3684_P0" in STG_CACHE:
        P = stg_prepare(STG_CACHE["hr3684_P0"], sample)
        STG_CACHE[("hr3684_panel", sample)] = P
        return P
    PR, TR = stg_inventory()
    D, _ = stg_panel(stg_sections_final(), PR, TR, stg_textlinks_all(), stg_pred("mention"), "off", {}, {}, bills=[HR3684])
    _, m296 = stg_renumbering_lists()
    rh = {k: st for (b, k), (j, st) in m296.items() if b == HR3684}
    sel = (D.bill_id == HR3684) & D.canonical_key.isin(list(rh)) & (D.label == D.canonical_key) & (D.status_A == "added")
    D.loc[sel, "o_A"] = [STG_CODE_A[rh[k]] for k in D.loc[sel, "canonical_key"]]
    D.loc[sel, "status_A"] = [rh[k] for k in D.loc[sel, "canonical_key"]]
    pp = stg_pred("product")
    STG_CACHE["hr3684_P0"] = stg_load(D, pp[pp.bill_id == HR3684], stg_key(pp[pp.bill_id == HR3684]))
    P = stg_prepare(STG_CACHE["hr3684_P0"], sample)
    STG_CACHE[("hr3684_panel", sample)] = P
    return P


def stg_textlinks_final():
    if "tl296" not in STG_CACHE:
        PR, _ = stg_inventory()
        _, merges = stg_stage_panel()
        STG_CACHE["tl296"] = stg_textlinks_a296(stg_textlinks_all(), PR, merges)
    return STG_CACHE["tl296"]


def stg_group_stats(df, seed=20261217, nb=2000):
    b = "BDM_product"
    c = stg_comps(df, b); st = stg_stats_from(*c)
    st.update(bills=int(df.bill_id.nunique()))
    bills = df.bill_id.to_numpy(); ub = pd.unique(bills)
    if len(ub) > 1:
        per = {u: np.where(bills == u)[0] for u in ub}
        bs = []
        for dr in boot_draws(seed, len(ub), nb):
            ix = np.concatenate([per[ub[i]] for i in dr]); d = df.iloc[ix]
            bs.append(stg_stats_from(*stg_comps(d, b))["stage_level_change"])
        v = np.array(bs, float); v = v[~np.isnan(v)]
        st["ci_low"], st["ci_high"] = (np.percentile(v, 2.5), np.percentile(v, 97.5)) if len(v) else (np.nan, np.nan)
    return st


def stg_fmt3(x):
    return f"{x:.3f}".replace("-", chr(0x2212))


def stg_dot3(x):
    return f"{x:.3f}".lstrip("0") if x >= 0 else "-" + f"{-x:.3f}".lstrip("0")


def stg_int(x):
    return f"{int(x):,}"


def stg_row(res, sample, stage):
    t = res[sample]["ST"]
    return t[(t.stage == stage) & (t.benchmark == "BDM_product")].iloc[0]


# USED IN CHAPTER 6 SECTION Data and Design
def stg_ch7_table_7_1():
    P = stg_hr3684_panel()
    h = stg_hr3684(P, "full").set_index("print")
    out("[1621] Stages of H.R. 3684: Section observations (Sections at introduction plus Sections at Senate passage)", stg_int(h.loc["ih", "n_benchmarked"] + h.loc["eas", "n_benchmarked"]))
    res = stg_stage_results()
    out("[1630] Stages across bills: transitions between bill versions", stg_int(len(res["full"]["TR"])))


# USED IN CHAPTER 6 SECTION Changes for H.R. 3684
def stg_ch7_evolution():
    P = stg_hr3684_panel()
    h = stg_hr3684(P, "full").set_index("print")
    for v, lab in (("ih", "introduced"), ("rh", "committee report"), ("eh", "House passage"), ("eas", "Senate passage"), ("enr", "House concurrence")):
        out(f"[1649] Figure 6.1 point {lab}: average gap", stg_dot3(h.loc[v, "mean_D_BDM"]))
        out(f"[1649] Figure 6.1 point {lab}: Sections", stg_int(h.loc[v, "n_benchmarked"]))
    ih, eh, eas = h.loc["ih", "mean_D_BDM"], h.loc["eh", "mean_D_BDM"], h.loc["eas", "mean_D_BDM"]
    out("[1650] average gap at introduction", stg_dot3(ih))
    out("[1650] average gap at House passage", stg_dot3(eh))
    out("[1650] percent increase in the average gap at Senate passage", f"{100 * (eas / eh - 1):.1f}")
    out("[1650] percent of the gap increase between House and Senate passage", f"{100 * (eas - eh) / (eas - ih):.1f}")
    out("[1650] Sections at introduction", stg_int(h.loc["ih", "n_benchmarked"]))
    out("[1650] Sections at Senate passage", stg_int(h.loc["eas", "n_benchmarked"]))


# USED IN CHAPTER 6 SECTION Changes Across Our Sample Population
def stg_ch7_sample_population():
    res = stg_stage_results()
    out("[1694] bills with second chamber action data (bills with a transition)", stg_int(res["full"]["TR"].bill_id.nunique()))
    out("[1694] change in mean gap at committee reporting", stg_fmt3(stg_row(res, "full", "committee-reported").stage_level_change))
    out("[1694] change in mean gap at second-chamber action", stg_fmt3(stg_row(res, "full", "second-chamber amended/passed").stage_level_change))
    fd = res["full"]["FD"]
    out("[1694] Sections that moved farther at some stage", stg_int(fd["n_sections_with_increase"]))
    out("[1694] first moved farther at committee", stg_int(fd["first_increase__committee-reported"]))
    out("[1694] first moved farther at second chamber action", stg_int(fd["first_increase__second-chamber amended/passed"]))
    out("[1695 fn325] both-version Sections: rise in mean gap at committee reporting", stg_fmt3(stg_row(res, "RF_strict", "committee-reported").stage_level_change))
    out("[1695 fn325] both-version Sections: rise in mean gap at second-chamber action", stg_fmt3(stg_row(res, "RF_strict", "second-chamber amended/passed").stage_level_change))


# USED IN CHAPTER 6 SECTION Bicameral Resolution
def stg_ch7_bicameral():
    RT = stg_routes()
    pas = RT[RT.passed]
    out("[1698] passed bills in the sample", number_words(len(pas)))
    out("[1698] passed bills ending with a vote to concur", number_words(int((pas.route == "concur").sum())))
    out("[1698] passed bills ending with a conference report", number_words(int((pas.route == "conference report").sum())))
    out("[1698] passed bills passed by the second chamber, text unchanged", number_words(int((pas.route == "none recorded").sum())))
    T = stg_textlinks_final()
    TLg = T[(T.is_gate == 1) & (T.vehicle_swap == 0)]
    rem = TLg[TLg.stage == "resolution"].merge(RT[["bill_id", "route"]], on="bill_id", how="left")
    R34 = set(rem[rem.route.isin(["concur", "conference report"])].bill_id)
    out("[1698] bills analyzed at bicameral resolution", number_words(len(R34)))
    res = stg_stage_results()
    TR = res["full"]["TR"].merge(RT[["bill_id", "route"]], on="bill_id", how="left")
    RES = ["bicameral resolution / enrolled", "bicameral resolution / amendment exchange"]
    pts = [("committee reporting", TR[TR.stage == "committee-reported"]), ("second-chamber action", TR[TR.stage == "second-chamber amended/passed"]),
           ("resolution by a vote to concur", TR[TR.stage.isin(RES) & TR.bill_id.isin(R34) & (TR.route == "concur")]),
           ("resolution by a conference report", TR[TR.stage.isin(RES) & TR.bill_id.isin(R34) & (TR.route == "conference report")])]
    for lab, d in pts:
        st = stg_group_stats(d)
        out(f"[1699] Figure 6.4 point {lab}: change in average gap", f"{st['stage_level_change']:.4f}")
        out(f"[1699] Figure 6.4 point {lab}: 95% interval", f"{st['ci_low']:.4f} to {st['ci_high']:.4f}")
        out(f"[1699] Figure 6.4 point {lab}: bills", stg_int(st["bills"]))
    by = {rt: g for rt, g in rem.groupby("route")}
    cf, cc = by["conference report"], by["concur"]
    out("[1700] conference bills: Sections removed", stg_int(cf.removed.sum()))
    out("[1700] conference bills: Sections", stg_int(len(cf)))
    out("[1700] conference bills: percent removed", f"{100 * cf.removed.mean():.0f}")
    out("[1700] paths 1 and 2: Sections removed", stg_int(cc.removed.sum()))
    out("[1700] paths 1 and 2: Sections", stg_int(len(cc)))
    out("[1700] paths 1 and 2: percent removed", f"{100 * cc.removed.mean():.1f}")


# USED IN APPENDIX G SECTION Bill Advancement and Section Removal
def stg_appg_removal():
    G1 = stg_removal_tables(stg_textlinks_final())
    g = G1.set_index("stage")
    out("[4155] removal between introduction and committee reporting (percent)", g.loc["committee", "removal_rate"].rstrip("%"))
    out("[4155] removal between committee reporting and first-chamber passage (percent)", g.loc["origin_floor", "removal_rate"].rstrip("%"))
    out("[4155] removal at separately observed second-chamber transitions (percent)", g.loc["second_chamber", "removal_rate"].rstrip("%"))
    out("[4155] removal during bicameral resolution (percent)", g.loc["resolution", "removal_rate"].rstrip("%"))
    base = 4162
    for j, r in enumerate(G1.itertuples()):
        out(f"[{base + 5 * j}] Table G.1 {r.transition}: Entering Sections", r.entering_sections)
        out(f"[{base + 5 * j + 1}] Table G.1 {r.transition}: Removed", r.removed)
        out(f"[{base + 5 * j + 2}] Table G.1 {r.transition}: Removal rate", r.removal_rate)
        out(f"[{base + 5 * j + 3}] Table G.1 {r.transition}: Bills", r.bills)


# USED IN APPENDIX G SECTION Fixed-Prediction Gap Decomposition
def stg_appg_decomposition():
    res = stg_stage_results()
    t = res["full"]["ST"]; t = t[t.benchmark == "BDM_product"].set_index("stage")
    base = 4205
    for j, s in enumerate(STG_STAGE_ORDER + ["ALL"]):
        r = t.loc[s]; i0 = base + 8 * j
        out(f"[{i0}] Table G.2 {s}: Bills", stg_int(r.n_bills_with_transition))
        out(f"[{i0 + 1}] Table G.2 {s}: Transitions", stg_int(r.n_transitions))
        out(f"[{i0 + 2}] Table G.2 {s}: Continuing", stg_int(r.n_continuing_defined))
        out(f"[{i0 + 3}] Table G.2 {s}: Entrants", stg_int(r.n_entering_defined))
        out(f"[{i0 + 4}] Table G.2 {s}: change in mean gap", stg_fmt3(r.stage_level_change))
        out(f"[{i0 + 5}] Table G.2 {s}: continuing part", stg_fmt3(r.stage_level_change__within_part))
        out(f"[{i0 + 6}] Table G.2 {s}: entrant part", stg_fmt3(r.stage_level_change__entry_part))


VS_SPLIT_SEED = 42
VS_SPLIT_FRACTION_FIT = 0.5
VS_PREDICT_THRESHOLD = 0.5
VS_RIDGE_L2 = 1e-8
VS_STEWART = DATA / "stewart_committees"
VS_JSON_117 = DATA / "committee_membership_117.json"
VS_CHAIR_CODES = {11, 12, 13, 14, 16}
VS_RANKING_CODES = {21, 22, 23, 24}
VS_NON_COMMITTEE_CODES = {661, 662} | set(range(770, 796))
VS_CHAIR_TITLES_117 = {"Chairman", "Chair", "Chairperson"}
VS_RANKING_TITLES_117 = {"Ranking Member"}
VS_RENAME_HOUSE = {"Congress": "congress", "Committee code": "stewart_code", "ID #": "member_id",
                   "Name": "name", "Maj/Min": "party_status", "Party": "party_code",
                   "Committee Name": "committee_name"}
VS_RENAME_SENATE = {"Congress": "congress", "Committee Code": "stewart_code", "ID #": "member_id",
                    "Name": "name", "Maj/Min": "party_status", "Party Code": "party_code",
                    "Committee Name": "committee_name"}
VS_NAMES = ["ideology", "party", "state homogeneity", "assignment count", "seniority", "chair or ranking"]
SUPERSCRIPT = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")


def fmt_pct(v, d=1):
    return f"{100 * v:.{d}f}%"


def vs_oc_cut(x, y):
    n = len(y)
    order = np.argsort(x, kind="mergesort")
    xs, ys = np.asarray(x)[order], np.asarray(y)[order]
    total_yea = int(ys.sum())
    cum = np.concatenate([[0], np.cumsum(ys)])
    idx = np.arange(n + 1)
    yea_left = cum
    nay_left = idx - yea_left
    yea_right = total_yea - yea_left
    nay_right = (n - idx) - yea_right
    a = nay_left + yea_right
    b = yea_left + nay_right
    if a.max() >= b.max():
        i, pol, best = int(a.argmax()), "+", int(a.max())
    else:
        i, pol, best = int(b.argmax()), "-", int(b.max())
    if i == 0:
        cut = float(xs[0] - 1e-6)
    elif i == n:
        cut = float(xs[-1] + 1e-6)
    else:
        cut = float((xs[i - 1] + xs[i]) / 2.0)
    return best, n, cut, pol


def vs_normbill(s):
    return re.sub(r"[^A-Z0-9]", "", str(s).upper())


def vs_vote_type(q):
    ql = str(q).lower()
    if any(p in ql for p in PASSAGE_WORDS):
        return "passage"
    if any(p in ql for p in CLOTURE_WORDS):
        return "cloture"
    if "amendment" in ql:
        return "amendment"
    return "procedural"


def vs_vt(q):
    ql = str(q).lower()
    if any(e in ql for e in EXCLUDE_WORDS):
        return "other"
    if any(p in ql for p in PASS_WORDS):
        return "passage"
    if any(p in ql for p in CLOTURE_WORDS):
        return "cloture"
    return "other"


def vs_vote_loader():
    cache = {}

    def vg(cong, ch, rn):
        key = (cong, ch)
        if key not in cache:
            code = "H" if ch == "House" else "S"
            try:
                v = pd.read_csv(VOTEVIEW / f"{code}{cong}_votes.csv", low_memory=False, usecols=["rollnumber", "icpsr", "cast_code"])
                cache[key] = {r: g for r, g in v.groupby("rollnumber")}
            except Exception:
                cache[key] = {}
        return cache[key].get(rn)

    return vg


def vs_failed_pool(vg):
    rc = pd.read_csv(VOTEVIEW / "HSall_rollcalls.csv", low_memory=False)
    rc = rc[rc.congress.isin(CONGRESSES) & rc.bill_number.notna()].copy()
    rc["vt"] = rc.vote_question.map(vs_vt)
    rc["dt"] = pd.to_datetime(rc["date"], errors="coerce")
    rc["failed"] = rc.vote_result.astype(str).str.contains("Fail|Reject|Defeat|Not Agreed", case=False, na=False)
    rc["bn"] = rc.bill_number.map(vs_normbill)
    pc = rc[rc.vt.isin(["passage", "cloture"])]
    passed_keys = set(zip(pc[~pc.failed & pc.vote_result.astype(str).str.contains("Pass", na=False)].congress,
                          pc[~pc.failed & pc.vote_result.astype(str).str.contains("Pass", na=False)].bn))
    failed = pc[pc.failed].copy()
    mem = pd.read_csv(VOTEVIEW / "HSall_members.csv", low_memory=False)
    memp = {c: dict(zip(g.icpsr, g.party_code)) for c, g in mem[mem.congress.isin(CONGRESSES)].groupby("congress")}
    rows = []
    for (cong, bn), grp in failed.groupby(["congress", "bn"]):
        if (cong, bn) in passed_keys:
            continue
        g2 = grp[grp.vt == "passage"]
        basis = "failed_passage"
        if not len(g2):
            g2, basis = grp[grp.vt == "cloture"], "failed_cloture"
        if not len(g2):
            continue
        dec = g2.sort_values("dt").iloc[-1]
        v = vg(cong, dec.chamber, dec.rollnumber)
        if v is None:
            continue
        vote = v.cast_code.map(lambda c: 1 if c in YEA_CODES else (0 if c in NAY_CODES else np.nan))
        party = v.icpsr.map(memp.get(cong, {}))
        sub = pd.DataFrame({"vote": vote, "party": party}).dropna()
        dd, rr = sub[sub.party == 100], sub[sub.party == 200]
        pd_ = float(dd.vote.mean()) if len(dd) else np.nan
        pr_ = float(rr.vote.mean()) if len(rr) else np.nan
        if np.isnan(pd_) or np.isnan(pr_):
            continue
        toks = re.findall(r"(HJRES|SJRES|HCONRES|SCONRES|HRES|SRES|HR|S)(\d+)", bn)
        bill_id = f"{(toks[0][0]+toks[0][1]).lower()}-{cong}" if toks else ""
        rows.append({"bill_id": bill_id, "congress": int(cong), "decisive_basis": basis, "chamber": dec.chamber,
                     "rollnumber": int(dec.rollnumber)})
    return pd.DataFrame(rows)


def vs_member_tables():
    hs = pd.read_csv(VOTEVIEW / "HSall_members.csv", low_memory=False)
    hs1 = hs[hs.congress.isin(CONGRESSES) & hs.chamber.isin(["House", "Senate"])].copy()
    dim1 = {c: dict(zip(g.icpsr, g.nominate_dim1)) for c, g in hs1.groupby("congress")}
    party = {c: dict(zip(g.icpsr, g.party_code)) for c, g in hs1.groupby("congress")}
    state = {c: dict(zip(g.icpsr, g.state_abbrev)) for c, g in hs1.groupby("congress")}
    pmed = hs1.groupby(["congress", "chamber", "party_code"]).nominate_dim1.median().to_dict()
    house = hs1[(hs1.chamber == "House") & (hs1.state_abbrev != "USA")]
    homog = {}
    for (c, st), g in house.groupby(["congress", "state_abbrev"]):
        homog[(c, st)] = float(g.party_code.value_counts().max() / len(g))
    homog_fb = {c: float(np.median([v for (cc, _), v in homog.items() if cc == c])) for c in CONGRESSES}
    g = hs.groupby("icpsr")["nokken_poole_dim1"]
    dsd, dn = g.std(), g.count()
    drift = {i: float(s) for i, s, n in zip(dsd.index, dsd, dn) if n >= RW_DRIFT_MIN_CONGRESSES and pd.notna(s) and s > 0}
    ch_med = {}
    for ch in ["House", "Senate"]:
        ids = set(hs1[hs1.chamber == ch].icpsr)
        vals = [drift[i] for i in ids if i in drift]
        ch_med[ch] = float(np.median(vals))
    return {"dim1": dim1, "party": party, "state": state, "pmed": pmed, "homog": homog, "homog_fb": homog_fb, "drift": drift, "ch_med": ch_med}


def vs_read_stewart(path, rename, **kw):
    df = pd.read_excel(path, engine="xlrd", **kw)
    df = df.rename(columns=rename)
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    core = {"congress", "stewart_code", "member_id", "party_status", "party_code"}
    for c in df.columns:
        if str(c).lower().startswith("date"):
            df[c] = df[c].astype(str)
        elif c not in core:
            df[c] = df[c].map(lambda v: None if pd.isna(v) else str(v))
    return df


# USED IN CHAPTER 4 SECTION Covariates for Model Development
# USED IN CHAPTER 4 SECTION Which Combination of Covariates Predicts Best
def vs_committee_tables():
    hs = pd.read_csv(VOTEVIEW / "HSall_members.csv", low_memory=False)
    hs = hs[hs.chamber.isin(["House", "Senate"])].copy()
    hs["person"] = hs.bioguide_id.fillna("icpsr:" + hs.icpsr.astype(str))
    person_congs = hs.groupby("person").congress.apply(lambda s: np.sort(s.unique()))
    senior = {}
    for r in hs[hs.congress.isin(CONGRESSES)].itertuples():
        cs = person_congs[r.person]
        senior[(int(r.congress), int(r.icpsr))] = int(np.searchsorted(cs, r.congress, "right"))
    house = vs_read_stewart(VS_STEWART / "House_assignments_103-117.xls", VS_RENAME_HOUSE, header=1)
    senate = vs_read_stewart(VS_STEWART / "senate_assignments_103-115-3.xls", VS_RENAME_SENATE, sheet_name="Sheet1", header=0)
    house["chamber"], senate["chamber"] = "House", "Senate"
    house.columns = [str(c) for c in house.columns]
    senate.columns = [str(c) for c in senate.columns]
    stew = pd.concat([house, senate], ignore_index=True)
    stew = stew[stew.member_id.notna()].copy()
    stew["member_id"] = stew.member_id.astype(int)
    stew["spm"] = pd.to_numeric(stew["Senior Party Member"], errors="coerce")
    stew = stew[stew.congress.notna()].copy()
    stew["congress"] = stew.congress.astype(int)
    assign, chair = {}, {}
    for cong in sorted(set(stew.congress) & set(CONGRESSES)):
        if cong == 117:
            continue
        sub = stew[stew.congress == cong]
        for chamber in ["House", "Senate"]:
            ssub = sub[sub.chamber == chamber]
            if not len(ssub):
                continue
            cm = ssub[~ssub.stewart_code.isin(VS_NON_COMMITTEE_CODES)]
            cnt = cm.groupby("member_id").stewart_code.nunique()
            flag = cm[cm.spm.isin(VS_CHAIR_CODES | VS_RANKING_CODES)].member_id.unique()
            for m in ssub.member_id.unique():
                assign[(cong, int(m))] = int(cnt.get(m, 0))
                chair[(cong, int(m))] = 0
            for m in flag:
                chair[(cong, int(m))] = 1
    raw = json.loads(VS_JSON_117.read_text())
    top = {k: v for k, v in sorted(raw.items()) if len(k) == 4}
    m117 = hs[hs.congress == 117]
    bio2icpsr = dict(zip(m117.bioguide_id, m117.icpsr))
    bio_assign, bio_flag = {}, set()
    for k, v in top.items():
        for m in v:
            b = m.get("bioguide")
            if not b or b not in bio2icpsr:
                continue
            bio_assign[b] = bio_assign.get(b, 0) + 1
            if m.get("title") in (VS_CHAIR_TITLES_117 | VS_RANKING_TITLES_117):
                bio_flag.add(b)
    for r in m117.itertuples():
        b = r.bioguide_id
        assign[(117, int(r.icpsr))] = int(bio_assign.get(b, 0))
        chair[(117, int(r.icpsr))] = int(b in bio_flag)
    return {"assign": assign, "chair": chair, "senior": senior}


def vs_score_rollcall(g, cong, chamber, T):
    d1m, ptm, stm = T["dim1"].get(cong, {}), T["party"].get(cong, {}), T["state"].get(cong, {})
    icpsr = g.icpsr.to_numpy()
    y = g.cast_code.map(lambda c: 1 if c in YEA_CODES else (0 if c in NAY_CODES else np.nan)).to_numpy()
    d1 = np.array([d1m.get(i, np.nan) for i in icpsr])
    keep = ~(np.isnan(y) | np.isnan(d1))
    icpsr, y, d1 = icpsr[keep], y[keep].astype(int), d1[keep]
    n = len(y)
    if n == 0 or y.sum() == 0 or y.sum() == n:
        return None
    best, _, cut, pol = vs_oc_cut(d1, y)
    s = 1.0 if pol == "+" else -1.0
    x1 = s * (d1 - cut)
    pm = np.array([T["pmed"].get((cong, chamber, ptm.get(i)), np.nan) for i in icpsr])
    pm = np.where(np.isnan(pm), d1, pm)
    x2 = s * (pm - cut)
    h = np.array([T["homog"].get((cong, stm.get(i)), T["homog_fb"].get(cong, 1.0)) for i in icpsr])
    x3 = h * x2
    sd = np.array([T["drift"].get(i, T["ch_med"][chamber]) for i in icpsr])
    z = (d1 - cut) / sd
    p_yea_env = norm.cdf(s * z)
    p_actual = np.where(y == 1, p_yea_env, 1 - p_yea_env)
    CT = T["committee"]
    a = np.array([CT["assign"].get((cong, int(i)), np.nan) for i in icpsr], float)
    ch = np.array([CT["chair"].get((cong, int(i)), np.nan) for i in icpsr], float)
    se = np.array([CT["senior"].get((cong, int(i)), np.nan) for i in icpsr], float)
    X6 = np.column_stack([x1, x2, x3, a * x2, se * x2, ch * x2])
    cov = ~(np.isnan(a) | np.isnan(ch) | np.isnan(se))
    return {"n": n, "X6": X6, "y": y, "rw": p_actual < RW_ALPHA, "oc_correct": int(best), "cov": cov, "p_drift": p_actual,
            "icpsr": icpsr.astype(int), "assign": a, "senior": se, "chair": ch}


def vs_assemble():
    T = vs_member_tables()
    T["committee"] = vs_committee_tables()
    vg = vs_vote_loader()
    rc = pd.read_csv(VOTEVIEW / "HSall_rollcalls.csv", low_memory=False)
    rc = rc[rc.congress.isin(CONGRESSES)].copy()
    rc["bn"] = rc.bill_number.map(vs_normbill)
    u = pd.read_csv(WORK / "universe_features.csv")
    u = u[u.bill_id.notna() & (u.bill_id != "")].drop_duplicates("bill_id")
    bills, recs = {}, {}
    castb = {}

    def cast_add(g, cong, bid):
        for k, v in g.cast_code[g.icpsr.isin(T["party"].get(int(cong), {}).keys())].value_counts().items():
            castb[bid][int(k)] = castb[bid].get(int(k), 0) + int(v)
    for b in u.itertuples():
        toks = [vs_normbill(t) for t in str(b.bill_number).split("/") if t and t != "nan"]
        bills[b.bill_id] = {"bill_id": b.bill_id, "congress": int(b.congress), "pool": "passed_universe"}
        recs[b.bill_id] = []
        castb[b.bill_id] = {}
        if not toks or not b.matched_rollcalls:
            continue
        brc = rc[(rc.congress == b.congress) & (rc.bn.isin(toks))]
        for r in brc.itertuples():
            g = vg(b.congress, r.chamber, r.rollnumber)
            if g is None:
                continue
            cast_add(g, b.congress, b.bill_id)
            sc = vs_score_rollcall(g, b.congress, r.chamber, T)
            if sc is not None:
                sc["date"] = str(r.date)
                sc["chamber"] = r.chamber
                recs[b.bill_id].append(sc)
    fp = vs_failed_pool(vg)
    fp = fp[fp.bill_id != ""].drop_duplicates("bill_id")
    date_of = {(int(r.congress), r.chamber, int(r.rollnumber)): r.date for r in rc.itertuples()}
    for b in fp.itertuples():
        bills[b.bill_id] = {"bill_id": b.bill_id, "congress": int(b.congress), "pool": "failed_floor"}
        recs[b.bill_id] = []
        castb[b.bill_id] = {}
        g = vg(b.congress, b.chamber, b.rollnumber)
        if g is None:
            continue
        cast_add(g, b.congress, b.bill_id)
        sc = vs_score_rollcall(g, int(b.congress), b.chamber, T)
        if sc is not None:
            sc["date"] = str(date_of.get((int(b.congress), b.chamber, int(b.rollnumber))))
            sc["chamber"] = b.chamber
            recs[b.bill_id].append(sc)
    T["cast_all"] = {}
    for bid, cb in castb.items():
        for k, v in cb.items():
            T["cast_all"][k] = T["cast_all"].get(k, 0) + v
    T["cast_bills"] = sum(1 for cb in castb.values() if cb)
    return bills, recs, fp, T


def vs_split_ids(bills):
    ids = sorted(bills.keys())
    rng = np.random.default_rng(VS_SPLIT_SEED)
    perm = rng.permutation(len(ids))
    n_fit = int(len(ids) * VS_SPLIT_FRACTION_FIT)
    fit_ids = {ids[i] for i in perm[:n_fit]}
    held_ids = {ids[i] for i in perm[n_fit:]}
    return ids, fit_ids, held_ids


def vs_pool_votes(recs, id_set, cols, complete_case=False):
    Xs, ys, nb, nrc = [], [], 0, 0
    for bid in sorted(id_set):
        got = False
        for r in recs.get(bid, []):
            X = r["X6"][:, cols]
            yv = r["y"]
            if complete_case:
                X, yv = X[r["cov"]], yv[r["cov"]]
            if len(yv) == 0:
                continue
            Xs.append(X)
            ys.append(yv)
            nrc += 1
            got = True
        nb += int(got)
    return np.vstack(Xs), np.concatenate(ys), nb, nrc


def vs_fit_logit(X, y, ridge=VS_RIDGE_L2, max_iter=100, tol=1e-10):
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    k = X.shape[1]
    beta = np.zeros(k)
    it = 0
    for it in range(1, max_iter + 1):
        eta = np.clip(X @ beta, -30, 30)
        p = 1.0 / (1.0 + np.exp(-eta))
        w = np.maximum(p * (1 - p), 1e-10)
        grad = X.T @ (y - p) - ridge * beta
        H = (X * w[:, None]).T @ X + ridge * np.eye(k)
        step = np.linalg.solve(H, grad)
        if np.max(np.abs(step)) > 10:
            step = step * (10 / np.max(np.abs(step)))
        beta = beta + step
        if np.max(np.abs(step)) < tol:
            break
    return beta, it


def vs_predict(X, beta):
    eta = np.clip(np.asarray(X, float) @ beta, -30, 30)
    return 1.0 / (1.0 + np.exp(-eta))


def vs_metrics(p, y):
    p = np.clip(p, VOTE_EPS, 1 - VOTE_EPS)
    y = np.asarray(y, float)
    p_act = np.where(y == 1, p, 1 - p)
    return {"accuracy": float(((p >= VS_PREDICT_THRESHOLD).astype(float) == y).mean()),
            "log_loss": float(-np.mean(np.log(p_act))), "n_votes": int(len(y))}


def vs_vote_loss(p, y):
    p = np.clip(p, VOTE_EPS, 1 - VOTE_EPS)
    return -np.log(np.where(y == 1, p, 1 - p))


def vs_dm_test(loss_model, loss_ref, bill):
    d = pd.Series(loss_model - loss_ref).groupby(bill)
    db = d.mean()
    nb = d.size()
    w = nb / nb.sum()
    D = float((w * db).sum())
    v = float(((w * (db - D)) ** 2).sum())
    B = len(db)
    if v == 0:
        return D, 0.0, 1.0, B
    t = D / np.sqrt(v)
    return D, float(t), float(2 * stats.t.sf(abs(t), B - 1)), B


def vs_fmt_p(p):
    if p < 0.001:
        k = int(np.floor(-np.log10(p)))
        return "p<10" + ("-" + str(k)).translate(SUPERSCRIPT)
    return f"p={p:.3f}".replace("0.", ".")


def vs_panel(recs, fit_ids, held_ids):
    frames = []
    for bid in sorted(set(fit_ids) | set(held_ids)):
        for k, r in enumerate(recs.get(bid, [])):
            X6 = np.asarray(r["X6"], float)
            frames.append(pd.DataFrame({
                "bill_id": bid, "chamber": r["chamber"], "split": "fit" if bid in fit_ids else "held",
                "y": r["y"], "x1": X6[:, 0], "x2": X6[:, 1], "t_homog": X6[:, 2], "t_assign": X6[:, 3],
                "t_senior": X6[:, 4], "t_chair": X6[:, 5], "assign": r["assign"], "senior": r["senior"], "chair": r["chair"],
                "cov": np.asarray(r["cov"], bool)}))
    return pd.concat(frames, ignore_index=True)


def vs_evaluate(F, H, spec, ref_loss):
    yF, yH = F.y.to_numpy(), H.y.to_numpy()
    b, _ = vs_fit_logit(F[spec].to_numpy(float), yF)
    p = vs_predict(H[spec].to_numpy(float), b)
    loss = vs_vote_loss(p, yH)
    o = {"coefs": b}
    for ch in ["All", "House", "Senate"]:
        m = np.ones(len(yH), bool) if ch == "All" else (H.chamber.to_numpy() == ch)
        mt = vs_metrics(p[m], yH[m])
        o[("log_loss", ch)] = mt["log_loss"]
        o[("accuracy", ch)] = mt["accuracy"]
    if ref_loss is None or np.allclose(loss, ref_loss):
        o["verdict"] = "Reference"
    else:
        Dd, t, pv, B = vs_dm_test(loss, ref_loss, H.bill_id.to_numpy())
        o["verdict"] = (("Worse" if Dd > 0 else "Better") + ", " + vs_fmt_p(pv)) if pv < .05 else "No reliable difference, " + vs_fmt_p(pv)
    return o, loss


def vs_cluster_fit(bills_xy, cols):
    X = np.vstack([x[:, cols] for _, x, _ in bills_xy])
    y = np.concatenate([yy for _, _, yy in bills_xy])
    beta, _ = vs_fit_logit(X, y)
    eta = np.clip(X @ beta, -30, 30)
    p = 1.0 / (1.0 + np.exp(-eta))
    w = np.maximum(p * (1 - p), 1e-10)
    H = (X * w[:, None]).T @ X + VS_RIDGE_L2 * np.eye(len(cols))
    bread = np.linalg.inv(H)
    meat = np.zeros((len(cols), len(cols)))
    pos = 0
    for _, xb, yb in bills_xy:
        nb = len(yb)
        g = xb[:, cols].T @ (yb - p[pos:pos + nb])
        meat += np.outer(g, g)
        pos += nb
    V = bread @ meat @ bread
    return beta, np.sqrt(np.diag(V)), len(y), len(bills_xy)


def vs_bill_arrays(recs, id_set):
    out = []
    for bid in sorted(id_set):
        Xs, ys = [], []
        for r in recs.get(bid, []):
            m = r["cov"]
            if m.any():
                Xs.append(r["X6"][m])
                ys.append(r["y"][m])
        if Xs:
            out.append((bid, np.vstack(Xs), np.concatenate(ys)))
    return out


def ch4_vote_screen():
    bills, recs, fp, T = vs_assemble()
    ids, fit_ids, held_ids = vs_split_ids(bills)
    P = vs_panel(recs, fit_ids, held_ids)
    CC = P[P["cov"]].copy()
    F = CC[CC.split == "fit"].copy()
    H = CC[CC.split == "held"].copy()
    comp = ["assign", "senior", "chair"]
    mu = F[comp].mean()
    sd = F[comp].std(ddof=0)
    for D in (F, H, CC):
        for k in comp:
            D["z_" + k] = (D[k] - mu[k]) / sd[k]
    Z = ["z_" + k for k in comp]
    Xe = np.column_stack([F.x1, F.x2] + [F[z] * F.x2 for z in Z])
    be, _ = vs_fit_logit(Xe, F.y.to_numpy())
    w_emp = be[2:]
    for D in (F, H, CC):
        D["I_emp"] = D[Z].to_numpy() @ w_emp
    lo, hi = F.I_emp.min(), F.I_emp.max()
    for D in (F, H, CC):
        D["sway"] = np.clip((D.I_emp - lo) / (hi - lo), 0, 1) * D.x2
    ref, ref_loss = vs_evaluate(F, H, ["x1", "x2"], None)
    rows = [("Ideology alone", ["x1"]), ("Party alone", ["x2"]), ("Institutional Sway alone", ["sway"]),
            ("Committee assignments alone", ["t_assign"]), ("Seniority alone", ["t_senior"]),
            ("Chair/ranking member alone", ["t_chair"]), ("Ideology + party (retained)", ["x1", "x2"]),
            ("Ideology + party + institutional sway", ["x1", "x2", "sway"])]
    res = {}
    for lab, spec in rows:
        res[lab], _ = vs_evaluate(F, H, spec, ref_loss)
    n_norc = sum(1 for b in ids if not recs[b])
    n_nocov = sum(1 for b in ids if recs[b] and not any(r["cov"].any() for r in recs[b]))

    # USED IN CHAPTER 4 SECTION Which Combination of Covariates Predicts Best
    i = 930
    for lab, _ in rows:
        r = res[lab]
        out(f"[{i + 1}] Table 4.1 {lab} / log loss", nl(r[("log_loss", "All")], 6))
        out(f"[{i + 2}] Table 4.1 {lab} / accuracy", fmt_pct(r[("accuracy", "All")], 2))
        out(f"[{i + 3}] Table 4.1 {lab} / paired comparison", r["verdict"])
        i += 4
    out("[962] Table 4.1 note validation votes", n0(len(H)))
    out("[962] Table 4.1 note validation bills", H.bill_id.nunique())
    out("[962] Table 4.1 note validation bills (Diebold-Mariano)", H.bill_id.nunique())
    out("[925 fn243] training bills", F.bill_id.nunique())
    out("[925 fn243] testing bills", H.bill_id.nunique())
    out("[925 fn243] bills with no scored roll call", n_norc)
    out("[925 fn243] bills lacking committee data", n_nocov)
    io, ip = res["Ideology alone"], res["Ideology + party (retained)"]
    out("[964] log loss, ideology alone", nl(io[("log_loss", "All")], 6))
    out("[964] log loss, ideology and party", nl(ip[("log_loss", "All")], 6))
    out("[964] p, ideology alone against ideology and party", io["verdict"].split(", ")[-1])
    out("[964] percent of House validation votes classified, ideology and party", f"{100 * ip[('accuracy', 'House')]:.2f}")
    out("[964] percent of Senate validation votes classified, ideology and party", f"{100 * ip[('accuracy', 'Senate')]:.2f}")
    out("[964] support: Senate log loss ideology alone / ideology and party", f"{io[('log_loss', 'Senate')]:.6f} / {ip[('log_loss', 'Senate')]:.6f}")
    out("[964] support: House log loss ideology alone / ideology and party", f"{io[('log_loss', 'House')]:.6f} / {ip[('log_loss', 'House')]:.6f}")
    out("[964] highest correlation, party position and state-delegation homogeneity", f"{np.corrcoef(CC.x2, CC.t_homog)[0, 1]:.3f}")
    R = np.corrcoef(CC[["x1", "x2", "sway"]].to_numpy(), rowvar=False)
    labs = ["ideology", "party", "institutional sway"]
    for a in range(3):
        for b_ in range(3):
            out(f"[{968 + 4 * a + 1 + b_}] Table 4.2 {labs[a]} / {labs[b_]}", f"{R[a, b_]:.3f}")
    out("[980] Table 4.2 note votes", n0(len(CC)))
    out("[980] Table 4.2 note bills", CC.bill_id.nunique())
    out("[981] correlation, institutional sway and ideology", f"{R[0, 2]:.3f}")
    out("[981] correlation, institutional sway and party", f"{R[1, 2]:.3f}")

    # USED IN CHAPTER 4 SECTION The Final Model
    Xa, ya, _, _ = vs_pool_votes(recs, fit_ids, [0, 1])
    ba, _ = vs_fit_logit(Xa, ya)
    out("[985] coefficient, legislator NOMINATE distance", f"{ba[0]:.2f}")
    out("[985] coefficient, party-median distance", f"{ba[1]:.2f}")

    # USED IN CHAPTER 4 SECTION Congressional Votes and The Bill Population
    cast = T["cast_all"]
    tot = sum(v for k, v in cast.items() if 1 <= k <= 9)
    out("[988] percent present votes", f"{100 * (cast.get(7, 0) + cast.get(8, 0)) / tot:.2f}%")
    out("[988] percent nonvotes", f"{100 * cast.get(9, 0) / tot:.2f}%")
    out("[988] total votes", n0(tot))
    out("[988] support: present, nonvote counts, bills", f"{cast.get(7, 0) + cast.get(8, 0)} / {cast.get(9, 0)} / {T['cast_bills']}")
    dv = pd.read_csv(WORK / "deviation_index.csv")
    n_pass, n_fail = int((dv.pool == "passed_universe").sum()), int((dv.pool == "failed_floor").sum())
    out("[994] Table 4.3 passed bills from the significant-legislation lists", n0(n_pass))
    out("[995] Table 4.3 failed-bill pool, first Congress", min(CONGRESSES))
    out("[995] Table 4.3 failed-bill pool, last Congress", max(CONGRESSES))
    out("[997] Table 4.3 failed bills", n0(n_fail))
    out("[999] Table 4.3 combined population sources", f"{n_pass} + {n_fail}")
    out("[1000] Table 4.3 combined population", n0(len(dv)))
    out("[1001] Table 4.3 caption population", n0(len(dv)))

    # USED IN CHAPTER 4 SECTION Covariates for Model Development
    out("[923] population bills", n0(len(dv)))
    out("[923] bills per group", n0(len(dv) // 2))

    # USED IN CHAPTER 4 SECTION Conclusions
    out("[1093] percent of votes classified, party and ideology", f"{100 * ip[('accuracy', 'All')]:.0f}")
    out("[1093] percent of votes classified, ideology alone", f"{100 * io[('accuracy', 'All')]:.1f}")

    # USED IN APPENDIX E SECTION Party Trends and Coefficients
    scored = [b for b in sorted(recs) if recs[b]]
    years = {}
    for b in scored:
        ds = [r["date"] for r in recs[b] if r.get("date") and r["date"] != "None"]
        years[b] = int(max(ds)[:4]) if ds else None
    dec = {b: (years[b] // 10) * 10 for b in scored if years[b] is not None}
    coef_dec, ll_dec = {}, {}
    for p_ in sorted(set(dec.values())):
        idp = {b for b, v in dec.items() if v == p_}
        Xd, yd, _, _ = vs_pool_votes(recs, idp, [0, 1, 2, 3, 4, 5])
        b2, _ = vs_fit_logit(Xd[:, [0, 1]], yd)
        b3, _ = vs_fit_logit(Xd[:, [0, 1, 2]], yd)
        coef_dec[p_] = b2[1]
        ll_dec[p_] = vs_metrics(vs_predict(Xd[:, [0, 1, 2]], b3), yd)["log_loss"]
    hs = pd.read_csv(VOTEVIEW / "HSall_members.csv", low_memory=False)
    hs = hs[hs.chamber.isin(["House", "Senate"]) & hs.congress.between(104, 118) & hs.nominate_dim1.notna() & hs.party_code.isin([100, 200])]
    prow = []
    for cong, g in hs.groupby("congress"):
        rec = {"congress": cong, "decade": ((1789 + 2 * (cong - 1)) // 10) * 10}
        d, r = g[g.party_code == 100], g[g.party_code == 200]
        rec["dist_pooled"] = r.nominate_dim1.mean() - d.nominate_dim1.mean()
        for ch in ["House", "Senate"]:
            gc = g[g.chamber == ch]
            rec[f"dist_{ch}"] = gc[gc.party_code == 200].nominate_dim1.mean() - gc[gc.party_code == 100].nominate_dim1.mean()
        rec["sd_dem"] = d.nominate_dim1.std(ddof=1)
        rec["sd_rep"] = r.nominate_dim1.std(ddof=1)
        prow.append(rec)
    pdist = pd.DataFrame(prow).groupby("decade").agg(lo=("congress", "min"), hi=("congress", "max"), dist_pooled=("dist_pooled", "mean"),
                                                     dist_House=("dist_House", "mean"), dist_Senate=("dist_Senate", "mean"),
                                                     sd_dem=("sd_dem", "mean"), sd_rep=("sd_rep", "mean"))
    i = 3372
    for p_ in sorted(coef_dec):
        q = pdist.loc[p_]
        out(f"[{i}] Table E.1 decade / congresses", f"{p_}s, {int(q.lo)} to {int(q.hi)}")
        out(f"[{i + 1}] Table E.1 {p_}s / party coefficient", f"{coef_dec[p_]:.2f}")
        out(f"[{i + 2}] Table E.1 {p_}s / party distance", f"{q.dist_pooled:.2f}")
        out(f"[{i + 3}] Table E.1 {p_}s / House", f"{q.dist_House:.2f}")
        out(f"[{i + 4}] Table E.1 {p_}s / Senate", f"{q.dist_Senate:.2f}")
        out(f"[{i + 5}] Table E.1 {p_}s / Democratic spread", f"{q.sd_dem:.2f}")
        out(f"[{i + 6}] Table E.1 {p_}s / Republican spread", f"{q.sd_rep:.2f}")
        i += 7
    dk = sorted(coef_dec)
    out(f"[3364] log loss, {dk[0]}s", nl(ll_dec[dk[0]], 3))
    out(f"[3364] log loss, {dk[-1]}s", nl(ll_dec[dk[-1]], 3))

    # USED IN APPENDIX E SECTION Six Variable Regression
    held_b = vs_bill_arrays(recs, held_ids)
    beta6, se6, nv6, nb6 = vs_cluster_fit(held_b, list(range(6)))
    i = 3408
    for j in range(6):
        z = beta6[j] / se6[j]
        pz = 2 * norm.sf(abs(z))
        out(f"[{i + 1}] Table E.2 {VS_NAMES[j]} / coefficient", f"{beta6[j]:+.3f}")
        out(f"[{i + 2}] Table E.2 {VS_NAMES[j]} / clustered standard error", f"{se6[j]:.3f}")
        out(f"[{i + 3}] Table E.2 {VS_NAMES[j]} / z", f"{z:.2f}")
        out(f"[{i + 4}] Table E.2 {VS_NAMES[j]} / p", "< 0.001" if pz < 0.001 else f"{pz:.3f}")
        i += 5
    out("[3438] support: Table E.2 votes and bills", f"{nv6} / {nb6}")
    return {"bills": bills, "recs": recs, "fp": fp, "T": T, "ba": ba}


# USED IN APPENDIX D SECTION Vote Filter and Deviation Index
def drift_bands(vs):
    n, k = 0, {a: 0 for a in RW_BANDS}
    for rs in vs["recs"].values():
        for r in rs:
            wrong = (vs_predict(r["X6"][:, [0, 1]], vs["ba"]) >= VS_PREDICT_THRESHOLD).astype(int) != r["y"]
            n += r["n"]
            for a in RW_BANDS:
                k[a] += int((wrong & (r["p_drift"] < a)).sum())
    for a in RW_BANDS:
        out(f"[3244] unusual votes, drift band {a:.2f}", n0(k[a]))
        out(f"[3244] unusual votes, drift band {a:.2f}, percent", f"{100 * k[a] / n:.1f}")


E4_RULES = {"R1": 0.25, "R2": 0.15, "R3": 0.35}


def e4_class(x, cut):
    if pd.isna(x):
        return "Unclassified"
    if x <= -cut:
        return "liberal"
    if x >= cut:
        return "conservative"
    return "moderate"


def e4_party(code):
    if code == 100:
        return "Democrat"
    if code == 200:
        return "Republican"
    return "Independent/other"


def decisive_plan(fp):
    rc = pd.read_csv(VOTEVIEW / "HSall_rollcalls.csv", low_memory=False)
    rc = rc[rc.congress.isin(CONGRESSES)].copy()
    rc["bn"] = rc.bill_number.map(vs_normbill)
    rc["dt"] = pd.to_datetime(rc["date"], errors="coerce")
    rc["vt"] = rc.vote_question.map(vs_vote_type)
    uf = pd.read_csv(WORK / "universe_features.csv")
    u = uf[uf.bill_id.notna() & (uf.bill_id != "")].drop_duplicates("bill_id")
    plan = []
    for b in u.itertuples():
        toks = [vs_normbill(t) for t in str(b.bill_number).split("/") if t and t != "nan"]
        brc = rc[(rc.congress == b.congress) & rc.bn.isin(toks) & rc.vt.isin(["passage", "cloture"])]
        for ch, g in brc.groupby("chamber"):
            r = g.sort_values(["dt"], na_position="first").iloc[-1]
            plan.append({"bill_id": b.bill_id, "congress": int(b.congress), "chamber": ch, "rollnumber": int(r.rollnumber),
                         "pool": "passed_universe", "basis": r.vt})
    for r in fp.itertuples():
        plan.append({"bill_id": r.bill_id, "congress": int(r.congress), "chamber": r.chamber, "rollnumber": int(r.rollnumber),
                     "pool": "failed_floor", "basis": r.decisive_basis})
    plan = pd.DataFrame(plan)
    mem = pd.read_csv(VOTEVIEW / "HSall_members.csv", low_memory=False)
    memp = {c: dict(zip(g.icpsr, g.party_code)) for c, g in mem[mem.congress.isin(CONGRESSES)].groupby("congress")}
    tal = {}
    for (c, ch), g in plan.groupby(["congress", "chamber"]):
        code = "H" if ch == "House" else "S"
        v = pd.read_csv(VOTEVIEW / f"{code}{c}_votes.csv", low_memory=False, usecols=["rollnumber", "icpsr", "cast_code"])
        v = v[v.rollnumber.isin(set(g.rollnumber))].copy()
        v["vote"] = v.cast_code.map(lambda x: 1 if x in YEA_CODES else (0 if x in NAY_CODES else np.nan))
        v["party"] = v.icpsr.map(memp.get(c, {}))
        v = v.dropna(subset=["vote", "party"])
        for rn, h in v.groupby("rollnumber"):
            dd, rr = h[h.party == 100], h[h.party == 200]
            tal[(c, ch, int(rn))] = (float(dd.vote.mean()) if len(dd) else np.nan, float(rr.vote.mean()) if len(rr) else np.nan)
    plan["pct_D"] = [tal.get((r.congress, r.chamber, r.rollnumber), (np.nan, np.nan))[0] for r in plan.itertuples()]
    plan["pct_R"] = [tal.get((r.congress, r.chamber, r.rollnumber), (np.nan, np.nan))[1] for r in plan.itertuples()]
    plan["minority_yea"] = plan[["pct_D", "pct_R"]].min(axis=1)
    binding = {}
    pp = plan[plan.pool == "passed_universe"].dropna(subset=["minority_yea"])
    for b, g in pp.groupby("bill_id"):
        r = g.loc[g.minority_yea.idxmax()]
        binding[b] = (r.chamber, int(r.rollnumber), r.basis)
    for r in plan[plan.pool == "failed_floor"].itertuples():
        binding[r.bill_id] = (r.chamber, int(r.rollnumber), r.basis)
    return plan, binding


def sample_member_votes(plan, sample, cats):
    mem = pd.read_csv(VOTEVIEW / "HSall_members.csv", low_memory=False)
    mem = mem[mem.congress.isin(CONGRESSES)]
    seats = mem[mem.chamber.isin(["House", "Senate"])][["congress", "chamber", "icpsr", "party_code", "nominate_dim1"]].copy()
    for rule, cut in E4_RULES.items():
        seats[rule] = seats.nominate_dim1.map(lambda x, c=cut: e4_class(x, c))
    pct = seats.groupby(["congress", "chamber"]).nominate_dim1.rank(method="average", pct=True)
    seats["R4"] = np.where(seats.nominate_dim1.isna(), "Unclassified", np.where(pct <= 1 / 3, "liberal", np.where(pct > 2 / 3, "conservative", "moderate")))
    seat_key = seats.set_index(["congress", "chamber", "icpsr"])
    pl = plan[plan.bill_id.isin(sample)].copy()
    parts, raw = [], []
    for (c, ch), g in pl.groupby(["congress", "chamber"]):
        code = "H" if ch == "House" else "S"
        v = pd.read_csv(VOTEVIEW / f"{code}{c}_votes.csv", low_memory=False, usecols=["rollnumber", "icpsr", "cast_code"])
        v = v[v.rollnumber.isin(set(g.rollnumber))].copy()
        v["congress"], v["chamber"] = c, ch
        v = v.join(seat_key[["party_code", "nominate_dim1", "R1", "R2", "R3", "R4"]], on=["congress", "chamber", "icpsr"])
        raw.append(v.merge(g[["bill_id", "congress", "chamber", "rollnumber"]], on=["congress", "chamber", "rollnumber"]))
    rv = pd.concat(raw, ignore_index=True)
    rv["is_member"] = rv.party_code.notna()
    mv = rv[rv.is_member & (rv.cast_code.isin(YEA_CODES) | rv.cast_code.isin(NAY_CODES))].copy()
    mv["vote"] = mv.cast_code.isin(YEA_CODES).astype(int)
    mv["party"] = mv.party_code.map(e4_party)
    mv["cat"] = mv.bill_id.map(cats).map(CAT_READER)
    return pl, rv, mv


def ch4_sample(vs):
    T, ba, fp = vs["T"], vs["ba"], vs["fp"]
    bl = pd.read_csv(WORK / "bill_list.csv")
    sample = sorted(pd.read_csv(WORK / "link_rules.csv").bill_id.unique())
    s = bl[bl.bill_id.isin(sample)].drop_duplicates("bill_id").copy()
    cats = dict(zip(s.bill_id, s.category))
    dv = pd.read_csv(WORK / "deviation_index.csv")
    s = s.merge(dv[["bill_id", "magnitude_v2"]], on="bill_id", how="left")
    sec = pd.read_parquet(WORK / "sections.parquet", columns=["bill_id", "is_canon"])
    nsec = sec[sec.is_canon].groupby("bill_id").size()
    s["n_sections"] = s.bill_id.map(nsec).fillna(0).astype(int)
    fc = pd.read_csv(WORK / "bill_filing_counts.csv")
    uf = pd.read_csv(WORK / "universe_features.csv")
    names = dict(zip(uf.bill_id, uf.billname))

    # USED IN CHAPTER 4 SECTION The Deviation Index
    sc = dv[dv.magnitude_v2.notna()]
    out("[1008] drift standard deviations", f"{norm.ppf(1 - RW_ALPHA):.3f}")
    out("[1008] chance the drift explains the vote, percent", number_words(round(100 * RW_ALPHA)))
    out("[1010] percent of scored population bills with a deviation index of 0.1 or less", f"{100 * (sc.magnitude_v2 <= 0.1).mean():.1f}")
    out("[1010] deviation index cutoff", "0.1")
    out("[1010 fn250] population bills with at least one lobbying filing", n0(dv.bill_id.isin(set(fc[fc.n_filings >= 1].bill_id)).sum()))
    out("[1010 fn250] population bills", n0(len(dv)))
    i = 1016
    med = {}
    for c in ["bipartisan-passed", "contested-passed", "contested-failed"]:
        g = s[s.category == c]
        m = g.n_filings.median()
        med[c] = m
        out(f"[{i + 1}] Table 4.4 {CAT_READER[c]} / bills", len(g))
        out(f"[{i + 2}] Table 4.4 {CAT_READER[c]} / median deviation", f"{g.magnitude_v2.median():.3f}")
        out(f"[{i + 3}] Table 4.4 {CAT_READER[c]} / deviation range", f"{g.magnitude_v2.min():.3f} to {g.magnitude_v2.max():.3f}")
        out(f"[{i + 4}] Table 4.4 {CAT_READER[c]} / median filings per bill", f"{m:g}" if float(m).is_integer() else f"{m:.1f}")
        i += 5
    out("[1032] failed median filings over bipartisan-passed median, percent", f"{100 * med['contested-failed'] / med['bipartisan-passed']:.1f}")
    out("[1032] failed median filings over party-line-passed median, percent", f"{100 * med['contested-failed'] / med['contested-passed']:.1f}")

    # USED IN CHAPTER 4 SECTION Bill Categories
    out("[1003 fn247] bipartisan-passed bills", len(s[s.category == "bipartisan-passed"]))
    out("[1003 fn247] party-line-passed bills", len(s[s.category == "contested-passed"]))

    # USED IN CHAPTER 4 SECTION The Ninety Bill Sample
    out("[1034 fn251] drawn bills replaced for lacking usable actor data", number_words(len(set(bl.bill_id) - set(sample))).capitalize())
    plan, binding = decisive_plan(fp)
    pl, rv, mv = sample_member_votes(plan, sample, cats)
    out("[1034] first Congress of the sample", f"{s.congress.min()}th")
    out("[1034] last Congress of the sample", f"{s.congress.max()}th")
    out("[1034] first year", 1789 + 2 * (int(s.congress.min()) - 1))
    out("[1034] last year", 1789 + 2 * (int(s.congress.max()) - 1) + 1)
    out("[1034] bills", len(s))
    out("[1034] legislators", n0(mv.icpsr.nunique()))
    out("[1034] votes", n0(len(mv)))
    out("[1034] roll calls", len(pl))
    out("[1034] liberal cutoff", MINUS + f"{E4_RULES['R1']:.2f}")
    out("[1034] conservative cutoff", f"+{E4_RULES['R1']:.2f}")
    t45 = mv[mv.R1 != "Unclassified"]
    i = 1039
    for party, lab in [("Democrat", "Democratic"), ("Republican", "Republican"), ("Independent/other", "Independent/other")]:
        order = {"Democrat": ["liberal", "moderate"], "Republican": ["conservative", "moderate"],
                 "Independent/other": ["liberal", "moderate", "conservative"]}[party]
        for cl in order:
            g = t45[(t45.party == party) & (t45.R1 == cl)]
            out(f"[{i + 1}] Table 4.5 {lab}, {cl} / congressional votes", n0(len(g)))
            out(f"[{i + 2}] Table 4.5 {lab}, {cl} / yeas", n0(g.vote.sum()))
            out(f"[{i + 3}] Table 4.5 {lab}, {cl} / yea rate", fmt_pct(g.vote.mean()))
            i += 4
    out("[1067] Table 4.5 caption votes", n0(len(t45)))
    out("[1067] Table 4.5 caption roll calls", len(pl))
    out("[1068 fn253] votes excluded for a missing NOMINATE score", number_words((mv.R1 == "Unclassified").sum()))
    yr = {k: g.vote.mean() for k, g in t45.groupby(["party", "R1"])}
    out("[1068] Democratic moderates yea rate", f"{100 * yr[('Democrat', 'moderate')]:.1f}")
    out("[1068] Democratic liberals yea rate", f"{100 * yr[('Democrat', 'liberal')]:.1f}")
    out("[1068] Republican moderates yea rate", f"{100 * yr[('Republican', 'moderate')]:.1f}")
    out("[1068] Republican conservatives yea rate", f"{100 * yr[('Republican', 'conservative')]:.1f}")
    io = t45[t45.party == "Independent/other"]
    out("[1068] non-moderate independents below moderates, points", f"{100 * (io[io.R1 == 'moderate'].vote.mean() - io[io.R1 != 'moderate'].vote.mean()):.1f}")
    bt = s.bill_type
    out("[1072] Table 4.6 House bills (H.R.)", int((bt == "hr").sum()))
    out("[1074] Table 4.6 Senate bills (S.)", int((bt == "s").sum()))
    out("[1076] Table 4.6 joint resolutions", f"{int(bt.isin(['hjres', 'sjres']).sum())}, including {int((bt == 'hjres').sum())} House and {int((bt == 'sjres').sum())} Senate")
    out("[1078] Table 4.6 House-originated measures", int(bt.isin(["hr", "hjres"]).sum()))
    out("[1080] Table 4.6 Senate-originated measures", int(bt.isin(["s", "sjres"]).sum()))
    out("[1082] Table 4.6 Sections", n0(s.n_sections.sum()))
    out("[1084] Table 4.6 median Sections per bill", f"{s.n_sections.median():g}")
    out("[1086] Table 4.6 bills over one hundred Sections", int((s.n_sections > 100).sum()))
    out("[1088] Table 4.6 single-Section bills", int((s.n_sections == 1).sum()))
    out("[1090] bills over one hundred Sections", int((s.n_sections > 100).sum()))
    ps, fs = s[s.category != "contested-failed"], s[s.category == "contested-failed"]
    out("[1091] passed bills median Sections", f"{ps.n_sections.median():g}")
    out("[1091] failed bills median Sections", f"{fs.n_sections.median():g}")
    out("[1091] passed bills median filings", f"{ps.n_filings.median():g}")
    out("[1091] failed bills median filings", f"{fs.n_filings.median():g}")
    st = pd.read_parquet(WORK / "sections.parquet", columns=["bill_id", "is_canon", "seq", "text"])
    st = st[st.is_canon & st.bill_id.isin(sample)].sort_values(["bill_id", "seq"])
    nda = {}
    for b, g in st.groupby("bill_id"):
        for tx in g.text.head(3):
            m_ = re.search(r"Act may be cited as the\W+National Defense Authorization Act for Fiscal Year (\d{4})", str(tx))
            if m_:
                nda[b] = m_.group(1)
                break
    out("[1091] National Defense Authorization acts in the sample", number_words(len(nda)))
    for b in sorted(nda, key=lambda x: nda[x]):
        out(f"[1091] National Defense Authorization Act fiscal year, {b}", nda[b])
        out(f"[1091] National Defense Authorization Act Sections, {b}", int(s.loc[s.bill_id == b, "n_sections"].iloc[0]))
    ar = s[s.bill_id.map(names).fillna("").str.contains("Recovery and Reinvestment", case=False)]
    pos = pd.read_parquet(WORK / "positions.parquet", columns=["bill_id", "client_name"])
    for r in ar.itertuples():
        out(f"[1091] American Recovery and Reinvestment Act filings, {r.bill_id}", n0(r.n_filings))
        out(f"[1091] American Recovery and Reinvestment Act actors with a position, {r.bill_id}", n0(pos[pos.bill_id == r.bill_id].client_name.nunique()))

    # USED IN CHAPTER 4 SECTION Chapter 4: Vote Filter and Bill Sample
    vgl = vs_vote_loader()
    for r in pl[(pl.bill_id == "hr3684-117") & (pl.chamber == "House")].itertuples():
        g = vgl(r.congress, r.chamber, r.rollnumber)
        scr = vs_score_rollcall(g, r.congress, r.chamber, T)
        p = vs_predict(scr["X6"][:, [0, 1]], ba)
        pty = np.array([T["party"][r.congress].get(i) for i in scr["icpsr"]])
        m = (pty == 100) & (scr["y"] == 0)
        hi = np.sort(p[m])[::-1]
        out("[915] support: Democrats voting nay on H.R. 3684 in the House", int(m.sum()))
        out("[915] Democrats voting nay on H.R. 3684 in the House with a predicted yea probability above .95", number_words(int((p[m] > .95).sum())))
        out("[915] support: predicted yea probabilities of those Democrats", ", ".join(f"{x:.4f}" for x in hi))

    # USED IN CHAPTER 4 SECTION Conclusions
    hit = []
    vgl = vs_vote_loader()
    for r in pl.itertuples():
        g = vgl(r.congress, r.chamber, r.rollnumber)
        scr = vs_score_rollcall(g, r.congress, r.chamber, T)
        if scr is None:
            continue
        p = vs_predict(scr["X6"][:, [0, 1]], ba)
        hit.append(((p >= VS_PREDICT_THRESHOLD).astype(int) == scr["y"]).astype(float))
    hit = np.concatenate(hit)
    shown = {"pct_classified": out("[1093] percent of decisive votes classified on the ninety bills", f"{100 * hit.mean():.1f}"),
             "pct_yea": out("[1093] percent yea on the decisive votes", f"{100 * mv.vote.mean():.1f}"), "classified": len(hit)}
    out("[1093] support: decisive votes classified", len(hit))
    fv = pd.read_csv(WORK / "final_votes.csv")
    h = fv[fv.bill_id == "hr3684-117"].set_index("chamber")
    out("[1093] H.R. 3684 voting Senate Republicans voting yea, percent", f"{100 * h.loc['Senate', 'R_yea'] / (h.loc['Senate', 'R_yea'] + h.loc['Senate', 'R_nay']):.1f}")
    out("[1093] H.R. 3684 voting House Republicans voting yea, percent", f"{100 * h.loc['House', 'R_yea'] / (h.loc['House', 'R_yea'] + h.loc['House', 'R_nay']):.1f}")

    # USED IN CHAPTER 4 SECTION Congressional Votes and The Bill Population
    fvp = fv[fv.bill_id.isin(ps.bill_id)].copy()
    fvp["passage_stage"] = ~fvp.vote_question.astype(str).str.lower().str.contains("cloture|motion to proceed")
    has = {(b, ch) for b, ch, ok in zip(fvp.bill_id, fvp.chamber, fvp.passage_stage) if ok}
    one = sum(1 for b in ps.bill_id if ((b, "House") in has) != ((b, "Senate") in has))
    out("[987] passed sample bills with a recorded passage-stage vote in one chamber only", number_words(one).capitalize())
    out("[987] passed sample bills", number_words(len(ps)))
    fs = fv[fv.bill_id.isin(sample)].copy()
    fs["congress"] = fs.bill_id.str.rsplit("-", n=1).str[1].astype(int)
    _, rvf, _ = sample_member_votes(fs[["bill_id", "congress", "chamber", "rollnumber"]], sample, cats)
    nvb = set()
    for (b, c, ch, rn), g in rvf.groupby(["bill_id", "congress", "chamber", "rollnumber"]):
        m = g[g.is_member]
        y, n_, nv = int(m.cast_code.isin(YEA_CODES).sum()), int(m.cast_code.isin(NAY_CODES).sum()), int((m.cast_code == 9).sum())
        if nv >= abs(y - n_):
            nvb.add(b)
    out("[988] sample bills whose result on a final recorded vote nonvoters could have changed", number_words(len(nvb)))

    # USED IN APPENDIX E SECTION Votes in the Ninety-Bill Sample
    i = 3448
    for c in ["bipartisan-passed", "failed", "party-line-passed", "all categories"]:
        g0 = mv if c == "all categories" else mv[mv.cat == c]
        for key, g in sorted(g0.groupby(["party", "R1"]), key=lambda kv: (kv[0][0], kv[0][1].lower())) + [(("all", "all"), g0)]:
            out(f"[{i + 3}] Table E.3 {c} / {key[0]} / {key[1]} / votes", n0(len(g)))
            out(f"[{i + 4}] Table E.3 {c} / {key[0]} / {key[1]} / yeas", n0(g.vote.sum()))
            out(f"[{i + 5}] Table E.3 {c} / {key[0]} / {key[1]} / yea rate", fmt_pct(g.vote.mean()))
            i += 6
    i = 3663
    for ch in ["House", "Senate"]:
        g = mv[mv.chamber == ch]
        m = rv[(rv.chamber == ch) & rv.is_member]
        out(f"[{i + 1}] Table E.4 {ch} / roll calls", int((pl.chamber == ch).sum()))
        k = 2
        for p_ in ["Democrat", "Republican", "Independent/other"]:
            out(f"[{i + k}] Table E.4 {ch} / {p_} yea", n0(g[(g.party == p_)].vote.sum()))
            out(f"[{i + k + 1}] Table E.4 {ch} / {p_} nay", n0((g[(g.party == p_)].vote == 0).sum()))
            k += 2
        out(f"[{i + 8}] Table E.4 {ch} / present", n0(m.cast_code.between(7, 8).sum()))
        out(f"[{i + 9}] Table E.4 {ch} / not voting", n0((m.cast_code == 9).sum()))
        i += 10
    i = 3688
    for rule, lab in [("R1", "Fixed ±0.25"), ("R2", "Fixed ±0.15"), ("R3", "Fixed ±0.35"), ("R4", "Within-chamber/Congress thirds")]:
        for cl, g in sorted(mv.groupby(rule), key=lambda kv: kv[0].lower()):
            out(f"[{i + 2}] Table E.5 {lab} / {cl} / congressional votes", n0(len(g)))
            out(f"[{i + 3}] Table E.5 {lab} / {cl} / yea rate", fmt_pct(g.vote.mean()))
            i += 4
    return {"binding": binding, "sample": sample, "cats": cats, "s": s, **shown}


T62_N_FEATS = ["dev_magnitude_v2", "chamber_senate", "party_median_gap"]
T62_TAIL = ["log_total_spend_bill", "log_n_actors_bill"]
T62_SEED_P = 20261218


def t62_band(p):
    if pd.isna(p):
        return None
    return "supporter" if p > 0.55 else ("opponent" if p < 0.45 else "neutral")


def t62_summaries(p, col, tag, scope):
    g = p.groupby("bill_id")[col]
    return pd.DataFrame({f"{tag}_mean_{scope}": g.mean(), f"{tag}_share_supporter_{scope}": g.apply(lambda s: float((s > 0.55).mean())),
                         f"{tag}_margin_{scope}": p.assign(_m=(p[col] - 0.5).abs()).groupby("bill_id")["_m"].mean()})


def t62_bill_table(binding, sample, cats):
    bl = pd.read_csv(WORK / "bill_list.csv").drop_duplicates("bill_id").set_index("bill_id")
    rc = pd.read_csv(VOTEVIEW / "HSall_rollcalls.csv", low_memory=False)
    rc = rc[rc.congress.between(104, 118)].set_index(["congress", "chamber", "rollnumber"])
    rows = []
    for b in sample:
        ch, rn, basis = binding[b]
        cong = int(bl.loc[b, "congress"])
        r = rc.loc[(cong, ch, rn)]
        rows.append({"bill_id": b, "congress": cong, "category": cats[b], "bind_chamber": ch,
                     "yea_count": int(r.yea_count), "nay_count": int(r.nay_count), "chamber_senate": int(ch == "Senate")})
    t = pd.DataFrame(rows)
    t["yea_share"] = t.yea_count / (t.yea_count + t.nay_count)
    dv = pd.read_csv(WORK / "deviation_index.csv")[["bill_id", "magnitude_v2"]].rename(columns={"magnitude_v2": "dev_magnitude_v2"})
    t = t.merge(dv, on="bill_id", how="left")
    mem = pd.read_csv(VOTEVIEW / "HSall_members.csv", low_memory=False)
    mem = mem[mem.congress.between(104, 118) & mem.chamber.isin(["House", "Senate"])]
    pm = mem.groupby(["congress", "chamber", "party_code"]).nominate_dim1.median().unstack("party_code")
    gap = (pm[200] - pm[100]).rename("party_median_gap").reset_index()
    t = t.merge(gap, left_on=["congress", "bind_chamber"], right_on=["congress", "chamber"], how="left").drop(columns=["chamber"])
    p = pd.read_csv(WORK / "predictions_actor_product_newstop_final.csv")
    p["bdm_class"] = p.scs.map(t62_band)
    p["bdm_margin"] = (p.scs - 0.5).abs()
    con = p[p.contested]
    agg = p.groupby("bill_id").agg(n_sections_scored=("section_key", "size"), n_contested=("contested", "sum"),
                                   bdm_mean_all=("scs", "mean"), bdm_mean_margin_all=("bdm_margin", "mean"),
                                   bdm_share_pred_supporter_all=("bdm_class", lambda s: (s == "supporter").mean())).reset_index()
    agc = con.groupby("bill_id").agg(bdm_mean_contested=("scs", "mean"), bdm_mean_margin_contested=("bdm_margin", "mean"),
                                     bdm_share_pred_supporter_contested=("bdm_class", lambda s: (s == "supporter").mean())).reset_index()
    agg = agg.merge(agc, on="bill_id", how="left")
    agg["share_contested"] = agg.n_contested / agg.n_sections_scored
    d = pickle.load(open(WORK / "frames_actor_C2_final.pkl", "rb"))
    fr = []
    for (b, s_), (f, c) in d["frames"].items():
        fr.append(pd.DataFrame({"bill_id": b, "client_name": f.client_name.values, "spend": f.spend.values}))
    ar = pd.concat(fr, ignore_index=True)
    act = ar.groupby(["bill_id", "client_name"]).spend.max().reset_index()
    act_b = act.groupby("bill_id").agg(n_actors_bill=("client_name", "nunique"), total_spend_bill=("spend", lambda s: s.fillna(0).sum())).reset_index()
    act_b["log_total_spend_bill"] = np.log1p(act_b.total_spend_bill)
    agg = agg.merge(act_b, on="bill_id", how="left")
    t = t.merge(agg, on="bill_id", how="left")
    t["has_predictions"] = t.n_sections_scored.notna().astype(int)
    t["has_contested"] = (t.n_contested.fillna(0) > 0).astype(int)
    t["log_n_actors_bill"] = np.log(t.n_actors_bill)
    t["passed"] = (t.category != "contested-failed").astype(int)
    S = pd.concat([t62_summaries(p, "weighted_median", "wmx", "all"), t62_summaries(p[p.contested], "weighted_median", "wmx", "contested")], axis=1).reset_index()
    return t.merge(S, on="bill_id", how="left")


def t62_loo(d, feats):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    y = d.passed.to_numpy()
    n = len(d)
    p = np.zeros(n)
    X = d[feats].to_numpy(float) if feats else None
    for i in range(n):
        tr = np.ones(n, bool)
        tr[i] = False
        if feats:
            sc = StandardScaler().fit(X[tr])
            m = LogisticRegression(C=1.0, max_iter=5000).fit(sc.transform(X[tr]), y[tr])
            p[i] = m.predict_proba(sc.transform(X[[i]]))[0, list(m.classes_).index(1)]
        else:
            p[i] = y[tr].mean()
    return p


def t62_score(d, p):
    y = d.passed.to_numpy()
    ll = -np.log(np.clip(np.where(y == 1, p, 1 - p), 1e-12, 1 - 1e-12))
    acc = ((p > 0.5).astype(int) == y)
    return int(acc.sum()), float(acc.mean()), float(ll.mean()), acc.astype(float)


def t62_acc_p(hit_a, hit_b, groups, B=2000):
    g = pd.factorize(groups)[0]
    K = g.max() + 1
    dsum = np.bincount(g, hit_a - hit_b, K)
    nsum = np.bincount(g, minlength=K).astype(float)
    W = boot_draws(T62_SEED_P, K, B, weights=True)
    dd = (W @ dsum) / (W @ nsum)
    return float(min(1.0, 2 * min((dd <= 0).mean(), (dd >= 0).mean())))


def t62_stars(p):
    return "***" if p < .001 else ("**" if p < .01 else ("*" if p < .05 else ""))


def t62_fmap(scope):
    bdm = [f"bdm_mean_{scope}", f"bdm_share_pred_supporter_{scope}", f"bdm_mean_margin_{scope}"]
    wm = [f"wmx_mean_{scope}", f"wmx_share_supporter_{scope}", f"wmx_margin_{scope}"]
    vote = list(T62_N_FEATS)
    return {"A1": [], "A2": vote, "A3": vote + ["share_contested"] + T62_TAIL, "A4": vote + ["share_contested"] + wm + T62_TAIL,
            "A5": vote + ["share_contested"] + bdm + T62_TAIL}


def bill_label_b(b):
    num, cong = b.rsplit("-", 1)
    typ = re.match(r"[a-z]+", num).group(0)
    lab = {"hr": "H.R.", "s": "S.", "hjres": "H.J.Res.", "sjres": "S.J.Res."}[typ]
    c = int(cong)
    suf = "th" if 10 <= c % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(c % 10, "th")
    return f"{lab} {num[len(typ):]} of the {c}{suf} Congress"


def ch6_passage(smp):
    t = t62_bill_table(smp["binding"], smp["sample"], smp["cats"])
    pub = T62_N_FEATS + ["share_contested", "bdm_mean_all", "bdm_share_pred_supporter_all", "bdm_mean_margin_all"] + T62_TAIL
    d87 = t[(t.has_predictions == 1) & t[pub].notna().all(axis=1)].sort_values(["category", "bill_id"]).reset_index(drop=True)
    d60 = t[t.has_contested == 1].sort_values(["category", "bill_id"]).reset_index(drop=True)
    comp = {"A1": None, "A2": "A1", "A3": "A2", "A4": "A3", "A5": "A3"}
    R = {}
    for sample, d, scope in (("87", d87, "all"), ("60c", d60, "contested"), ("60a", d60, "all")):
        hits = {}
        for row, feats in t62_fmap(scope).items():
            k, a, l, h = t62_score(d, t62_loo(d, feats))
            hits[row] = h
            pv = np.nan if comp[row] is None else t62_acc_p(h, hits[comp[row]], d.bill_id.to_numpy())
            R[(sample, row)] = (k, a, l, pv, len(d))

    # USED IN CHAPTER 5 SECTION Bill-Passage Classification
    out("[1484] Table 5.10 all bills", R[("87", "A1")][4])
    out("[1485] Table 5.10 bills with contested Sections", R[("60c", "A1")][4])
    i = 1494
    for row in ["A1", "A2", "A3", "A4", "A5"]:
        for j, smp_ in enumerate(["87", "60c"]):
            k, a, l, pv, n = R[(smp_, row)]
            out(f"[{i + 1 + 4 * j}] Table 5.10 {row} / {smp_} / correct", k)
            out(f"[{i + 2 + 4 * j}] Table 5.10 {row} / {smp_} / accuracy", f"{100 * a:.1f}%")
            out(f"[{i + 3 + 4 * j}] Table 5.10 {row} / {smp_} / log loss", f"{l:.4f}")
            out(f"[{i + 4 + 4 * j}] Table 5.10 {row} / {smp_} / p", "—" if np.isnan(pv) else nl(pv, 3) + t62_stars(pv))
        i += 9
    ex = t[(t.has_predictions == 1) & ~t.bill_id.isin(d87.bill_id)]
    for r in ex.itertuples():
        out("[1483 fn315] bill excluded from the 87", bill_label_b(r.bill_id))
        out("[1483 fn315] its actors / their lobbying expenditure", f"{int(r.n_actors_bill)} / {r.total_spend_bill:g}")
    out("[1541] bills", R[("87", "A1")][4])
    out("[1541] additional bills classified by A4 beyond A2", number_words(R[("87", "A4")][0] - R[("87", "A2")][0]))

    # USED IN APPENDIX E SECTION Bill-Passage Classification
    out("[3779] bills held constant", R[("60a", "A3")][4])
    i = 3789
    for row in ["A3", "A4", "A5"]:
        for j, smp_ in enumerate(["60a", "60c"]):
            k, a, l, pv, n = R[(smp_, row)]
            out(f"[{i + 1 + 3 * j}] Table E.7 {row} / {smp_} / correct", k)
            out(f"[{i + 2 + 3 * j}] Table E.7 {row} / {smp_} / accuracy", f"{100 * a:.1f}%")
            out(f"[{i + 3 + 3 * j}] Table E.7 {row} / {smp_} / log loss", f"{l:.4f}")
        i += 7
    out("[3810] Table E.7 caption bills", R[("60a", "A3")][4])
    out("[3811] A5 bills classified, contested Sections", R[("60c", "A5")][0])
    out("[3811] A5 bills classified, all Sections", R[("60a", "A5")][0])
    out("[3811] A4 bills classified", R[("60c", "A4")][0])
    out("[3811] A3 bills classified", R[("60c", "A3")][0])
    return dict(t=t, R=R)


B_HOUSE_MAJ = {c: 200 for c in CONGRESSES} | {110: 100, 111: 100, 116: 100, 117: 100}
B_SEN_MAJ = {c: 200 for c in CONGRESSES} | {110: 100, 111: 100, 112: 100, 113: 100, 117: 100, 118: 100}
B_OVERRIDE_BILL = "hres611-105"
B_OVERRIDE_ARTICLES = ["Adopting the First Article", "Adopting the Third Article"]


def b_maj_party(cong, ch, dt):
    if ch == "House":
        return B_HOUSE_MAJ[cong]
    if cong == 107:
        if pd.notna(dt) and pd.Timestamp("2001-01-03") <= dt < pd.Timestamp("2001-01-20"):
            return 100
        return 200 if pd.notna(dt) and dt < pd.Timestamp("2001-06-06") else 100
    return B_SEN_MAJ[cong]


def b_stage(row):
    q = str(row.vote_question).strip()
    ql = q.lower()
    if row.chamber == "Senate" and ql == "on the motion":
        t = row.bs_text if isinstance(row.bs_text, str) else None
        if t is not None:
            tl = t.lower()
            if tl.startswith("senate disagreed to the") and "concur" in tl:
                return "concur", "billstatus"
            if VOTE_SM_PROC.search(tl.split(" by yea-nay")[0]) and not tl.startswith("senate concurred") and not tl.startswith("senate agreed"):
                if "concur" in tl and "motion by senator" in tl:
                    return "concur", "billstatus"
                return "procedural", "billstatus"
            if VOTE_SM_CONCUR.search(tl):
                return "concur", "billstatus"
            return "procedural", "billstatus"
        if VOTE_TITLE.match(str(row.vote_desc)) and "Agreed" in str(row.vote_result):
            return "concur", "heuristic_title"
        return "procedural", "heuristic_title"
    if "veto" in ql or "objections of the president" in ql:
        return "override", "question"
    if VOTE_PROC.search(ql):
        return "procedural", "question"
    if "conference report" in ql:
        return "conference", "question"
    if "cloture" in ql:
        return "cloture", "question"
    if "motion to proceed" in ql:
        return "proceed", "question"
    if VOTE_CONCUR.search(ql):
        return "concur", "question"
    if VOTE_INITIAL.search(ql):
        return "initial", "question"
    if row.bill_type in ("hres", "sres", "hconres", "sconres", "hjres", "sjres") and ql in ("on agreeing to the resolution", "on the concurrent resolution", "on the resolution"):
        return "initial", "question"
    if "amendment" in ql:
        return "amendment", "question"
    return "procedural", "question"


def b_billstatus_votes():
    rows = []
    for f in sorted((DATA / "billstatus_cache").glob("BILLSTATUS-*.xml")):
        m = re.match(r"BILLSTATUS-(\d+)([a-z]+)(\d+)\.xml", f.name)
        cong, typ, num = int(m.group(1)), m.group(2), int(m.group(3))
        bill = ET.parse(f).getroot().find("bill")
        for it in bill.find("actions").findall("item"):
            rvs = it.find("recordedVotes")
            if rvs is not None:
                for v in rvs.findall("recordedVote"):
                    rows.append(dict(bill_id=f"{typ}{num}-{cong}", congress=cong, chamber=v.findtext("chamber"), session=int(v.findtext("sessionNumber")),
                                     roll=int(v.findtext("rollNumber")), text=it.findtext("text") or ""))
    return pd.DataFrame(rows)


def b_staged_rollcalls(fp):
    cat = pd.read_csv(WORK / "categories.csv")
    uf = pd.read_csv(WORK / "universe_features.csv")
    uf = uf[uf.bill_id.notna() & (uf.bill_id != "")].drop_duplicates("bill_id").set_index("bill_id")
    fpc = dict(zip(fp.bill_id, fp.congress))
    rc = pd.read_csv(VOTEVIEW / "HSall_rollcalls.csv", low_memory=False)
    rc = rc[rc.congress.isin(CONGRESSES)].copy()
    rc["bn"] = rc.bill_number.map(vs_normbill)
    rc["dt"] = pd.to_datetime(rc["date"], errors="coerce")
    mem = pd.read_csv(VOTEVIEW / "HSall_members.csv", low_memory=False)
    mem = mem[mem.congress.isin(CONGRESSES)]
    pty = {c: dict(zip(g.icpsr, g.party_code)) for c, g in mem.groupby("congress")}
    pres = {c: set(g[g.chamber == "President"].icpsr) for c, g in mem.groupby("congress")}
    vg = vs_vote_loader()
    rows = []
    for b in cat.itertuples():
        if b.pool == "passed_universe":
            toks = [vs_normbill(t) for t in str(uf.loc[b.bill_id, "bill_number"]).split("/") if t and t != "nan"]
            c = int(uf.loc[b.bill_id, "congress"])
            brc = rc[(rc.congress == c) & (rc.bn.isin(toks))]
        else:
            c = int(fpc[b.bill_id])
            brc = rc[(rc.congress == c) & (rc.bn == re.sub(r"-\d+$", "", b.bill_id).upper())]
        for r in brc.itertuples():
            g = vg(c, r.chamber, r.rollnumber)
            rec = dict(bill_id=b.bill_id, pool=b.pool, congress=c, chamber=r.chamber, rollnumber=int(r.rollnumber), clerk_rollnumber=r.clerk_rollnumber,
                       session=r.session, date=r.dt, vote_question=r.vote_question, vote_result=r.vote_result, vote_desc=r.vote_desc,
                       maj=b_maj_party(c, r.chamber, r.dt))
            if g is not None:
                party = g.icpsr.map(pty[c])
                isp = g.icpsr.isin(pres[c])
                grp = np.where(isp, "P", np.where(party == 100, "D", np.where(party == 200, "R", "O")))
                for G in ["D", "R", "O"]:
                    cc = g.cast_code[grp == G].value_counts()
                    for k in range(1, 7):
                        rec[f"{G}{k}"] = int(cc.get(k, 0))
            rows.append(rec)
    r = pd.DataFrame(rows)
    bs = b_billstatus_votes()
    bs["pref"] = bs.text.str.startswith("Resolving differences").astype(int) + bs.text.str.startswith("Passed/agreed").astype(int)
    bs = bs.sort_values(["pref"]).drop_duplicates(["bill_id", "congress", "chamber", "session", "roll"], keep="first")
    own = bs.rename(columns={"roll": "clerk_rollnumber", "text": "bs_text"})[["bill_id", "congress", "chamber", "session", "clerk_rollnumber", "bs_text"]]
    r = r.merge(own, on=["bill_id", "congress", "chamber", "session", "clerk_rollnumber"], how="left")
    anyb = bs.drop_duplicates(["congress", "chamber", "session", "roll"]).rename(columns={"roll": "clerk_rollnumber", "text": "bs_text_any"})
    r = r.merge(anyb[["congress", "chamber", "session", "clerk_rollnumber", "bs_text_any"]], on=["congress", "chamber", "session", "clerk_rollnumber"], how="left")
    r["bs_text"] = r.bs_text.fillna(r.bs_text_any)
    r["bill_type"] = r.bill_id.str.extract(r"^([a-z]+)")[0]
    st = r.apply(b_stage, axis=1, result_type="expand")
    r["stage"], r["stage_src"] = st[0], st[1]
    for G in ["D", "R", "O"]:
        for k in range(1, 7):
            r[f"{G}{k}"] = r[f"{G}{k}"].fillna(0).astype(int)
    return r, cat


def b_passes(y, n, t):
    if t == "60":
        return y >= 60
    if t == "2/3":
        return y >= 2 * (y + n) / 3
    return y > n


def ch4_first_final(vs, smp):
    r0, cat = b_staged_rollcalls(vs["fp"])
    sample = set(smp["sample"])
    P = cat[(cat.passed == True) & cat.max_low.notna()].set_index("bill_id").copy()
    P.loc[B_OVERRIDE_BILL, ["passed", "max_low", "category"]] = [True, 0.0, "contested-passed"]
    art = (r0.bill_id == B_OVERRIDE_BILL) & r0.vote_question.isin(B_OVERRIDE_ARTICLES)
    r = r0[(r0.bill_id.isin(P.index) & r0.stage.isin(["initial", "cloture", "proceed", "concur", "conference", "override"])) | art].copy()
    r["Dy"] = r[["D1", "D2", "D3"]].sum(axis=1)
    r["Dn"] = r[["D4", "D5", "D6"]].sum(axis=1)
    r["Ry"] = r[["R1", "R2", "R3"]].sum(axis=1)
    r["Rn"] = r[["R4", "R5", "R6"]].sum(axis=1)
    r = r[(r.Dy + r.Dn > 0) & (r.Ry + r.Rn > 0)]
    r["low"] = np.minimum(r.Dy / (r.Dy + r.Dn), r.Ry / (r.Ry + r.Rn))
    first = r.sort_values(["date", "rollnumber"]).groupby(["bill_id", "chamber"]).first()[["low"]]
    nrc = r.groupby(["bill_id", "chamber"]).size().rename("n_rc")
    F = pd.read_csv(WORK / "final_votes.csv")
    F = F[F.bill_id.isin(P.index)].copy()
    a3 = r[(r.bill_id == B_OVERRIDE_BILL) & (r.vote_question == B_OVERRIDE_ARTICLES[-1])].iloc[0]
    F = pd.concat([F, pd.DataFrame([dict(bill_id=B_OVERRIDE_BILL, chamber="House", rollnumber=a3.rollnumber, D_yea=a3.Dy, D_nay=a3.Dn, R_yea=a3.Ry, R_nay=a3.Rn)])], ignore_index=True)
    F["lowL"] = np.minimum(F.D_yea / (F.D_yea + F.D_nay), F.R_yea / (F.R_yea + F.R_nay))
    M = F.set_index(["bill_id", "chamber"])[["lowL"]].join(first, how="inner").join(nrc)
    M = M[M.n_rc > 1].reset_index()
    gain = M[(M.low <= .5) & (M.lowL > .5)]
    loss = M[(M.low > .5) & (M.lowL <= .5)]

    # USED IN CHAPTER 4 SECTION Bill Categories
    out("[1005] bills whose first vote lacked majorities of both parties present in the final vote", len(gain))
    out("[1005] bills with the reverse", len(loss))
    out("[1005] of those, bills with under ten percent of the less supportive party voting yea on the first vote", int((gain.low < .1).sum()))
    out("[1005] percent threshold", number_words(10))

    q = r0[r0.stage.isin(["initial", "concur", "conference", "override", "cloture"])].copy()
    bt = q.bs_text.fillna("").str.lower()
    vd = q.vote_desc.astype(str)
    amend_cl = (q.stage == "cloture") & ((bt.str.contains(r"amendment (?:no\. |sa |numbered )|substitute amendment|cloture on amendment") & ~bt.str.contains("house amendment"))
                                         | (bt.eq("") & vd.str.match(r"(?i)(in the nature of|of a perfecting|to )")))
    heur = (q.stage_src == "heuristic_title") & ~pd.Series([(b, n) in VERIFIED_FINALS for b, n in zip(q.bill_id, q.rollnumber)], index=q.index)
    q = q[~amend_cl & ~heur].copy()
    q["Dy"], q["Dn"], q["Ry"], q["Rn"], q["Oy"], q["On"] = q.D1, q.D6, q.R1, q.R6, q.O1, q.O6
    q["yea"] = q.Dy + q.Ry + q.Oy
    q["nay"] = q.Dn + q.Rn + q.On
    uf = pd.read_csv(WORK / "universe_features.csv").drop_duplicates("bill_id").set_index("bill_id")
    const = uf.billname.astype(str).str.contains("(?i)constitution", regex=True)
    q["const_amend"] = q.bill_id.map(const).fillna(False).astype(bool) | q.vote_desc.astype(str).str.contains("(?i)amendment to the constitution", regex=True)

    def thr(x):
        ql_ = str(x.vote_question).lower()
        t = str(x.bs_text).lower() if isinstance(x.bs_text, str) else ""
        if x.stage == "cloture":
            return "60"
        if "60 votes" in t:
            return "60"
        if x.stage == "override" or "suspend the rules" in ql_ or x.const_amend:
            return "2/3"
        return "majority"
    q["threshold"] = q.apply(thr, axis=1)
    q["pred_pass"] = [b_passes(y, n, t) for y, n, t in zip(q.yea, q.nay, q.threshold)]
    q["obs_pass"] = ~q.vote_result.astype(str).str.contains("Fail|Reject|Defeat|Not Agreed|Not Invoked|not invoked|Sustained", case=False, regex=True)
    mm = q.pred_pass != q.obs_pass
    q["vp_tie"] = mm & (q.chamber == "Senate") & q.obs_pass & (q.yea == q.nay)
    q.loc[q.vp_tie, "Oy"] += 1
    q.loc[q.vp_tie, "yea"] += 1
    q["maj_y"] = np.where(q.maj == 100, q.Dy, q.Ry)
    q["maj_n"] = np.where(q.maj == 100, q.Dn, q.Rn)
    q["maj_rolled"] = q.stage.isin(["initial", "concur", "conference", "override"]) & q.obs_pass & (q.maj_n > q.maj_y)
    q["in_sample"] = q.bill_id.isin(sample)
    t2 = F[F.source == "H.Res. final step"]
    add = []
    for t_ in t2.itertuples():
        cong = int(t_.bill_id.split("-")[1])
        add.append(dict(bill_id=t_.bill_id, chamber="House", rollnumber=int(t_.rollnumber), date=pd.Timestamp(t_.date), yea=t_.D_yea + t_.R_yea, nay=t_.D_nay + t_.R_nay,
                        Dy=t_.D_yea, Dn=t_.D_nay, Ry=t_.R_yea, Rn=t_.R_nay, maj=B_HOUSE_MAJ[cong], obs_pass=True, in_sample=t_.bill_id in sample))
    A_ = pd.DataFrame(add)
    A_["maj_rolled"] = np.where(A_.maj == 100, A_.Dn > A_.Dy, A_.Rn > A_.Ry)
    RA_ = pd.concat([q[["bill_id", "chamber", "rollnumber", "date", "yea", "nay", "Dy", "Dn", "Ry", "Rn", "maj", "obs_pass", "in_sample", "maj_rolled"]], A_], ignore_index=True)
    up = mg = 0
    for (b, ch), g in RA_.groupby(["bill_id", "chamber"]):
        rows = list(g.sort_values(["date", "rollnumber"]).itertuples())
        for a, z in zip(rows[:-1], rows[1:]):
            N1, N2 = a.yea + a.nay, z.yea + z.nay
            if not N1 or not N2:
                continue
            s1, s2 = a.yea / N1, z.yea / N2
            if not (((s1 - .5) * (s2 - .5) < 0) or (a.obs_pass != z.obs_pass)) or s2 <= s1:
                continue
            contrib = {p_: getattr(z, f"{p_}y") / N2 - getattr(a, f"{p_}y") / N1 for p_ in ["D", "R"]}
            minp = "R" if z.maj == 100 else "D"
            up += 1
            mg += max(["D", "R"], key=lambda p_: contrib[p_]) == minp
    rolled = RA_[(RA_.maj_rolled == True) & (RA_.in_sample == True)].bill_id.nunique()
    out("[1006] instances where minority party growth carried the support increase", mg)
    out("[1006] instances where support grew across successive votes", up)
    out("[1006] sample bills on which the majority party was rolled", number_words(rolled))


SEVEN = ["scs", "weighted_median", "compromise", "mean_voter", "prince", "butler", "nbs"]
G34_NAMES = {"weighted_median": "WM", "scs": "BDM", "compromise": "Achen", "mean_voter": "MeanV", "prince": "PRINCE", "butler": "Butler", "nbs": "Nash"}
MODEL_NAME = {"scs": "BDM", "weighted_median": "Condorcet winner", "compromise": "Achen weighted mean", "mean_voter": "Unweighted mean",
              "prince": "PRINCE", "butler": "Butler", "nbs": "Nash bargaining"}
CATS = [("bipartisan-passed", "bipartisan-passed"), ("contested-passed", "party-line-passed"), ("contested-failed", "failed")]
CLASSES = ["supporter", "opponent", "neutral"]
SEED_BOOT = 20260728
DIS_SEED, DIS_B = 20261028, 1000
BODY_SPILL = re.compile(r"^\s*\d+[A-Za-z]?\.\s")
TITLE_NAMES = {
    "2": "The Congress", "5": "Gov't Organization", "6": "Domestic Security",
    "7": "Agriculture", "8": "Immigration", "10": "Armed Forces",
    "12": "Banks & Banking", "15": "Commerce & Trade", "16": "Conservation",
    "18": "Crimes", "19": "Customs Duties", "20": "Education",
    "21": "Food & Drugs", "22": "Foreign Relations", "23": "Highways",
    "25": "Indians", "26": "Internal Revenue", "28": "Judiciary",
    "29": "Labor", "30": "Mineral Lands", "31": "Money & Finance",
    "33": "Navigable Waters", "34": "Crime Control", "38": "Veterans",
    "40": "Public Buildings", "41": "Public Contracts",
    "42": "Public Health & Welfare", "43": "Public Lands",
    "45": "Railroads", "46": "Shipping", "47": "Telecommunications",
    "49": "Transportation", "50": "War & Nat'l Defense",
    "52": "Voting & Elections", "54": "National Park Service"}
MIN_DOMAIN_N = 40


def bill_name(b):
    num, cong = b.rsplit("-", 1)
    typ = re.match(r"[a-z]+", num).group(0)
    lab = {"hr": "H.R.", "s": "S.", "hjres": "H.J. Res.", "sjres": "S.J. Res."}[typ]
    c = int(cong)
    suf = "th" if 10 <= c % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(c % 10, "th")
    return f"{lab} {num[len(typ):]} of the {c}{suf} Congress"


def extract_usc(text):
    out_ = set()
    for t, s in USC_RE.findall(text):
        out_.add((int(t), s))
    for s, t in OFTITLE_RE.findall(text):
        out_.add((int(t), s))
    return out_


def tokenize_words(text):
    return re.findall(r"[A-Za-z0-9]+", (text or "").lower())


def wc(text):
    return len(tokenize_words(text))


def endpoints(versions_present):
    ranked = [v for v in VERSION_ORDER if v in versions_present]
    if not ranked:
        return None, None
    return ranked[-1], ranked[0]


def pid_factory(early_usc, late_usc):
    e_t = set().union(*early_usc.values()) if early_usc else set()
    l_t = set().union(*late_usc.values()) if late_usc else set()
    shared = e_t & l_t

    def pid(uscs, k):
        if not uscs:
            return f"KEY:{k}"
        for u in uscs:
            if u in shared:
                return f"USC:{u[0]}-{u[1]}"
        return f"USC:{uscs[0][0]}-{uscs[0][1]}"
    return pid


def load_frames():
    return pickle.load(open(WORK / "frames_actor_C2_final.pkl", "rb"))


def load_pred(measure, d, kind="final"):
    df = pd.read_csv(WORK / f"predictions_actor_{measure}_newstop_{kind}.csv", float_precision="round_trip")
    assert df[K].drop_duplicates().shape[0] == len(df)
    df["contested"] = df.contested.astype(str).str.lower().eq("true")
    ref = pd.DataFrame(list(d["frames"].keys()), columns=K)
    df = ref.merge(df, on=K, how="left", validate="1:1").reset_index(drop=True)
    o = pd.read_csv(WORK / "outcome_rows.csv")
    st = {(b, s): x for b, s, x in zip(o.bill_id, o.section_key, o.status)}
    df["status"] = [st.get((b, s), "single_version") for b, s in zip(df.bill_id, df.section_key)]
    df["rule_free"] = df.status.isin(RULE_FREE)
    return df


def frame_rows(d):
    rows = []
    for (b, s), (f, con) in d["frames"].items():
        g = f.copy()
        g["bill_id"], g["section_key"], g["contested_frame"] = b, s, bool(con)
        rows.append(g)
    return pd.concat(rows, ignore_index=True)


def bases(df):
    rows = {}
    dec = df.target.isin(["supporter", "opponent"])
    con = df.contested
    for name in SEVEN:
        calls = df[name].map(band)
        ok = calls == df.target
        rows[name] = {
            "contested_3class": round(100 * ok[con].mean(), 1),
            "decided_fights": round(100 * ok[con & dec].mean(), 1),
            "all_decided": round(100 * ok[dec].mean(), 1),
            "one_sided_decided": round(100 * ok[~con & dec].mean(), 1),
            "all_3class": round(100 * ok.mean(), 1),
            "upset_recall": round(100 * ok[con & (df.target == "opponent")].mean(), 1),
            "sup_correct": int(ok[con & (df.target == "supporter")].sum()),
            "opp_correct": int(ok[con & (df.target == "opponent")].sum()),
            "neu_correct": int(ok[con & (df.target == "neutral")].sum()),
            "total_correct": int(ok[con].sum()),
            "n_defined_predictions": int(df[name].notna().sum())}
    d = {"n_contested": int(con.sum()), "n_decided_fights": int((con & dec).sum()), "n_all_decided": int(dec.sum()),
         "n_one_sided_decided": int((~con & dec).sum()), "n_all": len(df),
         "n_opponent_won": int((con & (df.target == "opponent")).sum()), "n_standoff": int((con & (df.target == "neutral")).sum()),
         "n_supporter_won": int((con & (df.target == "supporter")).sum())}
    return rows, d


def g34(df, replace=False):
    con = df[df.contested].copy()
    calls = {m: df[m].map(band) for m in G34_NAMES}
    out_ = {}
    acc = pd.DataFrame({nm: (calls[m][con.index] == con.target).astype(float) for m, nm in G34_NAMES.items()})
    acc["bill_id"] = con.bill_id.values
    ba = acc.groupby("bill_id").mean()
    out_["bills_with_contested"] = int(len(ba))
    out_["equal_bill_means"] = {nm: round(100 * float(ba[nm].mean()), 2) for nm in G34_NAMES.values()}
    rng = np.random.default_rng(1787)
    k = int(con.target.value_counts().min())
    idx = {c: con.index[con.target == c].to_numpy() for c in CLASSES}
    bal = {nm: [] for nm in G34_NAMES.values()}
    for _ in range(1000):
        draw = np.concatenate([rng.choice(idx[c], k, replace=replace) for c in CLASSES])
        for m, nm in G34_NAMES.items():
            bal[nm].append(float((calls[m][draw] == con.target[draw]).mean()))
    out_["balanced"] = {"draw_size": k, "models": {nm: {"balanced_pct": round(100 * np.array(v).mean(), 1), "full": 100 * np.array(v).mean()}
                                                   for nm, v in bal.items()}}
    return out_


def pairwise(df, B=2000):
    con = df[df.contested].reset_index(drop=True)
    hits = {m: (con[m].map(band) == con.target).to_numpy() for m in SEVEN}
    bills = sorted(con.bill_id.unique())
    bix = con.bill_id.map({b: i for i, b in enumerate(bills)}).to_numpy()
    nb = np.bincount(bix, minlength=len(bills)).astype(float)
    hb = {m: np.bincount(bix, weights=hits[m].astype(float), minlength=len(bills)) for m in SEVEN}
    idx = boot_draws(SEED_BOOT, len(bills), B)
    rows = []
    for a, b in combinations(SEVEN, 2):
        ha, hb_ = hits[a], hits[b]
        n10, n01 = int((ha & ~hb_).sum()), int((~ha & hb_).sum())
        p = float(stats.binomtest(min(n10, n01), n10 + n01, 0.5).pvalue) if n10 + n01 else np.nan
        pa, pb = hb[a] / nb, hb[b] / nb
        dd = pa - pb
        t = stats.ttest_1samp(dd, 0)
        diff_boot = (hb[a][idx].sum(1) - hb[b][idx].sum(1)) / nb[idx].sum(1)
        rows.append({"model_a": a, "model_b": b, "pooled_diff_pp": 100 * (ha.mean() - hb_.mean()), "mcnemar_exact_p": p,
                     "boot_diff_lo_pp": 100 * float(np.percentile(diff_boot, 2.5)), "boot_diff_hi_pp": 100 * float(np.percentile(diff_boot, 97.5)),
                     "equal_bill_paired_t_p": float(t.pvalue)})
    return pd.DataFrame(rows)


def model_block(df):
    con = df[df.contested]
    rows, den = bases(df)
    g = g34(df)
    o = {"n_all": len(df), "n_con": len(con), "bills_con": con.bill_id.nunique(), "den": den,
         "always_supporter_correct": int((con.target == "supporter").sum()),
         "always_supporter_pct": 100 * float((con.target == "supporter").mean()),
         "always_supporter_all_pct": 100 * float((df.target == "supporter").mean())}
    for m in SEVEN:
        hit = con[m].map(band) == con.target
        o[m] = {"correct_con": int(hit.sum()), "pct_con": 100 * float(hit.mean()), "pct_all": 100 * float((df[m].map(band) == df.target).mean()),
                "rows": rows[m], "equal_bill": g["equal_bill_means"][G34_NAMES[m]],
                "balanced": g["balanced"]["models"][G34_NAMES[m]]["balanced_pct"], "balanced_full": g["balanced"]["models"][G34_NAMES[m]]["full"]}
        for c, lab in CATS:
            gc = con[con.category == c]
            o[m][f"cat_{lab}"] = 100 * float((gc[m].map(band) == gc.target).mean()) if len(gc) else np.nan
    for c, lab in CATS:
        gc = con[con.category == c]
        o[f"n_{lab}"] = len(gc)
    o["equal_bill_n"] = g["bills_with_contested"]
    return o


def table58(df, B=10000, seed=20260728):
    con = df[df.contested].reset_index(drop=True)
    hitA = (con.scs.map(band) == con.target).to_numpy(float)
    hitB = (con.compromise.map(band) == con.target).to_numpy(float)
    res = {}
    frames = [("all", con.index.to_numpy())] + [(lab, np.where(con.category == c)[0]) for c, lab in CATS]
    for keyname, ix in frames:
        s = con.iloc[ix]
        bills = sorted(s.bill_id.unique())
        if not len(s):
            res[keyname] = {"n": 0, "bills": 0}
            continue
        bix = s.bill_id.map({x: i for i, x in enumerate(bills)}).to_numpy()
        nb = np.bincount(bix, minlength=len(bills)).astype(float)
        ha = np.bincount(bix, weights=hitA[ix], minlength=len(bills))
        hb = np.bincount(bix, weights=hitB[ix], minlength=len(bills))
        point = 100 * (ha.sum() - hb.sum()) / nb.sum()
        idx = boot_draws(seed, len(bills), B)
        dd = 100 * (ha[idx].sum(1) - hb[idx].sum(1)) / nb[idx].sum(1)
        lo, hi = np.percentile(dd, [2.5, 97.5])
        res[keyname] = {"n": len(s), "bills": len(bills), "always_support": 100 * float((s.target == "supporter").mean()),
                        "achen": 100 * hb.sum() / nb.sum(), "bdm": 100 * ha.sum() / nb.sum(), "diff": point, "lo": lo, "hi": hi}
    return res


def boot_ratio(num, den, bills, B=2000, seed=20260728):
    ub, inv = np.unique(bills, return_inverse=True)
    n_b = np.bincount(inv, weights=num, minlength=len(ub))
    d_b = np.bincount(inv, weights=den, minlength=len(ub))
    idx = boot_draws(seed, len(ub), B)
    with np.errstate(invalid="ignore", divide="ignore"):
        est = n_b[idx].sum(axis=1) / d_b[idx].sum(axis=1)
    est = est[np.isfinite(est)]
    return float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))


def side_totals(rows):
    r = rows.copy()
    r["side56"] = np.where(r.x < 0.5, "opponent", "supporter")
    g = r.groupby(["bill_id", "section_key", "side56"]).agg(N=("client_name", "nunique"), T=("spend", "sum")).reset_index()
    w = g.pivot_table(index=["bill_id", "section_key"], columns="side56", values=["N", "T"]).fillna(0.0)
    w.columns = [f"{a}_{'sup' if b == 'supporter' else 'opp'}" for a, b in w.columns]
    w = w.reset_index()
    meta = rows[["bill_id", "section_key", "target", "category", "contested"]].drop_duplicates()
    return w.merge(meta, on=["bill_id", "section_key"], how="left", validate="1:1")


def table56(S):
    cnt, spd = S[S.count_pick != "tie"], S[S.spend_pick != "tie"]
    both = S[(S.count_pick != "tie") & (S.spend_pick != "tie")]
    dis = both[both.count_pick != both.spend_pick]
    diff = (both.count_pick == both.target).to_numpy(float) - (both.spend_pick == both.target).to_numpy(float)
    lo, hi = boot_ratio(diff, np.ones(len(both)), both.bill_id.to_numpy())
    return {"count_eligible": len(cnt), "count_correct": int((cnt.count_pick == cnt.target).sum()),
            "spend_eligible": len(spd), "spend_correct": int((spd.spend_pick == spd.target).sum()),
            "both": len(both), "count_correct_both": int((both.count_pick == both.target).sum()),
            "spend_correct_both": int((both.spend_pick == both.target).sum()),
            "diff_pp": 100 * float(diff.mean()), "diff_lo": 100 * lo, "diff_hi": 100 * hi,
            "disagree": len(dis), "disagree_count_won": int((dis.count_pick == dis.target).sum()),
            "disagree_spend_won": int((dis.spend_pick == dis.target).sum())}


def actor_rows_t10(d, P):
    A = frame_rows(d)
    A = A.merge(P[K + ["contested", "target", "category"]], on=K, how="left", validate="m:1")
    return A[K + ["client_name", "x", "spend", "contested", "target", "category"]]


def band_edge(df):
    c = df.contested.to_numpy(bool)
    o = {}
    for m in SEVEN:
        v = df[m].to_numpy(float)
        incl = np.where(np.isnan(v), "none", np.where(v > .55 - 1e-9, "supporter", np.where(v < .45 + 1e-9, "opponent", "neutral")))
        o[m] = 100 * (incl == df.target.to_numpy())[c].mean()
    return o


def onset_frame(P):
    pred = P.copy()
    pred["sec_q"] = pred.groupby("bill_id").cumcount() / pred.groupby("bill_id").section_key.transform("size").clip(lower=1)
    rows = []
    for b, g in pred.groupby("bill_id"):
        mat_p = WORK / "coalitions" / b / "client_section_matrix_corrected.parquet"
        cap_p = WORK / "coalitions" / b / "client_capability_salience_completed.csv"
        if not (mat_p.exists() and cap_p.exists()):
            continue
        mat = pd.read_parquet(mat_p)
        mm = mat.set_index("client_name") if "client_name" in mat.columns else mat
        cap = pd.read_csv(cap_p).set_index("client_name")
        for r in g.itertuples():
            sec = r.section_key
            if sec not in mm.columns:
                continue
            stakers = mm.index[mm[sec] > 0]
            spend = cap.bill_spend.reindex(stakers).fillna(0.0)
            rows.append({"bill_id": b, "section_key": sec, "contested": bool(r.contested), "sec_q": float(r.sec_q),
                         "n_orgs": int(len(stakers)), "cap_sum": float(np.log1p(spend).sum()), "spend_sum": float(spend.sum())})
    return pd.DataFrame(rows)


def contest_design(frame):
    X = pd.DataFrame({"log_orgs": np.log1p(frame.n_orgs), "log_mass": np.log1p(frame.spend_sum), "sec_q": frame.sec_q})
    return sm.add_constant(X)


def contest_fit(y, Xc, groups):
    return sm.Logit(y, Xc).fit(disp=0, cov_type="cluster", cov_kwds={"groups": groups}, maxiter=200)


def ame_one_actor(m, Xc, n_orgs):
    b = m.params
    V = m.cov_params().to_numpy()
    p_hat = np.asarray(m.predict(Xc))
    lam = p_hat * (1 - p_hat)
    N = np.asarray(n_orgs, dtype=float)
    eta = np.log(p_hat / (1 - p_hat))
    bO = float(b["log_orgs"])
    eta2 = eta + bO * (np.log1p(N + 1) - np.log1p(N))
    p2 = 1 / (1 + np.exp(-eta2))
    X0 = Xc.to_numpy()
    X1 = X0.copy()
    X1[:, list(Xc.columns).index("log_orgs")] = np.log1p(N + 1)
    G = ((p2 * (1 - p2))[:, None] * X1 - lam[:, None] * X0).mean(axis=0)
    sd = float(np.sqrt(G @ V @ G))
    mu = float((p2 - p_hat).mean())
    return {"ame_pp": mu * 100, "ame_ci_lo_pp": (mu - 1.96 * sd) * 100, "ame_ci_hi_pp": (mu + 1.96 * sd) * 100}


def pairwise_D(S, O):
    S = np.asarray(S, dtype=float)
    O = np.asarray(O, dtype=float)
    n = S + O
    D = np.full(n.shape, np.nan)
    m = n >= 2
    D[m] = 2.0 * S[m] * O[m] / (n[m] * (n[m] - 1.0))
    return D


def dis_per_bill_stats(bill_ids, D, n, elig):
    d = pd.DataFrame({"bill_id": bill_ids[elig], "x": np.log2(n[elig]), "D": D[elig]})
    d["xt"] = d.x - d.groupby("bill_id").x.transform("mean")
    d["xx"] = d.xt ** 2
    d["xy"] = d.xt * d.D
    g = d.groupby("bill_id", sort=True)
    return pd.DataFrame({"N": g.size(), "sumD": g.D.sum(), "Sxx": g.xx.sum(), "Sxy": g.xy.sum()})


def dis_slope(st, m=None, scheme="section"):
    m = np.ones(len(st)) if m is None else m
    if scheme == "section":
        num, den = (m * st.Sxy).sum(), (m * st.Sxx).sum()
    else:
        num, den = (m * st.Sxy / st.N).sum(), (m * st.Sxx / st.N).sum()
    return float(100 * num / den) if den > 0 else np.nan


def dis_boot(st):
    rng = np.random.default_rng(DIS_SEED)
    nbills = len(st)
    rows = []
    for r in range(DIS_B):
        idx = rng.integers(0, nbills, size=nbills)
        m = np.bincount(idx, minlength=nbills).astype(float)
        rows.append({"slope_pp_section_weighted": dis_slope(st, m, "section"), "slope_pp_equal_bill": dis_slope(st, m, "equal_bill")})
    return pd.DataFrame(rows)


def disagreement(d, P):
    fr = P[K + ["contested"]].reset_index(drop=True)
    n_sec = len(fr)
    key = fr[K].reset_index().rename(columns={"index": "sec"})
    A = frame_rows(d)[K + ["client_name", "x"]].rename(columns={"x": "strength"})
    cells = A.merge(key, on=K, how="inner", validate="many_to_one")
    cells["label"] = np.where(cells.strength < 0.5, "O", np.where(cells.strength > 0.5, "S", "N"))
    bills = sorted(fr.bill_id.unique())
    bcode = {b: i for i, b in enumerate(bills)}
    nb = len(bills)
    sec_bill = fr.bill_id.map(bcode).to_numpy()
    S = np.bincount(cells.sec[cells.label == "S"], minlength=n_sec)
    O = np.bincount(cells.sec[cells.label == "O"], minlength=n_sec)
    N = np.bincount(cells.sec[cells.label == "N"], minlength=n_sec)
    n = S + O
    D = pairwise_D(S, O)
    elig = n >= 2
    contested = (O >= 1) & ((S + N) >= 1)
    dc = cells[cells.label != "N"].sort_values(["bill_id", "client_name", "section_key"], kind="mergesort").reset_index(drop=True)
    grp, _ = pd.factorize(dc.bill_id + "\x1f" + dc.client_name, sort=False)
    opp = (dc.label == "O").to_numpy().astype(np.int64)
    dsec = dc.sec.to_numpy()
    eidx = np.flatnonzero(elig)
    e_bill_raw = sec_bill[eidx]
    N_b = np.bincount(e_bill_raw, minlength=nb)
    has_b = N_b > 0

    def stats_from(lab):
        Ov = np.bincount(dsec, weights=lab, minlength=n_sec)
        Sv = n - Ov
        Dv = pairwise_D(Sv, Ov)
        con = (Ov >= 1) & ((Sv + N) >= 1)
        De = Dv[eidx]
        bsum = np.bincount(e_bill_raw, weights=De, minlength=nb)
        return {"share_contested_full_frame": float(con.mean()), "meanD_section_weighted": float(De.mean()),
                "meanD_equal_bill": float((bsum[has_b] / N_b[has_b]).mean())}
    act = stats_from(opp.astype(float))
    rng = np.random.default_rng(DIS_SEED)
    recs = []
    for r in range(DIS_B):
        keys = rng.random(len(dc))
        order = np.lexsort((keys, grp))
        recs.append(stats_from(opp[order].astype(float)))
    rp = pd.DataFrame(recs)
    st = dis_per_bill_stats(fr.bill_id.to_numpy(), D, n, elig)
    bt = dis_boot(st)
    return {"actual": act, "perm": rp, "contested_check": int(contested.sum()), "n_sec": n_sec,
            "eligible_sections": int(elig.sum()), "eligible_bills": int(fr.bill_id[elig].nunique()),
            "informative_bills": int((st.Sxx > 1e-12).sum()),
            "slope_section": dis_slope(st, None, "section"), "slope_equal_bill": dis_slope(st, None, "equal_bill"), "boot": bt}


def classify(hd):
    if not isinstance(hd, str) or not hd.strip():
        return "untitled"
    t = hd.lower().strip().rstrip(".")
    fm_terms = r"(short titles?|table of contents|purposes?|findings|references|principles|objectives|statement of purpose|amendment of 1986 code|and|of this act)"
    if re.fullmatch(rf"({fm_terms}[;,.\s]*)+", t):
        return "front matter"
    if "definition" in t:
        return "definitions"
    if "sense of" in t:
        return "sense of congress"
    if "effective date" in t or re.match(r"^applicability\b", t):
        return "effective dates"
    if ("authorization of appropriations" in t or "authorizations of appropriations" in t or "appropriation" in t or re.search(r"\bfunding\b", t)):
        return "money provisions"
    if (re.search(r"\breports?\b", t) or re.search(r"\bstud(y|ies)\b", t) or "comptroller general" in t):
        return "reports & studies"
    if (re.search(r"\bpenalt", t) or re.search(r"\benforcement\b", t) or re.search(r"\bprohibit", t)):
        return "enforcement & penalties"
    if re.search(r"\bgrants?\b", t):
        return "grant programs"
    if re.search(r"\bestablish", t) or "office of" in t or re.search(r"\bcreation\b", t):
        return "new bodies & programs"
    if "technical" in t and ("amendment" in t or "correction" in t):
        return "technical amendments"
    return "substantive (other)"


def stake_long(mat):
    mat = mat.copy()
    mat.index.name = None
    mat.columns = [str(c) for c in mat.columns]
    s = mat.reset_index().melt(id_vars="index", var_name="section_key", value_name="v")
    return s[s.v == 1].rename(columns={"index": "client_name"})[["client_name", "section_key"]]


def s4_dollars(b, pos, stk, spend=None):
    pos = pos[~pos.unclear.astype(bool)].copy()
    cl = pd.read_csv(WORK / "coalitions" / b / "client_capability_salience.csv").set_index("client_name")
    if spend is not None:
        cl["bill_spend"] = spend.reindex(cl.index).to_numpy()
    pos = pos[pos.client_name.isin(cl.index)].merge(stk, on=["client_name", "section_key"], how="inner")
    pos["side"] = np.where(pos.strength < 0.5, "oppose", "support")
    pos["bill_spend"] = cl.reindex(pos.client_name).bill_spend.to_numpy()
    pos["salience"] = cl.reindex(pos.client_name).salience.to_numpy()
    pos["coalition_id"] = -1
    g = pos.groupby(["section_key", "coalition_id", "side"]).agg(spend_sum=("bill_spend", "sum"), s_unit=("salience", "mean")).reset_index()
    g = g[np.isfinite(g.s_unit)]
    return g.groupby("section_key").spend_sum.sum()


def aca_dollars(b, cur, stk):
    cs = pd.read_csv(WORK / "coalitions" / b / "client_capability_salience.csv").set_index("client_name")
    p = cur[~cur.unclear.astype(bool)][["client_name", "section_key"]]
    p = p[p.client_name.isin(cs.index)].merge(stk, on=["client_name", "section_key"])
    p["bill_spend"] = cs.reindex(p.client_name).bill_spend.to_numpy()
    return p.groupby("section_key").bill_spend.sum()


def section_areas(P):
    sec = pd.read_parquet(WORK / "sections.parquet")
    canon = sec[sec.is_canon].copy()
    rows = []
    for r in canon.itertuples():
        u = sorted(extract_usc(r.text or ""))
        hd = r.heading if isinstance(r.heading, str) and not BODY_SPILL.match(r.heading) else ""
        rows.append(dict(bill_id=r.bill_id, section_key=str(r.sec_label), usc_titles=";".join(str(t) for t in sorted({t for t, _ in u})),
                         has_code_target=bool(u), sec_type=classify(hd)))
    U = pd.DataFrame(rows).drop_duplicates(K)
    m = P[K + ["contested"]].merge(U, on=K, how="left", validate="1:1")
    m["has_code_target"] = m.has_code_target.fillna(False).astype(bool)
    prim = m.usc_titles.astype(str).str.split(";").str[0]
    m["prim_title"] = np.where(m.has_code_target, prim, "NEW")
    counts = m.prim_title.value_counts()
    big = {t for t in counts.index if t == "NEW" or counts[t] >= MIN_DOMAIN_N}
    t_folded = int(m.loc[~m.prim_title.isin(big), "prim_title"].nunique())
    m["domain"] = np.where(m.prim_title.isin(big), m.prim_title.map(lambda t: "New authority" if t == "NEW" else TITLE_NAMES.get(t, f"Title {t}")),
                           f"{t_folded} other Code titles")
    PC = ["client_name", "section_key", "strength", "amend", "unclear"]
    RIF = pd.read_parquet(WORK / "readings_in_force.parquet")
    km = pd.read_csv(WORK / "section_key_map.csv")
    ks = km[(km.relation == "same key") & (km.text_unchanged == "yes")]
    text_same = set(zip(ks.bill_id, ks.new_key))
    aff = set(pd.read_csv(WORK / "recut_bills.csv").bill_id)
    cc = pd.read_csv(WORK / "capability_completed.csv")
    comp = {b: g.set_index("client_name").completed_dollars for b, g in cc.groupby("bill_id")}
    dr = []
    for b in sorted(P.bill_id.unique()):
        st0 = stake_long(pd.read_parquet(WORK / "coalitions" / b / "client_section_matrix.parquet"))
        cur = RIF[RIF.bill_id == b][PC].reset_index(drop=True)
        if b in aff:
            stW = stake_long(pd.read_parquet(WORK / "links" / f"{b}.parquet"))
            keep0 = st0[[(b, s) in text_same for s in st0.section_key]]
            stF = pd.concat([keep0, stW], ignore_index=True).drop_duplicates()
        else:
            stF = st0
        dd = aca_dollars(b, cur, stF) if b == "hr3590-111" else s4_dollars(b, cur, stF, spend=comp.get(b))
        dr.append(pd.DataFrame({"bill_id": b, "section_key": dd.index, "section_attributed_dollars": dd.values}))
    m = m.merge(pd.concat(dr, ignore_index=True), on=K, how="left")
    dom = m.groupby("domain").agg(n=("section_key", "size"), contested_share=("contested", "mean"),
                                  dollars=("section_attributed_dollars", lambda s: float(s.sum(skipna=True)))).reset_index()
    typ = m.groupby("sec_type").agg(n=("section_key", "size"), contested_share=("contested", "mean")).reset_index()
    return m, dom, typ


def epact_words(bill, key):
    sec = pd.read_parquet(WORK / "sections.parquet", columns=["bill_id", "version", "sec_label", "text"])
    g = sec[sec.bill_id == bill]
    early, late = endpoints(set(g.version))
    ge, gl = g[g.version == early], g[g.version == late]
    e_wc = {r.sec_label: wc(r.text) for r in ge.itertuples()}
    l_wc = {r.sec_label: wc(r.text) for r in gl.itertuples()}
    e_usc = {r.sec_label: sorted(extract_usc(r.text or "")) for r in ge.itertuples()}
    l_usc = {r.sec_label: sorted(extract_usc(r.text or "")) for r in gl.itertuples()}
    pid = pid_factory(e_usc, l_usc)
    e_ids = {k: pid(u, k) for k, u in e_usc.items()}
    l_ids = {k: pid(u, k) for k, u in l_usc.items()}
    ew_, lw_ = defaultdict(float), defaultdict(float)
    for k, w in e_wc.items():
        ew_[e_ids[k]] += w
    for k, w in l_wc.items():
        lw_[l_ids[k]] += w
    p = l_ids[key] if key in l_ids else e_ids[key]
    return ew_.get(p), lw_.get(p)


def jev_parse(variant, resp):
    out_ = dict(position=None, p_unclear=None)
    ans = resp.get("answers") or {}
    get = lambda k: ans.get(k) or {}
    pos, unc = get("position"), get("unclear")
    score = pos.get("score") if pos.get("type") == "score" else None
    pu = unc.get("noul") if unc.get("type") == "noul" else None
    if score is not None:
        out_["position"] = score / 6 if variant == "main" else 1 - score / 6
    if pu is not None:
        out_["p_unclear"] = pu if variant == "main" else 1 - pu
    return out_


def jev_cls(position, unclear):
    if unclear:
        return "unclear"
    return "support" if position >= .55 else "oppose" if position <= .45 else "mid"


def jev_agreement():
    rows = []
    for f in sorted((DATA / "answers" / "jev_check").glob("*.json")):
        if f.name.endswith(".error.json"):
            continue
        rec = json.load(open(f))
        pr = jev_parse("main", rec["response"])
        org, sk = rec["pair"].split("||")
        rows.append(dict(bill_id=rec["bill_id"], client_name=org, section_key=sk, js=pr["position"],
                         ju=bool(pr["p_unclear"] is not None and pr["p_unclear"] >= .5)))
    J = pd.DataFrame(rows)
    J = J[J.js.notna()]
    R = pd.read_parquet(WORK / "readings_in_force.parquet")
    B = J.merge(R[["bill_id", "client_name", "section_key", "strength", "unclear"]], on=["bill_id", "client_name", "section_key"], how="inner", validate="1:1")
    B["cs"] = [jev_cls(p, bool(u)) for p, u in zip(B.strength, B.unclear)]
    B["cj"] = [jev_cls(p, u) for p, u in zip(B.js, B.ju)]
    both = B.cs.isin(["support", "oppose"]) & B.cj.isin(["support", "oppose"])
    return {"pairs": len(B), "both_side": int(both.sum()), "same_side_pct": 100 * float((B.cs == B.cj)[both].mean())}


def strategy_counts():
    sp = pd.read_csv(WORK / "strategy" / "strategy_pairs.csv")
    split = pd.read_csv(WORK / "strategy" / "strategy_split.csv")
    cut = pd.read_csv(WORK / "strategy" / "strategy_cutoffs.csv").set_index("cutoff").value
    v = sp[(sp.role == "rule validating") & sp.eligible]
    sp_ = pd.read_csv(WORK / "strategy" / "spending_pairs.csv")
    al = pd.read_csv(WORK / "strategy" / "ally_pairs.csv")
    mv = pd.read_csv(WORK / "strategy" / "position_moves_rule_validating.csv").merge(v[["bill_id", "section_key", "focal_side", "group"]], on=["bill_id", "section_key", "focal_side"])
    away = mv[(mv.grid_delta.abs() == 0.05) & (mv.m0_class == "away_from_m0")]
    avail = away.drop_duplicates(["bill_id", "section_key", "focal_side"]).groupby("group").size()
    sr = pd.read_csv(WORK / "strategy" / "spread_pairs.csv")
    sr = sr[sr.n_members > 1]
    return {"no_tenfold": int(sp_.G_m10.isna().sum()), "allocation_pairs": len(sr), "allocation_bills": int(sr.bill_id.nunique()), "n_generating": int((split.role == "rule generating").sum()), "n_validating": int((split.role == "rule validating").sum()),
            "pairs": len(v), "sections": int(v[K].drop_duplicates().shape[0]), "bills": int(v.bill_id.nunique()),
            "groups": v.group.value_counts().to_dict(), "cut_closest": float(cut.iloc[0]), "cut_middle": float(cut.iloc[1]),
            "spend_cut_middle": float(cut.iloc[3]), "position_available": avail.to_dict(),
            "spend_pairs": len(sp_), "spend_actor_bill_pairs": int(sp_[["bill_id", "focal_name"]].drop_duplicates().shape[0]),
            "ally_pairs": len(al), "ally_sections": int(al[K].drop_duplicates().shape[0]), "ally_bills": int(al.bill_id.nunique())}


def stopping_table():
    S = pd.read_csv(WORK / "stopping" / "STOPPING_PILOT_SUMMARY.csv").set_index("config")
    sel = pd.read_csv(WORK / "stopping" / "STOPPING_PILOT_SELECTION.csv")
    rem = pd.read_csv(WORK / "stopping" / "STOPPING_PILOT_REMOVALS.csv")
    return {"S": S, "sections": len(sel), "removals": len(rem)}


def c_context():
    d = load_frames()
    P = load_pred("product", d)
    PM = load_pred("mention", d)
    PS = load_pred("spending", d)
    A = frame_rows(d)
    ctx = {"d": d, "P": P, "PM": PM, "PS": PS, "A": A}
    ctx["full"] = model_block(P)
    ctx["rf"] = model_block(P[P.rule_free].reset_index(drop=True))
    ctx["t58"] = table58(P)
    ctx["pw"] = pairwise(P)
    ctx["edge"] = band_edge(P)
    sal = {}
    for lab, q in (("mention", PM), ("spending", PS), ("product", P)):
        qc = q[q.contested]
        sal[lab] = {m: 100 * float((qc[m].map(band) == qc.target).mean()) for m in SEVEN}
    ctx["sal"] = sal
    qc = load_pred("mention", d, "common")
    qc = qc[qc.contested]
    ctx["sal_common"] = {m: 100 * float((qc[m].map(band) == qc.target).mean()) for m in SEVEN}
    T = actor_rows_t10(d, P)
    S = side_totals(T[T.contested])
    S["count_pick"] = np.select([S.N_sup > S.N_opp, S.N_opp > S.N_sup], ["supporter", "opponent"], "tie")
    S["spend_pick"] = np.select([S.T_sup > S.T_opp, S.T_opp > S.T_sup], ["supporter", "opponent"], "tie")
    ctx["t56"] = table56(S)
    on = onset_frame(P)
    ctx["onset"] = on
    Xc = contest_design(on)
    m = contest_fit(on.contested.astype(int), Xc, on.bill_id)
    ctx["reg"] = m
    ctx["ame"] = ame_one_actor(m, Xc, on.n_orgs)
    ctx["dis"] = disagreement(d, P)
    return ctx


def coverage_counts(P):
    sec = pd.read_parquet(WORK / "sections.parquet", columns=["bill_id", "sec_label", "text", "is_canon"])
    canon = sec[sec.is_canon]
    hits = canon.text.fillna("").map(lambda t: len(extract_usc(t)) > 0)
    bills90 = sorted(p.stem for p in (WORK / "links").glob("*.parquet"))
    linked, linked_bills = 0, set()
    for b in bills90:
        m = pd.read_parquet(WORK / "links" / f"{b}.parquet")
        cols = [c for c in m.columns if m[c].sum() > 0]
        linked += len(cols)
        if cols:
            linked_bills.add(b)
    c90 = canon[canon.bill_id.isin(bills90)]
    return {"sections_94": len(canon), "bills_94": int(canon.bill_id.nunique()), "code_94": int(hits.sum()), "bills_90": len(bills90),
            "sections_90": len(c90), "linked": linked, "linked_bills": len(linked_bills), "scored": len(P), "scored_bills": int(P.bill_id.nunique()),
            "bdm": int(P.scs.notna().sum()), "bdm_bills": int(P[P.scs.notna()].bill_id.nunique()), "contested": int(P.contested.sum()),
            "contested_bills": int(P[P.contested].bill_id.nunique()), "unscored_bills": sorted(set(bills90) - set(P.bill_id))}


def position_counts():
    R = pd.read_parquet(WORK / "readings_in_force.parquet")
    pos = pd.read_parquet(WORK / "positions.parquet")
    ab = R.groupby(["bill_id", "client_name"]).agg(n=("unclear", "size"), u=("unclear", "sum")).reset_index()
    w, o = ab[ab.n > 20], ab[ab.n == 1]
    acc = R[(R.bill_id == "hr3684-117") & (R.client_name == "AMERICAN CHEMISTRY COUNCIL") & (R.section_key == "SEC_80201")]
    return {"readings": len(R), "unclear": int(R.unclear.astype(bool).sum()), "unclear_over_20": 100 * w.u.sum() / w.n.sum(),
            "unclear_one": 100 * o.u.sum() / o.n.sum(), "model_rows": len(pos), "amend": int(pos.amend.astype(bool).sum()),
            "acc_80201": float(acc.strength.iloc[0])}


def salience_counts(d, A):
    V = pd.read_csv(WORK / "salience_measures.csv", float_precision="round_trip")
    pairs = A[["bill_id", "client_name"]].drop_duplicates()
    Vf = pairs.merge(V, on=["bill_id", "client_name"], how="left", validate="1:1")
    r = {"pairs": len(Vf), "defined": {m: int(Vf[m].notna().sum()) for m in ("s_M", "s_E", "s_P")}, "undefined": int(Vf.s_E.isna().sum())}
    r["dist"] = {m: (float(Vf[m].dropna().median()), float(Vf[m].dropna().quantile(.25)), float(Vf[m].dropna().quantile(.75))) for m in ("s_M", "s_E", "s_P")}
    r["rho"] = {}
    for a_, b_ in (("s_M", "s_E"), ("s_M", "s_P"), ("s_E", "s_P")):
        Y = Vf[[a_, b_]].dropna()
        r["rho"][(a_, b_)] = float(stats.spearmanr(Y[a_], Y[b_])[0])
    r["rho_n"] = int(Vf[["s_M", "s_E"]].dropna().shape[0])
    r["reason"] = Vf.loc[Vf.s_E.isna(), "s_E_reason"].value_counts().to_dict()
    r["cmax"] = float(A.c.max())
    return r


def octant_counts():
    vw = pd.read_csv(WORK / "ch5_22309_round1_views.csv")
    of = pd.read_csv(WORK / "ch5_22309_round1_offers.csv")
    ns = vw[vw.focal.str.contains("NORFOLK SOUTHERN")]
    br = vw[vw.focal.str.contains("BRIGHTLINE")]
    pick = lambda df, col, pat: df[df[col].str.upper().str.contains(pat, regex=False)]
    a = pick(pick(of, "challenger", "NORFOLK SOUTHERN"), "target", "CALIFORNIA INTERCITY RAIL")
    b = pick(pick(of, "challenger", "BRIGHTLINE"), "target", "ASSOCIATION OF AMERICAN RAILROADS")
    c = pick(of[of.selected.astype(bool)], "target", "ASSOCIATION OF AMERICAN RAILROADS")
    e = pick(pick(of[of.selected.astype(bool)], "target", "NORFOLK SOUTHERN"), "challenger", "GENESEE")
    return {"ns_n": len(ns), "ns_oct1": int((ns.C_octant == 1).sum()), "br_n": len(br), "br_oct8": int((br.C_octant == 8).sum()),
            "br_oct7": int((br.C_octant == 7).sum()), "ca_from": float(a.x_target.iloc[0]), "ca_to": float(a.proposed.iloc[0]),
            "aar_fraction": float(b.fraction.iloc[0]), "aar_from": float(c.x_target.iloc[0]), "aar_to": float(c.proposed.iloc[0]),
            "ns_move": float(e.movement.iloc[0]), "moveon": pick(ns, "rival", "MOVEON.ORG").iloc[0]}


def engine_params():
    r = pd.read_csv(WORK / "leverage" / "removal_records_record_newstop.csv", usecols=["engine_params"], low_memory=False)
    ep = sorted(r.engine_params.dropna().unique())[0]
    return dict(kv.split("=", 1) for kv in ep.split(";"))


def star_cells(vals, fmt):
    mx = max(vals.values())
    return {k: fmt(v) + ("*" if v == mx else "") for k, v in vals.items()}


# USED IN CHAPTER 5 SECTION Section Linkage
def link_k_contested(d, k):
    n, mats = 0, {}
    for (b, s), (f, c) in d["frames"].items():
        if b not in mats:
            mats[b] = pd.read_parquet(WORK / f"links_k{k}" / f"{b}.parquet")
        m = mats[b]
        if s not in m.columns:
            continue
        g = f[f.client_name.isin(set(m.index[m[s] > 0]))]
        n += int(len(g) > 0 and (g.x < 0.5).any() and (g.x >= 0.5).any())
    return n


# USED IN CHAPTER 5 SECTION Chapter 5: Section-Level Data, Models, and Evidence
def chapter_5(ctx):
    P, F, RFm = ctx["P"], ctx["full"], ctx["rf"]
    cov = coverage_counts(P)
    pos = need("c_pos")
    sal = salience_counts(ctx["d"], ctx["A"])
    t56, t58, pw = ctx["t56"], ctx["t58"], ctx["pw"]
    PW = {(r.model_a, r.model_b): r for r in pw.itertuples()}

    # USED IN CHAPTER 5 SECTION Chapter 5: Section-Level Data, Models, and Evidence
    out("[1095] sample size in words", number_words(cov["bills_90"]) + "-bill")
    out("[1098] Sections examined", n0(cov["scored"]))
    out("[1098] number of prediction models", number_words(len(SEVEN)))
    out("[1098 fn254] bills used", cov["scored_bills"])

    # USED IN CHAPTER 5 SECTION Data, Actor Links, and Section Outcomes
    out("[1110] candidate bills", number_words(cov["bills_94"]))
    out("[1110] Sections identified in the candidate bills", n0(cov["sections_94"]))
    out("[1110] of them linked to a provision of the U.S. Code", n0(cov["code_94"]))
    out("[1110] Sections in the final bills", n0(cov["sections_90"]))
    out("[1110] final bills", number_words(cov["bills_90"]))
    rows51 = [("[1118]", "[1119]", "[1120]", "[1121]", cov["bills_90"], cov["sections_90"]),
              ("[1123]", "[1124]", "[1125]", "[1126]", cov["linked_bills"], cov["linked"]),
              ("[1128]", "[1129]", "[1130]", "[1131]", cov["scored_bills"], cov["scored"]),
              ("[1133]", "[1134]", "[1135]", "[1136]", cov["bdm_bills"], cov["bdm"]),
              ("[1138]", "[1139]", "[1140]", "[1141]", cov["contested_bills"], cov["contested"])]
    for a, b, c, e, nb, ns in rows51:
        out(f"{a} Table 5.1 bills", nb)
        out(f"{b} Table 5.1 Sections", n0(ns))
        out(f"{c} Table 5.1 percent of bills", f1(100 * nb / cov["bills_90"]))
        out(f"{e} Table 5.1 percent of Sections", f1(100 * ns / cov["sections_90"]))
    out("[1143] Sections linked to an actor", n0(cov["linked"]))
    out("[1143] Sections with position, capability and salience", n0(cov["bdm"]))
    out("[1143] bills without scored Sections", number_words(len(cov["unscored_bills"])).capitalize())
    for b in cov["unscored_bills"]:
        out("[1143] bill without scored Sections", bill_name(b))

    # USED IN CHAPTER 5 SECTION Classifying Section Outcomes
    iw, ew = epact_words("hr6-109", "SEC_404")
    out("[1145] Section 404 of the Energy Policy Act of 2005, words in the first version", int(iw))
    out("[1145] Section 404 of the Energy Policy Act of 2005, words in the last version", int(ew))
    out("[1145] Section 404 outcome under the five percent band", "supporter" if ew > iw * 1.05 else ("opponent" if ew < iw * 0.95 else "neutral"))
    b5 = pd.read_csv(WORK / "outcome_rows.csv").set_index(K).side
    sc = P.set_index(K).index
    for pct_, i in ((1, "123"), (10, "70")):
        bx = pd.read_csv(WORK / f"outcome_rows_band{pct_}.csv").set_index(K).side
        kk = sc[sc.isin(b5.index)]
        out(f"[1145 fn259] Sections that change classification with a {pct_} percent band", int((bx.reindex(kk) != b5.reindex(kk)).sum()))
    out("[1145 fn259] Sections present in the earliest and latest versions", n0(int(P.rule_free.sum())))

    # USED IN CHAPTER 5 SECTION Section Linkage
    lk = pd.read_parquet(WORK / "links" / "hr3684-117.parquet")
    for i, nm in ((1161, "U.S. CHAMBER OF COMMERCE"), (1165, "AMERICAN CHEMISTRY COUNCIL"), (1169, "EARTHJUSTICE"), (1173, "NATIONWIDE INSURANCE")):
        for j, s in enumerate(("SEC_11206", "SEC_22204", "SEC_40206")):
            out(f"[{i + j}] Table 5.2 {nm.title()} / {s}", int(lk.loc[nm, s]))
    for k_ in (3, 4):
        out(f"[1154 fn267] contested Sections when links need {number_words(k_)} shared words", n0(link_k_contested(ctx["d"], k_)))

    # USED IN CHAPTER 5 SECTION Deriving Position Data
    out("[1183] actor-Section position estimates", n0(pos["readings"]))
    # USED IN CHAPTER 5 SECTION LLM Validity
    out("[1185 fn273] model rows with the amend flag", n0(pos["amend"]))
    out("[1185 fn273] model position readings", n0(pos["model_rows"]))

    # USED IN CHAPTER 5 SECTION LLM Validity
    jv = jev_agreement()
    out("[1185] position estimates", n0(pos["readings"]))
    out("[1185] pairs re-read by Jev", n0(jv["pairs"]))
    out("[1185] Jev and Sonnet on the same side, percent", f1(jv["same_side_pct"]))
    out("[1185] support: pairs both readers placed on a side", jv["both_side"])
    out("[1186] American Chemistry Council position on Section 80201", f2(pos["acc_80201"]))

    # USED IN CHAPTER 5 SECTION Section Coverage
    out("[1188] Sections in the ninety bills", n0(cov["sections_90"]))
    out("[1188] Sections linked to an actor", n0(cov["linked"]))
    out("[1188] Sections retained", n0(cov["scored"]))
    out("[1188] bills retained", cov["scored_bills"])
    out("[1188] position estimates", n0(pos["readings"]))
    out("[1188] estimates marked unclear", n0(pos["unclear"]))
    out("[1190] percent unclear, actors linked to more than twenty Sections", f1(pos["unclear_over_20"]))
    out("[1190] percent unclear, actors linked to one Section", f1(pos["unclear_one"]))

    # USED IN CHAPTER 5 SECTION Salience
    out("[1202] actor-bill pairs with combined salience", n0(sal["defined"]["s_P"]))
    out("[1202] actor-bill pairs", n0(sal["pairs"]))
    out("[1202] undefined pairs", n0(sal["undefined"]))
    out("[1202] undefined pairs with no usable amount", n0(sal["reason"].get("every bill-linked windowed report lacks an amount", 0)))
    out("[1202] undefined pairs with no positive expenditure", number_words(sal["reason"].get("no positive windowed total expenditure", 0)))
    out("[1204] Spearman correlation, mention and spending share", f"{sal['rho'][('s_M', 's_E')]:.3f}")

    # USED IN CHAPTER 5 SECTION Bargaining in the BDM Model
    oc = octant_counts()
    out("[1271] Norfolk Southern pairs in the conflict octant, focal actor favored", oc["ns_oct1"])
    out("[1271] Norfolk Southern pairs", oc["ns_n"])
    out("[1271] Brightline rivals expected to give ground", oc["br_oct8"])
    out("[1271] Brightline pairs", oc["br_n"])
    out("[1271] Brightline rivals expected to capitulate", oc["br_oct7"])
    mo = oc["moveon"]
    out("[1272] MoveOn.org position", f"{mo.x_rival:.2f}")
    out("[1272] Norfolk Southern's expected utility from challenging MoveOn.org, own view", f"{mo.A_x:.3f}")
    out("[1272] MoveOn.org's expected utility, own view", f"{mo.B_y:.3f}")
    out("[1272] MoveOn.org's expected utility, Norfolk Southern's view", f"{mo.A_y:.3f}")
    out("[1281] Table 5.5 California Intercity Rail Corridors moves from", nl(oc["ca_from"], 2))
    out("[1281] Table 5.5 California Intercity Rail Corridors moves to", nl(oc["ca_to"], 2))
    out("[1284] Table 5.5 Brightline / Association of American Railroads fraction", nl(oc["aar_fraction"], 3))
    out("[1285] Table 5.5 Association of American Railroads moves from", nl(oc["aar_from"], 2))
    out("[1285] Table 5.5 Association of American Railroads moves to", nl(oc["aar_to"], 2))
    out("[1289] Table 5.5 Norfolk Southern movement", nl(oc["ns_move"], 2))
    out("[1295] Norfolk Southern movement", nl(oc["ns_move"], 2))

    # USED IN CHAPTER 5 SECTION Contestation in the Aggregate
    m_, dom, typ = section_areas(P)
    ds = dom.set_index("domain")
    word5 = lambda v: number_words(int(5 * round(100 * v / 5)))
    out("[1299] highest area contest rate, words", "over " + word5(ds.contested_share.max()))
    out("[1299] lowest area contest rate, words", word5(ds.contested_share.min()))
    out("[1302] Armed Forces contest rate, words", word5(ds.contested_share["Armed Forces"]))
    out("[1302] War and National Defense contest rate, words", word5(ds.contested_share["War & Nat'l Defense"]))
    out("[1302] Banks and Banking contest rate, words", word5(ds.contested_share["Banks & Banking"]))
    out("[1302] Immigration contest rate, words", word5(ds.contested_share["Immigration"]))
    out("[1302] support: area contest rates, percent", "; ".join(f"{k} {100 * v:.1f}" for k, v in ds.contested_share.sort_values(ascending=False).items()))
    tt = typ[typ.sec_type != "front matter"].sort_values("contested_share", ascending=False)
    out("[1302] Section type with the highest contest rate", tt.sec_type.iloc[0].split()[0])
    out("[1303] areas of federal law", number_words(len(dom)))
    out("[1303] Spearman correlation, attributed lobbying and contest rate", f"{stats.spearmanr(ds.dollars, ds.contested_share)[0]:+.2f}")
    out("[1303 fn300] Pearson correlation", nl(stats.pearsonr(ds.dollars, ds.contested_share)[0], 2, True))

    # USED IN CHAPTER 5 SECTION Actor Count and Spending
    m = ctx["reg"]
    out("[1307] Sections in the regression", n0(len(ctx["onset"])))
    out("[1307] coefficient on actor count", f"{m.params['log_orgs']:.4f}")
    out("[1307] p-value on actor count", "p " + pv3(m.pvalues["log_orgs"]))
    out("[1307] coefficient on lobbying expenditure", f"{m.params['log_mass']:.4f}")
    out("[1307] p-value on lobbying expenditure", nl(m.pvalues["log_mass"], 4))
    out("[1307] average change per additional actor, points", f"{ctx['ame']['ame_pp']:.3f}")
    out("[1307] interval lower", f"{ctx['ame']['ame_ci_lo_pp']:.3f}")
    out("[1307] interval upper", f"{ctx['ame']['ame_ci_hi_pp']:.3f}")
    dis = ctx["dis"]
    out("[1308] contest rate under random reassignment, percent", f1(100 * dis["perm"].share_contested_full_frame.mean()))
    out("[1308] contest rate in the data, percent", f1(100 * dis["actual"]["share_contested_full_frame"]))

    # USED IN CHAPTER 5 SECTION The Effect of Actor Count and Spending on Outcomes
    out("[1311] side with more actors correct", n0(t56["count_correct_both"]))
    out("[1311] side with more actors percent", f1(100 * t56["count_correct_both"] / t56["both"]))
    out("[1311] side with more spending correct", n0(t56["spend_correct_both"]))
    out("[1311] side with more spending percent", f1(100 * t56["spend_correct_both"] / t56["both"]))
    out("[1312] accuracy gap, points", f1(t56["diff_pp"]))
    out("[1312] interval lower", f1(t56["diff_lo"]))
    out("[1312] interval upper", f1(t56["diff_hi"]))
    out("[1316] Table 5.6 matched Sections", "Matched " + n0(t56["both"]) + " Sections")
    own = {"count": 100 * t56["count_correct"] / t56["count_eligible"], "spend": 100 * t56["spend_correct"] / t56["spend_eligible"]}
    both = {"count": 100 * t56["count_correct_both"] / t56["both"], "spend": 100 * t56["spend_correct_both"] / t56["both"]}
    so = star_cells(own, lambda v: f"{v:.2f}%")
    sb = star_cells(both, lambda v: f"{v:.1f}%")
    out("[1318] Table 5.6 side with more actors eligible", n0(t56["count_eligible"]))
    out("[1319] Table 5.6 side with more actors accuracy", f"{so['count']} ({n0(t56['count_correct'])} correct)")
    out("[1320] Table 5.6 side with more actors, matched", f"{sb['count']} ({n0(t56['count_correct_both'])} correct)")
    out("[1322] Table 5.6 side with more spending eligible", n0(t56["spend_eligible"]))
    out("[1323] Table 5.6 side with more spending accuracy", f"{so['spend']} ({n0(t56['spend_correct'])} correct)")
    out("[1324] Table 5.6 side with more spending, matched", f"{sb['spend']} ({n0(t56['spend_correct_both'])} correct)")
    out("[1326] Sections where the two rules pick opposite sides", n0(t56["disagree"]))
    out("[1326] actor count prevailed", t56["disagree_count_won"])
    out("[1326] spending prevailed", t56["disagree_spend_won"])

    # USED IN CHAPTER 5 SECTION Pooled Accuracy and the Supporter Benchmark
    out("[1330] contested Sections", n0(F["n_con"]))
    out("[1330] supporter outcomes", n0(F["always_supporter_correct"]))
    out("[1330] supporter outcomes percent", f1(F["always_supporter_pct"]))
    for m_ in ("compromise", "mean_voter", "weighted_median", "scs"):
        out(f"[1330] {MODEL_NAME[m_]} correct contested", n0(F[m_]["correct_con"]))
    rset = P[P.contested & ~P.rule_free & (P.target == "supporter")]
    rfc = P[P.contested & P.rule_free]
    out("[1330 fn303] contested Sections with supporter outcomes", n0(F["always_supporter_correct"]))
    out("[1330 fn303] supporter outcomes set because the Section was new", n0(len(rset)))
    out("[1330 fn303] contested Sections in the earliest and latest versions", n0(len(rfc)))
    out("[1330 fn303] benchmark accuracy, all contested", f1(F["always_supporter_pct"]))
    out("[1330 fn303] benchmark accuracy, both versions", f1(RFm["always_supporter_pct"]))
    out("[1330 fn303] supporter outcomes, both versions", RFm["always_supporter_correct"])
    out("[1330 fn303] contested Sections, both versions", RFm["n_con"])
    out("[1330 fn303] support: best model accuracy, both versions", f1(max(RFm[m_]["pct_con"] for m_ in SEVEN)))
    out("[1330 fn303] contested Sections", n0(F["n_con"]))
    r = PW[("scs", "compromise")]
    out("[1330 fn305] Achen minus BDM, points", f2(-r.pooled_diff_pp))
    out("[1330 fn305] interval lower", um(f"{-r.boot_diff_hi_pp:.2f}"))
    out("[1330 fn305] interval upper", f"{-r.boot_diff_lo_pp:+.2f}")
    r = PW[("scs", "weighted_median")]
    out("[1330 fn305] Condorcet minus BDM, points", f2(-r.pooled_diff_pp))
    out("[1330 fn305] interval lower", um(f"{-r.boot_diff_hi_pp:.2f}"))
    out("[1330 fn305] interval upper", f"{-r.boot_diff_lo_pp:+.2f}")
    e = ctx["edge"]
    out("[1330 fn305] Condorcet winner accuracy with .55 and .45 counted as sides", f1(e["weighted_median"]))
    out("[1330 fn305] BDM accuracy with .55 and .45 counted as sides", f1(e["scs"]))
    out("[1330 fn305] top model with edges counted", MODEL_NAME[max(e, key=e.get)])
    out("[1330 fn305] contested Sections in the earliest and latest versions", n0(RFm["n_con"]))
    best_rf = max(SEVEN, key=lambda m_: RFm[m_]["pct_con"])
    out("[1330 fn305] best model on those Sections", MODEL_NAME[best_rf])
    out("[1330 fn305] its accuracy", f1(RFm[best_rf]["pct_con"]))
    t57_con = {"sup": F["always_supporter_pct"], **{m_: F[m_]["pct_con"] for m_ in SEVEN}}
    t57_all = {"sup": F["always_supporter_all_pct"], **{m_: F[m_]["pct_all"] for m_ in SEVEN}}
    c_con = star_cells(t57_con, pc1)
    c_all = star_cells(t57_all, pc1)
    out("[1336] Table 5.7 always supporter correct", n0(F["always_supporter_correct"]))
    out("[1337] Table 5.7 always supporter contested accuracy", c_con["sup"])
    out("[1338] Table 5.7 always supporter all-Section accuracy", c_all["sup"])
    for i, m_ in zip((1340, 1344, 1348, 1352, 1356, 1360, 1364), ("compromise", "mean_voter", "weighted_median", "prince", "scs", "butler", "nbs")):
        out(f"[{i}] Table 5.7 {MODEL_NAME[m_]} correct contested", n0(F[m_]["correct_con"]))
        out(f"[{i + 1}] Table 5.7 {MODEL_NAME[m_]} contested accuracy", c_con[m_])
        out(f"[{i + 2}] Table 5.7 {MODEL_NAME[m_]} all-Section accuracy", c_all[m_])
    out("[1368] supporter benchmark correct beyond the best model", n0(F["always_supporter_correct"] - max(F[m_]["correct_con"] for m_ in SEVEN)))
    out("[1368] BDM opponent outcomes identified, percent", f1(F["scs"]["rows"]["upset_recall"]))
    out("[1368] Achen opponent outcomes identified, percent", f1(F["compromise"]["rows"]["upset_recall"]))
    con_ = P[P.contested]
    out("[1368] supporter benchmark opponent outcomes identified", number_words(int(round(100 * float(((con_.target == "opponent") & (con_.target == "supporter")).sum()) / max(int((con_.target == "opponent").sum()), 1)))))

    # USED IN CHAPTER 5 SECTION Accuracy by Bill Category
    out("[1370] contested Sections, bipartisan-passed", n0(F["n_bipartisan-passed"]))
    out("[1370] Achen, bipartisan-passed", f1(F["compromise"]["cat_bipartisan-passed"]))
    out("[1370] BDM, bipartisan-passed", f1(F["scs"]["cat_bipartisan-passed"]))
    out("[1370] contested Sections, failed", n0(F["n_failed"]))
    out("[1370] BDM, failed", f1(F["scs"]["cat_failed"]))
    out("[1370] Achen, failed", f1(F["compromise"]["cat_failed"]))
    out("[1370] supporter benchmark, failed", f"{t58['failed']['always_support']:.0f}")
    for (i, lab) in ((1378, "bipartisan-passed"), (1384, "party-line-passed"), (1390, "failed"), (1396, "all")):
        t = t58[lab]
        out(f"[{i}] Table 5.8 {lab} bills / Sections", f"{t['bills']} / {n0(t['n']) if lab != 'all' else t['n']}")
        out(f"[{i + 1}] Table 5.8 {lab} always support", pc1(t["always_support"]))
        out(f"[{i + 2}] Table 5.8 {lab} Achen", pc1(t["achen"]))
        out(f"[{i + 3}] Table 5.8 {lab} BDM", pc1(t["bdm"]))
        lo, hi = (t["lo"], t["hi"]) if lab != "all" else (PW[("scs", "compromise")].boot_diff_lo_pp, PW[("scs", "compromise")].boot_diff_hi_pp)
        out(f"[{i + 4}] Table 5.8 {lab} BDM minus Achen [interval]", f"{'+' if t['diff'] > 0 else ''}{t['diff']:.1f} [{lo:.1f}, {'+' if hi > 0 else ''}{hi:.1f}]")
    passed = F["n_bipartisan-passed"] + F["n_party-line-passed"]
    out("[1402] percent of contested Sections from passed bills", f1(100 * passed / F["n_con"]))
    out("[1402] support: Achen and BDM accuracy over the benchmark on failed bills", f"{F['compromise']['cat_failed'] / t58['failed']['always_support']:.2f}, {F['scs']['cat_failed'] / t58['failed']['always_support']:.2f}")
    out("[1402] ratio on failed bills in words", "more than " + number_words(int(min(F["compromise"]["cat_failed"], F["scs"]["cat_failed"]) // t58["failed"]["always_support"])) + " times")
    stakes = pd.read_csv(WORK / "ch5_stakes_sections.csv")
    out("[1403] Sections in the expected-utility regression", n0(len(stakes)))
    out("[1405] BDM minus Achen on failed bills, points", f1(t58["failed"]["diff"]))

    # USED IN CHAPTER 5 SECTION Bills Weighted Equally
    out("[1407] equal-bill accuracy, Achen", f"{F['compromise']['equal_bill']:.2f}")
    out("[1407] equal-bill accuracy, unweighted mean", f"{F['mean_voter']['equal_bill']:.2f}")
    out("[1407] equal-bill accuracy, Condorcet winner", f"{F['weighted_median']['equal_bill']:.2f}")
    out("[1407] equal-bill accuracy, BDM", f"{F['scs']['equal_bill']:.2f}")

    # USED IN CHAPTER 5 SECTION Outcome Categories Weighted Equally
    out("[1409] supporter outcomes, percent of contested", f1(F["always_supporter_pct"]))
    for m_ in ("nbs", "compromise", "mean_voter", "scs", "weighted_median"):
        out(f"[1409] balanced accuracy, {MODEL_NAME[m_]}", f1(F[m_]["balanced"]))
    out("[1410] Achen minus Nash, every Section equal, points", f1(round(F["compromise"]["pct_con"], 1) - round(F["nbs"]["pct_con"], 1)))
    out("[1410] Nash minus Achen, outcome categories equal, points", f1(F["nbs"]["balanced"] - F["compromise"]["balanced"]))
    out("[1410] Nash change, points", f1(F["nbs"]["balanced"] - round(F["nbs"]["pct_con"], 1)))
    out("[1410] Achen change, points", f1(round(F["compromise"]["pct_con"], 1) - F["compromise"]["balanced"]))
    out("[1410 fn307] contested Sections in the first and last versions", n0(RFm["n_con"]))
    out("[1410 fn307] Nash, every Section equal", f1(RFm["nbs"]["pct_con"]))
    out("[1410 fn307] Nash, outcome categories equal", f1(RFm["nbs"]["balanced"]))
    out("[1410 fn307] Nash rank both ways", "last" if all(RFm["nbs"][k] == min(RFm[m_][k] for m_ in SEVEN) for k in ("pct_con", "balanced")) else "not last")

    # USED IN CHAPTER 5 SECTION Sensitivity to the Salience Measure
    s9 = ctx["sal"]
    cols = {lab: star_cells({m_: s9[lab][m_] for m_ in SEVEN}, pc1) for lab in ("mention", "spending", "product")}
    for i, m_ in zip((1418, 1422, 1426, 1430, 1434, 1438, 1442), ("compromise", "mean_voter", "weighted_median", "scs", "prince", "butler", "nbs")):
        for j, lab in enumerate(("mention", "spending", "product")):
            out(f"[{i + j}] Table F.6 (Chapter 5) {MODEL_NAME[m_]} / {lab}", cols[lab][m_])
    wm = [s9[lab]["weighted_median"] for lab in s9]
    out("[1446] Condorcet winner range across salience measures, points", f1(round(max(wm), 1) - round(min(wm), 1)))
    out("[1446] Achen lowest", f1(min(s9[lab]["compromise"] for lab in s9)))
    out("[1446] Achen highest", f1(max(s9[lab]["compromise"] for lab in s9)))
    out("[1446] BDM lowest", f1(min(s9[lab]["scs"] for lab in s9)))
    out("[1446] BDM highest", f1(max(s9[lab]["scs"] for lab in s9)))

    # USED IN CHAPTER 5 SECTION Conclusions
    out("[1600] contest rate in the data, percent", f1(100 * dis["actual"]["share_contested_full_frame"]))
    out("[1600] contest rate under random reassignment, percent", f1(100 * dis["perm"].share_contested_full_frame.mean()))
    out("[1600] identical contested Sections", n0(t56["both"]))
    out("[1600] side with more actors, percent", f1(100 * t56["count_correct_both"] / t56["both"]))
    out("[1600] side with more expenditure, percent", f1(100 * t56["spend_correct_both"] / t56["both"]))
    out("[1601] contested Sections", n0(F["n_con"]))
    out("[1601] Achen accuracy", f1(F["compromise"]["pct_con"]))
    out("[1601] BDM accuracy", f1(F["scs"]["pct_con"]))
    out("[1601] number of models", number_words(len(SEVEN)))
    out("[1601] supporter benchmark", f1(F["always_supporter_pct"]))


# USED IN APPENDIX C SECTION Capability
def appendix_c(ctx):
    sal = salience_counts(ctx["d"], ctx["A"])

    # USED IN APPENDIX C SECTION Salience and effective capability
    cc = pd.read_csv(WORK / "capability_completed.csv")
    out("[3193 fn362] bills whose dollars include searched 2022 reports", number_words(cc.bill_id.nunique()))
    for (i, m) in ((3199, "s_M"), (3203, "s_E"), (3207, "s_P")):
        med, lo, hi = sal["dist"][m]
        out(f"[{i}] Table C.1 {m} median", nl(med, 3))
        out(f"[{i + 1}] Table C.1 {m} interquartile range", f"{nl(lo, 3)}–{nl(hi, 3)}")
        out(f"[{i + 2}] Table C.1 {m} defined pairs", n0(sal["defined"][m]))
    for i, pr in ((3214, ("s_M", "s_E")), (3216, ("s_M", "s_P")), (3218, ("s_E", "s_P"))):
        out(f"[{i}] Table C.2 Spearman {pr[0]} and {pr[1]}", f"{sal['rho'][pr]:.3f}")
    out("[3219] Table C.2 pairs", n0(sal["rho_n"]))
    out("[3220] actor-bill pairs without a spending share", n0(sal["undefined"]))


# USED IN APPENDIX D SECTION Prediction Models
def appendix_d(ctx):
    sal = salience_counts(ctx["d"], ctx["A"])

    # USED IN APPENDIX D SECTION Prediction Models
    out("[3246] fixed capability normalizer", f"{sal['cmax']:.10f}")

    # USED IN APPENDIX D SECTION BDM Stopping Rules
    ep = engine_params()
    out("[3288] movement tolerance", nl(float(ep["tol"]), 2))
    out("[3288] complete rounds below the tolerance", number_words(int(ep["consec"])))
    out("[3288] round ceiling", ep["max_rounds"])
    sd = stopping_table()
    S = sd["S"]
    out("[3289] contested Sections in the comparison", number_words(sd["sections"]))
    out("[3289] actor removals", n0(sd["removals"]))
    for i, cfg in ((3295, "current"), (3299, "tol010"), (3303, "tol005"), (3307, "tol001")):
        r = S.loc[cfg]
        out(f"[{i}] Table D.1 {cfg} predictions within .01, intact / removal",
            f"{100 * r['S1_intact_share_dpred_le_.01']:.1f}% / {100 * r['S1_removal_share_dpred_le_.01']:.1f}%")
        out(f"[{i + 1}] Table D.1 {cfg} changed categories, intact / removal", f"{int(r.n_call_changes_intact)} / {int(r.n_call_changes_removal)}")
        out(f"[{i + 2}] Table D.1 {cfg} leverage within .01", f"{100 * r['S3_share_dlev_le_.01']:.1f}%")
    ok = [nl(float(c[3:]) / 100, 2) for c in ("tol010", "tol005", "tol001") if bool(S.loc[c].ADEQUATE)]
    out("[3311] tolerances meeting every criterion", ", ".join(ok))
    out("[3311] support: computation of the .01 tolerance relative to the reference (stored timings)", f"{S.loc['tol001'].cpu_rel_reference:.3f}")

    # USED IN APPENDIX D SECTION Strategic Simulation Procedure
    st = strategy_counts()
    out("[3353] selection bills", number_words(st["n_generating"]))
    out("[3353] assessment bills", number_words(st["n_validating"]))
    out("[3353] actor-Section pairs", n0(st["pairs"]))
    out("[3353] contested Sections", n0(st["sections"]))
    out("[3353] assessment bills with pairs", number_words(st["bills"]))
    for g in ("closest", "middle", "farthest"):
        out(f"[3354] pairs in the {g} group", n0(st["groups"].get(g, 0)))
    out("[3354] closest boundary", f"{st['cut_closest']:.2f}")
    out("[3354] middle boundary", f"{st['cut_middle']:.2f}")
    out("[3354] closest pairs with a position change available", st["position_available"].get("closest", 0))
    out("[3354] farthest pairs with a position change available", st["position_available"].get("farthest", 0))
    out("[3354] own-expenditure pairs", n0(st["spend_pairs"]))
    out("[3354] own-expenditure actor-bill pairs", st["spend_actor_bill_pairs"])
    out("[3354] own-expenditure pairs without a tenfold run", number_words(st["no_tenfold"]))
    out("[3354] own-expenditure farthest boundary", f"{st['spend_cut_middle']:.2f}")
    out("[3358] recruitment-salience and allocation pairs", n0(st["ally_pairs"]))
    out("[3358] their Sections", n0(st["ally_sections"]))
    out("[3358] their bills", number_words(st["ally_bills"]))
    out("[3358] allocation comparisons, pairs", n0(st["allocation_pairs"]))
    out("[3358] allocation comparisons, bills", number_words(st["allocation_bills"]))
    out("[3358] assessment bills", number_words(st["n_validating"]))
    out("[3358] selection bills", number_words(st["n_generating"]))
    out("[3358] assessment bills", number_words(st["n_validating"]))


# USED IN APPENDIX F SECTION Appendix F: Section Prediction and Alternative Specifications
def appendix_f(ctx):
    F = ctx["full"]
    den = F["den"]
    order = ("compromise", "mean_voter", "weighted_median", "prince", "scs", "butler", "nbs")

    # USED IN APPENDIX F SECTION Appendix F: Section Prediction and Alternative Specifications
    out("[3840] Table F.1 contested denominator", "Contested correct / " + n0(F["n_con"]))
    for i, m in zip((3844, 3849, 3854, 3859, 3864, 3869, 3874), order):
        out(f"[{i}] Table F.1 {MODEL_NAME[m]} defined predictions", n0(F[m]["rows"]["n_defined_predictions"]))
        out(f"[{i + 1}] Table F.1 {MODEL_NAME[m]} contested correct", F[m]["correct_con"])
        out(f"[{i + 2}] Table F.1 {MODEL_NAME[m]} contested accuracy", pc1(F[m]["pct_con"]))
        out(f"[{i + 3}] Table F.1 {MODEL_NAME[m]} all-Section accuracy", pc1(F[m]["pct_all"]))
    out("[3880] Table F.2 supporter outcomes", "Supporter correct / " + n0(den["n_supporter_won"]))
    out("[3881] Table F.2 opponent outcomes", "Opponent correct / " + n0(den["n_opponent_won"]))
    out("[3882] Table F.2 neutral outcomes", "Neutral correct / " + n0(den["n_standoff"]))
    for i, m in zip((3885, 3890, 3895, 3900, 3905, 3910, 3915), order):
        rw = F[m]["rows"]
        out(f"[{i}] Table F.2 {MODEL_NAME[m]} supporter correct", rw["sup_correct"])
        out(f"[{i + 1}] Table F.2 {MODEL_NAME[m]} opponent correct", rw["opp_correct"])
        out(f"[{i + 2}] Table F.2 {MODEL_NAME[m]} neutral correct", rw["neu_correct"])
        out(f"[{i + 3}] Table F.2 {MODEL_NAME[m]} total correct", rw["total_correct"])
    out("[3921] Table F.3 bipartisan-passed Sections", f"Bipartisan-passed, n={n0(F['n_bipartisan-passed'])}")
    out("[3922] Table F.3 party-line-passed Sections", f"Party-line-passed, n={n0(F['n_party-line-passed'])}")
    out("[3923] Table F.3 failed Sections", f"Failed, n={n0(F['n_failed'])}")
    for i, m in zip((3925, 3929, 3933, 3937, 3941, 3945, 3949), order):
        for j, (_, lab) in enumerate(CATS):
            out(f"[{i + j}] Table F.3 {MODEL_NAME[m]} {lab}", pc1(F[m][f"cat_{lab}"]))
    out("[3954] Table F.4 all Sections", f"All three categories, n={n0(den['n_all'])}")
    out("[3955] Table F.4 all directional", f"All directional, n={n0(den['n_all_decided'])}")
    out("[3956] Table F.4 contested directional", f"Contested directional, n={n0(den['n_decided_fights'])}")
    out("[3957] Table F.4 one-sided directional", f"One-sided directional, n={n0(den['n_one_sided_decided'])}")
    for i, m in zip((3959, 3964, 3969, 3974, 3979, 3984, 3989), order):
        rw = F[m]["rows"]
        for j, k in enumerate(("all_3class", "all_decided", "decided_fights", "one_sided_decided")):
            out(f"[{i + j}] Table F.4 {MODEL_NAME[m]} {k}", pc1(rw[k]))
    i = 4000
    for r in ctx["pw"].itertuples():
        lab = f"{MODEL_NAME[r.model_a]} minus {MODEL_NAME[r.model_b]}"
        out(f"[{i}] Table F.5 {lab} pooled difference", f"{r.pooled_diff_pp:+.2f}")
        out(f"[{i + 1}] Table F.5 {lab} whole-bill interval", f"{r.boot_diff_lo_pp:+.2f} to {r.boot_diff_hi_pp:+.2f}")
        out(f"[{i + 2}] Table F.5 {lab} McNemar p", pv3(r.mcnemar_exact_p))
        out(f"[{i + 3}] Table F.5 {lab} equal-bill p", pv3(r.equal_bill_paired_t_p))
        i += 5

    # USED IN APPENDIX F SECTION Actor Count and Pairwise Disagreement
    dis = ctx["dis"]
    bt = dis["boot"]
    q = lambda c, p: float(np.percentile(bt[c][np.isfinite(bt[c])], p))
    out("[4106] eligible Sections", n0(dis["eligible_sections"]))
    out("[4106] eligible bills", dis["eligible_bills"])
    out("[4107] bills with several eligible Sections and variation in actor count", number_words(dis["informative_bills"]).capitalize())
    out("[4107] slope per doubling, Sections equal, points", nl(dis["slope_section"], 2))
    out("[4107] interval", f"{nl(q('slope_pp_section_weighted', 2.5), 2)} to {nl(q('slope_pp_section_weighted', 97.5), 2)}")
    out("[4107] slope per doubling, bills equal, points", nl(dis["slope_equal_bill"], 2))
    out("[4107] interval", f"{nl(q('slope_pp_equal_bill', 2.5), 2)} to {nl(q('slope_pp_equal_bill', 97.5), 2, True)}")
    pm = dis["perm"]
    out("[4108] mean disagreement across Sections", f"{dis['actual']['meanD_section_weighted']:.3f}")
    out("[4108] under reassignment", f"{pm.meanD_section_weighted.mean():.3f}")
    out("[4108] mean disagreement across equally weighted bills", f"{dis['actual']['meanD_equal_bill']:.3f}")
    out("[4108] under reassignment", f"{pm.meanD_equal_bill.mean():.3f}")
    out("[4108] Sections in the full sample", n0(dis["n_sec"]))
    out("[4108] percent contested", f2(100 * dis["actual"]["share_contested_full_frame"]))
    out("[4108] percent contested under reassignment", f2(100 * pm.share_contested_full_frame.mean()))
    out("[4108] reference range lower", f1(100 * np.percentile(pm.share_contested_full_frame, 2.5)))
    out("[4108] reference range upper", f1(100 * np.percentile(pm.share_contested_full_frame, 97.5)))

    # USED IN APPENDIX F SECTION Actor Count and Pairwise Disagreement
    t56 = ctx["t56"]
    out("[4110] identical contested Sections", n0(t56["both"]))
    out("[4110] actor count accuracy", f1(100 * t56["count_correct_both"] / t56["both"]))
    out("[4110] attributed spending accuracy", f1(100 * t56["spend_correct_both"] / t56["both"]))

    # USED IN APPENDIX F SECTION Prediction Sensitivity to Salience
    s9 = ctx["sal"]
    cols = {lab: star_cells({m: s9[lab][m] for m in SEVEN}, pc1) for lab in ("mention", "spending", "product")}
    for i, m in zip((4117, 4121, 4125, 4129, 4133, 4137, 4141), ("compromise", "mean_voter", "weighted_median", "scs", "prince", "butler", "nbs")):
        for j, lab in enumerate(("mention", "spending", "product")):
            out(f"[{i + j}] Table F.6 {MODEL_NAME[m]} / {lab}", cols[lab][m].rstrip("*"))
    out("[4145] mention-share BDM accuracy on the actors shared by all measures", f1(ctx["sal_common"]["scs"]))
    out("[4145] mention-share BDM accuracy on its own coverage", f1(s9["mention"]["scs"]))

    # USED IN APPENDIX F SECTION Organized Disagreement
    m = ctx["reg"]
    out("[4149] intercept", "κ=" + um(f"{m.params['const']:.4f}"))
    out("[4149] coefficient on actor count", "θN=" + nl(m.params["log_orgs"], 5))
    out("[4149] coefficient on spending", "θT=" + nl(m.params["log_mass"], 5))
    out("[4149] coefficient on Section order", "θq=" + um(nl(m.params["sec_q"], 5)))
    out("[4150] Sections in the regression", n0(len(ctx["onset"])))
    out("[4150] bills in the regression", ctx["onset"].bill_id.nunique())
    out("[4151] p-value of the Section-order coefficient", "p=" + nl(m.pvalues["sec_q"], 3))


B2_CAUCUS_328 = {29147: 100, 94240: 100, 41300: 100, 99767: 200, 40106: None, 91143: None, 91737: None, 91996: None, 20964: None}
T61_EPS = 1e-6
T61_MODELS = [("N1", []), ("N2", ["T", "CU"]), ("N3", ["T", "CU", "CD", "CW"]), ("N4", ["T", "CU", "CD", "CW", "CB"])]
T61_BASE = ["Ideology", "Party"]
T61_SEED_INTERVAL = 20261215
T61_SEED_P = 20261218
T61_DRAWS = 2000
T63_MODELS = [("P1", []), ("P2 campaign finance", ["CFk"]), ("P2b lobbying", ["Lm"]), ("P2c both", ["CFk", "Lm"]),
              ("P3 start (number)", ["Start"]), ("P3 land (number)", ["Land"])]
T63_EPS = 1e-12
T63_SEED_P = 20261218
T63_DRAWS = 2000
T64_SIDES = {"money": "CF_raw", "lobbying": "L_raw", "start": "P3S", "landing": "P3L"}
T64_NDRAW, T64_SEED = 2000, 20261215
E9_SEED, E9_B = 20260930, 1000
E9_STATIC = ["wmed_mean", "wmean_mean", "share_contested", "log_actors", "log_spend"]
E9_BARGAIN = ["bdm_mean", "bdm_share_supporter", "bdm_margin", "lev_max_mean", "bdm_wm_agree"]


def b2_num(v, d, sign=False, lead=True):
    s = f"{abs(v):.{d}f}"
    zero = float(s) == 0
    if not lead and s.startswith("0."):
        s = s[1:]
    return (MINUS if v < 0 and not zero else ("+" if sign else "")) + s


def b2_n(v):
    return f"{int(v):,}"


def b2_stars(p):
    return "***" if p < .001 else ("**" if p < .01 else ("*" if p < .05 else ""))


def b2_p(p):
    return ("<.001" if p < .001 else b2_num(p, 3, lead=False)) + b2_stars(p)


def b2_lam(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))


def b2_logloss_vec(y, p, eps):
    p = np.clip(np.asarray(p, float), eps, 1 - eps)
    y = np.asarray(y, float)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def b2_csv_trip(df):
    return pd.read_csv(io.StringIO(df.to_csv(index=False)))


def b2_members():
    m = pd.read_csv(DATA / "voteview/HSall_members.csv", usecols=["congress", "chamber", "icpsr", "party_code", "nokken_poole_dim1"])
    return m[m.chamber.isin(["House", "Senate"])]


def b2_ideology_party(df):
    m = b2_members().rename(columns={"nokken_poole_dim1": "Ideology", "party_code": "party_code_vv"})
    d = df.merge(m, on=["congress", "chamber", "icpsr"], how="left", validate="m:1")
    cau = d.party_code_vv.where(d.party_code_vv.isin([100, 200])).astype(float)
    ind = d.party_code_vv == 328
    cau[ind] = d.icpsr[ind].map(lambda i: B2_CAUCUS_328.get(int(i))).astype(float)
    d["Party"] = np.where(cau == 100, 1.0, np.where(cau == 200, 0.0, np.nan))
    return d


def b2_fold_fit(D, base, extra, y, fold):
    X = sm.add_constant(D[base + extra].to_numpy(float), has_constant="add")
    p = np.full(len(D), np.nan)
    coefs = []
    for k in range(5):
        tr, te = fold != k, fold == k
        m = sm.Logit(y[tr], X[tr]).fit(disp=0, maxiter=200)
        p[te] = m.predict(X[te])
        coefs.append({"heldout_fold": k, **dict(zip(["const"] + base + extra, m.params))})
    return p, coefs


def b2_vote_table():
    V = pd.read_parquet(WORK / "ch6_vote_table.parquet")
    return b2_ideology_party(V)


# USED IN CHAPTER 5 SECTION Actors Linked to Legislators
# USED IN CHAPTER 5 SECTION Actors Linked to Legislators
def t61_table(D):
    y = D.yea.to_numpy(float)
    fold = D.fold.to_numpy()
    n = len(D)
    P, fc = {}, None
    for name, extra in T61_MODELS:
        P[name], coefs = b2_fold_fit(D, T61_BASE, extra, y, fold)
        if name == "N1":
            fc = b2_csv_trip(pd.DataFrame(coefs)).set_index("heldout_fold")
    pc = np.full(n, np.nan)
    for k in range(5):
        pc[fold == k] = y[fold != k].mean()
    LL = {k: b2_logloss_vec(y, v, T61_EPS) for k, v in P.items()}
    AC = {k: ((v >= .5) == (y == 1)).astype(float) for k, v in P.items()}
    AC["always"] = (y == 1).astype(float)
    LLa = float(b2_logloss_vec(y, pc, T61_EPS).mean())
    cl = pd.factorize(D.cluster_id)[0]
    K = cl.max() + 1
    sums = {k: np.bincount(cl, v, K) for k, v in AC.items()}
    cnt = np.bincount(cl, minlength=K).astype(float)
    rng = np.random.default_rng(T61_SEED_P)
    draws = np.stack([np.bincount(rng.integers(0, K, K), minlength=K) for _ in range(T61_DRAWS)])

    def pval(a, b):
        d = (draws @ (sums[a] - sums[b])) / (draws @ cnt)
        return min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
    ll = {k: float(v.mean()) for k, v in LL.items()}
    acc = {k: 100 * float(v.mean()) for k, v in AC.items()}
    best_ll = min(min(ll.values()), LLa)
    best_acc = max(acc.values())
    dag = lambda v, b: "†" if v == b else ""
    shown = {"votes": out("[1456] congressional votes in the Chapter 5 vote models", b2_n(n)), "bills": out("[1456] usable bills", D.bill_id.nunique())}
    out("[1480] votes (Table 5.9 caption)", b2_n(n))
    out("[1480] bills (Table 5.9 caption)", D.bill_id.nunique())
    shown["always log loss"] = out("[1461] Table 5.9 predict a yea on every vote: log loss", b2_num(LLa, 4) + dag(LLa, best_ll))
    shown["always accuracy"] = out("[1462] Table 5.9 predict a yea on every vote: accuracy", b2_num(acc["always"], 2) + "%" + dag(acc["always"], best_acc))
    prev = "always"
    paras = {"N1": (1465, 1466, 1467), "N2": (1469, 1470, 1471), "N3": (1473, 1474, 1475), "N4": (1477, 1478, 1479)}
    for name, _ in T61_MODELS:
        a, b, c = paras[name]
        shown[f"{name} log loss"] = out(f"[{a}] Table 5.9 {name}: log loss", b2_num(ll[name], 4) + dag(ll[name], best_ll))
        shown[f"{name} accuracy"] = out(f"[{b}] Table 5.9 {name}: accuracy", b2_num(acc[name], 2) + "%" + dag(acc[name], best_acc))
        shown[f"{name} p"] = out(f"[{c}] Table 5.9 {name}: p", b2_p(pval(name, prev)))
        prev = name
    ucl = np.unique(D.cluster_id.to_numpy())
    idx = {c: np.where(D.cluster_id.to_numpy() == c)[0] for c in ucl}
    rng = np.random.default_rng(T61_SEED_INTERVAL)
    dr = [rng.integers(0, len(ucl), len(ucl)) for _ in range(T61_DRAWS)]
    sm_ = {k: np.array([[LL[k][idx[c]].sum(), AC[k][idx[c]].sum(), len(idx[c])] for c in ucl]) for k in P}
    # USED IN APPENDIX E SECTION Actor-Legislator Connections
    out("[3755] congressional votes examined", b2_n(n))
    out("[3755] votes with at least one financial relationship", b2_n(int(D["T"].sum())))
    rows = {("N2", "N1"): (3764, 3765), ("N3", "N2"): (3767, 3768), ("N4", "N3"): (3770, 3771)}
    zero_in = 0
    for (a, b), (p1, p2) in rows.items():
        dS = sm_[a] - sm_[b]
        dS[:, 2] = sm_[a][:, 2]
        tot = np.array([dS[d].sum(0) for d in dr])
        dll = tot[:, 0] / tot[:, 2]
        lo, hi = np.percentile(dll, 2.5), np.percentile(dll, 97.5)
        zero_in += int(lo <= 0 <= hi)
        out(f"[{p1}] Table E.6 {a} - {b}: change in log loss", b2_num(ll[a] - ll[b], 5, sign=True))
        out(f"[{p2}] Table E.6 {a} - {b}: 95 percent interval", b2_num(lo, 5, sign=True) + " to " + b2_num(hi, 5, sign=True))
    out("[3773] intervals that include zero", number_words(zero_in))
    return dict(fc=fc, **shown)


def t63_rollcalls():
    M = pd.read_parquet(WORK / "ch6_member_vote_probabilities.parquet")
    R = M.drop_duplicates(["bill_id", "chamber", "rollnumber"])[
        ["bill_id", "congress", "chamber", "rollnumber", "vote_date", "stage_label", "stage_detail", "vote_question", "vote_result",
         "yea_is_pro_bill", "cutpoint", "polarity"]].copy()
    R["vd"] = pd.to_datetime(R.vote_date)
    R["s_raw"] = np.where(R.polarity == "+", 1.0, np.where(R.polarity == "-", -1.0, np.nan))
    return R.reset_index(drop=True)


def t63_is_before(r, chamber, rollnumber, vd):
    return (r.vd < vd) | ((r.vd == vd) & (r.chamber == chamber) & (r.rollnumber < rollnumber))


def t63_choose_earlier(R, bill_id, chamber, rollnumber, vd, pred_pro):
    r = R[R.bill_id == bill_id]
    c = r[t63_is_before(r, chamber, rollnumber, vd)]
    c = c[c.yea_is_pro_bill.notna()]
    if c.empty:
        return None
    o = c[c.chamber != chamber]
    pick = (o if len(o) else c).sort_values(["vd", "rollnumber"]).iloc[-1]
    epro = pick.yea_is_pro_bill
    flip = (epro is not None) and (pred_pro is not None) and (bool(epro) != bool(pred_pro))
    return {"c_e": float(pick.cutpoint), "s_e": float(pick.s_raw * (-1.0 if flip else 1.0)), "other_chamber": len(o) > 0}


def t63_earlier_map(V):
    R = t63_rollcalls()
    P = V.groupby("bill_id").agg(chamber=("chamber", "first"), rollnumber=("rollnumber", "first"), vd=("vote_date", "first"),
                                 n_votes=("row_id", "size")).reset_index()
    rows = []
    for p in P.itertuples():
        own = R[(R.bill_id == p.bill_id) & (R.chamber == p.chamber) & (R.rollnumber == p.rollnumber)].iloc[0]
        e = t63_choose_earlier(R, p.bill_id, p.chamber, p.rollnumber, p.vd, own.yea_is_pro_bill)
        if e is not None:
            rows.append({"bill_id": p.bill_id, "n_votes": int(p.n_votes), **e})
    return pd.DataFrame(rows)


def t63_party_medians():
    m = pd.read_csv(DATA / "voteview/HSall_members.csv", usecols=["congress", "chamber", "icpsr", "party_code", "nominate_dim1"], low_memory=False)
    m = m[m.congress.isin(CONGRESSES) & m.chamber.isin(["House", "Senate"])]
    return m.groupby(["congress", "chamber", "party_code"]).nominate_dim1.median().to_dict()


# USED IN CHAPTER 5 SECTION Departures from Expected Votes
def t63_table(D):
    D = D.copy()
    D["vote_date"] = pd.to_datetime(D.vote_date)
    E = t63_earlier_map(D)
    pm = t63_party_medians()
    S = D.merge(E[["bill_id", "c_e", "s_e"]], on="bill_id", how="inner", validate="m:1")
    m = np.array([pm.get((int(c), ch, float(p)), np.nan) for c, ch, p in zip(S.congress, S.chamber, S.party_code)])
    S["m_party_median"] = np.where(np.isnan(m), S.nominate_dim1, m)
    S["x1e"] = S.s_e * (S.nominate_dim1 - S.c_e)
    S["x2e"] = S.s_e * (S.m_party_median - S.c_e)
    S = S.sort_values("row_id").reset_index(drop=True)
    S["CFk"] = S.CF_raw / 1e3
    S["Lm"] = S.L_raw / 1e6
    S["Start"] = S.P3S
    S["Land"] = S.P3L
    y = S.yea.to_numpy(float)
    fold = S.fold.to_numpy()
    pred = {name: b2_fold_fit(S, ["x1e", "x2e"], extra, y, fold)[0] for name, extra in T63_MODELS}
    hit = {k: ((v >= .5) == (y == 1)).astype(float) for k, v in pred.items()}
    alw = (y == 1).astype(float)
    g = pd.factorize(S.cluster_id)[0]
    K = g.max() + 1
    ns = np.bincount(g, minlength=K).astype(float)
    W = boot_draws(T63_SEED_P, K, T63_DRAWS, weights=True)

    def p(a, b):
        x = (W @ np.bincount(g, a - b, K)) / (W @ ns)
        return float(min(1, 2 * min((x <= 0).mean(), (x >= 0).mean())))
    acc = {k: 100 * v.mean() for k, v in hit.items()}
    ll = {k: float(b2_logloss_vec(y, v, T63_EPS).mean()) for k, v in pred.items()}
    best_acc, best_ll = max(acc.values()), min(ll.values())
    dag = lambda v, b: "†" if v == b else ""
    paras = {"P1": (1551, 1552, 1553), "P2 campaign finance": (1555, 1556, 1557), "P2b lobbying": (1559, 1560, 1561),
             "P2c both": (1563, 1564, 1565), "P3 start (number)": (1567, 1568, 1569), "P3 land (number)": (1571, 1572, 1573)}
    for name, _ in T63_MODELS:
        a, b, c = paras[name]
        out(f"[{a}] Table 5.11 {name}: log loss", b2_num(ll[name], 4) + dag(ll[name], best_ll))
        out(f"[{b}] Table 5.11 {name}: accuracy", b2_num(acc[name], 2) + "%" + dag(acc[name], best_acc))
        out(f"[{c}] Table 5.11 {name}: p", b2_p(p(hit[name], alw if name == "P1" else hit["P1"])))
    dl = acc["P3 land (number)"] - acc["P3 start (number)"]
    out("[1576] Table 5.11 bargaining: positions after bargaining vs starting positions, accuracy change", b2_num(dl, 2) + " points")
    out("[1577] Table 5.11 bargaining: p", b2_p(p(hit["P3 land (number)"], hit["P3 start (number)"])))
    out("[1578] votes (Table 5.11 caption)", b2_n(len(S)))
    out("[1578] bills (Table 5.11 caption)", S.bill_id.nunique())
    out("[1544 fn317] votes in the second-chamber sample", b2_n(len(S)))
    out("[1544 fn317] bills in the second-chamber sample", S.bill_id.nunique())
    drop = max(acc["P1"] - acc[k] for k, _ in T63_MODELS[1:])
    out("[1579] support: largest accuracy decrease from party and ideology, points", b2_num(drop, 2))
    out("[1579] accuracy decreases were below this many percentage points", number_words(math.ceil(drop)))
    # USED IN APPENDIX E SECTION Chamber Support
    out("[3834] bills whose earlier roll call comes from the other chamber", int(E[E.bill_id.isin(set(S.bill_id))].other_chamber.sum()))
    out("[3834] bills", S.bill_id.nunique())


def t64_cells(F):
    cols = {}
    lk = F["T"] == 1
    for meas, c in T64_SIDES.items():
        cat = np.where(~lk, "none", np.where(F[c] > 0, "favor", np.where(F[c] < 0, "oppose", "linked_zero")))
        for pdir, pv in (("nay", 0), ("yea", 1)):
            for ct in ("favor", "oppose", "none", "linked_zero"):
                m = (F.pred_yea == pv) & (cat == ct)
                cols[(f"{meas}|{pdir}|{ct}", "n")] = m.astype(int)
                cols[(f"{meas}|{pdir}|{ct}", "k")] = (m & (F.unusual == 1)).astype(int)
    for nm, m in (("linked", lk), ("unlinked", ~lk)):
        cols[(f"all|all|{nm}", "n")] = m.astype(int)
        cols[(f"all|all|{nm}", "k")] = (m & (F.unusual == 1)).astype(int)
    X = pd.DataFrame(cols)
    X.columns = pd.MultiIndex.from_tuples(X.columns)
    return X.groupby(F.cluster_id.to_numpy()).sum().sort_index()


# USED IN CHAPTER 5 SECTION Departures from Expected Votes
def t64_table(D):
    F = D.copy()
    F["pred_yea"] = (F.p_R >= .5).astype(int)
    F["unusual"] = ((F.pred_yea != F.yea) & F.rw_beyond_drift).astype(int)
    G = t64_cells(F)
    ng = len(G)
    rng = np.random.default_rng(T64_SEED)
    W = np.stack([np.bincount(rng.integers(0, ng, ng), minlength=ng) for _ in range(T64_NDRAW)]).astype(float)
    tot = pd.Series(G.sum().to_numpy(float), index=G.columns)
    boot = pd.DataFrame(W @ G.to_numpy(float), columns=G.columns)

    def rate(cell, src):
        with np.errstate(invalid="ignore", divide="ignore"):
            return 100 * src[(cell, "k")] / src[(cell, "n")]
    paras = {"money": (1586, 1587), "lobbying": (1589, 1590), "start": (1592, 1593), "landing": (1595, 1596)}
    for meas in T64_SIDES:
        r = lambda s, p_, c, m=meas: rate(f"{m}|{p_}|{c}", s)
        f = lambda s: 0.5 * ((r(s, "nay", "favor") - r(s, "nay", "oppose")) + (r(s, "yea", "oppose") - r(s, "yea", "favor")))
        e = f(tot)
        b = np.asarray(f(boot), float)
        share = float(np.nanmean(b > 0))
        p = min(1.0, 2 * min(share, 1 - share))
        a, c = paras[meas]
        out(f"[{a}] Table 5.12 {meas}: difference (points)", b2_num(e, 1, sign=True))
        out(f"[{c}] Table 5.12 {meas}: p", b2_p(p))
    out("[1597] votes (Table 5.12 caption)", b2_n(len(F)))
    out("[1597] bills (Table 5.12 caption)", F.bill_id.nunique())
    out("[1598] linked legislators' unusual-vote rate, percent", b2_num(rate("all|all|linked", tot), 1))
    out("[1598] other legislators' unusual-vote rate, percent", b2_num(rate("all|all|unlinked", tot), 1))


def e9_fit_predict(tr, te, feats, target):
    y = tr[target].to_numpy(float)
    w = np.ones(len(tr))
    Xtr, Xte = tr[feats].to_numpy(float), te[feats].to_numpy(float)
    mu = Xtr.mean(0)
    sd = Xtr.std(0)
    sd[sd == 0] = 1.0
    Ztr, Zte = (Xtr - mu) / sd, (Xte - mu) / sd
    sw = np.sqrt(w)
    Dm = np.column_stack([np.ones(len(Ztr)), Ztr]) * sw[:, None]
    coef, *_ = np.linalg.lstsq(Dm, y * sw, rcond=None)
    return coef[0] + Zte @ coef[1:]


# USED IN APPENDIX E SECTION Chamber Support
def e9_table(D, fc):
    F = pd.read_csv(WORK / "ch6_stage_votes_frame.csv")
    M = pd.read_parquet(WORK / "ch6_member_vote_probabilities.parquet")[["bill_id", "congress", "chamber", "rollnumber", "icpsr"]]
    M = b2_ideology_party(M)
    V = D.drop_duplicates("bill_id")[["bill_id", "fold"]]
    M = M.merge(V, on="bill_id", how="left")
    k = M[["bill_id", "chamber", "rollnumber"]].apply(tuple, axis=1).isin(set(F[["bill_id", "chamber", "rollnumber"]].apply(tuple, axis=1)))
    M = M[k].copy()
    fcm = fc[["const", "Ideology", "Party"]].mean()
    ok = M.Ideology.notna() & M.Party.notna()
    b = pd.DataFrame([fc.loc[int(f)] if pd.notna(f) else fcm for f in M.loc[ok, "fold"]]).reset_index(drop=True)
    M.loc[ok, "p1"] = b2_lam(b["const"].to_numpy() + b["Ideology"].to_numpy() * M.loc[ok, "Ideology"].to_numpy() + b["Party"].to_numpy() * M.loc[ok, "Party"].to_numpy())
    g = M.groupby(["bill_id", "chamber", "rollnumber"]).agg(mean_p1=("p1", "mean")).reset_index()
    F2 = F.merge(g, on=["bill_id", "chamber", "rollnumber"], how="left", validate="1:1")
    F2["mean_p_hat"] = F2["mean_p1"]
    F2["baseline_residual"] = F2.yea_share - F2.mean_p_hat
    f0 = b2_csv_trip(F2[F.columns])
    df = f0[f0.in_primary_sample].reset_index(drop=True).copy()
    specs = {"A_i": ["mean_p_hat"], "A_ii": ["mean_p_hat"] + E9_STATIC, "A_iii": ["mean_p_hat"] + E9_STATIC + E9_BARGAIN}
    cl = df.cluster.to_numpy()
    uc = np.array(sorted(np.unique(cl)))
    oof = {n: np.full(len(df), np.nan) for n in specs}
    for c in uc:
        te_m = np.isin(cl, [c])
        for n, feats in specs.items():
            oof[n][te_m] = e9_fit_predict(df[~te_m], df[te_m], feats, "yea_share")
    y = df.yea_share.to_numpy(float)
    idx_by_c = {c: np.where(cl == c)[0] for c in np.unique(cl)}
    rng = np.random.default_rng(E9_SEED)
    draws = [np.concatenate([idx_by_c[c] for c in rng.choice(np.unique(cl), size=len(np.unique(cl)), replace=True)]) for _ in range(E9_B)]
    rmse = lambda yy, pp: float(np.sqrt(np.mean((yy - pp) ** 2)))
    point = {n: rmse(y, oof[n]) for n in specs}
    boot = {n: np.array([rmse(y[ix], oof[n][ix]) for ix in draws]) for n in specs}
    shared = df[df.cluster.str.contains(r"\|")].groupby(["chamber", "rollnumber"]).bill_id.nunique()
    shown = {"n": out("[3814] chamber-stage observations", len(df)), "bills": out("[3814] bills", df.bill_id.nunique())}
    out("[3814] roll calls shared by H.R. 1 and S. 1 of the 108th Congress", number_words(int((shared > 1).sum())))
    shown["A_i"] = out("[3820] Table E.8 party and ideology: RMSE", b2_num(100 * point["A_i"], 2))
    for n, prev, (a, b_, c) in (("A_ii", "A_i", (3824, 3825, 3826)), ("A_iii", "A_ii", (3828, 3829, 3830))):
        d = boot[n] - boot[prev]
        shown[n] = out(f"[{a}] Table E.8 {n}: RMSE", b2_num(100 * point[n], 2))
        out(f"[{b_}] Table E.8 {n}: change in RMSE", b2_num(100 * (point[n] - point[prev]), 2, sign=True))
        out(f"[{c}] Table E.8 {n}: 95% interval for change", b2_num(100 * np.percentile(d, 2.5), 2, sign=True) + " to " + b2_num(100 * np.percentile(d, 97.5), 2, sign=True))
    return shown


N_TYPE = {"hr": "H.R.", "hjres": "H.J. Res.", "s": "S.", "sjres": "S.J. Res."}


# USED IN APPENDIX E SECTION The Ninety Bills
def n_ninety_bills():
    sec = pd.read_parquet(WORK / "sections.parquet", columns=["bill_id", "is_canon"])
    P = pd.read_csv(WORK / "predictions_actor_product_newstop_final.csv")
    P["contested"] = f_true(P.contested)
    cat = pd.read_csv(WORK / "bill_list.csv").drop_duplicates("bill_id").set_index("bill_id").category
    n_sec, n_use, n_con = sec[sec.is_canon].groupby("bill_id").size(), P.groupby("bill_id").size(), P[P.contested].groupby("bill_id").size()
    rows = []
    for b in sorted(p.stem for p in (WORK / "links").glob("*.parquet")):
        m = re.match(r"([a-z]+)(\d+)-(\d+)", b)
        rows.append(dict(bill_id=b, congress=int(m.group(3)), bill=f"{N_TYPE[m.group(1)]} {m.group(2)}", category=f_cap(CAT_READER[cat[b]]), sections=int(n_sec.get(b, 0)),
                         usable=int(n_use.get(b, 0)), contested=int(n_con.get(b, 0)), order=(int(m.group(3)), list(N_TYPE).index(m.group(1)), int(m.group(2)))))
    T = pd.DataFrame(rows).sort_values("order").drop(columns="order").reset_index(drop=True)
    n_values("table_e9_ninety_bills.csv", T)
    put = lambda label, v: VALUES.append((UNITS["appendix_E"][1], "appendix_E", f"[Table E.9] {label}", str(v), RUNNING[-1] if RUNNING else ""))
    for r in T.itertuples():
        who = f"{r.bill}, Congress {r.congress}"
        put(f"{who}: category", r.category)
        put(f"{who}: Sections", n0(r.sections))
        put(f"{who}: usable Sections", n0(r.usable))
        put(f"{who}: contested Sections", n0(r.contested))
    put("bills", n0(len(T)))
    put("all bills: Sections", n0(T.sections.sum()))
    put("all bills: usable Sections", n0(T.usable.sum()))
    put("all bills: contested Sections", n0(T.contested.sum()))
    put("support: bills with a contested Section", n0((T.contested > 0).sum()))
    return T


CH8_SEED_W3, CH8_B_W3 = 20260728, 2000
CH8_SEED_CS, CH8_B_CS, CH8_B_CS_SHORT = 20260909, 2000, 400
CH8_CELLS = [(1, 100_000), (1, 1_000_000), (10, 100_000), (10, 1_000_000)]
CH8_LEVELS = [0.0, 1e4, 1e5, 1e6, 1e7]
CH8_STEP = 1e5
CH8_FLOORS = (3, 10)
CH8_RANK_MIN_CONTESTS, CH8_RANK_MIN_BILLS, CH8_TOP = 10, 3, 20
CH8_MIN_PARTICIPATIONS = 6
CH8_LEV_TAIL = (0.01, 0.05, 0.10)
CH8_VC_GRID_BILL = [0.8, 1.0, 1.2, 1.4, 1.6, 2.0, 2.3, 2.7, 3.2, 3.8, 4.5]
CH8_VC_GRID_ORG = [1e-6, 0.01, 0.03, 0.05, 0.07, 0.09, 0.13, 0.16, 0.20, 0.25, 0.32]
CF_FOR = WORK / "campaign_finance_for_amount.csv"
CF_PRE = WORK / "campaign_finance_pre_origin.csv"
CF_RECIPIENTS = WORK / "campaign_finance_recipients_pre_origin.csv"
CF_COMMITTEE_FLAGS = DATA / "committee_flags" / "E2_recipient_flags.csv"
BILL_DATES = WORK / "bill_terminal_dates.csv"


def f3m(v, d=3, sign=False):
    s = f"{abs(v):.{d}f}"
    zero = float(s) == 0
    return (MINUS if v < 0 and not zero else ("+" if sign and not zero else "")) + s


def ch8_signed(v, d):
    return nl(v, d, sign=float(f"{abs(v):.{d}f}") != 0)


def ch8_month_date(s):
    t = pd.Timestamp(s)
    return f"{t.strftime('%B')} {t.day}, {t.year}"


def ch8_load():
    d = pickle.load(open(WORK / "frames_actor_C2_final.pkl", "rb"))
    P = pd.read_csv(WORK / "predictions_actor_product_newstop_final.csv", float_precision="round_trip")
    P["contested"] = P.contested.astype(str).str.lower().eq("true")
    assert not P.duplicated(K).any()
    return d, P


def ch8_actor_rows(d, P):
    rows = []
    for (b, s), (f, c) in d["frames"].items():
        rows.append(pd.DataFrame({"bill_id": b, "section_key": s, "client_name": f.client_name.to_numpy(),
                                  "x": f.x.to_numpy(dtype=float), "spend": f.spend.to_numpy(dtype=float), "contested_frame": bool(c)}))
    A = pd.concat(rows, ignore_index=True).sort_values(K + ["client_name"]).reset_index(drop=True)
    km = {(b, s): v for b, dd in d["kmap"].items() for s, v in dd.items()}
    A["target"] = [km.get((b, s)) for b, s in zip(A.bill_id, A.section_key)]
    A["side"] = np.where(A.x < 0.5, "opponent", "supporter")
    A = A.merge(P[K + ["category", "contested"]], on=K, how="left", validate="m:1")
    assert (A.contested == A.contested_frame).all()
    return A


def ch8_fight(A):
    two = A.groupby(K).side.transform(lambda s: s.nunique() == 2)
    C = A[two & A.target.isin(["supporter", "opponent", "neutral"]) & A.contested.fillna(False)].copy()
    C = C.sort_values(K + ["client_name"]).reset_index(drop=True)
    F = C[C.target != "neutral"].copy().reset_index(drop=True)
    F["won"] = (F.side == F.target).astype(float)
    return C, F[["bill_id", "section_key", "client_name", "side", "spend", "target", "category", "contested", "won"]]


def ch8_lobo(F, keys):
    sec = F.drop_duplicates(["bill_id", "section_key", "side"])
    tot = sec.groupby(keys).won.agg(["sum", "size"]).rename(columns={"sum": "w", "size": "n"})
    pb = sec.groupby(["bill_id"] + keys).won.agg(["sum", "size"]).rename(columns={"sum": "wb", "size": "nb"}).reset_index().join(tot, on=keys)
    pb["rate"] = (pb.w - pb.wb) / (pb.n - pb.nb).clip(lower=1)
    return pb[["bill_id"] + keys + ["rate"]]


def ch8_fight_resid(F):
    F = F.merge(ch8_lobo(F, ["side"]).rename(columns={"rate": "rate_side"}), on=["bill_id", "side"], how="left")
    F = F.merge(ch8_lobo(F, ["side", "category"]).rename(columns={"rate": "rate_sc"}), on=["bill_id", "side", "category"], how="left")
    F["resid_side"] = F.won - F.rate_side
    F["resid_sc"] = F.won - F.rate_sc
    return F


def ch8_rule_free(d):
    T = pd.read_csv(WORK / "outcome_rows.csv")
    st = {(b, s): k for b, s, k in zip(T.bill_id, T.section_key, T.status)}
    keys = [(b, s) for (b, s) in d["frames"]]
    return {(b, s) for b, s in keys if st.get((b, s), "single_version") in RULE_FREE}


def ch8_removals(name):
    r = pd.read_csv(WORK / "leverage" / f"removal_records_{name}_newstop.csv", float_precision="round_trip", low_memory=False)
    r["leverage"] = pd.to_numeric(r.leverage, errors="coerce")
    r["cls"] = np.select([r.status.eq("DEFINED"), r.status.astype(str).str.startswith("NOT IN MODEL"),
                          r.status.astype(str).str.startswith("UNDEFINED")], ["DEFINED", "NOT IN MODEL", "UNDEFINED - NOT ZERO"], "OTHER")
    assert not r.duplicated(KEYO).any()
    assert (np.isfinite(r.leverage) == r.cls.eq("DEFINED")).all()
    return r.sort_values(KEYO).reset_index(drop=True)


def ch8_lev_descriptives(r):
    d = r[r.cls.eq("DEFINED")]
    x = d.leverage.to_numpy(dtype=float)
    q = lambda p: float(np.percentile(x, p))
    o = dict(rows=len(r), n_defined=len(d), not_in_model=int(r.cls.eq("NOT IN MODEL").sum()), undefined=int(r.cls.eq("UNDEFINED - NOT ZERO").sum()),
             n_sections=int(d.groupby(K).ngroups), n_bills=int(d.bill_id.nunique()), n_actors=int(d.org.nunique()),
             mean=float(x.mean()), median=q(50), p25=q(25), p75=q(75), p90=q(90), p95=q(95), p99=q(99), max=float(x.max()),
             share_zero=float((x == 0).mean()), n_zero=int((x == 0).sum()))
    for t in CH8_LEV_TAIL:
        o[f"share_gt_{t}"] = float((x > t).mean())
    return o


def ch8_rank_table(df):
    g = df.groupby("org").agg(mean_leverage=("leverage", "mean"), contests=("leverage", "size"), bills=("bill_id", "nunique"))
    return g[(g.contests >= CH8_RANK_MIN_CONTESTS) & (g.bills >= CH8_RANK_MIN_BILLS)].sort_values("mean_leverage", ascending=False)


def ch8_rank_compare(Dref, Dalt):
    t_ref, t_alt = ch8_rank_table(Dref), ch8_rank_table(Dalt)
    common = t_ref.index.intersection(t_alt.index)
    rho = stats.spearmanr(t_ref.loc[common, "mean_leverage"], t_alt.loc[common, "mean_leverage"]).statistic
    return dict(shared_eligible=len(common), rho=float(rho), top_overlap=len(set(t_ref.index[:CH8_TOP]) & set(t_alt.index[:CH8_TOP])))


def ch8_lo_design(f, spec, l_col):
    role_opp = (f["role"] == "opponent").astype(float)
    cat_cp = (f["cat"] == "contested-passed").astype(float)
    cat_cf = (f["cat"] == "contested-failed").astype(float)
    cols = {"const": np.ones(len(f))}
    if spec == "M1":
        cols["role_opponent"] = role_opp.values
        cols["cat_contested_passed"] = cat_cp.values
        cols["cat_contested_failed"] = cat_cf.values
        cols["role_opp_X_cat_contested_passed"] = (role_opp * cat_cp).values
        cols["role_opp_X_cat_contested_failed"] = (role_opp * cat_cf).values
    else:
        bills = sorted(f["bill_id"].unique())
        for b in bills[1:]:
            cols[f"bill[{b}]"] = (f["bill_id"] == b).astype(float).values
        cols["role_opponent"] = role_opp.values
        cols["role_opp_X_cat_contested_passed"] = (role_opp * cat_cp).values
        cols["role_opp_X_cat_contested_failed"] = (role_opp * cat_cf).values
    cols[l_col] = f[l_col].values
    return pd.DataFrame(cols, index=f.index)


def ch8_lo_cluster_cov(X, y, p, bread, groups):
    u = (y - p)[:, None] * X
    df = pd.DataFrame(u)
    df["_g"] = np.asarray(groups)
    S = df.groupby("_g").sum().values
    meat = S.T @ S
    G, N, Kp = S.shape[0], X.shape[0], X.shape[1]
    c = (G / (G - 1.0)) * ((N - 1.0) / (N - Kp))
    return c * (bread @ meat @ bread), G


def ch8_lo_ame(X, beta, l_idx):
    eta = X @ beta
    p = 1.0 / (1.0 + np.exp(-eta))
    w = p * (1.0 - p)
    ame = float(np.mean(w) * beta[l_idx])
    g = (np.mean((w * (1.0 - 2.0 * p))[:, None] * X, axis=0)) * beta[l_idx]
    g[l_idx] += float(np.mean(w))
    return ame, g


def ch8_lo_fit(f, spec, l_col):
    X = ch8_lo_design(f, spec, l_col)
    y = f["Y"].values.astype(float)
    Xv = X.values
    assert int(np.linalg.matrix_rank(Xv)) == Xv.shape[1]
    res = sm.GLM(y, Xv, family=sm.families.Binomial()).fit(maxiter=200, tol=1e-10)
    beta = res.params
    Vc, G = ch8_lo_cluster_cov(Xv, y, res.fittedvalues, np.asarray(res.cov_params()), f["bill_id"].values)
    li = list(X.columns).index(l_col)
    ame, g = ch8_lo_ame(Xv, beta, li)
    se = float(np.sqrt(Vc[li, li]))
    crit = float(stats.t.ppf(0.975, G - 1))
    ame_se = float(np.sqrt(g @ Vc @ g))
    return dict(n_rows=int(len(f)), n_bills=int(f["bill_id"].nunique()), n_sections=int(f.groupby(K).ngroups),
                beta=float(beta[li]), lo=float(beta[li] - crit * se), hi=float(beta[li] + crit * se),
                p=float(2 * stats.t.sf(abs(beta[li] / se), G - 1)), ame_pp=float(100 * ame),
                ame_lo=float(100 * (ame - crit * ame_se)), ame_hi=float(100 * (ame + crit * ame_se)))


def ch8_leverage_outcome(F, D):
    d = F.copy()
    d["role"], d["cat"] = d["side"], d["category"]
    d["Y"] = (d["side"] == d["target"]).astype(int)
    L = D.rename(columns={"org": "client_name"})[["bill_id", "section_key", "client_name", "leverage"]]
    m = d.merge(L, on=["bill_id", "section_key", "client_name"], how="outer", indicator=True)
    f = m.loc[m["_merge"] == "both"].drop(columns="_merge").copy().reset_index(drop=True)
    f["L"] = f["leverage"].astype(float)
    f["zL"] = (f["L"] - float(f["L"].mean())) / float(f["L"].std(ddof=0))
    return {spec: ch8_lo_fit(f, spec, "zL") for spec in ("M1", "M2")}


def ch8_lev_vs_performance(FR, D, rf=None):
    lev = D.groupby("org").leverage.mean()
    F = FR
    if rf is not None:
        F = FR[[(b, s) in rf for b, s in zip(FR.bill_id, FR.section_key)]].drop(columns=["rate_side", "rate_sc", "resid_side", "resid_sc"]).copy()
        F = F.merge(ch8_lobo(F, ["side", "category"]).rename(columns={"rate": "rate_sc"}), on=["bill_id", "side", "category"], how="left")
        F["resid_sc"] = F.won - F.rate_sc
    g = F.groupby("client_name").agg(sac=("resid_sc", "mean"), n=("won", "size"))
    J = g[g.n >= CH8_MIN_PARTICIPATIONS].join(lev.rename("lev"), how="inner")
    rho, p = stats.spearmanr(J.lev, J.sac)
    return dict(n_actors=len(J), rho=float(J.lev.corr(J.sac, method="spearman")), p=float(p))


def ch8_codes(a):
    u, c = np.unique(np.asarray(a), return_inverse=True)
    return u, c


class Ch8CrossedLogit:
    def __init__(self, y, X, bill=None, org=None, weights=None):
        self.y = np.asarray(y, float)
        self.wt = np.ones(len(self.y)) if weights is None else np.asarray(weights, float)
        self.X = np.asarray(X, float)
        self.n, self.p = self.X.shape
        self.groups = []
        if bill is not None:
            lv, cd = ch8_codes(bill)
            self.groups.append(("bill", lv, cd, len(lv)))
        if org is not None:
            lv, cd = ch8_codes(org)
            self.groups.append(("org", lv, cd, len(lv)))
        self.q = sum(g[3] for g in self.groups)
        rows = np.tile(np.arange(self.n), len(self.groups))
        off, cols = 0, []
        for _, lv, cd, qg in self.groups:
            cols.append(cd + off)
            off += qg
        cols = np.concatenate(cols)
        self.Z = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(self.n, self.q))
        self.Xs = sparse.csr_matrix(self.X)
        self.A = sparse.hstack([self.Xs, self.Z], format="csc")

    def _pen_fit(self, sig2, tol=1e-9, maxit=200, warm=None):
        dpen = np.concatenate([np.full(g[3], 1.0 / s2) for g, s2 in zip(self.groups, sig2)])
        Dfull = sparse.diags(np.concatenate([np.zeros(self.p), dpen]), format="csc")
        th = np.zeros(self.p + self.q) if warm is None else warm.copy()
        A = self.A
        ll_old = -np.inf
        for it in range(maxit):
            eta = np.clip(A @ th, -30, 30)
            mu = expit(eta)
            w = self.wt * np.maximum(mu * (1 - mu), 1e-9)
            g = A.T @ (self.wt * (self.y - mu)) - Dfull @ th
            H = (A.T @ sparse.diags(w) @ A + Dfull).tocsc()
            lu = splu(H)
            step = lu.solve(g)
            del lu

            def pll(t):
                e = np.clip(A @ t, -30, 30)
                return float(np.sum(self.wt * (self.y * e - np.logaddexp(0, e))) - 0.5 * t @ (Dfull @ t))
            base = pll(th)
            s = 1.0
            for _ in range(30):
                cand = th + s * step
                if pll(cand) >= base - 1e-12:
                    break
                s *= 0.5
            th = th + s * step
            ll = pll(th)
            if abs(ll - ll_old) < tol * (1 + abs(ll)):
                ll_old = ll
                break
            ll_old = ll
        eta = np.clip(A @ th, -30, 30)
        mu = expit(eta)
        w = self.wt * np.maximum(mu * (1 - mu), 1e-9)
        Huu = (self.Z.T @ sparse.diags(w) @ self.Z + sparse.diags(dpen)).tocsc()
        return dict(theta=th, beta=th[:self.p], u=th[self.p:], pll=ll_old, iters=it + 1, Huu=Huu, mu=mu, w=w, dpen=dpen)

    def _laplace(self, log_s2):
        sig2 = np.exp(np.asarray(log_s2, float))
        if np.any(sig2 < 1e-12) or np.any(sig2 > 1e6):
            return -np.inf, None
        f = self._pen_fit(sig2, warm=getattr(self, "_warm", None))
        self._warm = f["theta"]
        lu = splu(f["Huu"])
        logdet = float(np.sum(np.log(np.abs(lu.U.diagonal()))) + np.sum(np.log(np.abs(lu.L.diagonal()))))
        del lu
        pen = 0.5 * sum(g[3] * np.log(s2) for g, s2 in zip(self.groups, sig2))
        return f["pll"] - pen - 0.5 * logdet, f

    def fit(self):
        k = len(self.groups)
        starts = [np.log([0.5] * k), np.log([0.1] * k), np.log([1.5] * k)]
        best = None
        for s0 in starts:
            self._warm = None

            def nll(v):
                val, _ = self._laplace(v)
                return -val
            r = optimize.minimize(nll, s0, method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-5, maxiter=400))
            if best is None or r.fun < best.fun:
                best = r
        val, f = self._laplace(best.x)
        sig2 = np.exp(best.x)
        return dict(beta=f["beta"], u=f["u"], sig2=sig2, logL=val, converged=bool(best.success))

    def profile_ci(self, mle, which, grid):
        out_ = []
        for v in grid:
            other = 1 - which

            def nll(z):
                x = np.empty(2)
                x[which] = np.log(v)
                x[other] = z[0]
                val, _ = self._laplace(x)
                return -val
            self._warm = None
            r = optimize.minimize(nll, [np.log(max(mle["sig2"][other], 1e-4))], method="Nelder-Mead",
                                  options=dict(xatol=1e-4, fatol=1e-5, maxiter=200))
            out_.append((float(v), float(-r.fun)))
        return out_


def ch8_vc_model(F):
    F = F.copy()
    F["cell"] = F.side + "|" + F.category
    cells = sorted(F.cell.unique())
    X = np.column_stack([(F.cell == c).astype(float) for c in cells])
    m = Ch8CrossedLogit(F.won.values.astype(float), X, bill=F.bill_id.values, org=F.client_name.values)
    return m, F, cells


def ch8_vc_point(F):
    m, F, cells = ch8_vc_model(F)
    fit = m.fit()
    s2b, s2o = [float(v) for v in fit["sig2"]]
    tot = s2b + s2o + np.pi ** 2 / 3
    beta = dict(zip(cells, fit["beta"]))
    eta0 = F.cell.map(beta).values
    avg = lambda db, do: float(np.mean(expit(np.clip(eta0 + db + do, -30, 30))))
    q25, q75 = norm.ppf(.25), norm.ppf(.75)
    return dict(n_rows=len(F), n_sections=int(F.groupby(K).ngroups), n_bills=int(F.bill_id.nunique()), s2b_mle=s2b, s2o_mle=s2o,
                s2b=round(s2b, 4), s2o=round(s2o, 4), share_bill=round(s2b / tot, 4), share_org=round(s2o / tot, 4),
                logL=float(fit["logL"]), converged=fit["converged"],
                iqr_bill=round(100 * (avg(q75 * np.sqrt(s2b), 0) - avg(q25 * np.sqrt(s2b), 0)), 2),
                iqr_org=round(100 * (avg(0, q75 * np.sqrt(s2o)) - avg(0, q25 * np.sqrt(s2o))), 2))


def ch8_vc_profile(F, vc, which):
    m, _, _ = ch8_vc_model(F)
    mle = {"sig2": np.array([vc["s2b_mle"], vc["s2o_mle"]]), "logL": vc["logL"]}
    grid = np.sort(np.array((CH8_VC_GRID_BILL if which == 0 else CH8_VC_GRID_ORG) + [mle["sig2"][which]]))
    curve = m.profile_ci(mle, which, grid)
    v = np.array([c[0] for c in curve])
    L = np.array([c[1] for c in curve])
    thr = max(L.max(), mle["logL"]) - 1.920729
    idx = np.argsort(v)
    vv, LL = v[idx], L[idx]
    pk = int(np.argmax(LL))

    def interp(lo):
        rg = range(pk, 0, -1) if lo else range(pk, len(vv) - 1)
        for i in rg:
            j = i - 1 if lo else i + 1
            if LL[j] < thr <= LL[i]:
                t = (thr - LL[j]) / (LL[i] - LL[j])
                return float(vv[j] + t * (vv[i] - vv[j]))
        return float(vv[0] if lo else vv[-1])
    return round(interp(True), 4), round(interp(False), 4)


def ch8_vc(F):
    vc = ch8_vc_point(F)
    vc["bill_lo"], vc["bill_hi"] = ch8_vc_profile(F, vc, 0)
    vc["org_lo"], vc["org_hi"] = ch8_vc_profile(F, vc, 1)
    return vc


def ch8_period_scores(H, clip=False):
    keys = ["side", "category"]
    sec = H.drop_duplicates(["bill_id", "section_key", "side"])
    tot = sec.groupby(keys).won.agg(["sum", "size"]).rename(columns={"sum": "W", "size": "N"})
    pb = sec.groupby(["bill_id"] + keys).won.agg(["sum", "size"]).rename(columns={"sum": "Wb", "size": "Nb"}).reset_index().join(tot, on=keys)
    pb["denom"] = pb.N - pb.Nb
    if clip:
        pb["rate"] = (pb.W - pb.Wb) / pb.denom.clip(lower=1)
        pb["available"] = True
    else:
        pb["available"] = pb.denom > 0
        pb["rate"] = np.where(pb.available, (pb.W - pb.Wb) / pb.denom.where(pb.denom > 0, np.nan), np.nan)
    Z = H.merge(pb[["bill_id"] + keys + ["rate", "available"]], on=["bill_id"] + keys, how="left")
    Z = Z[Z.available.astype(bool)].copy()
    Z["resid"] = Z.won - Z.rate
    return Z.groupby("client_name").resid.agg(["mean", "size"])


def ch8_splits(FR, dates):
    bills = sorted(FR.bill_id.unique())
    meta = pd.DataFrame(index=pd.Index(bills, name="bill_id"))
    meta["congress"] = [int(b.rsplit("-", 1)[1]) for b in bills]
    meta["n_sections"] = FR.groupby("bill_id").section_key.nunique()
    out_ = {}
    first = set(bills[:len(bills) // 2])
    out_["alphabetical"] = ({b: ("early" if b in first else "late") for b in bills}, None)
    per = meta.groupby("congress").size()
    cum = per.cumsum()
    n = len(bills)
    c = min(cum.index, key=lambda k: (abs(int(cum[k]) - (n - int(cum[k]))), k))
    out_["congress"] = ({b: ("early" if meta.loc[b, "congress"] <= c else "late") for b in bills}, None)
    if dates is not None:
        meta["date"] = dates.reindex(bills).to_numpy()
        assert meta.date.notna().all()
        total = int(meta.n_sections.sum())
        m = meta.reset_index().sort_values(["date", "bill_id"]).reset_index(drop=True)
        m["cum_sections"] = m.n_sections.cumsum()
        idx = int((m.cum_sections >= total / 2).idxmax())
        early = set(m.loc[:idx, "bill_id"])
        out_["chronological"] = ({b: ("early" if b in early else "late") for b in bills}, m.loc[idx, "date"])
    return out_


def ch8_persistence(FR, dates, splits=None):
    res = {}
    present = set(FR.bill_id)
    for name, (assign, boundary) in (ch8_splits(FR, dates) if splits is None else splits).items():
        early = [b for b, v in assign.items() if v == "early" and b in present]
        late = [b for b, v in assign.items() if v == "late" and b in present]
        H1, H2 = FR[FR.bill_id.isin(early)], FR[FR.bill_id.isin(late)]
        s1, s2 = ch8_period_scores(H1, name == "alphabetical"), ch8_period_scores(H2, name == "alphabetical")
        for floor in CH8_FLOORS:
            J = s1.join(s2, lsuffix="_early", rsuffix="_late", how="inner")
            J = J[(J.size_early >= floor) & (J.size_late >= floor)]
            r, p = stats.pearsonr(J.mean_early, J.mean_late)
            rho, ps = stats.spearmanr(J.mean_early, J.mean_late)
            res[(name, floor)] = dict(n_actors=len(J), r=float(r), p=float(p), rho=float(rho), p_rho=float(ps),
                                      bills_early=len(early), bills_late=len(late),
                                      sections_early=int(H1.groupby(K).ngroups), sections_late=int(H2.groupby(K).ngroups),
                                      boundary=boundary)
    return res


def ch8_firth(y, X, groups=None, maxiter=200, tol=1e-9):
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    n, k = X.shape
    b = np.zeros(k)
    converged = False

    def pll(bb):
        eta = X @ bb
        ll = float(np.sum(y * eta - np.logaddexp(0.0, eta)))
        p = 1.0 / (1.0 + np.exp(-eta))
        w = p * (1 - p)
        sign, logdet = np.linalg.slogdet(X.T @ (X * w[:, None]))
        return ll + 0.5 * logdet
    pl = pll(b)
    for it in range(maxiter):
        eta = X @ b
        p = 1.0 / (1.0 + np.exp(-eta))
        w = p * (1 - p)
        inv = np.linalg.inv(X.T @ (X * w[:, None]))
        h = np.einsum("ij,jk,ik->i", X * np.sqrt(w)[:, None], inv, X * np.sqrt(w)[:, None])
        step = inv @ (X.T @ (y - p + h * (0.5 - p)))
        t = 1.0
        while True:
            nb = b + t * step
            npl = pll(nb)
            if npl >= pl - 1e-12 or t < 1e-8:
                break
            t /= 2
        b, pl = nb, npl
        if np.max(np.abs(t * step)) < tol:
            converged = True
            break
    eta = X @ b
    p = 1.0 / (1.0 + np.exp(-eta))
    w = p * (1 - p)
    inv = np.linalg.inv(X.T @ (X * w[:, None]))
    if groups is not None:
        g = np.asarray(groups)
        S = np.zeros((k, k))
        sc = X * (y - p)[:, None]
        for gg in np.unique(g):
            s = sc[g == gg].sum(axis=0)
            S += np.outer(s, s)
        G = len(np.unique(g))
        cov = G / (G - 1) * (n - 1) / (n - k) * inv @ S @ inv
    else:
        cov = inv
    se = np.sqrt(np.diag(cov))
    return dict(params=b, bse=se, pvalues=2 * stats.norm.sf(np.abs(b / se)), converged=converged, nobs=n)


def ch8_side_totals(rows):
    r = rows.copy()
    r["side56"] = np.where(r.x < 0.5, "opponent", "supporter")
    g = r.groupby(["bill_id", "section_key", "side56"]).agg(N=("client_name", "nunique"), T=("spend", "sum")).reset_index()
    w = g.pivot_table(index=["bill_id", "section_key"], columns="side56", values=["N", "T"]).fillna(0.0)
    w.columns = [f"{a}_{'sup' if b == 'supporter' else 'opp'}" for a, b in w.columns]
    w = w.reset_index()
    meta = rows[["bill_id", "section_key", "target", "category", "bill_category", "contested"]].drop_duplicates()
    assert not meta.duplicated(K).any()
    return w.merge(meta, on=K, how="left", validate="1:1")


def ch8_tradeoff(A):
    A = A.copy()
    A["bill_category"] = A.category.map(CAT_READER)
    S = ch8_side_totals(A[A.contested])
    D = S[S.target.isin(["supporter", "opponent"])].reset_index(drop=True)
    D["y"] = (D.target == "supporter").astype(float)
    for s_ in ("sup", "opp"):
        D[f"lnN_{s_}"], D[f"lnT_{s_}"] = np.log1p(D[f"N_{s_}"]), np.log1p(D[f"T_{s_}"])
    D["pl"] = (D.bill_category == "party-line-passed").astype(float)
    D["fl"] = (D.bill_category == "failed").astype(float)
    D["const"] = 1.0
    cols = ["const", "lnN_sup", "lnT_sup", "lnN_opp", "lnT_opp", "pl", "fl"]
    med = {k: float(D[k].median()) for k in ("N_opp", "T_opp")}
    cat_mean = {"pl": float(D.pl.mean()), "fl": float(D.fl.mean())}

    def win_fit(d, cluster=True):
        keep = [c for c in cols if c not in ("pl", "fl") or d[c].sum() > 0]
        r = ch8_firth(d.y.to_numpy(), d[keep].to_numpy(), groups=pd.factorize(d.bill_id)[0] if cluster else None)
        return r, pd.Series(r["params"], index=keep).reindex(cols)

    def p_win(b, n, t):
        idx = (b["const"] + b["lnN_opp"] * np.log1p(med["N_opp"]) + b["lnT_opp"] * np.log1p(med["T_opp"])
               + np.nan_to_num(b["pl"]) * cat_mean["pl"] + np.nan_to_num(b["fl"]) * cat_mean["fl"])
        return 1.0 / (1.0 + np.exp(-(idx + b["lnN_sup"] * np.log1p(n) + b["lnT_sup"] * np.log1p(t))))
    r1, b1 = win_fit(D)
    z = stats.norm.ppf(0.975)
    co = {c: dict(coef=float(r1["params"][i]), p=float(r1["pvalues"][i]), lo=float(r1["params"][i] - z * r1["bse"][i]),
                  hi=float(r1["params"][i] + z * r1["bse"][i])) for i, c in enumerate(cols)}
    ub = D.bill_id.unique()
    grp = {b: D[D.bill_id == b] for b in ub}
    rng = np.random.default_rng(CH8_SEED_W3)
    draws = []
    for _ in range(CH8_B_W3):
        pick = rng.choice(ub, size=len(ub), replace=True)
        d = pd.concat([grp[b].assign(bill_id=f"{b}#{k}") for k, b in enumerate(pick)], ignore_index=True)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                r, b = win_fit(d, cluster=False)
            draws.append({f"{n}_{t}": p_win(b, n, t) for n, t in CH8_CELLS})
        except Exception:
            pass
    BT = pd.DataFrame(draws)
    cells = {(n, t): dict(p=float(p_win(b1, n, t)), lo=float(np.percentile(BT[f"{n}_{t}"], 2.5)), hi=float(np.percentile(BT[f"{n}_{t}"], 97.5)))
             for n, t in CH8_CELLS}
    return dict(n=len(D), bills=int(D.bill_id.nunique()), coef=co, cells=cells, draws=len(BT))


def ch8_participation_base(A, d):
    base = A.groupby(["bill_id", "client_name"]).spend.max().reset_index()
    seated = A[A.contested].groupby(["bill_id", "client_name"]).size().rename("n_con").reset_index()
    base = base.merge(seated, on=["bill_id", "client_name"], how="left")
    base["present"] = (base.n_con.fillna(0) > 0).astype(int)
    base["eligible_variation"] = base.groupby("bill_id").present.transform("nunique") == 2
    SB = base.groupby("bill_id").agg(n=("client_name", "size"), events=("present", "sum"), eligible=("eligible_variation", "first"))
    sel = pd.read_csv(WORK / "link_rules.csv").bill_id
    fb = set(SB.index)
    gone = sorted(set(sel) - fb)
    staked = [b for b in gone if (WORK / "links" / f"{b}.parquet").exists() and bool((pd.read_parquet(WORK / "links" / f"{b}.parquet").select_dtypes("number").to_numpy() > 0).any())]
    H1 = dict(selected=int(sel.nunique()), with_rows=len(SB), no_contested=int((SB.events == 0).sum()),
              all_present=int((SB.events == SB.n).sum()), retained=int(SB.eligible.sum()),
              excluded_first=len(gone), excluded_staked=len(staked), excluded_no_reports=len(gone) - len(staked))
    frame = base[base.eligible_variation][["bill_id", "client_name", "spend", "present"]].reset_index(drop=True)
    return frame, H1


def ch8_cf_tables():
    if not (CF_FOR.exists() and CF_PRE.exists()):
        return None
    fam = pd.read_csv(CF_FOR)
    pre = pd.read_csv(CF_PRE)
    return {"for": {b: g.groupby("client").for_amount.sum() for b, g in fam.groupby("bill_id", sort=False)},
            "pre": {b: g.set_index("client").pre_origin.fillna(0.0) for b, g in pre.groupby("bill_id", sort=False)}}


def ch8_attach_cf(d, cf, bill_col="bill_id", org_col="client_name"):
    E = pd.Series(dtype=float)
    d = d.copy()
    d["cf_for"] = [float(cf["for"].get(b, E).get(c, 0.0)) for b, c in zip(d[bill_col], d[org_col])]
    d["cf_pre_origin"] = [float(cf["pre"].get(b, E).get(c, 0.0)) for b, c in zip(d[bill_col], d[org_col])]
    d["cf_bill_has_bt"] = d[bill_col].isin(cf["pre"]).astype(int)
    d["D_prefunded"] = (d.cf_pre_origin > 0).astype(float)
    d["pre_funded"] = d.cf_pre_origin > 0
    return d


def ch8_part_design(d, full=True):
    cols = {"pre_funded": d.pre_funded.astype(float)} if full else {}
    X = pd.DataFrame({**cols, "log_spend": np.log1p(d.spend)}, index=d.index)
    X = pd.concat([X, pd.get_dummies(d.bill_id, prefix="b", drop_first=True, dtype=float)], axis=1)
    return sm.add_constant(X, has_constant="add")


def ch8_part_fit(d, full=True):
    return sm.Logit(d.present, ch8_part_design(d, full)).fit(disp=0, cov_type="cluster", cov_kwds={"groups": d.bill_id}, maxiter=200)


def ch8_levels(spend):
    return sorted(CH8_LEVELS + [float(f"{np.median(spend):.2g}")])


def ch8_participation(d):
    m = ch8_part_fit(d)
    X = ch8_part_design(d)
    p, V = m.params, m.cov_params()
    bE = float(p["log_spend"])
    X1, X0 = X.copy(), X.copy()
    X1["pre_funded"], X0["pre_funded"] = 1.0, 0.0
    a1, a0 = m.predict(X1).to_numpy(), m.predict(X0).to_numpy()
    o = dict(n=len(d), bills=int(d.bill_id.nunique()), actors=int(d.client_name.nunique()), bD=float(p["pre_funded"]),
             seD=float(m.bse["pre_funded"]), pD=float(m.pvalues["pre_funded"]), bE=bE, seE=float(m.bse["log_spend"]),
             pE=float(m.pvalues["log_spend"]), contrast_D=float((a1 - a0).mean() * 100), zero_spend=int((d.spend == 0).sum()))
    L = lambda v: 1.0 / (1.0 + np.exp(-v))
    lam = lambda v: L(v) * (1.0 - L(v))
    params = list(V.columns)
    beta = p.reindex(params).to_numpy()
    Xf = X[params].copy()
    Xf["log_spend"] = 0.0
    f = Xf.to_numpy() @ beta
    Xf_np = Xf.to_numpy()
    j_ls = params.index("log_spend")
    rows = []
    for E0 in ch8_levels(d.spend):
        E1 = E0 + CH8_STEP
        L0, L1 = np.log1p(E0), np.log1p(E1)
        e0, e1 = f + bE * L0, f + bE * L1
        dd = L(e1) - L(e0)
        w = lam(e1) - lam(e0)
        g = np.array([float((w * Xf_np[:, j]).mean()) for j in range(len(params))])
        g[j_ls] = float((lam(e1) * L1 - lam(e0) * L0).mean())
        se = float(np.sqrt(g @ V.to_numpy() @ g))
        rows.append(dict(start=E0, end=E1, mean=float(dd.mean()) * 100, lo=float(dd.mean() - 1.959963985 * se) * 100,
                         hi=float(dd.mean() + 1.959963985 * se) * 100))
    o["contrasts"] = rows
    return o


def ch8_lobo_auc(d):
    d = d.copy()
    d["log_spend"] = np.log1p(d.spend)
    d["pf"] = d.pre_funded.astype(float)
    d["y"] = d.present.astype(int)
    rows = []
    for b in sorted(d.bill_id.unique()):
        tr, ho = d[d.bill_id != b], d[d.bill_id == b]
        rf = sm.Logit(tr.y.values, ch8_part_design(tr, True)).fit(disp=0, cov_type="cluster", cov_kwds={"groups": tr.bill_id.values}, maxiter=200)
        rb = sm.Logit(tr.y.values, ch8_part_design(tr, False)).fit(disp=0, cov_type="cluster", cov_kwds={"groups": tr.bill_id.values}, maxiter=200)
        sf = rf.params["log_spend"] * ho.log_spend.values + rf.params["pre_funded"] * ho.pf.values
        sb = rb.params["log_spend"] * ho.log_spend.values
        y = ho.y.values
        if y.min() == 0 and y.max() == 1:
            rows.append(float(roc_auc_score(y, sf)) - float(roc_auc_score(y, sb)))
    gain = np.array(rows)
    return dict(bills=len(gain), gain=float(gain.mean()), p=float(stats.ttest_1samp(gain, 0.0).pvalue))


def ch8_cs_logit(y, X, groups):
    Xc = sm.add_constant(X.astype(float), has_constant="add")
    r = sm.Logit(np.asarray(y, dtype=float), Xc).fit(disp=0, cov_type="cluster", cov_kwds={"groups": pd.factorize(groups)[0]}, maxiter=300)
    return r, Xc


def ch8_cs_ame_shift(r, Xc, var, delta):
    X = Xc.to_numpy(dtype=float)
    k = list(Xc.columns).index(var)
    b = np.asarray(r.params, dtype=float)
    eta = X @ b
    return float(np.mean(1 / (1 + np.exp(-(eta + b[k] * delta))) - 1 / (1 + np.exp(-eta)))) * 100


def ch8_cs_frames(frameA, frameD, rf=None):
    Dk = frameD if rf is None else frameD[[(b, s) in rf for b, s in zip(frameD.bill_id, frameD.section_key)]]
    bills_D = set(Dk.bill_id)
    A2 = frameA[frameA.bill_id.isin(bills_D)].copy().reset_index(drop=True)
    shared = set(zip(A2.bill_id, A2.client_name)) & set(zip(Dk.bill_id, Dk.client_name))
    dd = Dk[[t in shared for t in zip(Dk.bill_id, Dk.client_name)]].copy().reset_index(drop=True)
    return A2, dd, shared


def ch8_cs_point(A2, dd, shared):
    S = A2[[t in shared for t in zip(A2.bill_id, A2.client_name)]]
    muE, sdE = np.log1p(S.spend).mean(), np.log1p(S.spend).std(ddof=1)
    muF, sdF = np.log1p(S.cf_for).mean(), np.log1p(S.cf_for).std(ddof=1)
    a = A2[A2.groupby("bill_id").present.transform(lambda s: s.nunique() == 2)].copy()
    a["zE"] = (np.log1p(a.spend) - muE) / sdE
    a["zF"] = (np.log1p(a.cf_for) - muF) / sdF
    FEa = pd.get_dummies(a.bill_id, prefix="b", drop_first=True, dtype=float)
    FEa.index = a.index
    fa, Xa = ch8_cs_logit(a.present, pd.concat([a[["D_prefunded", "zE", "zF"]], FEa], axis=1), a.bill_id)
    fa2, Xa2 = ch8_cs_logit(a.present, pd.concat([a[["zE", "zF"]], FEa], axis=1), a.bill_id)
    d = dd.copy()
    d["zE"] = (np.log1p(d.spend) - muE) / sdE
    d["zF"] = (np.log1p(d.cf_for) - muF) / sdF
    d["cell"] = d.side.astype(str) + "|" + d.category.astype(str)
    CELL = pd.get_dummies(d.cell, prefix="c", drop_first=True, dtype=float)
    CELL.index = d.index
    fd, Xd = ch8_cs_logit(d.won, pd.concat([CELL, d[["zE", "zF"]]], axis=1), d.bill_id)
    return dict(A_zE=ch8_cs_ame_shift(fa2, Xa2, "zE", 1.0), A_zF=ch8_cs_ame_shift(fa2, Xa2, "zF", 1.0),
                D_zE=ch8_cs_ame_shift(fd, Xd, "zE", 1.0), D_zF=ch8_cs_ame_shift(fd, Xd, "zF", 1.0),
                Av_zF=ch8_cs_ame_shift(fa, Xa, "zF", 1.0), n_A=len(a), bills_A=int(a.bill_id.nunique()), n_D=len(d),
                bills_D=int(d.bill_id.nunique()), shared=len(shared))


def ch8_cs_mle(y, X):
    for meth, kw in [("newton", dict(maxiter=300)), ("bfgs", dict(maxiter=800)), ("lbfgs", dict(maxiter=800))]:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m = sm.Logit(y, X).fit(disp=0, method=meth, **kw)
            if not np.all(np.isfinite(m.params)) or not bool(m.mle_retvals.get("converged", True)):
                continue
            return np.asarray(m.params, float)
        except Exception:
            pass
    return None


def ch8_cs_ame(b, X, j):
    eta = X @ b
    return float(np.mean(1 / (1 + np.exp(-(eta + b[j]))) - 1 / (1 + np.exp(-eta)))) * 100


def ch8_cs_setup(A2, dd, shared):
    dd = dd.copy()
    dd["cell"] = dd.side.astype(str) + "|" + dd.category.astype(str)
    Ash = A2[[t in shared for t in zip(A2.bill_id, A2.client_name)]]
    return dict(bills=np.array(sorted(set(A2.bill_id) & set(dd.bill_id))), cells=sorted(dd.cell.unique())[1:],
                A={b: g for b, g in A2.groupby("bill_id")}, D={b: g for b, g in dd.groupby("bill_id")},
                S={b: g for b, g in Ash.groupby("bill_id")})


def ch8_cs_replicate(sel, st):
    sh = pd.concat([st["S"][b] for b in sel if b in st["S"]], ignore_index=True)
    if not len(sh):
        return None
    lE, lF = np.log1p(sh.spend.to_numpy(float)), np.log1p(sh.cf_for.to_numpy(float))
    muE, sdE = lE.mean(), lE.std(ddof=1)
    muF, sdF = lF.mean(), lF.std(ddof=1)
    if not (sdE > 0 and sdF > 0):
        return None
    parts, gid = [], []
    for i, b in enumerate(sel):
        g = st["A"].get(b)
        if g is None or not len(g):
            continue
        parts.append(g)
        gid.append(np.full(len(g), i))
    if not parts:
        return None
    a = pd.concat(parts, ignore_index=True)
    a["_g"] = np.concatenate(gid)
    a = a[a.groupby("_g").present.transform(lambda s: s.nunique() == 2)]
    if not len(a) or a.present.nunique() < 2:
        return None
    zEa = (np.log1p(a.spend.to_numpy(float)) - muE) / sdE
    zFa = (np.log1p(a.cf_for.to_numpy(float)) - muF) / sdF
    G = pd.get_dummies(a["_g"], drop_first=True, dtype=float).to_numpy(float)
    one = np.ones((len(a), 1))
    Xa = np.column_stack([one, zEa, zFa, G])
    XaV = np.column_stack([one, a.D_prefunded.to_numpy(float), zEa, zFa, G])
    ya = a.present.to_numpy(float)
    dparts = [st["D"][b] for b in sel if b in st["D"] and len(st["D"][b])]
    if not dparts:
        return None
    d = pd.concat(dparts, ignore_index=True)
    if d.won.nunique() < 2:
        return None
    zEd = (np.log1p(d.spend.to_numpy(float)) - muE) / sdE
    zFd = (np.log1p(d.cf_for.to_numpy(float)) - muF) / sdF
    CD = np.column_stack([(d.cell.to_numpy() == c).astype(float) for c in st["cells"]])
    Xd = np.column_stack([np.ones((len(d), 1)), CD, zEd, zFd])
    yd = d.won.to_numpy(float)
    ba = ch8_cs_mle(ya, Xa)
    if ba is None:
        return None
    bv = ch8_cs_mle(ya, XaV)
    bd = ch8_cs_mle(yd, Xd)
    if bd is None:
        return None
    o = {"A_zE": ch8_cs_ame(ba, Xa, 1), "A_zF": ch8_cs_ame(ba, Xa, 2), "D_zE": ch8_cs_ame(bd, Xd, Xd.shape[1] - 2),
         "D_zF": ch8_cs_ame(bd, Xd, Xd.shape[1] - 1)}
    if bv is not None:
        o["Av_zF"] = ch8_cs_ame(bv, XaV, 3)
    return o


def ch8_cs_draws(bills, B):
    rng = np.random.RandomState(CH8_SEED_CS)
    return [list(rng.choice(bills, size=len(bills), replace=True)) for _ in range(B)]


def ch8_cs_summary(rows):
    R = pd.DataFrame([r for r in rows if r is not None])
    R["diff_zE"] = R.A_zE - R.D_zE
    R["diff_zF"] = R.A_zF - R.D_zF
    R["diff_variant_zF"] = R.Av_zF - R.D_zF
    ci = lambda c: (float(np.nanpercentile(R[c], 2.5)), float(np.nanpercentile(R[c], 97.5)))
    return dict(reps=len(R), diff_zE=ci("diff_zE"), diff_zF=ci("diff_zF"), diff_variant_zF=ci("diff_variant_zF"))


def ch8_common_scale(frameA, frameD, rf=None, B=CH8_B_CS):
    A2, dd, shared = ch8_cs_frames(frameA, frameD, rf)
    P = ch8_cs_point(A2, dd, shared)
    st = ch8_cs_setup(A2, dd, shared)
    rows = [ch8_cs_replicate(sel, st) for sel in ch8_cs_draws(st["bills"], B)]
    P["boot"] = ch8_cs_summary(rows)
    P["boot_bills"] = len(st["bills"])
    return P


def ch8_committee(d):
    if not (CF_RECIPIENTS.exists() and CF_COMMITTEE_FLAGS.exists()):
        return None
    R = pd.read_csv(CF_RECIPIENTS)
    G = pd.read_csv(CF_COMMITTEE_FLAGS)
    R = R[R.window == "pre_origin"].copy()
    G2 = G[["bill_id", "icpsr", "jurisdiction_member", "member_in_source", "coverage_flag", "referral_source"]].drop_duplicates(["bill_id", "icpsr"])
    R = R.merge(G2, on=["bill_id", "icpsr"], how="left")
    isH = R.jurisdiction_member.isna() & (R.member_in_source == 0) & (R.coverage_flag != "none") & (R.referral_source != "none")
    isC = R.jurisdiction_member.isna() & (R.referral_source == "none") & (R.coverage_flag != "none")
    R.loc[isH | isC, "jurisdiction_member"] = 0
    R["classified"] = R.jurisdiction_member.notna()
    C = R.groupby(["bill_id", "client_name"]).apply(lambda x: pd.Series(dict(
        J=x.loc[x.jurisdiction_member == 1, "amount_dedup"].sum(), O=x.loc[x.jurisdiction_member == 0, "amount_dedup"].sum(),
        U=x.loc[~x.classified, "amount_dedup"].sum())), include_groups=False).reset_index()
    Dd = d.merge(C, on=["bill_id", "client_name"], how="left").fillna({"J": 0, "O": 0, "U": 0})
    Dd["log_spend"], Dd["log_J"], Dd["log_O"] = np.log1p(Dd.spend), np.log1p(Dd.J), np.log1p(Dd.O)
    Dd = Dd[~(Dd.U > 0)].copy()
    Dd = Dd[Dd.groupby("bill_id").present.transform("nunique") == 2].copy()

    def fit(D, cols):
        X = pd.concat([D[cols].reset_index(drop=True), pd.get_dummies(D.bill_id, drop_first=True, dtype=float).reset_index(drop=True)], axis=1)
        return sm.Logit(D.present.values, sm.add_constant(X).astype(float)).fit(disp=0, maxiter=200, cov_type="cluster", cov_kwds={"groups": D.bill_id.values})
    tgt = fit(Dd, ["log_J", "log_O", "log_spend"])
    c = np.zeros(len(tgt.params))
    names = list(tgt.params.index)
    c[names.index("log_J")], c[names.index("log_O")] = 1, -1
    est = float(c @ tgt.params.values)
    se = float(np.sqrt(c @ tgt.cov_params().values @ c))
    gains = []
    for b in sorted(Dd.bill_id.unique()):
        tr, te = Dd[Dd.bill_id != b], Dd[Dd.bill_id == b]
        mb, mt = fit(tr, ["pre_funded", "log_spend"]), fit(tr, ["log_J", "log_O", "log_spend"])
        sb = te.pre_funded * mb.params["pre_funded"] + te.log_spend * mb.params["log_spend"]
        stt = te.log_J * mt.params["log_J"] + te.log_O * mt.params["log_O"] + te.log_spend * mt.params["log_spend"]
        y = te.present.values
        if y.min() != y.max():
            gains.append(roc_auc_score(y, stt) - roc_auc_score(y, sb))
    return dict(n=len(Dd), bills=int(Dd.bill_id.nunique()), est=est, lo=est - 1.96 * se, hi=est + 1.96 * se,
                auc=float(np.mean(gains)))


def d_context():
    d, P = ch8_load()
    A = ch8_actor_rows(d, P)
    C, F = ch8_fight(A)
    FR = ch8_fight_resid(F)
    rf = ch8_rule_free(d)
    R = {m: ch8_removals(m) for m in ("record", "salE", "salP")}
    Dl = {m: r[r.cls.eq("DEFINED")][KEYO + ["leverage"]].copy() for m, r in R.items()}
    ctx = dict(A=A, F=F, FR=FR, rf=rf, n_rf=len(rf))
    ctx["lev"] = ch8_lev_descriptives(R["salP"])
    ctx["rank_P"] = ch8_rank_compare(Dl["record"], Dl["salP"])
    ctx["rank_E"] = ch8_rank_compare(Dl["record"], Dl["salE"])
    ctx["lo"] = ch8_leverage_outcome(F, Dl["salP"])
    ctx["lvp"] = ch8_lev_vs_performance(FR, Dl["salP"])
    ctx["lvp_rf"] = ch8_lev_vs_performance(FR, Dl["salP"], rf)
    ctx["ch7"] = json.loads((WORK / "ch7_scenario_summary.json").read_text())
    dates = pd.read_csv(BILL_DATES).set_index("bill_id").date_terminal_event if BILL_DATES.exists() else None
    ctx["pers"] = ch8_persistence(FR, dates)
    ctx["w3"] = ch8_tradeoff(A)
    ctx["vc"] = ch8_vc(F)
    frame, H1 = ch8_participation_base(A, d)
    ctx["H1"], ctx["frame"] = H1, frame
    ctx["frameD_rows"] = F[F.spend.notna() & F.won.notna()].reset_index(drop=True)
    cf = ch8_cf_tables()
    ctx["cf"] = cf is not None
    if cf is not None:
        dA = ch8_attach_cf(frame, cf)
        dD = ch8_attach_cf(ctx["frameD_rows"], cf)
        ctx["cf_bills_retained"] = int(dA.groupby("bill_id").cf_bill_has_bt.first().sum())
        ctx["part"] = ch8_participation(dA)
        ctx["lobo_auc"] = ch8_lobo_auc(dA)
        ctx["cs"] = ch8_common_scale(dA, dD, None, CH8_B_CS)
        ctx["cs_rf"] = ch8_common_scale(dA, dD, rf, CH8_B_CS_SHORT)
        ctx["committee"] = ch8_committee(dA)
    else:
        A2, dd, shared = ch8_cs_frames(frame, ctx["frameD_rows"])
        keep = A2.groupby("bill_id").present.transform(lambda s: s.nunique() == 2)
        ctx["cs_counts"] = dict(bills=int(A2[keep].bill_id.nunique()), n_A=int(keep.sum()), n_D=len(dd), shared=len(shared))
    return ctx


def ch8_pct_cell(c):
    return f"{100 * c['p']:.1f}% [{100 * c['lo']:.1f}–{100 * c['hi']:.1f}]"


def chapter_8(ctx):
    fr = ctx["frame"]
    # USED IN CHAPTER 7 SECTION Political Resources and Participation
    if ctx["cf"]:
        pt = ctx["part"]
        out("[1785] Table 7.1 campaign-finance support / coefficient", nl(pt["bD"], 5))
        out("[1786] Table 7.1 campaign-finance support / bill-clustered standard error", nl(pt["seD"], 5))
        out("[1787] Table 7.1 campaign-finance support / p-value", "<.001" if pt["pD"] < 0.001 else nl(pt["pD"], 4))
        out("[1789] Table 7.1 lobbying expenditure / coefficient", nl(pt["bE"], 5))
        out("[1790] Table 7.1 lobbying expenditure / bill-clustered standard error", nl(pt["seE"], 5))
        out("[1791] Table 7.1 lobbying expenditure / p-value", "<.001" if pt["pE"] < 0.001 else nl(pt["pE"], 4))
    out("[1792] Table 7.1 caption actor-bill pairs", n0(len(fr)))
    out("[1792] Table 7.1 caption bills", fr.bill_id.nunique())
    if ctx["cf"]:
        cr = pt["contrasts"]
        out("[1793] campaign-finance support, percentage points", f"{pt['contrast_D']:.2f}")
        out("[1793] lobbying zero to 100,000 dollars, points", f"{cr[0]['mean']:.3f}")
        out("[1793] lobbying 1 million to 1.1 million dollars, points", f"{cr[4]['mean']:.3f}")
        for i0, r in zip((1800, 1804, 1808, 1812, 1816, 1820), cr):
            out(f"[{i0}] Table 7.2 start {r['start']:,.0f} dollars / average marginal effect", nl(r["mean"], 3))
            out(f"[{i0 + 1}] Table 7.2 start {r['start']:,.0f} dollars / 95 percent interval", f"{nl(r['lo'], 3)} to {nl(r['hi'], 3)}")
        out("[1823] zero to 100,000 dollars, points", f"{cr[0]['mean']:.3f}")
        out("[1823] 1 million to 1.1 million dollars, points", f"{cr[4]['mean']:.3f}")
    # USED IN CHAPTER 7 SECTION Rely on Extra Supporters not Extra Dollars
    w = ctx["w3"]
    out("[1884] contested Sections", n0(w["n"]))
    out("[1884] actor count coefficient", f3m(w["coef"]["lnN_sup"]["coef"]))
    out("[1884] actor count p-value", nl(w["coef"]["lnN_sup"]["p"], 3))
    out("[1884] spending coefficient", f3m(w["coef"]["lnT_sup"]["coef"]))
    out("[1884] spending 95 percent interval lower", f3m(w["coef"]["lnT_sup"]["lo"]))
    out("[1884] spending 95 percent interval upper", f3m(w["coef"]["lnT_sup"]["hi"], sign=True))
    for i0, cell in zip((1890, 1893, 1896, 1899), CH8_CELLS):
        out(f"[{i0}] Table 7.4 {cell[0]} supporting actors, {cell[1]:,} dollars / probability [95% interval]", ch8_pct_cell(w["cells"][cell]))
    out("[1901] ten actors at 100,000 dollars, percent", f"{100 * w['cells'][(10, 100_000)]['p']:.1f}")
    out("[1901] one actor at 100,000 dollars, percent", f"{100 * w['cells'][(1, 100_000)]['p']:.1f}")
    # USED IN CHAPTER 7 SECTION Actor-Removal Leverage
    c7 = ctx["ch7"]
    out("[1965] support: share of Table 6.3 scenarios with a changed forecast", f"{c7['forecast_differs_from_baseline'] / c7['scenario_rows']:.4f}")
    lv = ctx["lev"]
    out("[1969] actor-removal comparisons", n0(lv["rows"]))
    out("[1969] actors lacking defined salience", n0(lv["not_in_model"]))
    out("[1969] removals leaving no valid prediction", number_words(lv["undefined"]))
    out("[1969] remaining removals", n0(lv["n_defined"]))
    out("[1969] actors", n0(lv["n_actors"]))
    out("[1969] contested Sections", n0(lv["n_sections"]))
    out("[1969] bills", lv["n_bills"])
    out("[1970] unchanged comparisons", n0(lv["n_zero"]))
    out("[1970] of comparisons", n0(lv["n_defined"]))
    out("[1970] unchanged, percent", f"{100 * lv['share_zero']:.1f}")
    out("[1970] moved by more than 0.10, percent", f"{100 * lv['share_gt_0.1']:.1f}")
    out("[1970] mean change", f"{lv['mean']:.3f}")
    out("[1970] defined actor removals", n0(lv["n_defined"]))
    for i0, k in ((1976, "mean"), (1978, "p99"), (1982, "max"), (1984, "p25"), (1988, "p75"), (1992, "p90"), (1996, "p95")):
        out(f"[{i0}] Table 7.6 {k}", f"{lv[k]:.3f}")
    out("[1980] Table 7.6 median", f"{lv['median']:.7f}")
    out("[1986] Table 7.6 exactly zero", f"{100 * lv['share_zero']:.1f}% ({n0(lv['n_zero'])})")
    for i0, t in ((1990, 0.01), (1994, 0.05), (1998, 0.1)):
        out(f"[{i0}] Table 7.6 greater than {t}", f"{100 * lv[f'share_gt_{t}']:.1f}%")
    out("[1999] Table 7.6 caption removals", n0(lv["n_defined"]))
    out("[2000] 90th percentile", f"{lv['p90']:.3f}")
    out("[2004 fn331] Spearman, mention share and combined salience", f"{ctx['rank_P']['rho']:.2f}")
    out("[2004 fn331] shared top-twenty actors, mention share and combined salience", number_words(ctx["rank_P"]["top_overlap"]))
    out("[2004 fn331] Spearman, spending share", f"{ctx['rank_E']['rho']:.2f}")
    out("[2004 fn331] shared top-twenty actors, spending share", number_words(ctx["rank_E"]["top_overlap"]))
    # USED IN CHAPTER 7 SECTION Leverage and Section Outcomes
    m1, m2 = ctx["lo"]["M1"], ctx["lo"]["M2"]
    out("[2006] actor-Section observations", n0(m1["n_rows"]))
    out("[2006] contested Sections", n0(m1["n_sections"]))
    out("[2006] bills", m1["n_bills"])
    for i0, m in ((2016, m1), (2020, m2)):
        out(f"[{i0}] Table 7.7 leverage coefficient", ch8_signed(m["beta"], 3))
        out(f"[{i0 + 1}] Table 7.7 95% interval", f"{ch8_signed(m['lo'], 3)} to {ch8_signed(m['hi'], 3)}")
        out(f"[{i0 + 2}] Table 7.7 p-value", nl(m["p"], 3))
    out("[2024] percentage points per standard deviation", f"{m1['ame_pp']:.3f}")
    # USED IN CHAPTER 7 SECTION Resources and Outcomes on a Common Scale
    if ctx["cf"]:
        cs = ctx["cs"]
        out("[2029] bills", number_words(cs["bills_A"]))
        out("[2030] lobbying, participation", f"{cs['A_zE']:.3f}")
        out("[2030] lobbying, favorable outcome", f"{cs['D_zE']:.3f}")
        for i0, a, b_, k in ((2038, "A_zE", "D_zE", "diff_zE"), (2043, "A_zF", "D_zF", "diff_zF")):
            out(f"[{i0}] Table 7.8 participation", nl(cs[a], 3))
            out(f"[{i0 + 1}] Table 7.8 favorable outcome", nl(cs[b_], 3))
            out(f"[{i0 + 2}] Table 7.8 difference", nl(cs[a] - cs[b_], 3))
            out(f"[{i0 + 3}] Table 7.8 paired whole-bill 95 percent interval", f"{nl(cs['boot'][k][0], 3)} to {nl(cs['boot'][k][1], 3)}")
        out("[2048] campaign finance, participation", f"{cs['A_zF']:.3f}")
        out("[2048] campaign finance, favorable outcome", f"{cs['D_zF']:.3f}")
        out("[2048] difference", f"{cs['A_zF'] - cs['D_zF']:.3f}")
        out("[2048] interval lower", f3m(cs["boot"]["diff_zF"][0]))
        out("[2048] interval upper", f3m(cs["boot"]["diff_zF"][1]))
        out("[2049] difference", f"{cs['A_zF'] - cs['D_zF']:.3f}")
        out("[2049] difference with the earlier-activity indicator", f"{cs['Av_zF'] - cs['D_zF']:.3f}")
        out("[2029 fn332] actor-bill pairs common to both analyses", n0(cs["shared"]))
    else:
        out("[2029] bills", number_words(ctx["cs_counts"]["bills"]))
        out("[2029 fn332] actor-bill pairs common to both analyses", n0(ctx["cs_counts"]["shared"]))
    # USED IN CHAPTER 7 SECTION Differences among bills and actors
    vc = ctx["vc"]
    out("[2054] actor-Section observations", n0(vc["n_rows"]))
    out("[2054] contested Sections", n0(vc["n_sections"]))
    out("[2054] bills", vc["n_bills"])
    out("[2055] bill variance", f"{vc['s2b']:.3f}")
    out("[2055] actor variance", f"{vc['s2o']:.3f}")
    out("[2055] bill quartile contrast, points", f"{vc['iqr_bill']:.2f}")
    out("[2055] actor quartile contrast, points", f"{vc['iqr_org']:.2f}")
    out("[2060] Table 7.9 bill variance", f"{vc['s2b']:.3f}")
    out("[2061] Table 7.9 bill profile interval", f"{vc['bill_lo']:.3f} to {vc['bill_hi']:.3f}")
    out("[2063] Table 7.9 actor variance", nl(vc["s2o"], 3))
    out("[2064] Table 7.9 actor profile interval", f"{nl(vc['org_lo'], 3)} to {nl(vc['org_hi'], 3)}")
    # USED IN CHAPTER 7 SECTION Performance across earlier and later bills
    if ("chronological", 3) in ctx["pers"]:
        c3 = ctx["pers"][("chronological", 3)]
        out("[2069] boundary date", ch8_month_date(c3["boundary"]))
        out("[2069] earlier bills", c3["bills_early"])
        out("[2069] earlier contested Sections", n0(c3["sections_early"]))
        out("[2069] later bills", c3["bills_late"])
        out("[2069] later Sections", n0(c3["sections_late"]))
        out("[2069] actors", n0(c3["n_actors"]))
        out("[2070] correlation", f3m(c3["rho"]))
        out("[2070] p-value", f"{c3['p_rho']:.3f}")
    # USED IN CHAPTER 7 SECTION Conclusions
    out("[2074] shared top-twenty actors", number_words(ctx["rank_P"]["top_overlap"]))


def appendix_h(ctx):
    fr = ctx["frame"]
    h = ctx["H1"]
    # USED IN APPENDIX H SECTION Participation
    out("[4305] Table H.1 selected bills", h["selected"])
    out("[4307] Table H.1 no eligible row / excluded", h["selected"] - h["with_rows"])
    out("[4308] Table H.1 no eligible row / retained", h["with_rows"])
    out("[4310] Table H.1 no contested Section / excluded", h["no_contested"])
    out("[4311] Table H.1 no contested Section / retained", h["with_rows"] - h["no_contested"])
    out("[4313] Table H.1 every actor on a contested Section / excluded", h["all_present"])
    out("[4314] Table H.1 every actor on a contested Section / retained", h["retained"])
    out("[4315] Table H.1 caption bills", h["retained"])
    out("[4316] bills excluded first", number_words(h["excluded_first"]))
    out("[4316] with no lobbying reports", number_words(h["excluded_no_reports"]))
    out("[4316] with a staked cell but no position", number_words(h["excluded_staked"]))
    if ctx["cf"]:
        pt = ctx["part"]
        out("[4316] retained bills with campaign-finance records", ctx["cf_bills_retained"])
        out("[4317] actor-bill pairs", n0(pt["n"]))
        out("[4317] bills", pt["bills"])
        out("[4317] coefficient", nl(pt["bD"], 3))
        out("[4317] p-value", nl(pt["pD"], 4))
        out("[4317] odds ratio", f"{np.exp(pt['bD']):.2f}")
        out("[4318] AUC change", nl(ctx["lobo_auc"]["gain"], 4))
        out("[4318] p-value", nl(ctx["lobo_auc"]["p"], 2))
    else:
        out("[4317] actor-bill pairs", n0(len(fr)))
        out("[4317] bills", fr.bill_id.nunique())
    # USED IN APPENDIX H SECTION Common-Scale Resource Comparison
    if ctx["cf"]:
        cs, rr = ctx["cs"], ctx["cs_rf"]
        out("[4322] bills", cs["bills_A"])
        out("[4322] participation actor-bill pairs", n0(cs["n_A"]))
        out("[4322] outcome actor-Section observations", n0(cs["n_D"]))
        out("[4324] difference", f"{cs['A_zF'] - cs['D_zF']:.3f}")
        out("[4324] difference with the earlier-activity indicator", f"{cs['Av_zF'] - cs['D_zF']:.3f}")
        out("[4324] its interval", f"{f3m(cs['boot']['diff_variant_zF'][0])} to {f3m(cs['boot']['diff_variant_zF'][1], sign=True)}")
        out("[4324 fn371] both-version difference", f"{rr['A_zF'] - rr['D_zF']:.2f}")
        out("[4324 fn371] both-version interval", f"[{f3m(rr['boot']['diff_zF'][0], 2)}, {f3m(rr['boot']['diff_zF'][1], 2)}]")
    else:
        cc = ctx["cs_counts"]
        out("[4322] bills", cc["bills"])
        out("[4322] participation actor-bill pairs", n0(cc["n_A"]))
        out("[4322] outcome actor-Section observations", n0(cc["n_D"]))
    # USED IN APPENDIX H SECTION Participation Equations and Spending Changes
    out("[4326] bills", fr.bill_id.nunique())
    if ctx["cf"]:
        out("[4329] beta D", nl(pt["bD"], 7))
        out("[4329] beta E", nl(pt["bE"], 7))
        out("[4332] campaign-finance indicator, points", f"{pt['contrast_D']:.3f}")
    out("[4333] actor-bill pairs", n0(len(fr)))
    out("[4333] actors", n0(fr.client_name.nunique()))
    out("[4333] bills", fr.bill_id.nunique())
    out("[4336] starting amounts", number_words(len(ch8_levels(fr.spend))))
    # USED IN APPENDIX H SECTION Committee Targeting
    if ctx["cf"] and ctx["committee"] is not None:
        cm = ctx["committee"]
        out("[4338] actor-bill observations", n0(cm["n"]))
        out("[4338] bills", cm["bills"])
        out("[4338] committee-directed difference", f3m(cm["est"]))
        out("[4338] interval", f"{f3m(cm['lo'])} to {f3m(cm['hi'])}")
        out("[4338] AUC change", f3m(cm["auc"]))
    out("[4338 fn372] bills with an actor-Section link", h["with_rows"])
    out("[4338 fn372] bills with a contested Section", h["with_rows"] - h["no_contested"])
    out("[4338 fn372] bills where an actor does and one does not participate", h["retained"])
    # USED IN APPENDIX H SECTION Bill and Actor Differences
    vc = ctx["vc"]
    out("[4344] bill variance", f"{vc['s2b']:.3f}")
    out("[4344] actor variance", nl(vc["s2o"], 3))
    out("[4344] bill share, percent", f"{100 * vc['share_bill']:.1f}")
    out("[4344] actor share, percent", f"{100 * vc['share_org']:.1f}")
    # USED IN APPENDIX H SECTION Performance Across Periods and Alternative Partitions
    P = ctx["pers"]
    for i0, key in ((4355, ("chronological", 3)), (4360, ("chronological", 10)), (4365, ("congress", 3)), (4370, ("alphabetical", 3))):
        if key in P:
            out(f"[{i0}] Table H.2 {key[0]} / {key[1]} / actors", n0(P[key]["n_actors"]))
            out(f"[{i0 + 1}] Table H.2 {key[0]} / {key[1]} / Pearson r", nl(P[key]["r"], 3))
            out(f"[{i0 + 2}] Table H.2 {key[0]} / {key[1]} / Spearman rho", nl(P[key]["rho"], 3))
    if ("chronological", 3) in P:
        c3 = P[("chronological", 3)]
        out("[4374] Pearson p-value", nl(c3["p"], 3))
        out("[4374] Spearman p-value", nl(c3["p_rho"], 3))
    # USED IN APPENDIX H SECTION Actor-Average Leverage and Adjusted Performance
    out("[4377] actors", n0(ctx["lvp"]["n_actors"]))
    out("[4377] Spearman", nl(ctx["lvp"]["rho"], 3))
    out("[4377 fn373] both-version p-value", nl(ctx["lvp_rf"]["p"], 3))


PC = ["client_name", "section_key", "strength", "amend", "unclear"]
B_BOOT, SEED_T10 = 2000, 20260728
O_FULL = {"supporter": 1.0, "opponent": 0.0, "neutral": 0.5}
EXT_HI, EXT_LO, BAND_TOL = 0.35, 0.15, 1e-9
WIDTHS = [round(0.05 + 0.01 * i, 2) for i in range(21)]
MEAS = {"s_M": "mention", "s_E": "spending", "s_P": "product"}
f3 = lambda v: um(f"{v:.3f}")
f3a = lambda v: f"{abs(v):.3f}"
p1 = lambda v: f"{100 * v:.1f}%"
s4 = lambda v: f"{v:+.4f}"


def actor_rows(pkl):
    d = pickle.load(open(pkl, "rb")); rows = []
    for (b, s), (f, con) in d["frames"].items():
        g = pd.DataFrame({"bill_id": b, "section_key": s, "client_name": f.client_name.to_numpy(), "strength": f.x.to_numpy(float),
                          "spend": f.spend.to_numpy(float), "salience": f.s.to_numpy(float), "_c_frame": f.c.to_numpy(float)})
        g["contested"] = bool(con); g["outcome_side"] = d["kmap"][b][s]; g["bill_category"] = d["cat"][b]
        rows.append(g)
    ar = pd.concat(rows, ignore_index=True)
    ar["side"] = np.where(ar.strength < 0.5, "opponent", "supporter")
    ar["capability"] = np.log1p(ar.spend)
    ar["weight"] = ar.capability * ar.salience
    return ar, d


def usc_rows(sec):
    rows = []
    for r in sec.itertuples():
        u = sorted(extract_usc(r.text or ""))
        rows.append(dict(bill_id=r.bill_id, section_key=r.sec_label, usc_titles=";".join(str(t) for t in sorted({t for t, _ in u})),
                         usc_sections=";".join(f"{t}USC{s}" for t, s in u), has_code_target=bool(u), scope="code-matched" if u else "new-authority"))
    return pd.DataFrame(rows, columns=["bill_id", "section_key", "usc_titles", "usc_sections", "has_code_target", "scope"])


def domains(sections, usc):
    m = sections.merge(usc, on=K, how="left", validate="1:1")
    assert m.has_code_target.notna().all(), "a scored Section has no Code-title row"
    m["has_code_target"] = m.has_code_target.astype(bool)
    prim = m.usc_titles.astype(str).str.split(";").str[0]
    m["prim_title"] = np.where(m.has_code_target, prim, "NEW")
    counts = m.prim_title.value_counts()
    big = {t for t in counts.index if t == "NEW" or counts[t] >= MIN_DOMAIN_N}
    t_folded = int(m.loc[~m.prim_title.isin(big), "prim_title"].nunique())
    m["domain"] = np.where(m.prim_title.isin(big), m.prim_title.map(lambda t: "New authority" if t == "NEW" else TITLE_NAMES.get(t, f"Title {t}")),
                           f"{t_folded} other Code titles")
    return m


def build_c9_frame():
    aF, dF = actor_rows(WORK / "frames_actor_C2_final.pkl")
    pF = dF["frames"]
    sec0 = pd.read_parquet(WORK / "sections.parquet")
    sec0 = sec0[sec0.is_canon]
    aff = set(pd.read_csv(WORK / "recut_bills.csv").bill_id)
    uscF = usc_rows(sec0)
    sF = aF[K].drop_duplicates().reset_index(drop=True)
    atF = domains(sF, uscF)
    RIF = pd.read_parquet(WORK / "readings_in_force.parquet")
    keymap = pd.read_csv(WORK / "section_key_map.csv")
    ks = keymap[(keymap.relation == "same key") & (keymap.text_unchanged == "yes")]
    text_same = set(zip(ks.bill_id, ks.new_key))
    cc = pd.read_csv(WORK / "capability_completed.csv")
    COMP = {b: g.set_index("client_name").completed_dollars for b, g in cc.groupby("bill_id")}
    drows = []
    for b in sorted(sF.bill_id.unique()):
        st0 = stake_long(pd.read_parquet(WORK / "coalitions" / b / "client_section_matrix.parquet"))
        cur = RIF[RIF.bill_id == b][PC].reset_index(drop=True)
        if b in aff:
            stW = stake_long(pd.read_parquet(WORK / "links" / f"{b}.parquet"))
            keep0 = st0[[(b, s) in text_same for s in st0.section_key]]
            stF = pd.concat([keep0, stW], ignore_index=True).drop_duplicates()
        else:
            stF = st0
        dd = aca_dollars(b, cur, stF) if b == "hr3590-111" else s4_dollars(b, cur, stF, spend=COMP.get(b))
        drows.append(pd.DataFrame({"bill_id": b, "section_key": dd.index, "section_attributed_dollars": dd.values}))
    atF = atF.merge(pd.concat(drows, ignore_index=True), on=K, how="left")
    fF = aF.merge(atF[K + ["domain", "prim_title", "has_code_target", "scope", "section_attributed_dollars"]], on=K, how="left", validate="m:1")
    fF = fF.sort_values(K + ["client_name"]).reset_index(drop=True)
    T = pd.read_csv(WORK / "outcome_rows.csv")
    tside = {(b, s): k for b, s, k in zip(T.bill_id, T.section_key, T.side)}
    tstat = {(b, s): k for b, s, k in zip(T.bill_id, T.section_key, T.status)}

    def outcome(b, s):
        if (b, s) in tstat and tstat[(b, s)] != "single_version":
            return tside[(b, s)], tstat[(b, s)]
        return ("opponent" if dF["cat"][b] == "contested-failed" else "supporter"), "single_version"
    rk = []
    for (b, s), (f, c) in pF.items():
        sd, stt = outcome(b, s)
        rk.append(dict(bill_id=b, section_key=s, status=stt, side=sd, contested=bool(c), category=dF["cat"][b]))
    RK = pd.DataFrame(rk)
    RK["rule_free"] = RK.status.isin(RULE_FREE)
    assert all(dF["kmap"][b][s] == sd for b, s, sd in zip(RK.bill_id, RK.section_key, RK.side)), "outcome rule does not reproduce the final outcome key"
    return fF, RK


def boot_mean(d, w, bills, B=B_BOOT, seed=SEED_T10):
    ub, inv = np.unique(bills, return_inverse=True)
    num = np.bincount(inv, weights=w * d, minlength=len(ub))
    den = np.bincount(inv, weights=w, minlength=len(ub))
    idx = boot_draws(seed, len(ub), B)
    est = num[idx].sum(axis=1) / den[idx].sum(axis=1)
    return float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))


def utility_frame():
    d = pickle.load(open(WORK / "frames_actor_C2_final.pkl", "rb"))
    rows = []
    for (b, s), (f, con) in d["frames"].items():
        g = f.copy()
        g["bill_id"], g["section_key"], g["contested_frame"] = b, s, bool(con)
        rows.append(g)
    A = pd.concat(rows, ignore_index=True)
    Pp = pd.read_csv(WORK / "predictions_actor_product_newstop_final.csv", float_precision="round_trip")
    Pp["contested"] = Pp.contested.astype(str).str.lower().eq("true")
    A = A.merge(Pp[K + ["contested", "target", "category", "scs", "weighted_median"]], on=K, how="left", validate="m:1")
    assert A.target.notna().all() and (A.contested == A.contested_frame).all()
    V = pd.read_csv(WORK / "salience_measures.csv", float_precision="round_trip")
    A = A.merge(V[["bill_id", "client_name", "s_M", "s_P"]], on=["bill_id", "client_name"], how="left", validate="m:1")
    A["z_full"] = A.target.map(O_FULL)
    A["U_actual_full"] = 1.0 - (A.x - A.z_full).abs()
    A["U_pred_bdm"] = 1.0 - (A.x - A.scs).abs()
    A["D_bdm_full"] = A.U_actual_full - A.U_pred_bdm
    A["D_own_full"] = A.U_actual_full - 1.0
    A["side"] = np.select([A.x > 0.5, A.x < 0.5], ["supporter", "opponent"], default="midpoint")
    A["ext"] = (A.x - 0.5).abs()
    A["grp"] = np.select([A.ext >= EXT_HI - BAND_TOL, A.ext <= EXT_LO + BAND_TOL], ["extreme", "moderate"], default="middle")
    A["w_c"] = A.c
    A["w_cs_P"] = A.c * A.s_P
    return A, Pp


def utility_block(A, Pp):
    ok = A.scs.notna().to_numpy()
    GM = {"all": np.ones(len(A), bool), "sup": (A.side == "supporter").to_numpy(), "opp": (A.side == "opponent").to_numpy(),
          "ext": (A.grp == "extreme").to_numpy(), "mod": (A.grp == "moderate").to_numpy()}
    SM = {"all": np.ones(len(A), bool), "con": A.contested.to_numpy()}
    M = {}
    for sc, sm_ in SM.items():
        for g, gm in GM.items():
            sub = A[sm_ & gm & ok]
            dd = sub.D_bdm_full.to_numpy(float)
            bills = sub.bill_id.to_numpy()
            r = {"n_rows": len(sub), "n_sections": sub[K].drop_duplicates().shape[0], "n_bills": sub.bill_id.nunique(),
                 "mean": dd.mean(), "median": float(np.median(dd)), "share_positive": (dd > 0).mean(), "share_negative": (dd < 0).mean(),
                 "share_zero_exact": (dd == 0).mean()}
            r["mean_ci95_lo"], r["mean_ci95_hi"] = boot_mean(dd, np.ones_like(dd), bills)
            for tag in ("c", "cs_P"):
                w = sub[f"w_{tag}"].to_numpy(float)
                okw = np.isfinite(w)
                r[f"mean_w_{tag}"] = (w[okw] * dd[okw]).sum() / w[okw].sum()
                r[f"mean_w_{tag}_ci95_lo"], r[f"mean_w_{tag}_ci95_hi"] = boot_mean(dd[okw], w[okw], bills[okw])
            r["n_rows_cs_P_defined"] = int(np.isfinite(sub.w_cs_P.to_numpy()).sum())
            M[(sc, g)] = r
    own = {}
    for sc, sm_ in SM.items():
        for g in ("sup", "opp"):
            own[(sc, g)] = float(-A[sm_ & GM[g]].D_own_full.mean())
    Bd = A[ok]
    cat = np.where(Bd.scs > .55, 1.0, np.where(Bd.scs < .45, 0.0, .5))
    plac = float(((1 - (Bd.x - cat).abs()) - Bd.U_pred_bdm).mean())
    info = {"n_sections_all": int(A[K].drop_duplicates().shape[0]), "n_bills_all": int(A.bill_id.nunique()),
            "n_sections_nopred": int(Pp.scs.isna().sum()),
            "nsup_contested": int(((Pp.target == "supporter") & Pp.contested).sum()), "ncon": int(Pp.contested.sum())}
    return M, own, plac, info


def width_check(A):
    B_ = A[A.D_bdm_full.notna()].reset_index(drop=True)
    bills_u, inv = np.unique(B_.bill_id.to_numpy(), return_inverse=True)
    IDX = boot_draws(SEED_T10, len(bills_u), B_BOOT)
    dd, ext, con = B_.D_bdm_full.to_numpy(), B_.ext.to_numpy(), B_.contested.to_numpy()

    def boot(mask):
        m = mask.astype(float)
        num = np.bincount(inv, weights=m * dd, minlength=len(bills_u))
        den = np.bincount(inv, weights=m, minlength=len(bills_u))
        with np.errstate(invalid="ignore", divide="ignore"):
            return num[IDX].sum(1) / den[IDX].sum(1)
    res = []
    for k in WIDTHS:
        for scope, sm_ in (("All eligible", np.ones(len(B_), bool)), ("Contested", con)):
            e = sm_ & (ext >= .5 - k - BAND_TOL)
            m = sm_ & (ext <= k + BAND_TOL)
            diff = boot(m) - boot(e)
            res.append({"width": k, "scope": scope, "overlap_rows": int((e & m).sum()), "extreme_rows": int(e.sum()), "moderate_rows": int(m.sum()),
                        "extreme_mean": float(dd[e].mean()), "moderate_mean": float(dd[m].mean()),
                        "ci_lo": float(np.nanpercentile(diff, 2.5)), "ci_hi": float(np.nanpercentile(diff, 97.5))})
    return pd.DataFrame(res)


def load_c9_frame(f0):
    V = pd.read_csv(WORK / "salience_measures.csv", float_precision="round_trip")
    f0 = f0.merge(V[["bill_id", "client_name", "s_E", "s_P"]], on=["bill_id", "client_name"], how="left", validate="many_to_one")
    assert (f0.loc[f0.s_E.isna(), "capability"] == 0).all()
    return f0


def measure_weights(f0, m):
    if m == "s_M":
        return f0.weight.astype(float).to_numpy()
    return np.where(f0[m].notna(), f0.capability * f0[m], 0.0)


def structure(f0, w):
    d = f0[K + ["client_name", "side", "contested", "outcome_side", "bill_category", "domain", "prim_title", "section_attributed_dollars"]].copy()
    d["wz"] = np.nan_to_num(w, nan=0.0)
    d["w2"] = d.wz ** 2
    d["w_sup"] = np.where(d.side == "supporter", d.wz, 0.0)
    d["w_opp"] = np.where(d.side == "opponent", d.wz, 0.0)
    g = d.groupby(K, sort=True)
    S = g.agg(n_orgs=("client_name", "nunique"), total_weight=("wz", "sum"), sum_w2=("w2", "sum"), max_w=("wz", "max"),
              support_weight=("w_sup", "sum"), oppose_weight=("w_opp", "sum"), contested=("contested", "first"),
              outcome_category=("outcome_side", "first"), bill_category=("bill_category", "first"), domain=("domain", "first"),
              prim_title=("prim_title", "first"), section_attributed_dollars=("section_attributed_dollars", "first")).reset_index()
    W = S.total_weight.to_numpy(float)
    us = W > 0
    S["hhi"] = np.where(us, S.sum_w2 / np.where(us, W, 1.0) ** 2, np.nan)
    S["n_effective"] = np.where(S.hhi > 0, 1 / S.hhi, np.nan)
    S["top_org_share"] = np.where(us, S.max_w / np.where(us, W, 1.0), np.nan)
    Ms, Mo = S.support_weight.to_numpy(float), S.oppose_weight.to_numpy(float)
    den = Ms + Mo
    con = S.contested.astype(bool).to_numpy()
    okc = con & (den > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        S["competition"] = np.where(okc, 1 - np.abs(Ms - Mo) / den, np.nan)
        S["dominant_side_share"] = np.where(okc, np.maximum(Ms, Mo) / den, np.nan)
    S["dominant_side"] = np.where(okc, np.where(Ms > Mo, "supporter", np.where(Mo > Ms, "opponent", "tie")), None)
    S["contested"] = con
    S["directional_contested"] = con & S.outcome_category.isin(["supporter", "opponent"])
    return S


def _cluster_ids(groups):
    _, ids = np.unique(np.asarray(groups), return_inverse=True)
    return ids


def fit_logit_clustered(y, X, groups):
    gid = _cluster_ids(groups)
    m = sm.Logit(np.asarray(y, float), np.asarray(X, float))
    res_c = m.fit(disp=0, maxiter=200, method="newton", cov_type="cluster", cov_kwds={"groups": gid, "use_correction": True})
    return res_c, gid


def fit_ols_clustered(y, X, groups):
    gid = _cluster_ids(groups)
    m = sm.OLS(np.asarray(y, float), np.asarray(X, float))
    return m.fit(cov_type="cluster", cov_kwds={"groups": gid, "use_correction": True}), gid


def _ame_vector(beta, X, cont_idx, dummy_idx):
    X = np.asarray(X, float)
    xb = X @ beta
    p = 1.0 / (1.0 + np.exp(-xb))
    dens = p * (1.0 - p)
    o = np.zeros(X.shape[1])
    for k in cont_idx:
        o[k] = np.mean(dens * beta[k])
    for k in dummy_idx:
        X1 = X.copy(); X1[:, k] = 1.0
        X0 = X.copy(); X0[:, k] = 0.0
        o[k] = np.mean(1.0 / (1.0 + np.exp(-(X1 @ beta))) - 1.0 / (1.0 + np.exp(-(X0 @ beta))))
    return o


def ame_with_delta(res, X, names, dummy_names, intercept_name="const"):
    beta = np.asarray(res.params, float)
    V = np.asarray(res.cov_params(), float)
    X = np.asarray(X, float)
    idx = {n: i for i, n in enumerate(names)}
    dummy_idx = [idx[n] for n in dummy_names if n in idx]
    cont_idx = [i for i, n in enumerate(names) if n != intercept_name and i not in dummy_idx]
    base = _ame_vector(beta, X, cont_idx, dummy_idx)
    J = np.zeros((len(beta), len(beta)))
    step = 1e-6 * np.maximum(np.abs(beta), 1.0)
    for j in range(len(beta)):
        bp = beta.copy(); bp[j] += step[j]
        bm = beta.copy(); bm[j] -= step[j]
        J[:, j] = (_ame_vector(bp, X, cont_idx, dummy_idx) - _ame_vector(bm, X, cont_idx, dummy_idx)) / (2 * step[j])
    se = np.sqrt(np.clip(np.diag(J @ V @ J.T), 0, None))
    z = 1.959963984540054
    return {n: {"ame_pp": 100.0 * base[i], "ame_ci95_lo_pp": 100.0 * (base[i] - z * se[i]), "ame_ci95_hi_pp": 100.0 * (base[i] + z * se[i])}
            for i, n in enumerate(names) if n != intercept_name}


def coef_table(res, names):
    b, se, z = np.asarray(res.params, float), np.asarray(res.bse, float), 1.959963984540054
    return {n: {"coef": float(b[i]), "p_value": float(res.pvalues[i]), "coef_ci95_lo": float(b[i] - z * se[i]),
                "coef_ci95_hi": float(b[i] + z * se[i])} for i, n in enumerate(names)}


def zscore(x):
    x = np.asarray(x, float)
    return (x - np.nanmean(x)) / np.nanstd(x, ddof=1)


def design(df, terms):
    X = pd.DataFrame({"const": 1.0}, index=df.index)
    for t in terms:
        X[t] = df[t].astype(float)
    return X


CATTERMS = [f"cat_{CAT_READER[c]}" for c in CAT_ORDER[1:]]


def s7(S):
    c = S[S.contested]
    neutral = int((c.outcome_category == "neutral").sum())
    dcon = c[c.outcome_category != "neutral"].copy()
    dcon = dcon[dcon.total_weight > 0]
    dcon = dcon[(dcon.support_weight + dcon.oppose_weight) > 0]
    dcon = dcon[dcon.support_weight != dcon.oppose_weight]
    dcon = dcon[dcon.hhi.notna() & dcon.competition.notna()].copy()
    dcon["heavier_side"] = dcon.dominant_side
    dcon["Y"] = (dcon.heavier_side.astype(str).str.strip().str.lower() == dcon.outcome_category.astype(str).str.strip().str.lower()).astype(int)
    dcon["S_majority_support"] = (dcon.heavier_side == "supporter").astype(int)
    dcon["z_competition"] = zscore(dcon.competition)
    dcon["z_hhi"] = zscore(dcon.hhi)
    for cc in CAT_ORDER[1:]:
        dcon[f"cat_{CAT_READER[cc]}"] = (dcon.bill_category == cc).astype(int)
    ct = {f"{a}/{b}": int(((dcon.heavier_side == a) & (dcon.outcome_category == b)).sum()) for a in ("supporter", "opponent") for b in ("supporter", "opponent")}
    raw = {"n": len(dcon), "nb": dcon.bill_id.nunique(), "match": int(dcon.Y.sum()), "pct": 100 * dcon.Y.mean(),
           "const": 100 * (dcon.outcome_category == "supporter").mean(), "neutral": neutral, "ct": ct}
    terms = ["z_competition", "z_hhi", "S_majority_support"] + CATTERMS
    X = design(dcon, terms)
    names = list(X.columns)
    res, _ = fit_logit_clustered(dcon.Y.values, X.values, dcon.bill_id.values)
    coefs = coef_table(res, names)
    ame = ame_with_delta(res, X.values, names, ["S_majority_support"] + CATTERMS)
    for n in coefs:
        if n in ame:
            coefs[n].update(ame[n])
    return dcon, raw, coefs


def removal_records(path):
    r = pd.read_csv(path, float_precision="round_trip", low_memory=False)
    r["leverage"] = pd.to_numeric(r.leverage, errors="coerce")
    r["cls"] = np.select([r.status.eq("DEFINED"), r.status.astype(str).str.startswith("NOT IN MODEL"),
                          r.status.astype(str).str.startswith("UNDEFINED")], ["DEFINED", "NOT IN MODEL", "UNDEFINED - NOT ZERO"], "OTHER")
    assert not r.duplicated(KEYO).any()
    assert (np.isfinite(r.leverage) == r.cls.eq("DEFINED")).all()
    return r


def s8(S, dcon, L):
    g = L.groupby(K).leverage
    lev = pd.DataFrame({"lev_mean": g.mean(), "lev_max": g.max()}).reset_index()
    lv = dcon.merge(lev, on=K, how="left")
    lv = lv[lv.lev_mean.notna()].copy()
    lterms = ["z_hhi", "z_competition"] + CATTERMS
    o = {"n": len(lv), "nb": lv.bill_id.nunique(), "models": {}}
    for dep in ("lev_max", "lev_mean"):
        X = design(lv, lterms)
        res, _ = fit_ols_clustered(lv[dep].values, X.values, lv.bill_id.values)
        o["models"][dep] = {"coef": coef_table(res, list(X.columns)), "r2": float(res.rsquared), "dep_mean": float(lv[dep].mean())}
    allc = S[S.contested].merge(lev, on=K, how="left")
    allc = allc[allc.lev_mean.notna() & allc.hhi.notna() & allc.competition.notna()]
    o["allc_n"], o["allc_nb"] = len(allc), allc.bill_id.nunique()
    return o


def structure_block(fF, RK):
    f0 = load_c9_frame(fF)
    ST = {m: structure(f0, measure_weights(f0, m)) for m in MEAS}
    S7 = {m: s7(ST[m]) for m in MEAS}
    RRm = {m: removal_records(WORK / "leverage" / f"removal_records_{REMOVAL_SPEC[m]}_newstop.csv") for m in MEAS}
    D, S8 = {}, {}
    for m, r in RRm.items():
        D[m] = r[r.cls.eq("DEFINED")][KEYO + ["leverage"]].copy()
        S8[m] = s8(ST[m], S7[m][0], D[m])
    rf = set(RK.loc[RK.rule_free, "bill_id"] + "||" + RK.loc[RK.rule_free, "section_key"])
    SP = ST["s_P"]
    srf = SP[(SP.bill_id + "||" + SP.section_key).isin(rf)].copy()
    RFr = s7(srf)
    return f0, ST, S7, D, S8, RFr


def fight_rows_directional(fF):
    Pp = pd.read_csv(WORK / "predictions_actor_product_newstop_final.csv")
    ar = fF[["bill_id", "section_key", "client_name", "side", "spend", "outcome_side"]].rename(columns={"outcome_side": "target"})
    ar = ar.merge(Pp[["bill_id", "section_key", "category", "contested"]], on=["bill_id", "section_key"], how="left")
    two = ar.groupby(["bill_id", "section_key"]).side.transform(lambda s: s.nunique() == 2)
    FULL_CT = ar[two & ar.target.isin(["supporter", "opponent", "neutral"]) & ar.contested.fillna(False)].copy()
    F = FULL_CT[FULL_CT.target != "neutral"].copy()
    F["won"] = (F.side == F.target).astype(float)
    d = F.sort_values(["bill_id", "section_key", "client_name"]).reset_index(drop=True)
    d["congress"] = d["bill_id"].str.split("-").str[-1].astype(int)
    d["role"] = d["side"]
    d["cat"] = d["category"]
    d["cell"] = d["role"] + "|" + d["cat"]
    d["Y"] = (d["side"] == d["target"]).astype(int)
    return d


def build_design(f, spec, l_col=None):
    role_opp = (f["role"] == "opponent").astype(float)
    cat_cp = (f["cat"] == "contested-passed").astype(float)
    cat_cf = (f["cat"] == "contested-failed").astype(float)
    cols = {}
    cols["const"] = np.ones(len(f))
    if spec in ("M0", "M1"):
        cols["role_opponent"] = role_opp.values
        cols["cat_contested_passed"] = cat_cp.values
        cols["cat_contested_failed"] = cat_cf.values
        cols["role_opp_X_cat_contested_passed"] = (role_opp * cat_cp).values
        cols["role_opp_X_cat_contested_failed"] = (role_opp * cat_cf).values
    elif spec == "M2":
        bills = sorted(f["bill_id"].unique())
        for b in bills[1:]:
            cols[f"bill[{b}]"] = (f["bill_id"] == b).astype(float).values
        cols["role_opponent"] = role_opp.values
        cols["role_opp_X_cat_contested_passed"] = (role_opp * cat_cp).values
        cols["role_opp_X_cat_contested_failed"] = (role_opp * cat_cf).values
    if l_col is not None:
        cols[l_col] = f[l_col].values
    return pd.DataFrame(cols, index=f.index)


def cluster_cov(X, y, p, beta_cov_bread, groups):
    u = (y - p)[:, None] * X
    df = pd.DataFrame(u); df["_g"] = np.asarray(groups)
    S = df.groupby("_g").sum().values
    meat = S.T @ S
    G, N, Kp = S.shape[0], X.shape[0], X.shape[1]
    c = (G / (G - 1.0)) * ((N - 1.0) / (N - Kp))
    return c * (beta_cov_bread @ meat @ beta_cov_bread), G


def ame_and_grad(X, beta, l_idx):
    eta = X @ beta
    p = 1.0 / (1.0 + np.exp(-eta))
    w = p * (1.0 - p)
    ame = float(np.mean(w) * beta[l_idx])
    g = (np.mean((w * (1.0 - 2.0 * p))[:, None] * X, axis=0)) * beta[l_idx]
    g[l_idx] += float(np.mean(w))
    return ame, g


def fit_model(f, spec, l_col):
    X = build_design(f, spec, l_col)
    y = f["Y"].values.astype(float)
    Xv = X.values
    rank = int(np.linalg.matrix_rank(Xv))
    if rank < Xv.shape[1]:
        raise RuntimeError(f"{spec}: design rank {rank} < {Xv.shape[1]}")
    res = sm.GLM(y, Xv, family=sm.families.Binomial()).fit(maxiter=200, tol=1e-10)
    beta = res.params
    p = res.fittedvalues
    bread = res.cov_params()
    Vc, G = cluster_cov(Xv, y, p, np.asarray(bread), f["bill_id"].values)
    names = list(X.columns)
    li = names.index(l_col)
    ame, g = ame_and_grad(Xv, beta, li)
    se = float(np.sqrt(Vc[li, li]))
    dfree = G - 1
    crit = float(stats.t.ppf(0.975, dfree))
    ame_se = float(np.sqrt(g @ Vc @ g))
    return dict(n_rows=int(len(f)), n_bills=int(f["bill_id"].nunique()), n_sections=int(f.groupby(["bill_id", "section_key"]).ngroups),
                beta_leverage=float(beta[li]), ci95_lo=float(beta[li] - crit * se), ci95_hi=float(beta[li] + crit * se),
                p_bill_clustered_t=float(2 * stats.t.sf(abs(beta[li] / se), dfree)), ame_pp_per_SD=float(100 * ame),
                ame_ci95_lo_pp=float(100 * (ame - crit * ame_se)), ame_ci95_hi_pp=float(100 * (ame + crit * ame_se)))


def table_8_6(fF, D):
    d = fight_rows_directional(fF)
    T = {}
    for conv, m in (("mention", "s_M"), ("spending", "s_E"), ("product", "s_P")):
        L = D[m].rename(columns={"org": "client_name"})
        kd = ["bill_id", "section_key", "client_name"]
        mm = d.merge(L, on=kd, how="outer", indicator=True)
        f = mm.loc[mm["_merge"] == "both"].drop(columns="_merge").copy().reset_index(drop=True)
        f["L"] = f["leverage"].astype(float)
        mu, sd = float(f["L"].mean()), float(f["L"].std(ddof=0))
        f["zL"] = (f["L"] - mu) / sd
        for spec in ("M1", "M2"):
            T[(conv, spec)] = fit_model(f, spec, "zL")
    return T


REMOVAL_SPEC = {"s_M": "record", "s_E": "salE", "s_P": "salP"}


def s7_alt(dcon, vals):
    df = dcon.copy()
    df["z_hhi"] = zscore(vals)
    X = design(df, ["z_competition", "z_hhi", "S_majority_support"] + CATTERMS)
    names = list(X.columns)
    res, _ = fit_logit_clustered(df.Y.values, X.values, df.bill_id.values)
    coefs = coef_table(res, names)
    ame = ame_with_delta(res, X.values, names, ["S_majority_support"] + CATTERMS)
    for n in coefs:
        if n in ame:
            coefs[n].update(ame[n])
    return coefs


def removal_shape(D):
    L = D["s_P"].leverage.to_numpy(float)
    return {"n": len(L), "zero": int((L == 0).sum()), "share_zero": float((L == 0).mean()), "share_ge_030": float((L >= 0.3).mean()),
            "p90": float(np.percentile(L, 90)), "mean": float(L.mean())}


def e_context():
    fF, RK = build_c9_frame()
    A, Pp = utility_frame()
    M, own, plac, uinfo = utility_block(A, Pp)
    WC = width_check(A)
    f0, ST, S7, D, S8, RFr = structure_block(fF, RK)
    T86 = table_8_6(fF, D)
    SP = ST["s_P"]
    samp = {"all": SP[SP.hhi.notna()], "con": SP[SP.contested], "one": SP[~SP.contested & SP.hhi.notna()], "dir": SP[SP.directional_contested]}
    dP = S7["s_P"][0]
    alt = {"n_effective": s7_alt(dP, dP.n_effective), "log_n_effective": s7_alt(dP, np.log(dP.n_effective))}
    S0 = ST["s_M"].copy()
    S0["Y_eligible"] = S0.directional_contested & S0.dominant_side.notna()
    T5 = {}
    for dom, g in S0.groupby("domain", sort=False):
        con = g[g.contested]
        dg = g[g.Y_eligible]
        T5[dom] = dict(n=len(g), ncon=len(con), nbcon=con.bill_id.nunique(), usd=float(np.median(con.section_attributed_dollars.dropna())),
                       ndir=len(dg), nbdir=dg.bill_id.nunique())
    DOMP = {}
    for dom, g in SP.groupby("domain"):
        cg, dg = g[g.contested], g[g.directional_contested]
        DOMP[dom] = dict(neff=g.n_effective.median(), C=cg.competition.median(),
                         light=float((dg.dominant_side != dg.outcome_category).mean()) if len(dg) else np.nan, ndir=len(dg))
    return dict(M=M, own=own, plac=plac, uinfo=uinfo, WC=WC, f0=f0, ST=ST, S7=S7, D=D, S8=S8, RFr=RFr, T86=T86,
                samp=samp, alt=alt, T5=T5, DOMP=DOMP, pos=need("f_strategy")["away05"], lev=removal_shape(D))


GR = [("all", "All actors"), ("sup", "Supporters"), ("opp", "Opponents"), ("ext", "Extreme positions"), ("mod", "Moderate positions")]


def chapter_9(X):
    M, own, plac, WC = X["M"], X["own"], X["plac"], X["WC"]
    pa = M[("all", "all")]

    # USED IN CHAPTER 8 SECTION Policy-Distance Gains and Losses
    out("[2090] actor-Section pairs with a valid BDM prediction", n0(pa["n_rows"]))
    i = 2096
    for sc, scl in (("all", "All eligible"), ("con", "Contested")):
        for g, gl in GR:
            r = M[(sc, g)]
            out(f"[{i + 2}] Table 8.1 {scl} / {gl} / actor-Section rows", n0(r["n_rows"]))
            out(f"[{i + 3}] Table 8.1 {scl} / {gl} / mean difference", f3(r["mean"]))
            out(f"[{i + 4}] Table 8.1 {scl} / {gl} / capability-weighted mean", f3(r["mean_w_c"]))
            i += 5
    nov = [k for k in WIDTHS if k < 0.5 - k - BAND_TOL]
    out("[2146 fn337] smallest width checked", f"{min(nov):.2f}")
    out("[2146 fn337] largest width before the extreme and moderate groups overlap", f"{max(nov):.2f}")
    out("[2146 fn337] width step", f"{min(np.diff(sorted(nov))):.2f}")
    W_ = WC[WC.width.isin(nov)]
    out("[2146 fn337] support: widths and scopes where moderate actors lose more than extreme actors",
        f"{int((W_.moderate_mean < W_.extreme_mean).sum())} of {len(W_)}")
    out("[2146 fn337] support: widths and scopes whose bootstrap interval of moderate minus extreme lies below zero",
        f"{int((W_.ci_hi < 0).sum())} of {len(W_)}")
    out("[2146 fn337] support: widths with an actor in both groups", ", ".join(f"{k:.2f}" for k in WC[WC.overlap_rows > 0].width.unique()))
    for r in W_.itertuples():
        out(f"[2146 fn337] support: width {r.width:.2f} {r.scope} extreme / moderate mean, rows",
            f"{r.extreme_mean:.3f} / {r.moderate_mean:.3f}, {r.extreme_rows:,} / {r.moderate_rows:,}")
    ex, mo = M[("all", "ext")]["mean"], M[("all", "mod")]["mean"]
    exc, moc = M[("con", "ext")]["mean"], M[("con", "mod")]["mean"]
    out("[2147] support: ratio opponents / supporters, all eligible", f"{M[('all', 'opp')]['mean'] / M[('all', 'sup')]['mean']:.2f}")
    out("[2147] support: ratio opponents / supporters, contested", f"{M[('con', 'opp')]['mean'] / M[('con', 'sup')]['mean']:.2f}")
    out("[2147] extreme positions mean loss, all eligible", f"{abs(ex):.2f}")
    out("[2147] moderate positions mean loss, all eligible", f3a(mo))
    out("[2147] percent increase from extreme to moderate, all eligible", f"{100 * (mo / ex - 1):.0f}")
    out("[2147] extreme positions mean loss, contested", f3a(exc))
    out("[2147] moderate positions mean loss, contested", f3a(moc))
    out("[2147] percent increase from extreme to moderate, contested", f"{100 * (moc / exc - 1):.0f}")
    out("[2148] mean difference with predictions recoded as outcomes", f3a(plac))
    out("[2148] observed minus recoded difference", f3a(pa["mean"] - plac))
    out("[2148] observed mean difference", f3a(pa["mean"]))
    P_ = X["pos"]
    out("[2150] farthest group gains from asking 0.05 more", n0(P_["farthest"]["gains"]))
    out("[2150] farthest group losses from asking 0.05 more", number_words(P_["farthest"]["losses"]))
    out("[2150] closest group gains from asking 0.05 more", number_words(P_["closest"]["gains"]))
    out("[2150] closest group losses from asking 0.05 more", n0(P_["closest"]["losses"]))
    for sc, scl in (("all", "All eligible"), ("con", "Contested")):
        for g, gl in GR:
            r = M[(sc, g)]
            out(f"[2151] support: Figure 8.1 {scl} / {gl}", f"{r['mean']:.4f} [{r['mean_ci95_lo']:.4f}, {r['mean_ci95_hi']:.4f}]")

    # USED IN CHAPTER 8 SECTION Few Actors and Unequal Opposing Sides
    ST, S7, samp = X["ST"], X["S7"], X["samp"]
    SP = ST["s_P"]
    c = samp["con"]
    Dd, Cc = c.dominant_side_share, c.competition
    out("[2165] Sections with positive effective capability", n0(len(samp["all"])))
    out("[2165] percent with three actors or fewer", f"{100 * float((SP[SP.total_weight > 0].n_orgs <= 3).mean()):.1f}")
    out("[2165] median actors", number_words(samp["all"].n_orgs.median()))
    out("[2165] median effective actors", f"{samp['all'].n_effective.median():.1f}")
    out("[2165] percent of contested Sections with three actors or fewer", f"{100 * float((c.n_orgs <= 3).mean()):.1f}")
    out("[2165] contested Sections", n0(len(c)))
    out("[2165] median actors, contested", number_words(c.n_orgs.median()))
    out("[2165] median effective actors, contested", f2(c.n_effective.median()))
    i = 2171
    for k, lab in (("all", "all Sections with positive effective capability"), ("con", "contested Sections"),
                   ("one", "one-sided Sections with positive effective capability"), ("dir", "contested, supporter/opponent outcomes")):
        x = samp[k]
        out(f"[{i + 1}] Table 8.2 {lab} / Sections", n0(len(x)))
        out(f"[{i + 2}] Table 8.2 {lab} / bills", n0(x.bill_id.nunique()))
        out(f"[{i + 3}] Table 8.2 {lab} / median actors", n0(x.n_orgs.median()))
        out(f"[{i + 4}] Table 8.2 {lab} / median effective actors", f2(x.n_effective.median()))
        i += 5
    out("[2195] contested Sections", n0(len(c)))
    b90 = float((Dd >= .9).mean())
    out("[2196] support: percent of contested Sections where one side holds at least ninety percent", f"{100 * b90:.1f}")
    out("[2196] percent of contested Sections below ninety percent", number_words(round(100 * (1 - b90))))
    out("[2196] support: percent of contested Sections with the larger side from fifty to seventy-five percent", f"{100 * float((Dd < .75).mean()):.1f}")
    out("[2196] support: percent of contested Sections with the larger side from seventy-five to ninety percent", f"{100 * float(((Dd >= .75) & (Dd < .9)).mean()):.1f}")
    out("[2196] support: median side-balance score", f"{Cc.median():.3f}")
    for lo, hi in ((.5, .75), (.75, .9), (.9, 1.0 + 1e-12)):
        n_ = int(((Dd >= lo) & (Dd < hi)).sum())
        out(f"[2195] support: Figure 8.2 larger side from {lo:.2f} to {min(hi, 1):.2f}", f"{n_} ({100 * n_ / len(c):.1f}%)")

    # USED IN CHAPTER 8 SECTION Does More Effective Capability Correspond with Outcomes?
    dP, x, cf = S7["s_P"]
    ct = x["ct"]
    out("[2199] contested Sections with a supporter or opponent outcome", n0(x["n"]))
    out("[2199] percent won by the side with more effective capability", number_words(round(x["pct"])))
    out("[2199] support: percent won by the side with more effective capability", f"{x['pct']:.1f}")
    out("[2199] Sections where opponents held more effective capability", n0(ct["opponent/supporter"] + ct["opponent/opponent"]))
    out("[2199] opponents favorable outcomes", n0(ct["opponent/opponent"]))
    out("[2199] supporters favorable outcomes where opponents were heavier", n0(ct["opponent/supporter"]))
    rows3 = [("supporter", 2205, "Supporters"), ("opponent", 2209, "Opponents")]
    for side, i0, lab in rows3:
        a, b_ = ct[f"{side}/supporter"], ct[f"{side}/opponent"]
        out(f"[{i0}] Table 8.3 {lab} heavier / supporter outcome", f"{n0(a)} ({100 * a / (a + b_):.1f}%)")
        out(f"[{i0 + 1}] Table 8.3 {lab} heavier / opponent outcome", f"{n0(b_)} ({100 * b_ / (a + b_):.1f}%)")
        out(f"[{i0 + 2}] Table 8.3 {lab} heavier / total", n0(a + b_))
    ts, to = ct["supporter/supporter"] + ct["opponent/supporter"], ct["supporter/opponent"] + ct["opponent/opponent"]
    out("[2213] Table 8.3 Total / supporter outcome", f"{n0(ts)} ({100 * ts / x['n']:.1f}%)")
    out("[2214] Table 8.3 Total / opponent outcome", f"{n0(to)} ({100 * to / x['n']:.1f}%)")
    out("[2215] Table 8.3 Total / total", n0(x["n"]))
    rd_, rx, rcf = X["RFr"]
    rct = rx["ct"]
    out("[2199 fn344] opponents heavier and favored, both versions", n0(rct["opponent/opponent"]))
    out("[2199 fn344] opponents heavier, both versions", n0(rct["opponent/opponent"] + rct["opponent/supporter"]))
    out("[2217] contested Sections with a supporter or opponent outcome", n0(x["n"]))
    for i0, term, lab in ((2224, "z_competition", "side balance"), (2229, "z_hhi", "concentration")):
        v = cf[term]
        out(f"[{i0 + 1}] Table 8.4 {lab} / log-odds coefficient", nl(v["coef"], 3))
        out(f"[{i0 + 2}] Table 8.4 {lab} / p-value", nl(v["p_value"], 3))
        out(f"[{i0 + 3}] Table 8.4 {lab} / probability, pp", nl(v["ame_pp"], 2))
        out(f"[{i0 + 4}] Table 8.4 {lab} / 95% interval", f"{nl(v['ame_ci95_lo_pp'], 2)} to {nl(v['ame_ci95_hi_pp'], 2, True)}")
    out("[2234] Table 8.4 note contested Sections", n0(x["n"]))
    out("[2234] Table 8.4 note bills", x["nb"])
    for nm, co in X["alt"].items():
        for term in ("z_competition", "z_hhi"):
            v = co[term]
            out(f"[2218 fn345] support: {nm} in place of concentration / {term} coefficient, p, pp, interval",
                f"{v['coef']:.4f}, {v['p_value']:.4f}, {v['ame_pp']:.3f} [{v['ame_ci95_lo_pp']:.3f}, {v['ame_ci95_hi_pp']:.3f}]")
    out("[2235] side balance, percentage points", um(f"{cf['z_competition']['ame_pp']:.2f}"))
    out("[2235] concentration, percentage points", um(f"{cf['z_hhi']['ame_pp']:.2f}"))
    v = rcf["z_competition"]
    out("[2235 fn346] contested Sections with a supporter or opponent outcome, both versions", n0(rx["n"]))
    out("[2235 fn346] side balance, percentage points", um(f"{v['ame_pp']:.2f}"))
    out("[2235 fn346] interval lower", um(f"{v['ame_ci95_lo_pp']:.2f}"))
    out("[2235 fn346] interval upper", um(f"{v['ame_ci95_hi_pp']:.2f}"))
    for m, lab in (("s_E", "spending share"), ("s_M", "mention share"), ("s_P", "combined salience")):
        cm = ST[m][ST[m].contested]
        out(f"[2235 fn347] support: median larger-side share under {lab}, percent", f"{100 * cm.dominant_side_share.median():.1f}")

    # USED IN CHAPTER 8 SECTION Differences Across Areas of Federal Law
    T5, DOMP = X["T5"], X["DOMP"]
    out("[2238] areas", number_words(len(T5)))
    resid = [d_ for d_ in T5 if "other Code titles" in d_][0]
    nfold = SP[SP.domain == resid].prim_title.nunique()
    out("[2259] Table 8.5 Code titles in the residual area", nfold)
    out("[2354] Table 8.6 Code titles in the residual area", nfold)
    for r_, dom in enumerate(sorted(T5, key=lambda k: -T5[k]["n"])):
        t, dp = T5[dom], DOMP[dom]
        i95 = 2244 + 5 * r_
        out(f"[{i95 + 1}] Table 8.5 {dom} / all / contested Sections", f"{n0(t['n'])} / {n0(t['ncon'])}")
        out(f"[{i95 + 2}] Table 8.5 {dom} / contested bills", n0(t["nbcon"]))
        out(f"[{i95 + 3}] Table 8.5 {dom} / median attributed $M per contest", f2(t["usd"] / 1e6))
        out(f"[{i95 + 4}] Table 8.5 {dom} / median effective actors", f2(dp["neff"]))
    for r_, dom in enumerate(sorted(T5, key=lambda k: -T5[k]["n"])):
        t, dp = T5[dom], DOMP[dom]
        i96 = 2342 + 4 * r_
        out(f"[{i96 + 1}] Table 8.6 {dom} / median contested balance", f"{dp['C']:.3f}")
        out(f"[{i96 + 2}] Table 8.6 {dom} / outcome favoring side with less effective capability", p1(dp["light"]))
        out(f"[{i96 + 3}] Table 8.6 {dom} / Sections with supporter or opponent outcomes / bills", f"{n0(t['ndir'])} / {n0(t['nbdir'])}")
    bk, im = T5["Banks & Banking"], T5["Immigration"]
    out("[2335] banking contested Sections", bk["ncon"])
    out("[2335] banking Sections", bk["n"])
    out("[2335] banking contested percent", f"{100 * bk['ncon'] / bk['n']:.1f}")
    out("[2335] banking median $M per contest", f"{bk['usd'] / 1e6:.2f}")
    out("[2335] immigration contested Sections", im["ncon"])
    out("[2335] immigration Sections", im["n"])
    out("[2335] immigration contested percent", f"{100 * im['ncon'] / im['n']:.1f}")
    out("[2335] immigration median $M per contest", f"{im['usd'] / 1e6:.2f}")
    for dom in ("Banks & Banking", "Immigration", "Public Health & Welfare", "New authority"):
        out(f"[2335] {dom} percent favoring lighter side", f"{100 * DOMP[dom]['light']:.1f}")
    mxd = max(DOMP, key=lambda k: DOMP[k]["C"])
    cmax = DOMP[mxd]["C"]
    out("[2415] support: area with the highest median balance", mxd)
    out("[2415] highest median side-balance score", f"{cmax:.3f}")
    out("[2415] larger side percent", f"{100 * (1 - cmax / 2):.0f}")
    out("[2415] smaller side percent", f"{100 * cmax / 2:.0f}")
    out("[2415] times the effective capability of the smaller side", number_words(int((1 - cmax / 2) / (cmax / 2))))
    out("[2415] support: ratio larger / smaller", f"{(1 - cmax / 2) / (cmax / 2):.2f}")
    ds, nw = DOMP["Domestic Security"], DOMP["Navigable Waters"]
    out("[2416] Domestic Security median balance", f"{ds['C']:.3f}")
    out("[2416] Navigable Waters median balance", f"{nw['C']:.3f}")
    out("[2416] Domestic Security larger side percent", f"{100 * (1 - ds['C'] / 2):.0f}")
    out("[2416] Navigable Waters larger side percent", f"{100 * (1 - nw['C'] / 2):.0f}")
    out("[2416] Domestic Security percent favoring lighter side", f"{100 * ds['light']:.1f}")
    out("[2416] Navigable Waters percent favoring lighter side", f"{100 * nw['light']:.1f}")
    out("[2417] Domestic Security eligible Sections", number_words(T5["Domestic Security"]["ndir"]))
    out("[2417] Navigable Waters eligible Sections", number_words(T5["Navigable Waters"]["ndir"]))
    out("[2417] Immigration percent favoring lighter side", f"{100 * DOMP['Immigration']['light']:.1f}")
    out("[2417] Immigration eligible Sections", number_words(T5["Immigration"]["ndir"]))
    out("[2417] Banks percent favoring lighter side", f"{100 * DOMP['Banks & Banking']['light']:.1f}")
    out("[2417] Banks eligible Sections", number_words(T5["Banks & Banking"]["ndir"]))
    lv = X["lev"]
    out("[2418] support: removals leaving the prediction unchanged", f"{lv['zero']:,} of {lv['n']:,} ({100 * lv['share_zero']:.1f}%)")
    out("[2418] support: removals moving the prediction by 0.3 or more, percent", f"{100 * lv['share_ge_030']:.1f}")
    out("[2418] support: 90th percentile of removal changes", f"{lv['p90']:.3f}")

    # USED IN CHAPTER 8 SECTION Concentration and Actor-Removal Changes
    P8 = X["S8"]["s_P"]
    out("[2422] contested Sections", n0(P8["n"]))
    out("[2422] bills", P8["nb"])
    for i0, dep, term in [(2428, "lev_max", "z_hhi"), (2433, "lev_max", "z_competition"), (2438, "lev_mean", "z_hhi"), (2443, "lev_mean", "z_competition")]:
        v = P8["models"][dep]["coef"][term]
        lab = {"lev_max": "maximum", "lev_mean": "mean"}[dep] + " / " + {"z_hhi": "concentration", "z_competition": "side balance"}[term]
        out(f"[{i0 + 2}] Table 8.7 {lab} / coefficient", s4(v["coef"]))
        out(f"[{i0 + 3}] Table 8.7 {lab} / 95% interval", f"{v['coef_ci95_lo']:+.4f} to {v['coef_ci95_hi']:+.4f}")
        out(f"[{i0 + 4}] Table 8.7 {lab} / p-value", pv3(v["p_value"]))
    out("[2448 fn348] maximum change per SD side balance", f"{P8['models']['lev_max']['coef']['z_competition']['coef']:.4f}")
    out("[2450] support: percent of contested Sections where one side holds at least ninety percent", f"{100 * b90:.1f}")
    out("[2450] support: removals leaving the prediction unchanged, percent", f"{100 * lv['share_zero']:.1f}")


def appendix_i(X):
    M, uinfo, D, S8, ST, S7, samp, T86 = (X[k] for k in ("M", "uinfo", "D", "S8", "ST", "S7", "samp", "T86"))
    pa, ca = M[("all", "all")], M[("con", "all")]
    dP, x, cf = S7["s_P"]
    P8 = S8["s_P"]
    c = samp["con"]

    # USED IN APPENDIX I SECTION Data and Exclusions
    for i0, n_, nb_, lab in [(4385, uinfo["n_sections_all"], uinfo["n_bills_all"], "Sections used in the model comparison"),
                             (4389, len(samp["all"]), samp["all"].bill_id.nunique(), "defined weight shares"),
                             (4393, len(c), c.bill_id.nunique(), "contested"), (4397, x["n"], x["nb"], "directional contested outcomes"),
                             (4401, P8["n"], P8["nb"], "primary directional removal summaries"),
                             (4405, P8["allc_n"], P8["allc_nb"], "primary all-contested removal summaries")]:
        out(f"[{i0 + 1}] Table I.1 {lab} / Sections", n0(n_))
        out(f"[{i0 + 2}] Table I.1 {lab} / bills", n0(nb_))
    out("[4392] Table I.1 one-sided Sections without positive total weight", n0(uinfo["n_sections_all"] - len(samp["all"])))
    out("[4400] Table I.1 neutral outcomes excluded", n0(x["neutral"]))

    # USED IN APPENDIX I SECTION Concentration and Side balance in Leverage Regressions
    for i0, term in ((4422, "cat_party-line-passed"), (4426, "cat_failed")):
        for j, dep in enumerate(("lev_max", "lev_mean")):
            v = P8["models"][dep]["coef"][term]
            out(f"[{i0 + j}] Table I.2 {dep} / {term} / estimate", s4(v["coef"]))
            out(f"[{i0 + j}] Table I.2 {dep} / {term} / 95% interval", f"{v['coef_ci95_lo']:+.4f} to {v['coef_ci95_hi']:+.4f}")
        out(f"[{i0 + 2}] Table I.2 {term} / significant difference in both columns", "Yes" if all(P8["models"][dep]["coef"][term]["p_value"] < .05 for dep in ("lev_max", "lev_mean")) else "No")
    dm = {m: float(D[m].leverage.mean()) for m in MEAS}

    # USED IN APPENDIX I SECTION Utility Groups, Signs, and Alternative Weighting
    out("[4432] actor-Section observations", n0(pa["n_rows"]))
    out("[4432] Sections", n0(pa["n_sections"]))
    out("[4432] bills", pa["n_bills"])
    out("[4432] contested observations", n0(ca["n_rows"]))
    out("[4432] contested Sections", n0(ca["n_sections"]))
    out("[4432] contested bills", ca["n_bills"])
    i3 = 4444
    for sc, scl in (("all", "All"), ("con", "Contested")):
        for g, gl in GR:
            r = M[(sc, g)]
            for k, (lab, fm, col) in enumerate([("rows", n0, "n_rows"), ("Sections", n0, "n_sections"), ("bills", n0, "n_bills"), ("mean", f3, "mean"), ("median", f3, "median"),
                                                ("positive", p1, "share_positive"), ("negative", p1, "share_negative"), ("zero", p1, "share_zero_exact")]):
                out(f"[{i3 + 2 + k}] Table I.3 {scl} / {gl} / {lab}", fm(r[col]))
            i3 += 10

    # USED IN APPENDIX I SECTION Leverage and Favorable Outcomes
    for conv, i0 in (("mention", 4554), ("spending", 4560), ("product", 4566)):
        r = T86[(conv, "M1")]
        out(f"[{i0 + 1}] Table I.4 {conv} / actor-Section observations", n0(r["n_rows"]))
        out(f"[{i0 + 2}] Table I.4 {conv} / Sections", n0(r["n_sections"]))
        out(f"[{i0 + 3}] Table I.4 {conv} / coefficient", f"{r['beta_leverage']:+.3f}")
        out(f"[{i0 + 4}] Table I.4 {conv} / 95% interval", f"{r['ci95_lo']:+.3f} to {r['ci95_hi']:+.3f}")
        out(f"[{i0 + 5}] Table I.4 {conv} / p-value", f"{r['p_bill_clustered_t']:.3f}")

    # USED IN APPENDIX I SECTION Probability-Scale Interpretation of Actor-Removal Leverage
    r1, r2 = T86[("product", "M1")], T86[("product", "M2")]
    out("[4575] M1 AME per SD", nl(r1["ame_pp_per_SD"], 3, True))
    out("[4575] M1 AME interval lower", nl(r1["ame_ci95_lo_pp"], 3))
    out("[4575] M1 AME interval upper", nl(r1["ame_ci95_hi_pp"], 3, True))
    out("[4575] M2 AME per SD", nl(r2["ame_pp_per_SD"], 3, True))
    out("[4575] M2 AME interval lower", nl(r2["ame_ci95_lo_pp"], 3))
    out("[4575] M2 AME interval upper", nl(r2["ame_ci95_hi_pp"], 3, True))

    # USED IN APPENDIX I SECTION Concentration and Side Balance Under Different Salience Measures
    for m, j in (("s_M", 0), ("s_E", 1), ("s_P", 2)):
        S_ = ST[m]
        cm = S_[S_.contested]
        out(f"[{4582 + j}] Table I.5 {MEAS[m]} / median effective actors, all", f2(S_[S_.hhi.notna()].n_effective.median()))
        out(f"[{4586 + j}] Table I.5 {MEAS[m]} / median effective actors, contested", f2(cm.n_effective.median()))
        out(f"[{4590 + j}] Table I.5 {MEAS[m]} / median larger-side share", p1(cm.dominant_side_share.median()))
        out(f"[{4594 + j}] Table I.5 {MEAS[m]} / larger side at least 90%", f"{100 * (cm.dominant_side_share >= .9).mean():.1f}%")
        out(f"[{4598 + j}] Table I.5 {MEAS[m]} / outcome match", f"{S7[m][1]['pct']:.1f}%")
    out("[4601] Table I.5 note Sections", n0(len(samp["all"])))
    out("[4601] Table I.5 note contested Sections", n0(len(c)))
    out("[4601] Table I.5 note outcome-match Sections", n0(x["n"]))
    out("[4602] outcome match percent, nearest whole percent", f"{round(np.mean([S7[m][1]['pct'] for m in MEAS])):.0f}")
    out("[4602] support: outcome match percent by measure", ", ".join(f"{S7[m][1]['pct']:.2f}" for m in MEAS))
    for m, i0 in (("s_M", 4607), ("s_E", 4611), ("s_P", 4615)):
        v = S7[m][2]["z_competition"]
        out(f"[{i0 + 1}] Table I.6 {MEAS[m]} / balance slope", nl(v["ame_pp"], 2))
        out(f"[{i0 + 2}] Table I.6 {MEAS[m]} / 95% slope interval", f"{nl(v['ame_ci95_lo_pp'], 2)} to {nl(v['ame_ci95_hi_pp'], 2, True)}")
        out(f"[{i0 + 3}] Table I.6 {MEAS[m]} / coefficient p-value", nl(v["p_value"], 3))
    out("[4621] mean removal change, mention share", nl(dm["s_M"], 3))
    out("[4621] mean removal change, spending share", nl(dm["s_E"], 3))
    out("[4621] mean removal change, combined salience", nl(dm["s_P"], 2))
    for m in MEAS:
        for dep in ("lev_max", "lev_mean"):
            v = S8[m]["models"][dep]["coef"]
            out(f"[4621] support: {MEAS[m]} {dep} side balance coefficient, p", f"{v['z_competition']['coef']:+.4f}, {v['z_competition']['p_value']:.4f}")
        out(f"[4621] support: {MEAS[m]} lev_max concentration p", f"{S8[m]['models']['lev_max']['coef']['z_hhi']['p_value']:.4f}")


F_STRAT = WORK / "strategy"
F_TAU = 0.01
F_DAG = chr(8224)
F_SEVEN = ["compromise", "mean_voter", "weighted_median", "prince", "butler", "nbs", "scs"]
F_NAME = {"compromise": "Achen" + chr(8217) + "s weighted mean", "mean_voter": "Unweighted mean", "weighted_median": "Condorcet winner", "prince": "PRINCE",
          "butler": "Butler", "nbs": "Nash bargaining", "scs": "BDM model"}
F_CELLS = ["time1q", "amt25", "pos02", "pos05", "pos10"]
F_BANDS = {1: "outcome_rows_band1.csv", 3: "outcome_rows_band3.csv", 5: "outcome_rows.csv", 10: "outcome_rows_band10.csv"}
F_EDGE = 1e-9
F_FORMAT_BILL, F_FORMAT_TWINS = "hr3304-113", ("cmp", "cmp2")
F_FORMAT_BATCH = 15
F_NAMED_AREAS = ["Immigration", "Banks & Banking", "Public Health & Welfare", "New authority"]


def f_cap(s):
    return s[:1].upper() + s[1:]


def f_num(v, d, sign=False, lead=True):
    s = f"{abs(v):.{d}f}"
    if not lead and s.startswith("0."):
        s = s[1:]
    zero = float(s) == 0
    return (MINUS if v < 0 and not zero else ("+" if sign and not zero else "")) + s


def f_true(s):
    return s.astype(str).str.lower().eq("true")


def f_gl(g):
    g = pd.to_numeric(pd.Series(g), errors="coerce").dropna().to_numpy(float)
    ga, lo = g >= F_TAU, g <= -F_TAU
    return dict(n=len(g), gains=int(ga.sum()), losses=int(lo.sum()), unch=int(len(g) - ga.sum() - lo.sum()), net=int(ga.sum() - lo.sum()),
                mean=float(g.mean()) if len(g) else np.nan, mg=float(g[ga].mean()) if ga.any() else np.nan,
                ml=float(g[lo].mean()) if lo.any() else np.nan)


def f_call(v):
    v = np.asarray(v, float)
    return np.where(np.isnan(v), "none", np.where(v > .55, "supporter", np.where(v < .45, "opponent", "neutral")))


def f_rule_step(action):
    m = re.search(r"step (\d+\.\d+)", action)
    return float(m.group(1)) if m else 0.0


def f_strategy():
    rd = lambda n: pd.read_csv(F_STRAT / f"{n}.csv", float_precision="round_trip")
    st = {"cut": rd("strategy_cutoffs").value.to_numpy(float)}
    rp = rd("position_rule_pairs")
    st["n_pairs"] = len(rp)
    st["t75"] = {g: f_gl(x.G) for g, x in rp.groupby("group")}
    pr = rd("position_rule")
    st["rule"] = dict(zip(pr.group, pr.chosen_action))
    fam = rd("position_families_rule_validating")
    st["away05"] = {g: f_gl(x.G) for g, x in fam[fam.family_id == "step 0.05 | away from m0"].groupby("group")}
    ex = rd("position_example")
    up = ex[ex.grid_delta.round(2).isin([0.1, 0.2, 0.3])].sort_values("grid_delta")
    st["example"] = dict(name=ex.focal_name.iloc[0], bill=ex.bill_id.iloc[0], section=ex.section_key.iloc[0],
                         rows=[(float(a), float(g)) for a, g in zip(up.actual_step, up.G)])
    al = rd("ally_pairs")
    st["ally"] = {c: {"all": f_gl(al[c]), **{g: f_gl(x[c]) for g, x in al.groupby("group")}}
                  for c in ("G_typical_offset", "G_typical_same", "G_salience_050", "G_salience_075", "G_salience_100")}
    sp = rd("spending_pairs")
    st["spend"] = {c: {"all": f_gl(sp[c]), **{g: f_gl(x[c]) for g, x in sp.groupby("spend_group")}} for c in ("G_m10", "G_typical_bill", "G_matched")}
    st["spend_n"] = {g: len(x) for g, x in sp.groupby("spend_group")}
    st["flags"] = {c: int(f_true(sp[c]).sum()) for c in ("any_added_gain", "step_small_gives_full_m10_gain", "threshold_only_m10_helps")}
    sr = rd("spread_pairs")
    st["multi"] = int((sr.n_members > 1).sum())
    st["spread"] = {}
    for al_ in ("spread", "conc"):
        q = sr[~f_true(sr[f"identical_{al_}"])]
        st["spread"][al_] = {g: f_gl(x[f"G_{al_}"]) for g, x in q.groupby("group")}
    return st


def f_t98_marks(S):
    marks = {}
    for grp in ("farthest", "middle", "closest"):
        net = {o: S[o][grp]["gains"] - S[o][grp]["losses"] for o in ("spread", "conc")}
        star = max(net, key=net.get)
        elig = [o for o in ("spread", "conc") if S[o][grp]["gains"] > S[o][grp]["losses"]]
        dag = max(elig, key=lambda o: S[o][grp]["gains"]) if elig else None
        marks[grp] = (star, dag)
    return marks


# USED IN CHAPTER 6 SECTION When Changing an Actor’s Position May Affect the Outcome
def f_ch7_position(st):
    c, t, a = st["cut"], st["t75"], st["away05"]
    mid, far = f_rule_step(st["rule"]["middle"]), f_rule_step(st["rule"]["farthest"])
    out("[1726] actor-Section pairs", n0(st["n_pairs"]))
    out("[1727] closest group upper cutoff", f"{c[0]:.2f}")
    out("[1727] middle group upper cutoff", f"{c[1]:.2f}")
    out("[1727] closest group: chosen move", st["rule"]["closest"])
    out("[1727] middle group: demand more by", f"{mid:.2f}")
    out("[1727] farthest group: lower cutoff", f"{c[1]:.2f}")
    out("[1727] farthest group: demand more by", f"{far:.2f}")
    out("[1728] closest group, demand 0.05 more: gains", a["closest"]["gains"])
    out("[1728] closest group, demand 0.05 more: losses", a["closest"]["losses"])
    out("[1728] middle group rule: gains", t["middle"]["gains"])
    out("[1728] middle group rule: losses", t["middle"]["losses"])
    out("[1728] farthest group rule: gains", t["farthest"]["gains"])
    out("[1728] farthest group rule: losses", t["farthest"]["losses"])
    out("[1728] middle group demand", f"{mid:.2f}")
    out("[1728] farthest group demand", f"{far:.2f}")
    for i0, g, rule in ((1737, "closest", None), (1744, "middle", mid), (1751, "farthest", far)):
        r = t[g]
        if rule is not None:
            out(f"[{i0}] Table 6.5 {g} rule: ask for more by", f"{rule:.2f}")
        out(f"[{i0 + 1}] Table 6.5 {g} actor-Section pairs", n0(r["n"]))
        out(f"[{i0 + 2}] Table 6.5 {g} gains", n0(r["gains"]))
        out(f"[{i0 + 3}] Table 6.5 {g} losses", n0(r["losses"]))
        out(f"[{i0 + 4}] Table 6.5 {g} unchanged", n0(r["unch"]))
        out(f"[{i0 + 5}] Table 6.5 {g} gains minus losses", ("+" if r["net"] > 0 else "") + n0(r["net"]))
    ex = st["example"]
    out("[1725] example actor", ex["name"])
    out("[1725] example bill and Section", f"{ex['bill']} {ex['section']}")
    for step, g in ex["rows"]:
        out(f"[1725] example: raise by {step:.2f}, prediction moved closer by", f"{g:.2f}")


N_KEY = ["bill_id", "section_key", "focal_side"]
N_GROUPS = ("farthest", "middle", "closest")
N_BALANCE = ("other side has 90% or more", "neither side has 90%", "own side has 90% or more")
N_SHARE = 0.90
N_MOVES = [("rule", "position rule"), ("ask20", "ask for 0.20 more toward own side, every pair"), ("double", "own salience doubled"), ("s050", "own salience 0.50"),
           ("s075", "own salience 0.75"), ("s100", "own salience 1.00"), ("m2", "own spending doubled"), ("m10", "tenfold spending"),
           ("typical_bill", "own spending plus a typical ally's amount"), ("matched", "own spending plus the ally's dollars"), ("ally_offset", "typical ally next to the actor"),
           ("ally_same", "typical ally at the same position"), ("ally050", "ally with salience 0.50"), ("ally075", "ally with salience 0.75"), ("ally100", "issue-focused ally"),
           ("spread", "spread equally"), ("conc", "concentrating expenditure")]
N_T93 = [(["ally100", "s075"], ["ally_offset", "rule"], ["m10"]), (["ally100", "s050"], ["ally_offset", "spread"], ["m10"]), (["ally100", "s050"], ["ally_offset", "rule"], ["conc"]),
         (["ally100", "s050"], ["ally_offset"], ["rule", "conc"]), (["ally100", "s050"], ["ally_offset", "rule"], ["conc"]), (["ally100", "s050"], ["ally_offset", "rule"], ["conc"]),
         ([], [], ["ally_offset", "s050"]), (["ally100", "s075"], [], ["ally_offset", "m10", "conc"]), (["ally100", "s075"], [], ["ally_offset", "conc"])]


def n_model_runs():
    P = pd.read_csv(WORK / "predictions_actor_product_newstop_final.csv", float_precision="round_trip")
    C = P[f_true(P.contested)]
    for name in ("risk_fixed", "proposal_perceived"):
        C = C.merge(pd.read_csv(WORK / f"{name}.csv", float_precision="round_trip"), on=K, how="left", validate="one_to_one")
    C["label"] = f_call(C.scs)
    V = pd.read_csv(WORK / "proposal_views_counts.csv")
    r = {}
    for tag, d in (("all", C), ("hr3684", C[C.bill_id == HR3684])):
        q = dict(n=len(d), correct=int((d.label == d.target).sum()), agree=int(((d.perceived - d.risk_100).abs() <= F_TAU).sum()),
                 offers_all=int(d.offers_all.sum()), offers_kept=int(d.offers_kept.sum()))
        for col in ("risk_100", "risk_050", "risk_200", "perceived"):
            q[col] = dict(moved=int(((d[col] - d.scs).abs() > F_TAU).sum()), label=int((d[f"{col}_label"] != d.label).sum()), correct=int((d[f"{col}_label"] == d.target).sum()))
        r[tag] = q
    h = C[(C.bill_id == HR3684) & C.section_key.isin(["SEC_80603", "SEC_40105"])]
    r["same_two"] = {s: all(abs(float(getattr(z, c)) - float(z.scs)) <= F_TAU for c in ("risk_100", "risk_050", "risk_200")) for s, z in zip(h.section_key, h.itertuples())}
    r["views"] = V[(V.bill_id == HR3684) & (V.section_key == "SEC_80603") & (V.measure == "product")].iloc[0]
    return r


def n_ch6_runs(r):
    h, a = r["hr3684"], r["all"]
    # USED IN CHAPTER 6 SECTION Risk Orientation and Perception in H.R. 3684
    for s, v in r["same_two"].items():
        out(f"[1689] support: {s} prediction within 0.01 at every fixed risk exponent", "yes" if v else "no")
    out("[1689] H.R. 3684 contested Sections", n0(h["n"]))
    out("[1689] every actor risk neutral: predictions changed by more than", f"{F_TAU:.2f}")
    out("[1689] every actor risk neutral: predictions changed", number_words(h["risk_100"]["moved"]))
    out("[1689] every actor risk neutral: outcome categories changed", number_words(h["risk_100"]["label"]))
    out("[1690] Section 80603: ordered pairs in which an actor expects to gain from a challenge, round one", n0(r["views"].wants))
    out("[1690] Section 80603: pairs held back by the actor's own view although the objective view favors the actor", number_words(r["views"].held_back))
    out("[1690] H.R. 3684, challenges decided from the perceptual view: predictions changed", number_words(h["perceived"]["moved"]))
    out("[1690] predictions changed by more than", f"{F_TAU:.2f}")
    out("[1690] H.R. 3684, challenges decided from the perceptual view: outcome categories changed", number_words(h["perceived"]["label"]))
    # USED IN CHAPTER 6 SECTION Risk Orientation and Perception Across the Sample
    k = a["risk_100"]
    out("[1721] contested Sections", n0(a["n"]))
    out("[1721] every actor risk neutral: predictions changed", n0(k["moved"]))
    out("[1721] every actor risk neutral: predictions changed, percent", f"{100 * k['moved'] / a['n']:.1f}")
    out("[1721] predictions changed by more than", f"{F_TAU:.2f}")
    out("[1721] every actor risk neutral: outcome categories changed", n0(k["label"]))
    out("[1721] every actor risk neutral: outcome categories changed, percent", f"{100 * k['label'] / a['n']:.1f}")
    out("[1721] correct predictions, calculated risk exponents", n0(a["correct"]))
    out("[1721] correct predictions, every actor risk neutral", n0(k["correct"]))
    out("[1721] support: correct predictions, exponent 0.5 / exponent 2.0", f"{a['risk_050']['correct']} / {a['risk_200']['correct']}")
    p = a["perceived"]
    out("[1722] offers withheld, percent", f"{100 * (1 - a['offers_kept'] / a['offers_all']):.1f}")
    out("[1722] predictions changed by more than", f"{F_TAU:.2f}")
    out("[1722] predictions changed", n0(p["moved"]))
    out("[1722] outcome categories changed", n0(p["label"]))
    out("[1722] outcome categories changed, percent", f"{100 * p['label'] / a['n']:.1f}")
    out("[1722] contested Sections", n0(a["n"]))
    out("[1722] Sections on which the risk-neutral and perceptual runs agree within 0.01", n0(a["agree"]))
    out("[1722] support: correct predictions, perceptual view", n0(p["correct"]))


def n_strategy_moves():
    rd = lambda n, **q: pd.read_csv(F_STRAT / f"{n}.csv", float_precision="round_trip", **q)
    sp, al, sr, own = rd("spending_pairs"), rd("ally_pairs"), rd("spread_pairs"), rd("own_salience_pairs")
    M = sp[N_KEY + ["group", "x", "z0"]].copy()
    R = rd("position_rule_pairs")
    fam = rd("position_families_rule_validating", usecols=N_KEY + ["z", "G", "family_id"]).drop_duplicates(N_KEY + ["family_id"])
    R = R[N_KEY + ["chosen_action", "G"]].rename(columns={"G": "G_rule"}).merge(
        fam.rename(columns={"family_id": "chosen_action"}).drop(columns="G"), on=N_KEY + ["chosen_action"], how="left").merge(M[N_KEY + ["z0"]], on=N_KEY)
    R["z_rule"] = np.where(R.chosen_action.str.startswith("do nothing"), R.z0, R.z)
    M = M.merge(R[N_KEY + ["z_rule", "G_rule"]], on=N_KEY, how="left", validate="one_to_one")
    ask = fam[fam.family_id == "step 0.20 | own pole"].rename(columns={"z": "z_ask20", "G": "G_ask20"})
    M = M.merge(ask[N_KEY + ["z_ask20", "G_ask20"]], on=N_KEY, how="left", validate="one_to_one")
    for d, names in ((own, {"double": "double", "050": "s050", "075": "s075", "100": "s100"}), (sp, {"m2": "m2", "m10": "m10", "typical_bill": "typical_bill", "matched": "matched"}),
                     (al, {"typical_offset": "ally_offset", "typical_same": "ally_same", "salience_050": "ally050", "salience_075": "ally075", "salience_100": "ally100"}),
                     (sr, {"spread": "spread", "conc": "conc"})):
        cols = {f"{q}_{a}": f"{q}_{b}" for a, b in names.items() for q in ("z", "G")}
        M = M.merge(d[N_KEY + list(cols)].rename(columns=cols), on=N_KEY, how="left", validate="one_to_one")
    d = pickle.load(open(WORK / "frames_actor_C2_final.pkl", "rb"))["frames"]
    c_star = max(float(f.c.max()) for f, c in d.values())
    sP = pd.read_csv(WORK / "salience_measures.csv").set_index(["bill_id", "client_name"])["s_P"]
    share = {}
    for b, s in M[K].drop_duplicates().itertuples(index=False):
        f = d[(b, s)][0]
        w = (f.c / c_star).to_numpy(float) * np.array([sP.get((b, n), np.nan) for n in f.client_name], float)
        ok = ~np.isnan(w)
        w, x = w[ok], f.x.to_numpy(float)[ok]
        sup, opp = w[x >= 0.5].sum(), w[x < 0.5].sum()
        share[(b, s)] = sup / (sup + opp) if sup + opp > 0 else np.nan
    M["sup_share"] = [share[k] for k in zip(M.bill_id, M.section_key)]
    M["own_share"] = np.where(M.focal_side == "sup", M.sup_share, 1 - M.sup_share)
    M["balance"] = np.where(M.own_share <= 1 - N_SHARE, N_BALANCE[0], np.where(M.own_share >= N_SHARE, N_BALANCE[2], N_BALANCE[1]))
    M["at_start"] = f_call(M.z0) == f_call(M.x)
    return M.merge(own[N_KEY + ["s0"]], on=N_KEY, how="left", validate="one_to_one")


def n_flip(M, move, mask=None):
    z, G = M[f"z_{move}"].to_numpy(float), M[f"G_{move}"].to_numpy(float)
    ok = np.isfinite(z) & np.isfinite(M.z0.to_numpy(float)) & (np.ones(len(M), bool) if mask is None else np.asarray(mask))
    a, b = M.at_start.to_numpy(bool), f_call(z) == f_call(M.x)
    return dict(pairs=int(ok.sum()), gains=int((G[ok] >= F_TAU).sum()), losses=int((G[ok] <= -F_TAU).sum()), away_at_start=int((ok & ~a).sum()), onto=int((ok & ~a & b).sum()),
                at_start=int((ok & a).sum()), off=int((ok & a & ~b).sum()), mean_gain=float(np.nanmean(G[ok])) if ok.any() else np.nan)


def n_strategy():
    M = n_strategy_moves()
    F = {(m, g): n_flip(M, m, None if g == "all" else M.group == g) for m, _ in N_MOVES for g in N_GROUPS + ("all",)}
    n_values("strategy_flips.csv", pd.DataFrame([dict(move=lab, group=g, **F[(m, g)]) for m, lab in N_MOVES for g in N_GROUPS + ("all",)]))
    rows = []
    for g in N_GROUPS:
        for bal in N_BALANCE:
            mask = ((M.group == g) & (M.balance == bal)).to_numpy()
            rows.append(dict(group=g, balance=bal, pairs=int(mask.sum()), away_at_start=int((mask & ~M.at_start.to_numpy(bool)).sum()), moves={m: n_flip(M, m, mask) for m, _ in N_MOVES}))
    n_values("strategy_conditional.csv", pd.DataFrame([dict(group=r["group"], balance=r["balance"], pairs=r["pairs"], away_at_start=r["away_at_start"], move=lab,
                                                            pairs_with_move=r["moves"][m]["pairs"], onto=r["moves"][m]["onto"], off=r["moves"][m]["off"]) for r in rows for m, lab in N_MOVES]))
    return dict(M=M, F=F, cells=rows)


def n_ch6_strategy(q, st):
    F, M, c = q["F"], q["M"], st["cut"]
    # USED IN CHAPTER 6 SECTION When Changing an Actor’s Position May Affect the Outcome
    out("[1724] gain threshold", f"{F_TAU:.2f}")
    for g in ("farthest", "middle"):
        out(f"[1728] {g} group, position rule: pairs not at the preferred outcome before the move", n0(F[("rule", g)]["away_at_start"]))
        out(f"[1728] {g} group, position rule: flips to the preferred outcome", n0(F[("rule", g)]["onto"]))
    # USED IN CHAPTER 6 SECTION When Changing an Actor’s Salience May Affect the Outcome
    d, h = F[("double", "all")], F[("s050", "all")]
    out("[1760] actor-Section pairs", n0(len(M)))
    out("[1760] gain and loss threshold", f"{F_TAU:.2f}")
    out("[1760] median salience of the focal actor", f"{M.s0.median():.3f}")
    out("[1760] salience doubled: gains", n0(d["gains"]))
    out("[1760] salience doubled: losses", n0(d["losses"]))
    out("[1760] salience 0.50: gains", n0(h["gains"]))
    out("[1760] salience 0.50: losses", n0(h["losses"]))
    out("[1760] farthest group lower cutoff", f"{c[1]:.2f}")
    out("[1760] salience 0.50: flips to the preferred outcome", n0(h["onto"]))
    out("[1760] pairs not at the preferred outcome before the move", n0(h["away_at_start"]))
    out("[1760] salience doubled: flips to the preferred outcome", n0(d["onto"]))
    out("[1760] salience doubled: flips away from the preferred outcome", n0(d["off"]))
    for k in ("s075", "s100"):
        r = F[(k, "all")]
        out(f"[1760] support: {dict(N_MOVES)[k]}, gains / losses / flips to / flips away", f"{r['gains']} / {r['losses']} / {r['onto']} / {r['off']}")


# USED IN CHAPTER 7 SECTION Recruit an ally when existing support leaves an unfavorable prediction
def f_ch8_recruit(st):
    A = st["ally"]["G_typical_offset"]
    out("[1904] farthest group gains", n0(A["farthest"]["gains"]))
    out("[1904] farthest group losses", number_words(A["farthest"]["losses"]))
    out("[1904] farthest group unchanged", n0(A["farthest"]["unch"]))
    out("[1904] farthest group pairs", n0(A["farthest"]["n"]))
    out("[1904] closest group pairs", n0(A["closest"]["n"]))
    out("[1904] closest group gains", number_words(A["closest"]["gains"]))
    out("[1904] closest group losses", n0(A["closest"]["losses"]))
    out("[1904] middle group gains", n0(A["middle"]["gains"]))
    out("[1904] middle group losses", n0(A["middle"]["losses"]))


# USED IN CHAPTER 7 SECTION Favor an issue-focused ally over additional spending
def f_ch8_ally(st):
    al, sp = st["ally"], st["spend"]
    full, typ, own = al["G_salience_100"]["all"], al["G_typical_same"]["all"], sp["G_matched"]["all"]
    out("[1906] actor-Section pairs", n0(full["n"]))
    out("[1906] fully salient ally gains", n0(full["gains"]))
    out("[1906] fully salient ally losses", number_words(full["losses"]))
    out("[1906] typical ally gains", n0(typ["gains"]))
    out("[1906] typical ally losses", n0(typ["losses"]))
    out("[1906] own expenditure gains", n0(own["gains"]))
    out("[1906] own expenditure losses", n0(own["losses"]))
    s50, s75, s100 = al["G_salience_050"]["all"], al["G_salience_075"]["all"], al["G_salience_100"]["all"]
    out("[1907] salience 0.75 gains", n0(s75["gains"]))
    out("[1907] salience 1.00 gains", n0(s100["gains"]))
    out("[1907] salience 0.75 losses", number_words(s75["losses"]))
    out("[1907] salience 1.00 losses", number_words(s100["losses"]))
    out("[1907] salience 0.75 mean improvement", f"{s75['mean']:.3f}")
    out("[1907] salience 1.00 mean improvement", f"{s100['mean']:.3f}")
    out("[1907] salience 0.50 gains", n0(s50["gains"]))
    out("[1907] salience 0.50 losses", n0(s50["losses"]))
    rows = [(1914, al["G_typical_offset"]["closest"]), (1919, al["G_typical_offset"]["middle"]), (1924, al["G_typical_offset"]["farthest"]),
            (1929, full), (1934, typ), (1939, own), (1944, s50), (1949, s75), (1954, s100)]
    for i0, r in rows:
        out(f"[{i0}] Table 7.5 actor-Section pairs", n0(r["n"]))
        out(f"[{i0 + 1}] Table 7.5 gains", n0(r["gains"]))
        out(f"[{i0 + 2}] Table 7.5 losses", n0(r["losses"]))
        out(f"[{i0 + 3}] Table 7.5 unchanged", n0(r["unch"]))
    out("[1958] Table 7.5 caption actor-Section pairs", n0(full["n"]))


# USED IN CHAPTER 7 SECTION Use a targeted increase rather than a blanket spending escalation
def f_ch8_spending(st):
    sp, fl = st["spend"], st["flags"]
    out("[1961] actor-Section pairs", n0(sum(st["spend_n"].values())))
    out("[1962] tenfold increase gains", n0(sp["G_m10"]["all"]["gains"]))
    out("[1962] tenfold increase losses", n0(sp["G_m10"]["all"]["losses"]))
    out("[1962] pairs at least the farthest own-expenditure cutoff away", n0(st["spend_n"]["farthest"]))
    out("[1962] farthest own-expenditure cutoff", f"{st['cut'][3]:.2f}")
    out("[1962] typical ally amount, farthest pairs: gains", n0(sp["G_typical_bill"]["farthest"]["gains"]))
    out("[1962] typical ally amount, farthest pairs: losses", number_words(sp["G_typical_bill"]["farthest"]["losses"]))
    out("[1962] pairs gaining from at least one increase", n0(fl["any_added_gain"]))
    out("[1962] smallest increase as good as tenfold", n0(fl["step_small_gives_full_m10_gain"]))
    out("[1962] gain from the tenfold increase alone", number_words(fl["threshold_only_m10_helps"]))


def n_ch7_strategy(q, st, w, r):
    F, c, t, a, S = q["F"], st["cut"], st["t75"], st["away05"], st["spread"]["spread"]
    al, sp = st["ally"], st["spend"]
    step = {g: f_rule_step(st["rule"][g]) for g in ("middle", "farthest")}
    # USED IN CHAPTER 7 SECTION Strategic Choices
    out("[1826] farthest group lower cutoff", f"{c[1]:.2f}")
    out("[1826] farthest group: demand more by", f"{step['farthest']:.2f}")
    out("[1826] closest group upper cutoff", f"{c[0]:.2f}")
    out("[1827] salience 0.50: gains", n0(F[("s050", "all")]["gains"]))
    out("[1827] actor-Section pairs", n0(F[("s050", "all")]["pairs"]))
    out("[1838] Table 7.3 farthest group lower cutoff", f"{c[1]:.2f}")
    out("[1839] Table 7.3 farthest group: demand more by", f"{step['farthest']:.2f}")
    out("[1840] Table 7.3 farthest group rule: gains", n0(t["farthest"]["gains"]))
    out("[1840] Table 7.3 farthest group rule: losses", n0(t["farthest"]["losses"]))
    out("[1840] Table 7.3 farthest group rule: pairs", n0(t["farthest"]["n"]))
    out("[1843] Table 7.3 closest group upper cutoff", f"{c[0]:.2f}")
    out("[1845] Table 7.3 closest group, tested demand", f"{step['middle']:.2f}")
    out("[1845] Table 7.3 closest group, demand 0.05 more: gains", n0(a["closest"]["gains"]))
    out("[1845] Table 7.3 closest group, demand 0.05 more: losses", n0(a["closest"]["losses"]))
    out("[1845] Table 7.3 closest group: pairs", n0(t["closest"]["n"]))
    out("[1850] Table 7.3 salience 0.50: gains", n0(F[("s050", "all")]["gains"]))
    out("[1850] Table 7.3 salience 0.50: losses", n0(F[("s050", "all")]["losses"]))
    out("[1850] Table 7.3 actor-Section pairs", n0(F[("s050", "all")]["pairs"]))
    out("[1850] Table 7.3 salience doubled: gains", n0(F[("double", "all")]["gains"]))
    out("[1850] Table 7.3 salience doubled: losses", n0(F[("double", "all")]["losses"]))
    out("[1855] Table 7.3 actor count coefficient", f3m(w["coef"]["lnN_sup"]["coef"]))
    out("[1855] Table 7.3 actor count p-value", nl(w["coef"]["lnN_sup"]["p"], 3))
    out("[1855] Table 7.3 spending coefficient", f3m(w["coef"]["lnT_sup"]["coef"]))
    out("[1855] Table 7.3 spending interval includes zero", "yes" if w["coef"]["lnT_sup"]["lo"] < 0 < w["coef"]["lnT_sup"]["hi"] else "no")
    out("[1858] Table 7.3 farthest group lower cutoff", f"{c[1]:.2f}")
    out("[1858] Table 7.3 closest group upper cutoff", f"{c[0]:.2f}")
    for g in ("farthest", "closest"):
        v = al["G_typical_offset"][g]
        out(f"[1860] Table 7.3 typical ally, {g} group: gains", n0(v["gains"]))
        out(f"[1860] Table 7.3 typical ally, {g} group: losses", n0(v["losses"]))
        out(f"[1860] Table 7.3 typical ally, {g} group: pairs", n0(v["n"]))
    full, own = al["G_salience_100"]["all"], sp["G_matched"]["all"]
    out("[1865] Table 7.3 fully salient ally: gains", n0(full["gains"]))
    out("[1865] Table 7.3 fully salient ally: losses", n0(full["losses"]))
    out("[1865] Table 7.3 own expenditure: gains", n0(own["gains"]))
    out("[1865] Table 7.3 own expenditure: losses", n0(own["losses"]))
    out("[1865] Table 7.3 actor-Section pairs", n0(full["n"]))
    typ, ten = sp["G_typical_bill"]["farthest"], sp["G_m10"]["all"]
    out("[1868] Table 7.3 farthest own-expenditure cutoff", f"{c[3]:.2f}")
    out("[1870] Table 7.3 typical ally's amount: gains", n0(typ["gains"]))
    out("[1870] Table 7.3 typical ally's amount: losses", n0(typ["losses"]))
    out("[1870] Table 7.3 pairs at least that far away", n0(st["spend_n"]["farthest"]))
    out("[1870] Table 7.3 tenfold increase: gains", n0(ten["gains"]))
    out("[1870] Table 7.3 tenfold increase: losses", n0(ten["losses"]))
    out("[1870] Table 7.3 actor-Section pairs", n0(sum(st["spend_n"].values())))
    for g in ("farthest", "closest"):
        out(f"[1875] Table 7.3 spread equally, {g} group: gains", n0(S[g]["gains"]))
        out(f"[1875] Table 7.3 spread equally, {g} group: losses", n0(S[g]["losses"]))
        out(f"[1875] Table 7.3 spread equally, {g} group: pairs", n0(S[g]["n"]))
    out("[1880] Table 7.3 every actor risk neutral: predictions changed", n0(r["all"]["risk_100"]["moved"]))
    out("[1880] Table 7.3 perceptual view: predictions changed", n0(r["all"]["perceived"]["moved"]))
    out("[1880] Table 7.3 contested Sections", n0(r["all"]["n"]))
    # USED IN CHAPTER 7 SECTION Recruit an ally when existing support leaves an unfavorable prediction
    v, u = F[("ally_offset", "farthest")], F[("ally_offset", "closest")]
    out("[1904] farthest group lower cutoff", f"{c[1]:.2f}")
    out("[1904] farthest group: pairs not at the preferred outcome before the move", n0(v["away_at_start"]))
    out("[1904] closest group: pairs at the preferred outcome before the move", n0(u["at_start"]))
    out("[1904] typical ally, farthest group: flips to the preferred outcome", n0(v["onto"]))
    out("[1904] typical ally, closest group: flips away from the preferred outcome", n0(u["off"]))
    # USED IN CHAPTER 7 SECTION Favor an issue-focused ally over additional spending
    out("[1906] pairs not at the preferred outcome before the move", n0(F[("ally100", "all")]["away_at_start"]))
    out("[1906] fully salient ally: flips to the preferred outcome", n0(F[("ally100", "all")]["onto"]))
    out("[1906] typical ally at the same position: flips to the preferred outcome", n0(F[("ally_same", "all")]["onto"]))
    out("[1906] own spending raised by the ally's dollars: flips to the preferred outcome", number_words(F[("matched", "all")]["onto"]))
    # USED IN CHAPTER 7 SECTION Use a targeted increase rather than a blanket spending escalation
    out("[1962] tenfold increase: flips to the preferred outcome", n0(F[("m10", "all")]["onto"]))
    out("[1962] tenfold increase: flips away from the preferred outcome", n0(F[("m10", "all")]["off"]))


# USED IN CHAPTER 8 SECTION Spreading One Side’s Expenditure
def f_ch9_spread(st):
    S, c = st["spread"], st["cut"]
    out("[2453] pairs with another actor on the focal side", n0(st["multi"]))
    out("[2453] actor-Section pairs from Chapter 7", n0(st["n_pairs"]))
    out("[2453] gain threshold", f"{F_TAU:.2f}")
    out("[2454] farthest group lower cutoff", f"{c[1]:.2f}")
    out("[2454] middle group range", f"{c[0]:.2f} and {c[1]:.2f}")
    out("[2454] closest group upper cutoff", f"{c[0]:.2f}")
    marks = f_t98_marks(S)
    i0 = 2460
    for grp in ("farthest", "middle", "closest"):
        star, dag = marks[grp]
        for o, lab in (("spread", "Spread equally"), ("conc", "Concentrate in one actor")):
            r = S[o][grp]
            out(f"[{i0}] Table 8.8 row", f"{lab}, prediction among {grp} group" + ("*" if o == star else ""))
            out(f"[{i0 + 1}] Table 8.8 {o} {grp} actor-Section pairs", n0(r["n"]))
            out(f"[{i0 + 2}] Table 8.8 {o} {grp} gains (average gain)", f"{n0(r['gains'])}{F_DAG if o == dag else ''} ({f_num(r['mg'], 3, lead=False)})")
            out(f"[{i0 + 3}] Table 8.8 {o} {grp} losses (average loss)", f"{n0(r['losses'])} ({f_num(r['ml'], 3, lead=False)})")
            out(f"[{i0 + 4}] Table 8.8 {o} {grp} unchanged", n0(r["unch"]))
            i0 += 5
    m = S["spread"]["middle"]
    out("[2491] middle group spread gains", n0(m["gains"]))
    out("[2491] middle group spread losses", n0(m["losses"]))
    out("[2491] middle group spread unchanged", n0(m["unch"]))
    rm = {o: S[o]["farthest"]["mg"] / S[o]["middle"]["mg"] for o in ("spread", "conc")}
    rc = {o: S[o]["farthest"]["mg"] / S[o]["closest"]["mg"] for o in ("spread", "conc")}
    out("[2491] support: farthest over middle average gain, spread / concentrate", f"{rm['spread']:.2f} / {rm['conc']:.2f}")
    out("[2491] support: farthest over closest average gain, spread / concentrate", f"{rc['spread']:.2f} / {rc['conc']:.2f}")
    out("[2491] times as much as the middle group (spread, rounded)", number_words(round(rm["spread"])))
    out("[2491] times as much as the closest group (range, rounded)", f"{number_words(round(min(rc.values())))} to {number_words(round(max(rc.values())))}")


# USED IN CHAPTER 8 SECTION Spreading One Side’s Expenditure
def n_ch8_spread(q):
    F = q["F"]
    out("[2491] spread equally, farthest group: flips to the preferred outcome", n0(F[("spread", "farthest")]["onto"]))
    out("[2491] spread equally, farthest group: pairs not at the preferred outcome before the move", n0(F[("spread", "farthest")]["away_at_start"]))
    out("[2491] concentrate, middle group: flips to the preferred outcome", number_words(F[("conc", "middle")]["onto"]))
    out("[2491] concentrate, middle group: flips away from the preferred outcome", n0(F[("conc", "middle")]["off"]))


def f_rule_free_keys():
    o = pd.read_csv(WORK / "outcome_rows.csv")
    return set(zip(o.bill_id[o.status.isin(RULE_FREE)], o.section_key[o.status.isin(RULE_FREE)]))


def f_restate_c(cx):
    P, d = cx["P"], cx["d"]
    T = actor_rows_t10(d, P)
    S = side_totals(T[T.contested])
    S["count_pick"] = np.select([S.N_sup > S.N_opp, S.N_opp > S.N_sup], ["supporter", "opponent"], "tie")
    S["spend_pick"] = np.select([S.T_sup > S.T_opp, S.T_opp > S.T_sup], ["supporter", "opponent"], "tie")
    S = S.merge(P[K + ["rule_free"]], on=K, how="left", validate="1:1")
    R = dict(full=cx["full"], rf=cx["rf"], t56=cx["t56"], t58=cx["t58"], pw=cx["pw"], pw_rf=pairwise(P[P.rule_free].reset_index(drop=True)),
             t56_rf=table56(S[S.rule_free]), pos=need("c_pos"))
    R["P"] = P[K + ["contested", "target", "category", "rule_free", "status", "scs_rounds"] + F_SEVEN].copy()
    R["S"] = S[K + ["count_pick", "spend_pick", "target", "rule_free"]].copy()
    R["frame_x"] = np.concatenate([f.x.to_numpy(float) for f, _ in d["frames"].values()])
    side = {s: d["frames"][("hr3684-117", s)][0] for s in ("SEC_60102", "SEC_60504")}
    R["both_ways"] = len(set(side["SEC_60102"].client_name[side["SEC_60102"].x >= .5]) & set(side["SEC_60504"].client_name[side["SEC_60504"].x < .5]))
    return R


def f_restate_d(dx):
    F, FR, rf, A = dx["F"], dx["FR"], dx["rf"], dx["A"]
    inrf = lambda df: df[[(b, s) in rf for b, s in zip(df.bill_id, df.section_key)]].reset_index(drop=True)
    L = ch8_removals("salP")
    L = L[L.cls.eq("DEFINED")][KEYO + ["leverage"]].copy()
    dates = pd.read_csv(BILL_DATES).set_index("bill_id").date_terminal_event if BILL_DATES.exists() else None
    R = dict(part=dx.get("part"), cs=dx.get("cs"), cs_rf=dx.get("cs_rf"), lvp=dx["lvp"], lvp_rf=dx["lvp_rf"], lo=dx["lo"], vc=dx["vc"], pers=dx["pers"])
    R["lo_rf"] = ch8_leverage_outcome(inrf(F), L)
    R["vc_rf"] = ch8_vc_point(inrf(F))
    R["pers_rf"] = ch8_persistence(inrf(FR), dates, ch8_splits(FR, dates))
    R["lev_share_03"] = float((L.leverage >= 0.3).mean())
    R["w3_cells"], R["w3_rf_cells"] = dx["w3"]["cells"], ch8_tradeoff(inrf(A))["cells"]
    return R


def f_restate_e(ex):
    rfk = f_rule_free_keys()
    isrf = lambda df: np.array([(b, s) in rfk for b, s in zip(df.bill_id, df.section_key)], bool)
    A, Pp = utility_frame()
    ok = A.scs.notna().to_numpy() & isrf(A)
    SP = ex["ST"]["s_P"]
    srf = SP[isrf(SP)].copy()
    rd_, rx, rcf = ex["RFr"]
    c = ex["samp"]["con"]
    S0 = ex["ST"]["s_M"].copy()
    S0["Y_eligible"] = S0.directional_contested & S0.dominant_side.notna()
    S0["rf"] = isrf(S0)
    dom = {}
    for k, g0 in S0.groupby("domain", sort=False):
        g = g0[g0.Y_eligible]
        gr = g[g.rf]
        dom[k] = dict(n=len(g), nb=g.bill_id.nunique(), n_rf=len(gr), nb_rf=gr.bill_id.nunique(), kept_rf=bool(g0.rf.any()))
    return dict(M=ex["M"], own=ex["own"], x=ex["S7"]["s_P"][1], cf=ex["S7"]["s_P"][2], rx=rx, rcf=rcf, s8=ex["S8"]["s_P"], s8_rf=s8(srf, rd_, ex["D"]["s_P"]),
                util_rf=float(A[ok].D_bdm_full.mean()), n_con=len(c), med_orgs=float(c.n_orgs.median()), med_neff=float(c.n_effective.median()),
                n90=int((c.dominant_side_share >= .9).sum()), dom=dom)


def f_restate_a():
    d, ll, ac, pv = need("a_t72")
    o = dict(t72=dict(n=len(d), bills=int(d.bill_id.nunique()), acc={k: 100 * float(v.mean()) for k, v in ac.items()}, ll={k: float(v.mean()) for k, v in ll.items()}))
    res = stg_stage_results()
    o["stage"] = {s: {g: float(stg_row(res, s, g).stage_level_change) for g in ("committee-reported", "second-chamber amended/passed")} for s in ("full", "RF_strict")}
    o["stage_bills"] = int(res["full"]["TR"].bill_id.nunique())
    o["hr3684"] = {s: stg_hr3684(stg_hr3684_panel(s), s).set_index("print").mean_D_BDM.to_dict() for s in ("full", "RF_strict")}
    h = ch3_accuracy()["product"]
    o["mcnemar"] = {}
    for lab, g in (("all", h[h.contested]), ("rf", h[h.contested & h.rule_free])):
        a, b = g.hit_weighted_median.to_numpy(bool), g.hit_scs.to_numpy(bool)
        n10, n01 = int((a & ~b).sum()), int((~a & b).sum())
        o["mcnemar"][lab] = dict(n=len(g), diff=100 * (a.mean() - b.mean()), p=float(stats.binomtest(min(n10, n01), n10 + n01, .5).pvalue) if n10 + n01 else 1.0)
    return o


def f_counts(P):
    rf, con = P[P.rule_free], P[P.contested]
    rc = rf[rf.contested]
    cd, rd = con[con.target != "neutral"], rc[rc.target != "neutral"]
    o = dict(n=len(P), nb=P.bill_id.nunique(), n_rf=len(rf), nb_rf=rf.bill_id.nunique(), n_con=len(con), nb_con=con.bill_id.nunique(),
             n_rc=len(rc), nb_rc=rc.bill_id.nunique(), out_con={t: int((con.target == t).sum()) for t in ("supporter", "neutral", "opponent")},
             out_rc={t: int((rc.target == t).sum()) for t in ("supporter", "neutral", "opponent")}, n_cd=len(cd), nb_cd=cd.bill_id.nunique(),
             n_rd=len(rd), nb_rd=rd.bill_id.nunique(),
             neutral_pct=100 * float((con.target == "neutral").mean()),
             neutral_pct_rf=100 * float((rc.target == "neutral").mean()),
             rc_failed_opp=int(((rc.category == "contested-failed") & (rc.target == "opponent")).sum()),
             rc_failed_bills=int(rc[rc.category == "contested-failed"].bill_id.nunique()), rd_failed_bills=int(rd[rd.category == "contested-failed"].bill_id.nunique()))
    six = P[(P.bill_id == "hr3684-117") & P.section_key.isin(["SEC_80603", "SEC_70921", "SEC_70922", "SEC_40105", "SEC_60504", "SEC_60102"])]
    o["six_added"] = int((six.status == "added").sum())
    o["removed_scored"] = int(pd.read_csv(WORK / "outcome_rows.csv").pipe(lambda r: ((r.status == "removed") & r.bill_id.isin(set(P.bill_id))).sum()))
    return o


def f_band_edge(P):
    con, tgt = P.contested.to_numpy(bool), P.target.to_numpy()
    o = {"bench": 100 * float((tgt[con] == "supporter").mean())}
    for m in F_SEVEN:
        v = P[m].to_numpy(float)
        incl = np.where(np.isnan(v), "none", np.where(v > .55 - F_EDGE, "supporter", np.where(v < .45 + F_EDGE, "opponent", "neutral")))
        o[m] = dict(at55=int((np.abs(v - .55) < F_EDGE).sum()), strict=100 * float((f_call(v) == tgt)[con].mean()), incl=100 * float((incl == tgt)[con].mean()))
    return o


def f_bands(P, S):
    tg = {}
    for b, fn in F_BANDS.items():
        o = pd.read_csv(WORK / fn)
        o = o[o.status != "single_version"]
        m = P[K + ["category"]].merge(o[K + ["side"]], on=K, how="left", validate="1:1")
        tg[b] = np.where(m.side.notna(), m.side, np.where(m.category == "contested-failed", "opponent", "supporter")).astype(object)
    con = P.contested.to_numpy(bool)
    pos = P[K].reset_index().merge(S[(S.count_pick != "tie") & (S.spend_pick != "tie")], on=K, how="inner")
    res = {}
    for b in F_BANDS:
        y, yc = tg[b], tg[b][con]
        cm = {m: f_call(P[m].to_numpy(float))[con] for m in F_SEVEN}
        r = dict(diff_all=int((y != tg[5]).sum()), diff_con=int((yc != tg[5][con]).sum()), out={t: int((yc == t).sum()) for t in ("supporter", "neutral", "opponent")},
                 acc={m: 100 * float((cm[m] == yc).mean()) for m in F_SEVEN}, bench=100 * float((yc == "supporter").mean()))
        yb = y[pos["index"].to_numpy()]
        r["count"] = 100 * float((pos.count_pick.to_numpy() == yb).mean())
        r["spend"] = 100 * float((pos.spend_pick.to_numpy() == yb).mean())
        r["n_both"] = len(pos)
        res[b] = r
    res["target_equal_5"] = bool((tg[5] == P.target.to_numpy()).all())
    return res


def f_perturb(P):
    Z = pd.read_csv(WORK / "appj_perturbation_predictions.csv.gz", float_precision="round_trip")
    key = P[K]
    arr = lambda c, r: key.merge(Z[(Z.cell == c) & (Z.rep == r)], on=K, how="left", validate="1:1")[F_SEVEN].to_numpy(float)
    base = arr("base", 0)
    bc = {m: f_call(base[:, j]) for j, m in enumerate(F_SEVEN)}
    LF, NR = {}, {}
    for c in F_CELLS:
        reps = sorted(Z[Z.cell == c].rep.unique())
        A = [arr(c, r) for r in reps]
        NR[c] = len(reps)
        for j, m in enumerate(F_SEVEN):
            ch = [f_call(a[:, j]) != bc[m] for a in A]
            LF[(c, m)] = 100 * float(np.mean([x.mean() for x in ch]))
    return dict(LF=LF, NR=NR, n=len(P))


def f_rounds(P):
    Z = pd.read_csv(WORK / "appj_rounds_by_k.csv.gz", float_precision="round_trip")
    ks = [c for c in Z.columns if re.fullmatch(r"k\d+", c)]
    z = P[K].merge(Z[(Z.cell == "base") & (Z.rep == 0)], on=K, how="left", validate="1:1")
    tgt = P.target.to_numpy()
    H = np.stack([(f_call(z[k].to_numpy(float)) == tgt).astype(float) for k in ks], 1)
    ub, bi = np.unique(P.bill_id.to_numpy(), return_inverse=True)
    tot = np.stack([np.bincount(bi, weights=H[:, j]) for j in range(len(ks))], 1)
    allsum = tot.sum(0)
    pick = [int(np.argmax(allsum - tot[g])) for g in range(len(ub))]
    return dict(n_bills=len(ub), chosen=dict(Counter(int(ks[p][1:]) for p in pick)))


def f_rereads():
    key = ["client_name", "section_key"]
    R = pd.read_csv(WORK / "rereads.csv", float_precision="round_trip")
    runs = sorted(R.reread.unique())
    base = R[R.reread == runs[0]][key].reset_index(drop=True)
    O = base.merge(pd.read_csv(WORK / "readings_hr3684-117.csv", float_precision="round_trip"), on=key, how="left", validate="1:1")
    cls = lambda d: np.where(f_true(d.unclear), "unclear", np.where(d.strength >= .55, "support", np.where(d.strength <= .45, "oppose", "mid")))
    co, so = cls(O), O.strength.to_numpy(float)
    C, Sv = {}, {}
    for r in runs:
        x = base.merge(R[R.reread == r], on=key, how="left", validate="1:1")
        C[r], Sv[r] = cls(x), x.strength.to_numpy(float)
    per = {}
    for r in runs:
        cr = C[r]
        dirb = np.isin(co, ["support", "oppose"]) & np.isin(cr, ["support", "oppose"])
        per[r] = dict(same=100 * float((co == cr).mean()), side=100 * float((co == cr)[dirb].mean()), opp=int((co != cr)[dirb].sum()), ndir=int(dirb.sum()),
                      unclear=100 * float((cr == "unclear").mean()), med=float(np.median(np.abs(Sv[r] - so)[dirb])))
    allc = np.stack([co] + [C[r] for r in runs], 1)
    one = np.array([len(set(row)) == 1 for row in allc])
    flip = np.array([("support" in row) and ("oppose" in row) for row in allc])
    unc = np.array([("unclear" in row) and len(set(row)) > 1 for row in allc])
    Q = pd.read_csv(WORK / "appj_reread_predictions.csv")
    rr = Q[Q.reading != "original"]
    calls = {s: (Q[(Q.reading == "original") & (Q.section == s)].scs_call.iloc[0], rr[rr.section == s].scs_call.value_counts().to_dict()) for s in ("SEC_80603", "SEC_60504")}
    return dict(n=len(base), runs=len(runs), per=per,
                unclear_orig=100 * float((co == "unclear").mean()), one=100 * float(one.mean()), flip=int(flip.sum()), flip_pct=100 * float(flip.mean()),
                unc=int(unc.sum()), unc_pct=100 * float(unc.mean()), calls=calls)


def appj_format_check():
    rd = lambda b: pd.read_csv(DATA / "answers" / "v4b" / f"{b}_positions_v4b.csv")
    base = rd(F_FORMAT_BILL).set_index(["client_name", "section_key"])[["strength", "unclear"]]
    tw = pd.concat([rd(F_FORMAT_BILL + s) for s in F_FORMAT_TWINS], ignore_index=True)
    j = tw.join(base, on=["client_name", "section_key"], rsuffix="_base", how="left")
    both = j[(~j.unclear) & (j.unclear_base == False)]
    links = {}
    for q in sorted((WORK / "links").glob("*.parquet")):
        k = (pd.read_parquet(q) > 0).sum(axis=1)
        links[q.stem] = (int((k > 0).sum()), int((k > F_FORMAT_BATCH).sum()))
    return dict(actors=links[F_FORMAT_BILL][0], many=links[F_FORMAT_BILL][1], median_many=float(np.median([v[1] for v in links.values()])), n=len(tw), both=len(both), agree=int(((both.strength >= .5) == (both.strength_base >= .5)).sum()),
                unclear_diff=100 * abs(j.unclear.mean() - j.unclear_base.mean()), median=float((both.strength - both.strength_base).abs().median()))


def f_sample_bills():
    bl = pd.read_csv(WORK / "bill_list.csv")
    sample = sorted(pd.read_csv(WORK / "link_rules.csv").bill_id.unique())
    s = bl[bl.bill_id.isin(sample)].drop_duplicates("bill_id")
    return dict(n=len(s), first=1789 + 2 * (int(s.congress.min()) - 1), last=1789 + 2 * (int(s.congress.max()) - 1) + 1, cats=s.category.value_counts().to_dict())


def f_pw(pw, a, b):
    r = pw[(pw.model_a == a) & (pw.model_b == b)]
    if len(r):
        r = r.iloc[0]
        return r.pooled_diff_pp, r.boot_diff_lo_pp, r.boot_diff_hi_pp, r.equal_bill_paired_t_p
    r = pw[(pw.model_a == b) & (pw.model_b == a)].iloc[0]
    return -r.pooled_diff_pp, -r.boot_diff_hi_pp, -r.boot_diff_lo_pp, r.equal_bill_paired_t_p


def f_rank(block, m):
    return 1 + sum(block[k]["pct_con"] > block[m]["pct_con"] for k in F_SEVEN if k != m)


def f_best(block):
    return max(F_SEVEN, key=lambda k: block[k]["pct_con"])


def f_t56_cells(t):
    own = {"count": 100 * t["count_correct"] / t["count_eligible"], "spend": 100 * t["spend_correct"] / t["spend_eligible"]}
    both = {"count": 100 * t["count_correct_both"] / t["both"], "spend": 100 * t["spend_correct_both"] / t["both"]}
    so = {k: f"{v:.2f}%" + ("*" if v == max(own.values()) else "") for k, v in own.items()}
    sb = {k: f"{v:.1f}%" + ("*" if v == max(both.values()) else "") for k, v in both.items()}
    return own, both, so, sb


def f_half(v):
    h = round(2 * v) / 2
    return number_words(int(h)) + (" and a half" if h % 1 else "")


def f_strip(s):
    return str(s).replace(F_DAG, "").replace("*", "")


# USED IN CHAPTER 1 SECTION Bill Selection and Generalizability
def f_ch1():
    s = need("f_sample")
    out("[206] bills selected", number_words(s["n"]))
    out("[206] first year", s["first"])
    out("[206] last year", s["last"])
    out("[206] bipartisan-passed bills", number_words(s["cats"].get("bipartisan-passed", 0)))
    out("[206] party-line-passed bills", number_words(s["cats"].get("contested-passed", 0)))
    out("[206] failed bills", number_words(s["cats"].get("contested-failed", 0)))


# USED IN CHAPTER 2 SECTION Reading Politics from Text
def f_ch2():
    out("[348] actor-Section estimates", n0(need("c_pos")["readings"]))


# USED IN APPENDIX A SECTION Sources, Access, and Data Use
def f_appa():
    out("[3103] actor-Section pairs with position estimates", n0(need("c_pos")["readings"]))
    out("[3103] H.R. 3684 pairs read by Jev", n0(len(pd.read_csv(WORK / "readings_hr3684-117.csv"))))


def f_ch10(st, R):
    c, d, e, a = R["c"], R.get("d"), R.get("e"), R.get("a")
    b4, R6, t61, e9 = need("b_sample"), need("b_passage")["R"], need("b2_t61"), need("b2_e9")
    F_, RF_, t56, t58, cnt = c["full"], c["rf"], c["t56"], c["t58"], c["counts"]
    own, both, so, sb = f_t56_cells(t56)

    # USED IN CHAPTER 9 SECTION Summary of Empirical Results
    out("[2514] actors supporting Section 60102 and opposing Section 60504", number_words(c["both_ways"]))
    out("[2519] bills with contested Sections (Table 5.10)", R6[("60c", "A1")][4])
    out("[2519] passage accuracy, votes already cast, bills with contested Sections", f"{100 * R6[('60c', 'A2')][1]:.1f}%")
    out("[2519] passage accuracy, adding organized interests and BDM predictions", f"{100 * R6[('60c', 'A5')][1]:.1f}%")
    out("[2524] Table 9.1 side with more actors, percent", f"{both['count']:.1f}")
    out("[2524] Table 9.1 side with more spending, percent", f"{both['spend']:.1f}")
    out("[2524] Table 9.1 same contested Sections", n0(t56["both"]))
    out("[2527] Table 9.1 bills with contested Sections", R6[("60c", "A1")][4])
    out("[2527] Table 9.1 votes already cast, percent", f"{100 * R6[('60c', 'A2')][1]:.1f}%")
    out("[2527] Table 9.1 adding organized interests and BDM, percent", f"{100 * R6[('60c', 'A5')][1]:.1f}%")
    out("[2527] Table 9.1 all bills", R6[("87", "A1")][4])
    out("[2527] Table 9.1 both models, all bills, percent", f"{100 * R6[('87', 'A2')][1]:.1f}% / {100 * R6[('87', 'A5')][1]:.1f}%")
    if d is not None and d.get("part") is not None:
        out("[2529] Table 9.1 campaign-finance history, points", f"{d['part']['contrast_D']:.2f}")
    if e is not None:
        out("[2531] Table 9.1 contested Sections where one side held at least ninety percent", n0(e["n90"]))
        out("[2531] Table 9.1 contested Sections", n0(e["n_con"]))
        out("[2531] Table 9.1 opponents' average utility loss", f"{abs(e['M'][('all', 'opp')]['mean']):.3f}")
        out("[2531] Table 9.1 supporters' average utility loss", f"{abs(e['M'][('all', 'sup')]['mean']):.3f}")

    # USED IN CHAPTER 9 SECTION RQ1(a). What relationship, if any, exists between political resources, including lobbying expenditure and campaign finance, and federal legislative outcomes?
    if d is not None and d.get("cs") is not None:
        cs = d["cs"]
        out("[2541] bills", cs["bills_A"])
        out("[2541] lobbying, participation, points", f"{cs['A_zE']:.3f}")
        out("[2541] lobbying, favorable outcome, points", f"{cs['D_zE']:.3f}")
        out("[2541] difference, points", f"{cs['A_zE'] - cs['D_zE']:.3f}")
        out("[2541] interval", f"{cs['boot']['diff_zE'][0]:.3f} to {cs['boot']['diff_zE'][1]:.3f}")
    out("[2542] same contested Sections", n0(t56["both"]))
    out("[2542] side with more actors, percent", f"{both['count']:.1f}")
    out("[2542] side with more spending, percent", f"{both['spend']:.1f}")
    out("[2546] Table 5.6 header, same Sections", f"{n0(t56['both'])} Sections")
    out("[2548] Table 5.6 side with more actors eligible", n0(t56["count_eligible"]))
    out("[2549] Table 5.6 side with more actors accuracy", f"{so['count']} ({n0(t56['count_correct'])} correct)")
    out("[2550] Table 5.6 side with more actors, same Sections", f"{sb['count']} ({n0(t56['count_correct_both'])} correct)")
    out("[2552] Table 5.6 side with more spending eligible", n0(t56["spend_eligible"]))
    out("[2553] Table 5.6 side with more spending accuracy", f"{so['spend']} ({n0(t56['spend_correct'])} correct)")
    out("[2554] Table 5.6 side with more spending, same Sections", f"{sb['spend']} ({n0(t56['spend_correct_both'])} correct)")
    out("[2556] Sections where the two rules predict opposite outcomes", n0(t56["disagree"]))
    out("[2556] side with more actors favored", t56["disagree_count_won"])
    out("[2556] side with more spending favored", t56["disagree_spend_won"])
    if d is not None and d.get("part") is not None:
        out("[2557] campaign-finance history, points", f"{d['part']['contrast_D']:.2f}")
    if d is not None and d.get("cs") is not None:
        out("[2558] campaign finance, participation, points", f"{d['cs']['A_zF']:.3f}")
        out("[2558] campaign finance, favorable outcome, points", f"{d['cs']['D_zF']:.3f}")

    # USED IN CHAPTER 9 SECTION Section Outcomes
    best = f_best(F_)
    out("[2563] contested Sections", n0(F_["n_con"]))
    out("[2563] models", number_words(len(F_SEVEN)))
    out("[2563] most accurate model", F_NAME[best])
    out("[2563] most accurate model, percent", f"{F_[best]['pct_con']:.1f}")
    out("[2563] BDM model, percent", f"{F_['scs']['pct_con']:.1f}")
    out("[2563] supporter benchmark, percent", f"{F_['always_supporter_pct']:.1f}")
    out("[2563 fn352] contested Sections in the first and last versions", n0(RF_["n_con"]))
    out("[2563 fn352] supporter benchmark, percent", f"{RF_['always_supporter_pct']:.1f}")
    out("[2563 fn352] unweighted mean, percent", f"{RF_['mean_voter']['pct_con']:.1f}")
    out("[2563 fn352] Achen, percent", f"{RF_['compromise']['pct_con']:.1f}")
    out("[2563 fn352] BDM model, percent", f"{RF_['scs']['pct_con']:.1f}")
    d_, lo_, hi_, _ = f_pw(c["pw"], "scs", "compromise")
    for i, lab in ((2572, "bipartisan-passed"), (2578, "party-line-passed"), (2584, "failed"), (2590, "all")):
        t = t58[lab]
        lo, hi = (t["lo"], t["hi"]) if lab != "all" else (lo_, hi_)
        out(f"[{i}] Table 5.8 {lab} bills / Sections", f"{t['bills']} / {n0(t['n'])}")
        out(f"[{i + 1}] Table 5.8 {lab} always support", f"{t['always_support']:.1f}%")
        out(f"[{i + 2}] Table 5.8 {lab} Achen", f"{t['achen']:.1f}%")
        out(f"[{i + 3}] Table 5.8 {lab} BDM", f"{t['bdm']:.1f}%")
        out(f"[{i + 4}] Table 5.8 {lab} BDM minus Achen [interval]", f"{f_num(t['diff'], 1, True)} [{f_num(lo, 1, True)}, {f_num(hi, 1, True)}]")
    out("[2596] Achen over BDM, bipartisan-passed, points", f"{abs(t58['bipartisan-passed']['diff']):.1f}")
    out("[2596] Achen over BDM, party-line-passed, points", f"{abs(t58['party-line-passed']['diff']):.1f}")
    out("[2596] BDM, failed, percent", f"{t58['failed']['bdm']:.1f}")
    out("[2596] Achen, failed, percent", f"{t58['failed']['achen']:.1f}")
    out("[2597] supporter benchmark, party-line-passed, percent", f"{t58['party-line-passed']['always_support']:.1f}")
    out("[2597] supporter benchmark, failed, percent", f"{t58['failed']['always_support']:.1f}")

    # USED IN CHAPTER 9 SECTION Individual Votes and Chamber Support
    out("[2599] votes evaluated", f"{b4['classified']:,}")
    out("[2599] selected bills", number_words(c["sample"]["n"]))
    out("[2599] party and ideology, percent", b4["pct_classified"])
    out("[2599] always yea, percent", b4["pct_yea"])
    out("[2600] votes", t61["votes"])
    out("[2600] bills", t61["bills"])
    for i, k_ in ((2605, "log loss"), (2606, "accuracy")):
        out(f"[{i}] Table 5.9 predict a yea on every vote: {k_}", t61[f"always {k_}"])
    for i, n in ((2609, "N1"), (2613, "N2"), (2617, "N3")):
        out(f"[{i}] Table 5.9 {n}: log loss", t61[f"{n} log loss"])
        out(f"[{i + 1}] Table 5.9 {n}: accuracy", t61[f"{n} accuracy"])
        out(f"[{i + 2}] Table 5.9 {n}: p", t61[f"{n} p"])

    # USED IN CHAPTER 9 SECTION Bill Passage
    out("[2625] passage accuracy, votes already cast", f"{100 * R6[('60c', 'A2')][1]:.1f}%")
    out("[2625] passage accuracy, with BDM information", f"{100 * R6[('60c', 'A5')][1]:.1f}%")
    out("[2627] all available bills", R6[("87", "A1")][4])
    out("[2633] Table 9.2 contested Sections and bills", f"{n0(F_['n_con'])} Sections in {F_['bills_con']} bills")
    out("[2635] Table 9.2 supporter benchmark", f"{F_['always_supporter_pct']:.1f}%")
    out("[2638] Table 9.2 Achen", f"{F_['compromise']['pct_con']:.1f}%")
    out("[2641] Table 9.2 BDM model", f"{F_['scs']['pct_con']:.1f}%")
    out("[2643] Table 9.2 votes and bills", f"{b4['classified']:,} votes on {c['sample']['n']} bills")
    out("[2645] Table 9.2 always yea", b4["pct_yea"] + "%")
    out("[2648] Table 9.2 party and ideology", b4["pct_classified"] + "%")
    out("[2650] Table 9.2 Chapter 5 votes and bills", f"{t61['votes']} votes on {t61['bills']} bills")
    for i, n in ((2652, "N1"), (2655, "N2"), (2658, "N3"), (2661, "N4")):
        out(f"[{i}] Table 9.2 {n} accuracy", f_strip(t61[f"{n} accuracy"]))
        out(f"[{i + 1}] Table 9.2 {n} log loss", f_strip(t61[f"{n} log loss"]))
    if a is not None:
        t = a["t72"]
        out("[2663] Table 9.2 later votes and bills", f"{n0(t['n'])} votes on {t['bills']} bills")
        out("[2665] Table 9.2 party and ideology (adjusted) accuracy", f"{t['acc']['EC1']:.2f}%")
        out("[2666] Table 9.2 party and ideology (adjusted) log loss", f"{t['ll']['EC1']:.3f}")
        out("[2668] Table 9.2 preceding vote accuracy", f"{t['acc']['EC2']:.2f}%")
        out("[2669] Table 9.2 preceding vote log loss", f"{t['ll']['EC2']:.3f}")
    out("[2670] Table 9.2 eligible bills", R6[("87", "A1")][4])
    for i0, smp in ((2671, "87"), (2687, "60c")):
        for k, row in enumerate(["A1", "A2", "A3", "A4", "A5"]):
            out(f"[{i0 + 1 + 3 * k}] Table 9.2 {row} / {smp} accuracy", f"{100 * R6[(smp, row)][1]:.1f}%")
            out(f"[{i0 + 2 + 3 * k}] Table 9.2 {row} / {smp} log loss", f"{R6[(smp, row)][2]:.4f}")
    out("[2686] Table 9.2 bills with contested Sections", R6[("60c", "A1")][4])
    out("[2705] Table 9.2 chamber-stage observations and bills", f"{e9['n']} observations on {e9['bills']} bills")
    out("[2707] Table 9.2 party and ideology RMSE", e9["A_i"])
    out("[2709] Table 9.2 starting Section information RMSE", e9["A_ii"])
    out("[2711] Table 9.2 simulated bargaining RMSE", e9["A_iii"])
    out("[2713] share of contested Sections the supporter benchmark classified", number_words(round(F_["always_supporter_pct"] / 25)) + "-quarters")

    # USED IN CHAPTER 9 SECTION RQ2. Through what features of the legislative process might campaign finance and lobbying be associated with legislative outcomes?
    if a is not None:
        out("[2717] bills with second-chamber action data", a["stage_bills"])

    # USED IN CHAPTER 9 SECTION RQ3. How are organized representation and distance-based gains and losses distributed among supporters and opponents of Section-level outcomes?
    if e is not None:
        x, ct = e["x"], e["x"]["ct"]
        out("[2723] median participating actors, contested Sections", number_words(round(e["med_orgs"])))
        out("[2723] median effective actors, contested Sections", f_half(e["med_neff"]))
        out("[2723] support: median effective actors, contested Sections", f"{e['med_neff']:.2f}")
        out("[2723] share of contested Sections where one side held at least ninety percent", ("more than half" if 2 * e["n90"] > e["n_con"] else "half or fewer"))
        out("[2723] support: percent of contested Sections where one side held at least ninety percent", f"{100 * e['n90'] / e['n_con']:.1f}")
        out("[2723] contested Sections", n0(e["n_con"]))
        out("[2724] contested Sections with a supporter or opponent outcome", n0(x["n"]))
        for side, i0 in (("supporter", 2730), ("opponent", 2734)):
            s_, o_ = ct[f"{side}/supporter"], ct[f"{side}/opponent"]
            out(f"[{i0}] Table 8.3 {side} heavier / supporter outcome", f"{n0(s_)} ({100 * s_ / (s_ + o_):.1f}%)")
            out(f"[{i0 + 1}] Table 8.3 {side} heavier / opponent outcome", f"{n0(o_)} ({100 * o_ / (s_ + o_):.1f}%)")
            out(f"[{i0 + 2}] Table 8.3 {side} heavier / total", n0(s_ + o_))
        ts, to = ct["supporter/supporter"] + ct["opponent/supporter"], ct["supporter/opponent"] + ct["opponent/opponent"]
        out("[2738] Table 8.3 total / supporter outcome", f"{n0(ts)} ({100 * ts / x['n']:.1f}%)")
        out("[2739] Table 8.3 total / opponent outcome", f"{n0(to)} ({100 * to / x['n']:.1f}%)")
        out("[2740] Table 8.3 total / total", n0(x["n"]))
        oo, os_ = ct["opponent/opponent"], ct["opponent/supporter"]
        so_, ss = ct["supporter/opponent"], ct["supporter/supporter"]
        out("[2742] opponents favored where opponents were heavier", n0(oo))
        out("[2742] Sections where opponents were heavier", n0(oo + os_))
        out("[2742] percent", f"{100 * oo / (oo + os_):.1f}")
        out("[2742] opponents favored where supporters were heavier", n0(so_))
        out("[2742] Sections where supporters were heavier", n0(so_ + ss))
        out("[2742] percent", f"{100 * so_ / (so_ + ss):.1f}")
        out("[2742] supporters favored where opponents were heavier, out of every five", number_words(round(5 * os_ / (oo + os_))))
        out("[2743] average distance, supporters, contested Sections", f"{e['own'][('con', 'sup')]:.3f}")
        out("[2743] average distance, opponents, contested Sections", f"{e['own'][('con', 'opp')]:.3f}")
        out("[2743] support: opponents' loss over supporters' loss (Table 8.1)", f"{e['M'][('all', 'opp')]['mean'] / e['M'][('all', 'sup')]['mean']:.2f}")

    # USED IN CHAPTER 9 SECTION Protect a favorable starting position
    aw = st["away05"]
    out("[2756] closest group losses", n0(aw["closest"]["losses"]))
    out("[2756] closest group gains", number_words(aw["closest"]["gains"]))
    out("[2756] farthest group gains from a 0.05 move away from the initial Condorcet winner", n0(aw["farthest"]["gains"]))
    out("[2756] farthest group losses", number_words(aw["farthest"]["losses"]))

    # USED IN CHAPTER 9 SECTION Recruit one closely aligned actor
    A = st["ally"]["G_typical_offset"]
    out("[2758] farthest group gains", n0(A["farthest"]["gains"]))
    out("[2758] farthest group losses", number_words(A["farthest"]["losses"]))
    out("[2758] closest group losses", n0(A["closest"]["losses"]))
    out("[2758] closest group gains", number_words(A["closest"]["gains"]))

    # USED IN CHAPTER 9 SECTION Favor an issue-focused ally over increasing expenditure
    full, own_ = st["ally"]["G_salience_100"]["all"], st["spend"]["G_matched"]["all"]
    out("[2760] fully salient ally gains", n0(full["gains"]))
    out("[2760] fully salient ally losses", number_words(full["losses"]))
    out("[2760] actor-Section pairs", n0(full["n"]))
    out("[2760] own expenditure gains", n0(own_["gains"]))
    out("[2760] own expenditure losses", n0(own_["losses"]))

    # USED IN CHAPTER 9 SECTION Identify Which Allies are Most Important to Retain
    if d is not None:
        out("[2762] percent of removals that moved the prediction by at least 0.3 (nearest ten)", number_words(round(10 * d["lev_share_03"]) * 10))
        out("[2762] support: percent of removals that moved the prediction by at least 0.3", f"{100 * d['lev_share_03']:.1f}")

    # USED IN CHAPTER 9 SECTION Lobbying expenditure has decreasing marginal returns in our logarithmic capability measure
    sp, fl = st["spend"], st["flags"]
    out("[2764] targeted addition, farthest pairs: gains", n0(sp["G_typical_bill"]["farthest"]["gains"]))
    out("[2764] targeted addition, farthest pairs: losses", number_words(sp["G_typical_bill"]["farthest"]["losses"]))
    out("[2764] pairs starting at least the cutoff away", n0(st["spend_n"]["farthest"]))
    out("[2764] cutoff", f"{st['cut'][3]:.2f}")
    out("[2764] smallest addition as good as tenfold", n0(fl["step_small_gives_full_m10_gain"]))

    # USED IN CHAPTER 9 SECTION Equalize existing expenditure across coordinated allies
    s = st["spread"]["spread"]["farthest"]
    out("[2766] spread equally, farthest group gains", n0(s["gains"]))
    out("[2766] spread equally, farthest group losses", number_words(s["losses"]))
    out("[2766] spread equally, farthest group unchanged", n0(s["unch"]))
    out("[2766] spread equally, farthest group pairs", n0(s["n"]))

    # USED IN CHAPTER 9 SECTION Recruiting an Ally and Maintaining Support
    far = [A["middle"], A["farthest"]]
    g_, l_ = sum(r["gains"] for r in far), sum(r["losses"] for r in far)
    out("[2768] recruiting outside the closest group: improvements", n0(g_))
    out("[2768] recruiting outside the closest group: losses", n0(l_))
    out("[2768] recruiting outside the closest group: unchanged", n0(A["all"]["n"] - g_ - l_))
    out("[2769] adding an ally on every pair: improvements", n0(A["all"]["gains"]))
    out("[2769] adding an ally on every pair: losses", n0(A["all"]["losses"]))

    # USED IN CHAPTER 9 SECTION Lobbying Expenditure and Organized Participation
    if d is not None and d.get("part") is not None:
        out("[2831] campaign-finance history, points", f"{d['part']['contrast_D']:.2f}")

    # USED IN CHAPTER 9 SECTION Identifying Favorable Legislative Outcomes
    out("[2833] supporter benchmark, all contested Sections, percent", f"{F_['always_supporter_pct']:.1f}")
    out("[2833] supporter benchmark, both versions, percent", f"{RF_['always_supporter_pct']:.1f}")
    out("[2833] most accurate model, both versions", F_NAME[f_best(RF_)])
    out("[2835] Sections removed before the latest version", n0(cnt["removed_scored"]))

    # USED IN CHAPTER 9 SECTION Reliability of Actor Positions and Strategic Recommendations
    rr = c["rereads"]
    out("[2837] lowest same-side agreement, percent", f"{min(p['side'] for p in rr['per'].values()):.1f}")
    out("[2837] additional readings", number_words(rr["runs"]))
    out("[2837] percent of pairs that moved between unclear and a side", f"{rr['unc_pct']:.1f}")
    out("[2837] actor-Section pairs", n0(rr["n"]))
    o60, k60 = rr["calls"]["SEC_60504"]
    out("[2838] Section 60504 original BDM call", o60)
    out("[2838] additional readings with an opponent BDM call", number_words(k60.get("opponent", 0)))
    out("[2838] additional readings", number_words(rr["runs"]))

    # USED IN CHAPTER 9 SECTION Generalizability and Statistical Uncertainty
    out("[2841] Sections", n0(cnt["n"]))
    out("[2841] bills", cnt["nb"])
    out("[2841] contested Sections", n0(cnt["n_con"]))
    out("[2841] bills with contested Sections", cnt["nb_con"])

    # USED IN CHAPTER 9 SECTION Policy Implications and Future Use
    out("[2847] side with more actors, percent", f"{both['count']:.1f}")
    out("[2847] side with more spending, percent", f"{both['spend']:.1f}")

    # USED IN CHAPTER 9 SECTION Future Research
    out("[2850] Sections", n0(cnt["n"]))
    out("[2850] bills", cnt["nb"])
    out("[2850] bills with contested Sections", cnt["nb_con"])
    out("[2851] actor-Section pairs read as unclear", n0(c["pos"]["unclear"]))
    out("[2851] actor-Section pairs assessed", n0(c["pos"]["readings"]))


# USED IN CHAPTER 9 SECTION Choosing a Strategic Choice
def n_ch9_table_9_3(q):
    name = dict(N_MOVES)
    for i, (r, cells) in enumerate(zip(q["cells"], N_T93)):
        i0 = 2777 + 5 * i
        row = f"{r['group']} group, {r['balance']}"
        out(f"[{i0 + 1}] Table 9.3 {row}: not yet at the preferred outcome", f"{n0(r['away_at_start'])} of {n0(r['pairs'])}")
        for j, (col, moves) in enumerate(zip(("best move", "next best", "avoid"), cells)):
            for m in moves:
                out(f"[{i0 + 2 + j}] Table 9.3 {row}: {col}, {name[m]}", f"{r['moves'][m]['onto']} / {r['moves'][m]['off']}")
    pct = lambda r, m: 100 * r["moves"][m]["onto"] / r["moves"][m]["away_at_start"]
    far = q["cells"][:3]
    out("[2823] issue-focused ally, farthest group: lowest percent of pairs moved to the preferred outcome", f"{min(pct(r, 'ally100') for r in far):.1f}")
    out("[2823] typical ally, farthest group, other side has 90 percent or more: percent of pairs moved", f"{pct(far[0], 'ally_offset'):.1f}")
    out("[2823] share of effective capability that marks the other side, percent", f"{100 * N_SHARE:.0f}")
    out("[2823] typical ally, farthest group, neither side has 90 percent: percent of pairs moved", f"{pct(far[1], 'ally_offset'):.1f}")


def f_appj(R):
    c, d, e, a = R["c"], R.get("d"), R.get("e"), R.get("a")
    k, F_, RF_ = c["counts"], c["full"], c["rf"]

    # USED IN APPENDIX J SECTION Results for Sections Present in Both the Earliest and Latest Bill Versions
    out("[4631] Table J.1 Sections, all", f"{n0(k['n'])} in {k['nb']} bills")
    out("[4632] Table J.1 Sections, both versions", f"{n0(k['n_rf'])} in {k['nb_rf']} bills")
    out("[4634] Table J.1 contested Sections, all", f"{n0(k['n_con'])} in {k['nb_con']} bills")
    out("[4635] Table J.1 contested Sections, both versions", f"{n0(k['n_rc'])} in {k['nb_rc']} bills")
    out("[4637] Table J.1 contested outcomes, all", ", ".join(n0(k["out_con"][t]) for t in ("supporter", "neutral", "opponent")))
    out("[4638] Table J.1 contested outcomes, both versions", ", ".join(n0(k["out_rc"][t]) for t in ("supporter", "neutral", "opponent")))
    out("[4640] Table J.1 contested with a supporter or opponent outcome, all", f"{n0(k['n_cd'])} in {k['nb_cd']} bills")
    out("[4641] Table J.1 contested with a supporter or opponent outcome, both versions", f"{n0(k['n_rd'])} in {k['nb_rd']} bills")
    out("[4642] neutral share, all contested, percent", f"{k['neutral_pct']:.1f}")
    out("[4642] neutral share, both versions, percent", f"{k['neutral_pct_rf']:.1f}")
    out("[4642] both-version contested Sections", n0(k["n_rc"]))

    # USED IN APPENDIX J SECTION Findings That Remained Consistent
    pa, pr = {}, {}
    for m in ("compromise", "weighted_median", "mean_voter"):
        pa[m], pr[m] = f_pw(c["pw"], m, "scs"), f_pw(c["pw_rf"], m, "scs")
    out("[4693] Table J.3 supporter benchmark against the best model, all", f"{F_['always_supporter_pct']:.1f} against {F_[f_best(F_)]['pct_con']:.1f}")
    out("[4694] Table J.3 supporter benchmark against the best model, both versions", f"{RF_['always_supporter_pct']:.1f} against {RF_[f_best(RF_)]['pct_con']:.1f}")
    out("[4696] Table J.3 BDM accuracy and rank, all", f"{F_['scs']['pct_con']:.1f}, {ordinal_words(f_rank(F_, 'scs'))}")
    out("[4697] Table J.3 BDM accuracy and rank, both versions", f"{RF_['scs']['pct_con']:.1f}, {ordinal_words(f_rank(RF_, 'scs'))}")
    for i, m in ((4699, "compromise"), (4702, "weighted_median")):
        for j, src in ((0, pa), (1, pr)):
            v_, lo, hi, _ = src[m]
            out(f"[{i + j}] Table J.3 {m} minus BDM", f"{f_num(v_, 1)} ({f_num(lo, 1)} to {f_num(hi, 1)})")
    for j, t in ((0, c["t56"]), (1, c["t56_rf"])):
        out(f"[{4705 + j}] Table J.3 more actors against more spending", f"{100 * t['count_correct_both'] / t['both']:.1f} against {100 * t['spend_correct_both'] / t['both']:.1f}")
        out(f"[{4708 + j}] Table J.3 actor count minus spending", f"{f_num(t['diff_pp'], 1)} ({f_num(t['diff_lo'], 1)} to {f_num(t['diff_hi'], 1)})")
    if d is not None:
        out("[4711] Table J.3 variance across bills against across actors, all", f"{d['vc']['s2b']:.2f} against {d['vc']['s2o']:.2f}")
        out("[4712] Table J.3 variance across bills against across actors, both versions", f"{d['vc_rf']['s2b']:.2f} against {d['vc_rf']['s2o']:.2f}")
        for j, cs in ((0, d.get("cs")), (1, d.get("cs_rf"))):
            if cs is not None:
                b = cs["boot"]["diff_zE"]
                out(f"[{4714 + j}] Table J.3 lobbying, participation minus favorable outcome", f"{f_num(cs['A_zE'] - cs['D_zE'], 2)} ({f_num(b[0], 2)} to {f_num(b[1], 2)})")
    if e is not None:
        out("[4717] Table J.3 side with more effective capability against the benchmark, all", f"{e['x']['pct']:.1f} against {e['x']['const']:.1f}")
        out("[4718] Table J.3 side with more effective capability against the benchmark, both versions", f"{e['rx']['pct']:.1f} against {e['rx']['const']:.1f}")
        out("[4720] Table J.3 utility at the outcome minus at the BDM prediction, all", f_num(e["M"][("all", "all")]["mean"], 3))
        out("[4721] Table J.3 utility at the outcome minus at the BDM prediction, both versions", f_num(e["util_rf"], 3))
    if d is not None:
        for j, lo in ((0, d["lo"]["M1"]), (1, d["lo_rf"]["M1"])):
            out(f"[{4723 + j}] Table J.3 leverage and favorable outcomes", f"{f_num(lo['beta'], 3)}, p = {f_num(lo['p'], 3, lead=False)}")
    if a is not None:
        for j, s in ((0, "full"), (1, "RF_strict")):
            h = a["hr3684"][s]
            out(f"[{4726 + j}] Table J.3 H.R. 3684 mean gap at introduction and after the Senate substitute", f"{h['ih']:.3f} and {h['eas']:.3f}")
    out("[4728] supporter benchmark, all and both versions", f"{F_['always_supporter_pct']:.1f} to {RF_['always_supporter_pct']:.1f}")
    ps = [pr[m][3] for m in ("compromise", "weighted_median", "mean_voter")]
    out("[4728 fn375] equal-bill paired p, range", f"{f_num(min(ps), 2, lead=False)} to {f_num(max(ps), 2, lead=False)}")

    # USED IN APPENDIX J SECTION Findings That Changed
    out("[4737] Table J.4 most accurate model, all", f"{F_NAME[f_best(F_)]}, {F_[f_best(F_)]['pct_con']:.1f}")
    out("[4738] Table J.4 most accurate model, both versions", f"{F_NAME[f_best(RF_)]}, {RF_[f_best(RF_)]['pct_con']:.1f}")
    bp = {lab: stats.binomtest(B["scs"]["correct_con"], B["n_con"], 1 / 3, alternative="greater").pvalue for lab, B in (("all", F_), ("rf", RF_))}
    out("[4740] Table J.4 BDM against one-third, all", f"{F_['scs']['pct_con']:.1f}, {'above' if F_['scs']['pct_con'] > 100 / 3 else 'below'}")
    out("[4740] support: one-sided binomial p, all", f_num(bp["all"], 3, lead=False))
    out("[4741] Table J.4 BDM against one-third, both versions", f"{RF_['scs']['pct_con']:.1f}, p = {f_num(bp['rf'], 3, lead=False)}")
    out("[4743] Table J.4 Nash against Achen, outcome categories weighted equally, all", f"{F_['nbs']['balanced']:.1f} against {F_['compromise']['balanced']:.1f}")
    out("[4744] Table J.4 Nash against Achen, outcome categories weighted equally, both versions", f"{RF_['nbs']['balanced']:.1f} against {RF_['compromise']['balanced']:.1f}")
    if a is not None:
        for j, s in ((0, "all"), (1, "rf")):
            m = a["mcnemar"][s]
            out(f"[{4746 + j}] Table J.4 H.R. 3684 Condorcet minus BDM", f"{m['diff']:.1f}, p = {f_num(m['p'], 3, lead=False)}")
    if e is not None:
        for j, cf in ((0, e["cf"]), (1, e["rcf"])):
            z = cf["z_competition"]
            out(f"[{4749 + j}] Table J.4 side balance and a favorable outcome", f"{f_num(z['ame_pp'], 2)} ({f_num(z['ame_ci95_lo_pp'], 2)} to {f_num(z['ame_ci95_hi_pp'], 2)})")
        for j, s8_ in ((0, e["s8"]), (1, e["s8_rf"])):
            z = s8_["models"]["lev_max"]["coef"]["z_competition"]
            out(f"[{4752 + j}] Table J.4 side balance and the largest removal change", f"{f_num(z['coef'], 4)}, p = {f_num(z['p_value'], 3, lead=False)}")
    if d is not None:
        for j, cs in ((0, d.get("cs")), (1, d.get("cs_rf"))):
            if cs is not None:
                b = cs["boot"]["diff_zF"]
                out(f"[{4755 + j}] Table J.4 campaign-finance amount, participation minus favorable outcome", f"{f_num(cs['A_zF'] - cs['D_zF'], 2)} ({f_num(b[0], 2)} to {f_num(b[1], 2)})")
        out("[4758] Table J.4 actor leverage against adjusted performance, all", f_num(d["lvp"]["rho"], 3, lead=False))
        out("[4759] Table J.4 actor leverage against adjusted performance, both versions", f_num(d["lvp_rf"]["rho"], 3, True, lead=False))
    if a is not None:
        for j, s in ((0, "full"), (1, "RF_strict")):
            g = a["stage"][s]
            out(f"[{4761 + j}] Table J.4 change in mean gap at committee reporting and at second-chamber action", f"{g['committee-reported']:.3f} and {g['second-chamber amended/passed']:.3f}")
    out("[4763] Nash behind Achen, outcome categories weighted equally, points", f"{RF_['compromise']['balanced'] - RF_['nbs']['balanced']:.1f}")
    if e is not None:
        out("[4764] side balance, both versions, points per standard deviation", f"{abs(e['rcf']['z_competition']['ame_pp']):.2f}")
    if a is not None:
        g0, g1 = a["stage"]["full"], a["stage"]["RF_strict"]
        out("[4765] committee reporting, all", f"{g0['committee-reported']:.3f}")
        out("[4765] second-chamber action, all", f"{g0['second-chamber amended/passed']:.3f}")
        out("[4765] second-chamber action, both versions", f"{g1['second-chamber amended/passed']:.3f}")
        out("[4765] committee reporting, both versions", f"{g1['committee-reported']:.3f}")

    # USED IN APPENDIX J SECTION Findings We Could No Longer Evaluate
    out("[4767] Chapter 3 Sections of note that entered through the Senate substitute", number_words(k["six_added"]))
    out("[4768] opponent outcomes left among contested Sections of failed bills", number_words(k["rc_failed_opp"]))
    if e is not None:
        dm = e["dom"]
        out("[4768] Immigration Sections with supporter or opponent outcomes", dm["Immigration"]["n"])
        out("[4768] of which present in both versions", number_words(dm["Immigration"]["n_rf"]))
        out("[4768] other areas below thirty Sections or five bills", f_cap(number_words(sum(((v_["n_rf"] < 30) or (v_["nb_rf"] < 5)) and v_["kept_rf"] for k_, v_ in dm.items() if k_ not in F_NAMED_AREAS))))
    if d is not None:
        out("[4768] actors kept with at least ten participations in each period, both versions", number_words(d["pers_rf"][("chronological", 10)]["n_actors"]))
        out("[4768] actors, all Sections", d["pers"][("chronological", 10)]["n_actors"])

    # USED IN APPENDIX J SECTION Limitations of the Restricted Sample
    out("[4770] failed bills with contested Sections, both versions", number_words(k["rc_failed_bills"]))
    out("[4770] bills with contested Sections, both versions", number_words(k["nb_rc"]))
    out("[4770] failed bills with supporter or opponent outcomes, both versions", number_words(k["rd_failed_bills"]))
    out("[4770] bills with supporter or opponent outcomes, both versions", number_words(k["nb_rd"]))
    if d is not None:
        for lab, w in (("all Sections", d["w3_cells"][CH8_CELLS[0]]), ("both versions", d["w3_rf_cells"][CH8_CELLS[0]])):
            out(f"[4770] Table 7.4 interval, one supporting actor and 100,000 dollars, {lab}", f"{100 * w['lo']:.1f} to {100 * w['hi']:.1f}")

    # USED IN APPENDIX J SECTION Sensitivity to Changes in Model Inputs
    pt = c["perturb"]
    out("[4773] runs of each test", number_words(min(pt["NR"].values())))
    for r, m in enumerate(F_SEVEN):
        for j, cell in enumerate(F_CELLS):
            out(f"[{4782 + 6 * r + j}] Table J.5 {F_NAME[m]} / {cell}", f"{pt['LF'][(cell, m)]:.1f}")
    out("[4774] Table J.5 caption Sections", n0(pt["n"]))

    # USED IN APPENDIX J SECTION Consistency of Actor Position Estimates
    fc = appj_format_check()
    out("[4825] actor-Section pairs read in both formats", n0(fc["n"]))
    out("[4825] actors of the bill linked to more than one batch of Sections", fc["many"])
    out("[4825] actors of the bill", fc["actors"])
    out("[4825] Sections in one batch, at most", number_words(F_FORMAT_BATCH))
    out("[4825] actors linked to more than one batch of Sections, median bill", number_words(int(fc["median_many"])))
    out("[4825] pairs on different sides", number_words(fc["both"] - fc["agree"]))
    out("[4825] pairs where both readings took a side", fc["both"])
    out("[4825] difference in the share of unclear positions, points", f"{fc['unclear_diff']:.1f}")
    out("[4825] median difference between position estimates", f"{fc['median']:.2f}")

    # USED IN APPENDIX J SECTION Predictions at Exactly .55
    x = c["frame_x"]
    n55 = int((np.abs(x - .55) < F_EDGE).sum())
    out("[4829] actor positions at exactly 0.55", n0(n55))
    out("[4829] estimated actor positions", n0(len(x)))
    eg = c["edge"]
    for i, m in ((4836, "weighted_median"), (4840, "scs"), (4844, "compromise"), (4848, "mean_voter"), (4852, "prince"), (4856, "butler"), (4860, "nbs")):
        out(f"[{i}] Table J.6 {F_NAME[m]} predictions at exactly .55", eg[m]["at55"])
        out(f"[{i + 1}] Table J.6 {F_NAME[m]} our rule", f"{eg[m]['strict']:.1f}")
        out(f"[{i + 2}] Table J.6 {F_NAME[m]} .55 as supporter", f"{eg[m]['incl']:.1f}")
    out("[4865] Table J.6 supporter benchmark, our rule", f"{eg['bench']:.1f}")
    out("[4866] Table J.6 supporter benchmark, .55 as supporter", f"{eg['bench']:.1f}")
    rk = lambda key, m: 1 + sum(eg[o][key] > eg[m][key] for o in F_SEVEN if o != m)
    out("[4830] Table J.6 caption contested Sections", n0(F_["n_con"]))
    out("[4867] Condorcet winner rank, .55 as supporter", ordinal_words(rk("incl", "weighted_median")))
    out("[4867] Condorcet winner accuracy, our rule and .55 as supporter", f"{eg['weighted_median']['strict']:.1f} to {eg['weighted_median']['incl']:.1f}")
    out("[4867] BDM rank, our rule", ordinal_words(rk("strict", "scs")))
    out("[4867] BDM rank, .55 as supporter", ordinal_words(rk("incl", "scs")))
    out("[4867] BDM accuracy, our rule and .55 as supporter", f"{eg['scs']['strict']:.1f} to {eg['scs']['incl']:.1f}")

    # USED IN APPENDIX J SECTION Width of the Neutral Band
    bd = c["bands"]
    order = [1, 3, 5, 10]
    for j, b in enumerate(order):
        r = bd[b]
        out(f"[{4876 + j}] Table J.7 Section outcomes that differ, band {b}", n0(r["diff_all"]))
        out(f"[{4881 + j}] Table J.7 contested outcomes that differ, band {b}", n0(r["diff_con"]))
        out(f"[{4886 + j}] Table J.7 contested supporter outcomes, band {b}", n0(r["out"]["supporter"]))
        out(f"[{4891 + j}] Table J.7 contested neutral outcomes, band {b}", n0(r["out"]["neutral"]))
        out(f"[{4896 + j}] Table J.7 contested opponent outcomes, band {b}", n0(r["out"]["opponent"]))
        out(f"[{4902 + j}] Table J.7 supporter benchmark, band {b}", f"{r['bench']:.1f}")
        for i0, m in ((4907, "compromise"), (4912, "mean_voter"), (4917, "weighted_median"), (4922, "prince"), (4927, "scs"), (4932, "butler"), (4937, "nbs")):
            out(f"[{i0 + j}] Table J.7 {F_NAME[m]}, band {b}", f"{r['acc'][m]:.1f}")
        out(f"[{4943 + j}] Table J.7 side with more actors, band {b}", f"{r['count']:.1f}")
        out(f"[{4948 + j}] Table J.7 side with more attributed spending, band {b}", f"{r['spend']:.1f}")
    out("[4875] Table J.7 Sections", n0(k["n"]))
    out("[4880] Table J.7 contested Sections", n0(F_["n_con"]))
    out("[4900] Table J.7 contested Sections", n0(F_["n_con"]))
    out("[4941] Table J.7 same contested Sections", n0(bd[5]["n_both"]))
    out("[4952] bands", number_words(len(order)))
    rk5 = {b: {m: 1 + sum(bd[b]["acc"][o] > bd[b]["acc"][m] for o in F_SEVEN) for m in F_SEVEN} for b in order}
    out("[4952] models whose pooled-accuracy rank is the same in every band", f_cap(number_words(sum(len({rk5[b][m] for b in order}) == 1 for m in F_SEVEN))))

    # USED IN APPENDIX J SECTION Bargaining Rounds
    rr_ = c["rounds"]
    out("[4954] other bills", rr_["n_bills"] - 1)
    out("[4954] bills for which zero rounds was chosen", rr_["chosen"].get(0, 0))
    out("[4954] bills", rr_["n_bills"])
    out("[4954] bills for which one round was chosen", number_words(rr_["chosen"].get(1, 0)))
    ks_ = sorted(rr_["chosen"], key=lambda q: -rr_["chosen"][q])
    out("[4954] rounds chosen most often", number_words(ks_[0]))
    if len(ks_) > 1:
        out("[4954] rounds chosen for the remaining bills", number_words(ks_[1]))

    # USED IN APPENDIX J SECTION Consistency Across Repeated Readings
    rr = c["rereads"]
    per = rr["per"].values()
    rng_ = lambda key, d_=1: f"{min(p[key] for p in per):.{d_}f} to {max(p[key] for p in per):.{d_}f}"
    out("[4956] actor-Section pairs", n0(rr["n"]))
    out("[4956] additional readings", number_words(rr["runs"]))
    out("[4960] Table J.8 same class", rng_("same") + " percent")
    out("[4962] Table J.8 same side", rng_("side") + " percent")
    out("[4964] Table J.8 opposite sides", f"{min(p['opp'] for p in per)} to {max(p['opp'] for p in per)} of {min(p['ndir'] for p in per)} to {max(p['ndir'] for p in per)}")
    out("[4965] Table J.8 unclear, original reading, percent", f"{rr['unclear_orig']:.1f}")
    out("[4966] Table J.8 unclear, rereadings", rng_("unclear") + " percent")
    out("[4968] Table J.8 median change in position", f"{f_num(min(p['med'] for p in per), 2, lead=False)} to {f_num(max(p['med'] for p in per), 2, lead=False)}")
    out("[4969] Table J.8 readings in all", number_words(rr["runs"] + 1))
    out("[4970] Table J.8 one class in all readings", f"{rr['one']:.1f} percent")
    out("[4972] Table J.8 ever changed between support and opposition", f"{rr['flip']} ({rr['flip_pct']:.1f} percent)")
    out("[4974] Table J.8 ever changed between unclear and a side", f"{rr['unc']} ({rr['unc_pct']:.1f} percent)")
    out("[4957] Table J.8 caption rereadings", number_words(rr["runs"]))
    out("[4957] Table J.8 caption pairs", n0(rr["n"]))


def a_chapter_3():
    D = ch3_load()
    ch3_intro()
    vot_ch3_legislative_history()
    base = ch3_in_numbers(D)
    ch3_80603(D)
    ch3_70921(D)
    vot_ch3_broadband_amendment_vote()
    ch3_60504(D)
    ch3_40105(D)
    T = ch3_accuracy()
    acc = ch3_whole_bill(D, T)
    ch3_conflict(D)
    ch3_rq_resources_prediction(D, T, acc)
    vot_ch3_amendments()
    vot_ch3_final_rollcall_fit()
    ch3_rq_representation(D, T, base)


def a_chapter_7():
    need("a_ch3")
    stg_ch7_table_7_1()
    vot_ch7_table71_rollcalls()
    ch7_design()
    stg_ch7_evolution()
    stg_ch7_sample_population()
    stg_ch7_bicameral()
    vot_ch7_earlier_votes()
    ch7_inside_bdm()
    ch7_inputs()


def a_appendix_g():
    need("a_ch7")
    stg_appg_removal()
    stg_appg_decomposition()


def f_restate():
    c = f_restate_c(need("c_ctx"))
    c["counts"], c["edge"], c["bands"] = f_counts(c["P"]), f_band_edge(c["P"]), f_bands(c["P"], c["S"])
    c["perturb"], c["rounds"], c["rereads"], c["sample"] = f_perturb(c["P"]), f_rounds(c["P"]), f_rereads(), need("f_sample")
    return dict(c=c, d=f_restate_d(need("d_ctx")), e=f_restate_e(need("e_ctx")), a=f_restate_a())


PRODUCERS = {
    "f_sample": f_sample_bills, "f_strategy": f_strategy, "f_ch1": f_ch1, "f_ch2": f_ch2,
    "a_ch3": a_chapter_3, "a_ch7": a_chapter_7, "a_appg": a_appendix_g, "a_t72": vot_table72,
    "b_screen": ch4_vote_screen, "b_sample": lambda: ch4_sample(need("b_screen")), "b_passage": lambda: ch6_passage(need("b_sample")),
    "b_first_final": lambda: [need("b_passage"), ch4_first_final(need("b_screen"), need("b_sample"))][1],
    "c_pos": position_counts, "c_ctx": c_context, "c_ch5": lambda: chapter_5(need("c_ctx")),
    "c_appc": lambda: [need("c_ch5"), appendix_c(need("c_ctx"))][1], "c_appd": lambda: [need("c_appc"), appendix_d(need("c_ctx"))][1],
    "c_appf": lambda: [need("c_appd"), appendix_f(need("c_ctx"))][1],
    "b2_votes": b2_vote_table, "b2_t61": lambda: t61_table(need("b2_votes")), "b2_t63": lambda: [need("b2_t61"), t63_table(need("b2_votes"))][1],
    "b2_t64": lambda: [need("b2_t63"), t64_table(need("b2_votes"))][1], "b2_e9": lambda: [need("b2_t64"), e9_table(need("b2_votes"), need("b2_t61")["fc"])][1],
    "f_ch7": lambda: f_ch7_position(need("f_strategy")),
    "d_ctx": d_context, "d_ch8": lambda: chapter_8(need("d_ctx")), "d_apph": lambda: [need("d_ch8"), appendix_h(need("d_ctx"))][1],
    "f_ch8": lambda: [f(need("f_strategy")) for f in (f_ch8_recruit, f_ch8_ally, f_ch8_spending)],
    "e_ctx": e_context, "e_ch9": lambda: chapter_9(need("e_ctx")), "e_appi": lambda: [need("e_ch9"), appendix_i(need("e_ctx"))][1],
    "f_ch9": lambda: f_ch9_spread(need("f_strategy")), "f_R": f_restate, "f_ch10": lambda: f_ch10(need("f_strategy"), need("f_R")),
    "f_appa": f_appa, "f_appj": lambda: f_appj(need("f_R")),
    "n_stage": n_stage_counts, "n_runs": n_model_runs, "n_strat": n_strategy, "n_ch6a": lambda: n_ch6_runs(need("n_runs")),
    "n_ch6b": lambda: n_ch6_strategy(need("n_strat"), need("f_strategy")),
    "n_ch7": lambda: n_ch7_strategy(need("n_strat"), need("f_strategy"), need("d_ctx")["w3"], need("n_runs")),
    "n_ch8": lambda: n_ch8_spread(need("n_strat")), "n_ch9": lambda: n_ch9_table_9_3(need("n_strat")), "n_bills": n_ninety_bills,
    "n_drift": lambda: drift_bands(need("b_screen")),
}
UNIT_PRODUCERS = {
    "chapter_1": ["f_ch1"], "chapter_2": ["f_ch2"], "chapter_3": ["a_ch3", "n_stage"], "chapter_4": ["b_screen", "b_sample", "b_first_final"],
    "chapter_5": ["c_ch5", "b_passage", "b2_t61", "b2_t63", "b2_t64"], "chapter_6": ["a_ch7", "f_ch7", "n_ch6a", "n_ch6b"], "chapter_7": ["d_ch8", "f_ch8", "n_ch7"],
    "chapter_8": ["e_ch9", "f_ch9", "n_ch8"], "chapter_9": ["f_ch10", "n_ch9"], "appendix_A": ["f_appa"], "appendix_B": [], "appendix_C": ["c_appc"],
    "appendix_D": ["c_appd", "n_drift"], "appendix_E": ["b_screen", "b_sample", "b_passage", "b2_t61", "b2_e9", "n_bills"], "appendix_F": ["c_appf"], "appendix_G": ["a_appg"],
    "appendix_H": ["d_apph"], "appendix_I": ["e_appi"], "appendix_J": ["f_appj"]}


def need(name):
    if name not in DONE:
        RUNNING.append(name)
        DONE[name] = PRODUCERS[name]()
        RUNNING.pop()
    return DONE[name]


def run_unit(u):
    for p in UNIT_PRODUCERS[u]:
        need(p)
    rows = sorted([v for v in VALUES if v[1] == u], key=lambda v: v[0])
    print(u)
    for r in rows:
        print(f"{r[2]}\t{r[3]}")
    (WORK / "values").mkdir(parents=True, exist_ok=True)
    pd.DataFrame([(r[2], r[3]) for r in rows], columns=["label", "value"]).to_csv(WORK / "values" / f"{u}.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chapter", default="")
    ap.add_argument("--appendix", default="")
    a = ap.parse_args()
    units = [f"chapter_{c}" for c in a.chapter.split(",") if c] + [f"appendix_{x.upper()}" for x in a.appendix.split(",") if x]
    for u in units or list(UNITS):
        run_unit(u)


if __name__ == "__main__":
    main()
