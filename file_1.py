import csv
import datetime
import hashlib
import html
import io
import json
import math
import os
import re
import subprocess
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

DATA = Path("/home/USER/projects/Thesis/repo_final_work_2026-12-23/DATA")
WORK = Path("/home/USER/projects/Thesis/repo_final_work_2026-12-23/WORK")

AFFECTED = []
DEAD = ["hjres58-106", "hjres124-113", "hr853-106", "hr4271-106"]
K = ["bill_id", "section_key"]
PC = ["client_name", "section_key", "strength", "amend", "unclear"]
SEP = "||"
PRINTS = DATA / "billtext"
CONGRESSES = list(range(104, 119))
YEA, NAY = {1, 2, 3}, {4, 5, 6}
MINORITY_YEA_BIPARTISAN = 0.38
_PASSAGE = ["on passage", "passage of the bill", "on the joint resolution", "joint resolution defeated",
            "conference report", "overriding the veto", "over the veto", "suspend the rules and pass",
            "concur in senate amendment", "concur in the senate amendment", "concurring in the senate"]
_CLOTURE = ["cloture", "motion to proceed"]
TARGET = {"bipartisan-passed": 30, "contested-passed": 30, "contested-failed": 30}
CASE_STUDY = "hr3684-117"
FORCE_INCLUDE_CASE_STUDY = True
UNSCORED_DEVIATION_FILL = -1
DRAW_SORT_KEYS = ["dev_rank", "n_filings"]
_PASS = ["on passage", "passage of the bill", "on the joint resolution", "suspend the rules and pass",
         "concur in senate amendment", "concur in the senate amendment"]
_CLOT = ["cloture", "motion to proceed"]
_EXCLUDE = ["recommit", "table", "amendment", "previous question", "instruct", "adjourn"]
SPLIT_FRACTION_FIT = 0.5
VARIANTS = {
    "V1_nominate": ["x1_nominate"],
    "V2_nominate_party": ["x1_nominate", "x2_party"],
    "V3_nominate_party_homog": ["x1_nominate", "x2_party", "x3_party_x_homogeneity"],
}
SPLIT_SEED = 42
RW_ALPHA = 0.05
RW_DRIFT_MIN_CONGRESSES = 2
PREDICT_THRESHOLD = 0.5
RIDGE_L2 = 1e-8
CARRIED_VARIANT = "V2_nominate_party"
FAILED_SCOPE = "decisive_failed_vote_only"
_EPS = 1e-12
VV = DATA / "voteview"


# USED IN CHAPTER 4 SECTION The Deviation Index
# USED IN CHAPTER 4 SECTION The Ninety Bill Sample
def scan_filing_counts():
    billre = re.compile(r"\b([a-z]+)(\d+)-(\d+)\b")
    seen = defaultdict(set)
    for ch in pd.read_csv(DATA / "lobbyview/lobbyview_issue_text/lobbyview_issue_text.csv", usecols=["report_uuid", "bill_id_agg"], dtype=str,
                          chunksize=300_000, on_bad_lines="skip", engine="c"):
        ch = ch.dropna(subset=["bill_id_agg"])
        for ru, agg in zip(ch.report_uuid.values, ch.bill_id_agg.values):
            for m in billre.finditer(agg.lower()):
                cong = int(m.group(3))
                if 104 <= cong <= 118:
                    seen[f"{m.group(1)}{m.group(2)}-{m.group(3)}"].add(ru)
    recs = []
    for bid, rs in seen.items():
        m = billre.match(bid)
        recs.append(dict(bill_id=bid, bill_type=m.group(1), bill_number=int(m.group(2)), congress=int(m.group(3)), n_filings=len(rs)))
    return pd.DataFrame(recs).sort_values("n_filings", ascending=False)


def oc_cut(x, y):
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


def normbill(s):
    return re.sub(r"[^A-Z0-9]", "", str(s).upper())


def bill_tokens(legislation):
    s = re.sub(r"[^A-Z0-9]", "", str(legislation).upper())
    s = re.sub(r"HJR(?!ES)", "HJRES", s)
    s = re.sub(r"SJR(?!ES)", "SJRES", s)
    s = re.sub(r"HCR(?!ES)", "HCONRES", s)
    s = re.sub(r"SCR(?!ES)", "SCONRES", s)
    return [p + n for p, n in re.findall(r"(HJRES|SJRES|HCONRES|SCONRES|HRES|SRES|HR|S)(\d+)", s)]


def vote_type(q):
    ql = str(q).lower()
    if any(p in ql for p in _PASSAGE):
        return "passage"
    if any(p in ql for p in _CLOTURE):
        return "cloture"
    if "amendment" in ql:
        return "amendment"
    return "procedural"


def _bill_id_from_tokens(toks, congress):
    return f"{toks[0].lower()}-{congress}" if toks else ""


def universe_load(with_votes=True):
    aps = pd.read_csv(DATA / "aps_significant_legislation.csv", encoding="latin-1", low_memory=False)
    u = aps[(aps.congress.isin(CONGRESSES)) & (aps.include_in_analysis == 1)].copy()
    u["bill_tokens"] = u.legislation.map(bill_tokens)
    u["bill_number"] = u.bill_tokens.map(lambda t: "/".join(t) if t else "")
    u["passed"] = u.passedfailedvetoed.isin(["Passed", "Overridden"])
    u["catalogue"] = "APS"
    u["bill_id"] = [_bill_id_from_tokens(t, c) for t, c in zip(u.bill_tokens, u.congress)]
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
    rc = pd.read_csv(VV / "HSall_rollcalls.csv", low_memory=False)
    rc = rc[rc.congress.isin(CONGRESSES)].copy()
    rc["bn"] = rc.bill_number.map(normbill)
    rc["dt"] = pd.to_datetime(rc["date"], errors="coerce")
    mem = pd.read_csv(VV / "HSall_members.csv", low_memory=False)
    memc = {c: {"dim1": dict(zip(g.icpsr, g.nominate_dim1)), "party": dict(zip(g.icpsr, g.party_code))}
            for c, g in mem[mem.congress.isin(CONGRESSES)].groupby("congress")}
    votes = {}
    for c in (CONGRESSES if with_votes else []):
        for ch, code in [("House", "H"), ("Senate", "S")]:
            v = pd.read_csv(VV / f"{code}{c}_votes.csv", low_memory=False, usecols=["chamber", "rollnumber", "icpsr", "cast_code"])
            votes[(c, ch)] = {rn: g for rn, g in v.groupby("rollnumber")}
    return u, rc, memc, votes


# USED IN CHAPTER 4 SECTION Congressional Votes and The Bill Population
def universe_features():
    u, rc, memc, votes = universe_load()
    rows = []
    for b in u.itertuples():
        brc = rc[(rc.congress == b.congress) & (rc.bn.isin(b.bill_tokens))]
        rec = {"id": b.id, "bill_id": b.bill_id, "catalogue": b.catalogue,
               "congress": b.congress, "billname": b.billname, "bill_number": b.bill_number,
               "category_topic": b.category, "passed": bool(b.passed), "outcome_raw": b.passedfailedvetoed,
               "matched_rollcalls": int(len(brc))}
        if not len(brc):
            rows.append({**rec, "deviation": np.nan, "n_rollcalls_scored": 0, "decisive_basis": "no_rollcall",
                         "category": "uncategorized"})
            continue
        d1 = memc.get(b.congress, {}).get("dim1", {})
        pty = memc.get(b.congress, {}).get("party", {})
        info, tot_correct, tot_n = [], 0, 0
        for r in brc.itertuples():
            g = votes.get((b.congress, r.chamber), {}).get(r.rollnumber)
            if g is None:
                continue
            sub = pd.DataFrame({"icpsr": g.icpsr,
                                "vote": g.cast_code.map(lambda c: 1 if c in YEA else (0 if c in NAY else np.nan))}).dropna()
            sub["d1"] = sub.icpsr.map(d1)
            sub["party"] = sub.icpsr.map(pty)
            y = sub.dropna(subset=["d1"]).vote.to_numpy().astype(int)
            x = sub.dropna(subset=["d1"]).d1.to_numpy()
            n, nyea = len(y), int(y.sum()) if len(y) else 0
            dev_rc = None
            if n and 0 < nyea < n:
                best, _, _, _ = oc_cut(x, y)
                tot_correct += best
                tot_n += n
                dev_rc = 1 - best / n
            info.append({"dt": r.dt, "chamber": r.chamber, "type": vote_type(r.vote_question),
                         "q": r.vote_question, "dev": dev_rc, "sub": sub})
        overall = 1 - tot_correct / tot_n if tot_n else np.nan
        passages = [i for i in info if i["type"] == "passage"]
        clotures = [i for i in info if i["type"] == "cloture"]
        if passages:
            dec, basis = max(passages, key=lambda i: (pd.notna(i["dt"]), i["dt"])), "passage"
        elif clotures:
            dec, basis = max(clotures, key=lambda i: (pd.notna(i["dt"]), i["dt"])), "cloture_fallback"
        else:
            dec, basis = None, "none"
        pct_d = pct_r = margin = np.nan
        bipartisan = None
        passage_dev = np.nan
        dec_q = None

        def split(sub):
            dd, rr = sub[sub.party == 100], sub[sub.party == 200]
            pd_ = float(dd.vote.mean()) if len(dd) else np.nan
            pr_ = float(rr.vote.mean()) if len(rr) else np.nan
            return pd_, pr_

        by_ch = {}
        for i in [x for x in info if x["type"] in ("passage", "cloture")]:
            ch = i["chamber"]
            if ch not in by_ch or (pd.notna(i["dt"]) and (by_ch[ch]["dt"] is pd.NaT or pd.isna(by_ch[ch]["dt"]) or i["dt"] >= by_ch[ch]["dt"])):
                by_ch[ch] = i
        chamber_bip, minority_yeas = [], []
        for ch, i in by_ch.items():
            pd_, pr_ = split(i["sub"])
            if not (np.isnan(pd_) or np.isnan(pr_)):
                minority_yeas.append(min(pd_, pr_))
                chamber_bip.append(min(pd_, pr_) >= MINORITY_YEA_BIPARTISAN)
        max_minority_yea = round(max(minority_yeas), 4) if minority_yeas else np.nan
        if chamber_bip:
            bipartisan = bool(any(chamber_bip))
        if dec is not None:
            s, dec_q = dec["sub"], dec["q"]
            pct_d, pct_r = split(s)
            pct_d = round(pct_d, 3) if not np.isnan(pct_d) else np.nan
            pct_r = round(pct_r, 3) if not np.isnan(pct_r) else np.nan
            margin = int(s.vote.sum()) - int((s.vote == 0).sum())
            passage_dev = round(dec["dev"], 4) if dec["dev"] is not None else 0.0
        amend = [i["dev"] for i in info if i["type"] == "amendment" and i["dev"] is not None]
        amend_dev = round(float(np.mean(amend)), 4) if amend else np.nan
        if bipartisan is None:
            cat = "uncategorized"
        elif b.passed and bipartisan:
            cat = "bipartisan-passed"
        elif b.passed and not bipartisan:
            cat = "contested-passed"
        elif (not b.passed) and bipartisan:
            cat = "bipartisan-failed"
        else:
            cat = "contested-failed"
        rows.append({**rec, "deviation": round(overall, 4) if not np.isnan(overall) else np.nan,
                     "n_rollcalls_scored": int(sum(1 for i in info if i["dev"] is not None)),
                     "decisive_basis": basis, "decisive_vote_question": dec_q,
                     "pct_D_yea": pct_d, "pct_R_yea": pct_r, "passage_margin": margin,
                     "max_minority_yea": max_minority_yea,
                     "bipartisan": bipartisan, "category": cat,
                     "passage_dev": passage_dev, "amend_dev": amend_dev})
    return pd.DataFrame(rows)


def _vt(q):
    ql = str(q).lower()
    if any(e in ql for e in _EXCLUDE):
        return "other"
    if any(p in ql for p in _PASS):
        return "passage"
    if any(p in ql for p in _CLOT):
        return "cloture"
    return "other"


# USED IN CHAPTER 4 SECTION Congressional Votes and The Bill Population
def failed_pool():
    rc = pd.read_csv(VV / "HSall_rollcalls.csv", low_memory=False)
    rc = rc[rc.congress.isin(CONGRESSES) & rc.bill_number.notna()].copy()
    rc["vt"] = rc.vote_question.map(_vt)
    rc["dt"] = pd.to_datetime(rc["date"], errors="coerce")
    rc["failed"] = rc.vote_result.astype(str).str.contains("Fail|Reject|Defeat|Not Agreed", case=False, na=False)
    rc["bn"] = rc.bill_number.map(normbill)
    pc = rc[rc.vt.isin(["passage", "cloture"])]
    passed_keys = set(zip(pc[~pc.failed & pc.vote_result.astype(str).str.contains("Pass", na=False)].congress,
                          pc[~pc.failed & pc.vote_result.astype(str).str.contains("Pass", na=False)].bn))
    failed = pc[pc.failed].copy()
    mem = pd.read_csv(VV / "HSall_members.csv", low_memory=False)
    memp = {c: dict(zip(g.icpsr, g.party_code)) for c, g in mem[mem.congress.isin(CONGRESSES)].groupby("congress")}
    memd = {c: dict(zip(g.icpsr, g.nominate_dim1)) for c, g in mem[mem.congress.isin(CONGRESSES)].groupby("congress")}
    vcache = {}

    def vg(cong, ch, rn):
        key = (cong, ch)
        if key not in vcache:
            code = "H" if ch == "House" else "S"
            try:
                v = pd.read_csv(VV / f"{code}{cong}_votes.csv", low_memory=False, usecols=["rollnumber", "icpsr", "cast_code"])
                vcache[key] = {r: g for r, g in v.groupby("rollnumber")}
            except Exception:
                vcache[key] = {}
        return vcache[key].get(rn)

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
        vote = v.cast_code.map(lambda c: 1 if c in YEA else (0 if c in NAY else np.nan))
        party = v.icpsr.map(memp.get(cong, {}))
        sub = pd.DataFrame({"vote": vote, "party": party}).dropna()
        dd, rr = sub[sub.party == 100], sub[sub.party == 200]
        pd_ = float(dd.vote.mean()) if len(dd) else np.nan
        pr_ = float(rr.vote.mean()) if len(rr) else np.nan
        if np.isnan(pd_) or np.isnan(pr_):
            continue
        bip = min(pd_, pr_) >= MINORITY_YEA_BIPARTISAN
        d1map = memd.get(cong, {})
        vv = pd.DataFrame({"vote": vote, "d1": v.icpsr.map(d1map)}).dropna()
        deviation = np.nan
        if len(vv) and 0 < int(vv.vote.sum()) < len(vv):
            best, _, _, _ = oc_cut(vv.d1.to_numpy(), vv.vote.to_numpy().astype(int))
            deviation = round(1 - best / len(vv), 4)
        toks = re.findall(r"(HJRES|SJRES|HCONRES|SCONRES|HRES|SRES|HR|S)(\d+)", bn)
        bill_id = f"{(toks[0][0]+toks[0][1]).lower()}-{cong}" if toks else ""
        rows.append({"bill_id": bill_id, "congress": int(cong), "billname": dec.vote_question,
                     "category": "bipartisan-failed" if bip else "contested-failed",
                     "catalogue": "failed_floor", "deviation": deviation,
                     "pct_D_yea": round(pd_, 3), "pct_R_yea": round(pr_, 3),
                     "decisive_basis": basis, "outcome_raw": "Failed",
                     "chamber": dec.chamber, "rollnumber": int(dec.rollnumber)})
    return pd.DataFrame(rows)


def _member_tables():
    hs = pd.read_csv(VV / "HSall_members.csv", low_memory=False)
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


def _vote_loader():
    cache = {}

    def vg(cong, ch, rn):
        key = (cong, ch)
        if key not in cache:
            code = "H" if ch == "House" else "S"
            try:
                v = pd.read_csv(VV / f"{code}{cong}_votes.csv", low_memory=False, usecols=["rollnumber", "icpsr", "cast_code"])
                cache[key] = {r: g for r, g in v.groupby("rollnumber")}
            except Exception:
                cache[key] = {}
        return cache[key].get(rn)

    return vg


def _score_rollcall(g, cong, chamber, T):
    d1m, ptm, stm = T["dim1"].get(cong, {}), T["party"].get(cong, {}), T["state"].get(cong, {})
    icpsr = g.icpsr.to_numpy()
    y = g.cast_code.map(lambda c: 1 if c in YEA else (0 if c in NAY else np.nan)).to_numpy()
    d1 = np.array([d1m.get(i, np.nan) for i in icpsr])
    keep = ~(np.isnan(y) | np.isnan(d1))
    icpsr, y, d1 = icpsr[keep], y[keep].astype(int), d1[keep]
    n = len(y)
    if n == 0 or y.sum() == 0 or y.sum() == n:
        return None
    best, _, cut, pol = oc_cut(d1, y)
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


def _assemble(T, vg, fp):
    rc = pd.read_csv(VV / "HSall_rollcalls.csv", low_memory=False)
    rc = rc[rc.congress.isin(CONGRESSES)].copy()
    rc["bn"] = rc.bill_number.map(normbill)
    u = pd.read_csv(WORK / "universe_features.csv")
    u = u[u.bill_id.notna() & (u.bill_id != "")].drop_duplicates("bill_id")
    bills, recs = {}, {}
    for b in u.itertuples():
        toks = [normbill(t) for t in str(b.bill_number).split("/") if t and t != "nan"]
        bills[b.bill_id] = {"bill_id": b.bill_id, "congress": int(b.congress), "category": b.category, "deviation_old": b.deviation,
                            "scope": "all_matched_rollcalls", "pool": "passed_universe"}
        recs[b.bill_id] = []
        if not toks or not b.matched_rollcalls:
            continue
        brc = rc[(rc.congress == b.congress) & (rc.bn.isin(toks))]
        for r in brc.itertuples():
            g = vg(b.congress, r.chamber, r.rollnumber)
            if g is None:
                continue
            sc = _score_rollcall(g, b.congress, r.chamber, T)
            if sc is not None:
                recs[b.bill_id].append(sc)
    fp = fp[fp.bill_id != ""].drop_duplicates("bill_id")
    for b in fp.itertuples():
        bills[b.bill_id] = {"bill_id": b.bill_id, "congress": int(b.congress), "category": b.category, "deviation_old": b.deviation,
                            "scope": FAILED_SCOPE, "pool": "failed_floor"}
        recs[b.bill_id] = []
        g = vg(b.congress, b.chamber, b.rollnumber)
        if g is None:
            continue
        sc = _score_rollcall(g, int(b.congress), b.chamber, T)
        if sc is not None:
            recs[b.bill_id].append(sc)
    return bills, recs


def _fit_logit(X, y, ridge=RIDGE_L2, max_iter=100, tol=1e-10):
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


def _predict(X, beta):
    eta = np.clip(np.asarray(X, float) @ beta, -30, 30)
    return 1.0 / (1.0 + np.exp(-eta))


def _metrics(p, y):
    p = np.clip(p, _EPS, 1 - _EPS)
    y = np.asarray(y, float)
    p_act = np.where(y == 1, p, 1 - p)
    return {
        "accuracy": float(((p >= PREDICT_THRESHOLD).astype(float) == y).mean()),
        "gmp": float(np.exp(np.mean(np.log(p_act)))),
        "log_loss": float(-np.mean(np.log(p_act))),
        "brier": float(np.mean((p - y) ** 2)),
        "error_rate": float(((p >= PREDICT_THRESHOLD).astype(float) != y).mean()),
        "n_votes": int(len(y)),
    }


# USED IN CHAPTER 4 SECTION The Final Model
# USED IN CHAPTER 4 SECTION The Deviation Index
# USED IN APPENDIX D SECTION Vote Filter and Deviation Index
def deviation_index(fp):
    T = _member_tables()
    vg = _vote_loader()
    bills, recs = _assemble(T, vg, fp)
    ids = sorted(bills.keys())
    rng = np.random.default_rng(SPLIT_SEED)
    perm = rng.permutation(len(ids))
    n_fit = int(len(ids) * SPLIT_FRACTION_FIT)
    fit_ids = {ids[i] for i in perm[:n_fit]}
    held_ids = {ids[i] for i in perm[n_fit:]}

    def _pool(id_set):
        Xs, ys = [], []
        for bid in id_set:
            for r in recs[bid]:
                Xs.append(r["X"])
                ys.append(r["y"])
        if not Xs:
            return np.zeros((0, 3)), np.zeros(0)
        return np.vstack(Xs), np.concatenate(ys)

    Xf, yf = _pool(fit_ids)
    Xh, yh = _pool(held_ids)
    cols = {"x1_nominate": 0, "x2_party": 1, "x3_party_x_homogeneity": 2}
    comparison, betas = [], {}
    for vname, terms in VARIANTS.items():
        ci = [cols[t] for t in terms]
        beta, n_iter = _fit_logit(Xf[:, ci], yf)
        betas[vname] = (beta, ci)
        mf = _metrics(_predict(Xf[:, ci], beta), yf)
        mh = _metrics(_predict(Xh[:, ci], beta), yh)
        comparison.append({"variant": vname, "terms": "+".join(terms), "n_iter": n_iter,
                           "coef_x1_nominate": round(float(beta[0]), 6),
                           "coef_x2_party": round(float(beta[1]), 6) if len(beta) > 1 else None,
                           "coef_x3_party_x_homogeneity": round(float(beta[2]), 6) if len(beta) > 2 else None,
                           "fit_accuracy": round(mf["accuracy"], 4), "fit_log_loss": round(mf["log_loss"], 6),
                           "heldout_accuracy": round(mh["accuracy"], 4), "heldout_gmp": round(mh["gmp"], 4),
                           "heldout_log_loss": round(mh["log_loss"], 6), "heldout_brier": round(mh["brier"], 6),
                           "heldout_error_rate": round(mh["error_rate"], 4),
                           "n_fit_votes": mf["n_votes"], "n_heldout_votes": mh["n_votes"]})
    beta_w, ci_w = betas[CARRIED_VARIANT]
    rows = []
    for bid in ids:
        n_votes = n_rc = n_dep_raw = n_dep_rw = 0
        abs_err_sum = 0.0
        for r in recs[bid]:
            p = _predict(r["X"][:, ci_w], beta_w)
            pred = (p >= PREDICT_THRESHOLD).astype(int)
            dep_raw = pred != r["y"]
            dep_rw = dep_raw & r["rw"]
            n_votes += r["n"]
            n_rc += 1
            n_dep_raw += int(dep_raw.sum())
            n_dep_rw += int(dep_rw.sum())
            abs_err_sum += float(np.abs(r["y"] - p).sum())
        b = bills[bid]
        rows.append({"bill_id": bid, "congress": b["congress"], "category": b["category"], "pool": b["pool"], "scope": b["scope"],
                     "half": "fit" if bid in fit_ids else "heldout", "deviation_old": b["deviation_old"],
                     "magnitude_v2": round(n_dep_rw / n_votes, 6) if n_votes else np.nan,
                     "raw_departure_rate": round(n_dep_raw / n_votes, 6) if n_votes else np.nan,
                     "mean_abs_pred_error": round(abs_err_sum / n_votes, 6) if n_votes else np.nan,
                     "rw_flag": bool(n_dep_rw > 0) if n_votes else False,
                     "n_rollcalls_scored": n_rc, "n_votes_scored": n_votes,
                     "n_departures_raw": n_dep_raw, "n_departures_rw": n_dep_rw})
    idx = pd.DataFrame(rows)
    scored = idx.magnitude_v2.notna()
    ranked = idx[scored].sort_values(["magnitude_v2", "bill_id"], ascending=[False, True]).reset_index()
    rank_map = {bid: i + 1 for i, bid in enumerate(ranked.bill_id)}
    idx["rank"] = idx.bill_id.map(rank_map).astype("Int64")
    idx = idx.sort_values(["rank"], na_position="last")
    return pd.DataFrame(comparison), idx


def draw_order(fp, counts, dev):
    u = pd.read_csv(WORK / "universe_features.csv")
    passed = u[u.category.isin(["bipartisan-passed", "contested-passed"]) & u.bill_id.notna() & (u.bill_id != "")].copy()
    failed = fp[fp.bill_id != ""]
    pool = pd.concat([passed, failed], ignore_index=True)
    pool = pool.merge(counts[["bill_id", "n_filings"]], on="bill_id", how="left")
    pool["n_filings"] = pool["n_filings"].fillna(0).astype(int)
    pool["deviation_insample_oc"] = pool["deviation"]
    pool = pool.drop(columns=["deviation"]).merge(dev[["bill_id", "magnitude_v2"]].rename(columns={"magnitude_v2": "deviation"}), on="bill_id", how="left")
    order = {}
    for cat in TARGET:
        after = pool[(pool.category == cat) & (pool.n_filings >= 1)].copy()
        after["dev_rank"] = after.deviation.fillna(UNSCORED_DEVIATION_FILL)
        order[cat] = after.sort_values(DRAW_SORT_KEYS, ascending=[False, False])
    return order


# USED IN CHAPTER 4 SECTION The Deviation Index
# USED IN CHAPTER 4 SECTION The Ninety Bill Sample
def select_bills(order, dead):
    rows = []
    for cat, k in TARGET.items():
        after = order[cat]
        drawn = after.head(k).copy()
        if FORCE_INCLUDE_CASE_STUDY and cat == "bipartisan-passed" and CASE_STUDY in set(after.bill_id) and CASE_STUDY not in set(drawn.bill_id):
            drawn = pd.concat([drawn.head(k - 1), after[after.bill_id == CASE_STUDY]])
        drawn["draw_category"] = cat
        rows.append(drawn)
    sel = pd.concat(rows, ignore_index=True)
    for b in dead:
        cat = sel.loc[sel.bill_id == b, "draw_category"].iloc[0]
        nxt = order[cat][~order[cat].bill_id.isin(set(sel.bill_id))].head(1).copy()
        nxt["draw_category"] = cat
        sel = pd.concat([sel, nxt], ignore_index=True)
    parts = sel.bill_id.str.extract(r"^([a-z]+)(\d+)-(\d+)$")
    out = pd.DataFrame({"bill_id": sel.bill_id, "congress": parts[2].astype(int), "bill_type": parts[0], "bill_number": parts[1].astype(int),
                        "tier": sel.draw_category, "draw_category": sel.draw_category, "n_filings": sel.n_filings})
    return out

BILLSTATUS = DATA / "billstatus"
BILLSTATUS_CACHE = DATA / "billstatus_cache"
CONGRESS_GOV = DATA / "congressgov"
RULE1_MAJORITY = 0.5
COMPANION_ROLLS = {"hr2654-106": (106, 366), "s3283-106": (106, 1146), "s505-105": (105, 699)}


def population_rollcalls(pop, fp):
    u, rc, _, _ = universe_load(with_votes=False)
    T = u.set_index("bill_id")
    mem = pd.read_csv(VV / "HSall_members.csv", low_memory=False)
    mem = mem[mem.congress.isin(CONGRESSES)]
    pty = {c: dict(zip(g.icpsr, g.party_code)) for c, g in mem.groupby("congress")}
    pres = {c: set(g[g.chamber == "President"].icpsr) for c, g in mem.groupby("congress")}
    votes = {}

    def vg(c, ch, rn):
        k = (c, ch)
        if k not in votes:
            v = pd.read_csv(VV / f"{'H' if ch == 'House' else 'S'}{c}_votes.csv", low_memory=False, usecols=["rollnumber", "icpsr", "cast_code"])
            votes[k] = {r: g for r, g in v.groupby("rollnumber")}
        return votes[k].get(rn)

    rows = []
    for b in pop.itertuples():
        if b.pool == "passed_universe":
            toks = T.loc[b.bill_id, "bill_tokens"]
            c = int(T.loc[b.bill_id, "congress"])
            brc = rc[(rc.congress == c) & (rc.bn.isin(toks))]
        else:
            f = fp[fp.bill_id == b.bill_id].iloc[0]
            c = int(f.congress)
            brc = rc[(rc.congress == c) & (rc.bn == re.sub(r"-\d+$", "", b.bill_id).upper())]
        for r in brc.itertuples():
            g = vg(c, r.chamber, r.rollnumber)
            rec = dict(bill_id=b.bill_id, pool=b.pool, congress=c, chamber=r.chamber, rollnumber=int(r.rollnumber), clerk_rollnumber=r.clerk_rollnumber,
                       session=r.session, date=r.dt.date() if pd.notna(r.dt) else None, vote_question=r.vote_question, vote_result=r.vote_result,
                       vote_desc=r.vote_desc, cur_type=vote_type(r.vote_question))
            if g is not None:
                party = g.icpsr.map(pty[c])
                isp = g.icpsr.isin(pres[c])
                grp = np.where(isp, "P", np.where(party == 100, "D", np.where(party == 200, "R", "O")))
                for G in ["D", "R"]:
                    cc = g.cast_code[grp == G]
                    rec[f"{G}_yea"] = int(cc.isin(YEA).sum())
                    rec[f"{G}_nay"] = int(cc.isin(NAY).sum())
            rows.append(rec)
    return pd.DataFrame(rows)


def billstatus_recorded_votes():
    rows = []
    for f in sorted(BILLSTATUS_CACHE.glob("BILLSTATUS-*.xml")):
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


def billstatus_actions():
    rows = []
    for f in sorted(BILLSTATUS.glob("BILLSTATUS-*.xml")):
        m = re.match(r"BILLSTATUS-(\d+)([a-z]+)(\d+)\.xml", f.name)
        b = f"{m.group(2)}{int(m.group(3))}-{int(m.group(1))}"
        acts = ET.parse(f).getroot().find("bill").find("actions")
        for it in (acts.findall("item") if acts is not None else []):
            rows.append(dict(bill_id=b, date=it.findtext("actionDate"), text=(it.findtext("text") or "").strip()))
    for f in sorted(CONGRESS_GOV.glob("*.json")):
        for it in json.load(open(f))["actions"]:
            rows.append(dict(bill_id=f.stem, date=it.get("actionDate"), text=(it.get("text") or "").strip()))
    return pd.DataFrame(rows).astype(str)


_PROC = re.compile(r"recommit|instruct|table|reconsider|adjourn|attendance|ruling of the chair|decision of the chair|point of order|"
                   r"committee rise|clos(e|ing) (portions|conference)|close conference|go to conference|discharge|consideration|consider the bill|"
                   r"motion to strike|motion to amend|previous question|article|motion for|motion to commit", re.I)
_CONCUR = re.compile(r"concur(?!rent)|agree(ing)?( to| with)? (the )?senate (amendment|adt|amdt)|senate (adt|amdt) to house|agree to senate", re.I)
_INITIAL = re.compile(r"^on passage|passage of the bill|suspend the rules and pass|^on the joint resolution$|joint resolution defeated", re.I)
_SM_PROC = re.compile(r"waive|table|to commit|suspend rule|instruct|insist|motion to disagree|point of order|proceed|cloture", re.I)
_SM_CONCUR = re.compile(r"concur|(agreed|agree) (to|in) (the )?house amendment|agreed to house amendment|receded", re.I)
_TITLE = re.compile(r"^(a bill|an act|a joint resolution|an original|making |a concurrent resolution)", re.I)
PASS_ST, CLOT_ST = {"initial", "concur", "conference", "override"}, {"cloture", "proceed"}


def stage_of(row):
    q = str(row.vote_question).strip()
    ql = q.lower()
    if row.chamber == "Senate" and ql == "on the motion":
        t = row.bs_text if isinstance(row.bs_text, str) else None
        if t is not None:
            tl = t.lower()
            if tl.startswith("senate disagreed to the") and "concur" in tl:
                return "concur"
            if _SM_PROC.search(tl.split(" by yea-nay")[0]) and not tl.startswith("senate concurred") and not tl.startswith("senate agreed"):
                if "concur" in tl and "motion by senator" in tl:
                    return "concur"
                return "procedural"
            if _SM_CONCUR.search(tl):
                return "concur"
            return "procedural"
        if _TITLE.match(str(row.vote_desc)) and "Agreed" in str(row.vote_result):
            return "concur"
        return "procedural"
    if "veto" in ql or "objections of the president" in ql:
        return "override"
    if _PROC.search(ql):
        return "procedural"
    if "conference report" in ql:
        return "conference"
    if "cloture" in ql:
        return "cloture"
    if "motion to proceed" in ql:
        return "proceed"
    if _CONCUR.search(ql):
        return "concur"
    if _INITIAL.search(ql):
        return "initial"
    if row.bill_type in ("hres", "sres", "hconres", "sconres", "hjres", "sjres") and ql in ("on agreeing to the resolution", "on the concurrent resolution", "on the resolution"):
        return "initial"
    if "amendment" in ql:
        return "amendment"
    return "procedural"


def final_votes(r, bs):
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
    r["stage"] = [stage_of(x) for x in r.itertuples()]
    r["failed_vote"] = r.vote_result.astype(str).str.contains("Fail|Reject|Defeat|Not Agreed", case=False, na=False)

    def pick_last(g):
        g = g.sort_values(["d", "rollnumber"])
        return g.iloc[-1] if len(g) else None

    cols = ["bill_id", "pool", "chamber", "rollnumber", "date", "vote_question", "stage", "D_yea", "D_nay", "R_yea", "R_nay"]
    rows = []
    for b, gb in r[r.pool == "passed_universe"].groupby("bill_id"):
        for ch, g in gb.groupby("chamber"):
            x = pick_last(g[g.stage.isin(PASS_ST | CLOT_ST)])
            if x is not None:
                rows.append(x[cols])
    for b, gb in r[r.pool == "failed_floor"].groupby("bill_id"):
        fv = gb[gb.failed_vote]
        p = fv[fv.stage.isin(PASS_ST)]
        x = pick_last(p) if len(p) else pick_last(fv[fv.stage.isin(CLOT_ST)])
        if x is not None:
            rows.append(x[cols])
    return pd.DataFrame(rows).reset_index(drop=True)


def _low(dy, dn, ry, rn):
    pD = dy / (dy + dn) if dy + dn else np.nan
    pR = ry / (ry + rn) if ry + rn else np.nan
    return np.nan if (np.isnan(pD) or np.isnan(pR)) else min(pD, pR)


def _house_party_tally(cong, rolls, cache, pty):
    if cong not in cache:
        cache[cong] = pd.read_csv(VV / f"H{cong}_votes.csv", usecols=["rollnumber", "icpsr", "cast_code"])
    v = cache[cong]
    v = v[v.rollnumber.isin(rolls)].copy()
    v["p"] = v.icpsr.map(pty[cong])
    return {f"{n}_{k}": int(((v.p == p) & v.cast_code.isin(c)).sum()) for n, p in (("D", 100), ("R", 200)) for k, c in (("yea", YEA), ("nay", NAY))}


_TYPE = [(r"H\.?\s?J\.?\s?RES\.?", "hjres"), (r"S\.?\s?J\.?\s?RES\.?", "sjres"), (r"H\.?\s?CON\.?\s?RES\.?", "hconres"),
         (r"S\.?\s?CON\.?\s?RES\.?", "sconres"), (r"H\.?\s?RES\.?", "hres"), (r"S\.?\s?RES\.?", "sres"), (r"H\.?\s?R\.?", "hr"), (r"S\.?", "s")]
_BILLRE = re.compile(r"(?<![A-Z.])(" + "|".join(t for t, _ in _TYPE) + r")\s*(\d{1,5})\b", re.I)
_FINAL_ACT = re.compile(r"considered (as )?passed|is considered passed|considered to have (agreed|passed|concurred)|"
                        r"agreed to (the )?senate amendments?|concurred? in the senate amendment|senate amendments? .{0,60}considered as agreed|"
                        r"motion that the house concur.{0,120}is adopted|conference report .{0,40}considered (as )?adopted|"
                        r"took from the speaker.s table .{0,120}agreed to the senate amendment|considered passed house", re.I)
_PROC_ACT = re.compile(r"order of procedure|amendment printed|considered as the original bill|appended|added as new matter|"
                       r"divided into portions|considered as read|general debate", re.I)


def _bills_named(text, cong):
    out = []
    for m in _BILLRE.finditer(str(text)):
        t = m.group(1).upper()
        nm = next((n for p, n in _TYPE if re.fullmatch(p, t.strip())), None)
        if nm:
            out.append(f"{nm}{int(m.group(2))}-{cong}")
    return out


def _hres_role(text):
    t = str(text).lower()
    if re.search(r"concurrence (by the house )?(in|to|with) (the )?senate amendment|senate amendments? .{0,80}(is|are) (hereby |considered (as )?)?(agreed|concurred)", t):
        return "final_concurrence"
    if re.search(r"(deemed|considered) (to have been |as )?(passed|adopted)|hereby (passed|adopted)|providing for (the )?passage of", t):
        return "final_passage"
    if re.search(r"consideration of|question of consideration|consider the resolution", t):
        return "rule_consideration"
    return "other"


def hres_final_steps(pop, fv):
    POP = set(pop.bill_id)
    rc = pd.read_csv(VV / "HSall_rollcalls.csv", low_memory=False)
    rc = rc[rc.congress.isin(CONGRESSES) & (rc.chamber == "House")].copy()
    hres = rc[rc.bill_number.astype(str).str.upper().str.startswith("HRES")].copy()
    rows = []
    for r in hres.itertuples():
        txt = f"{r.vote_desc} || {r.dtl_desc}"
        for b in sorted(set(x for x in _bills_named(txt, r.congress) if x in POP)):
            rows.append(dict(bill_id=b, congress=r.congress, rollnumber=r.rollnumber, date=r.date, hres=r.bill_number, role=_hres_role(txt)))
    H = pd.DataFrame(rows)
    F = H[H.role.str.startswith("final")].copy()
    fh = fv[fv.chamber == "House"].copy()
    fh["date"] = pd.to_datetime(fh.date)
    own_last = fh.sort_values("date").groupby("bill_id").last()[["rollnumber", "date"]]
    A = billstatus_actions()
    A = A[A.bill_id.isin(POP)].drop_duplicates(["bill_id", "date", "text"])
    hre = re.compile(r"H\.\s?Res\.?\s?(\d+)", re.I)
    brows = []
    for r in A.itertuples():
        t = str(r.text)
        for hn in sorted(set(int(m.group(1)) for m in hre.finditer(t))):
            cong = int(r.bill_id.rsplit("-", 1)[1])
            c = hres[(hres.congress == cong) & (hres.bill_number.astype(str).str.upper() == f"HRES{hn}")]
            adv = c[c.vote_question.astype(str).str.contains(r"agreeing to the resolution|suspend the rules and agree|suspend the rules and pass", case=False, regex=True)].sort_values("rollnumber").tail(1)
            final = bool(_FINAL_ACT.search(t)) and not _PROC_ACT.search(t) and re.search(r"pursuant|provisions of", t, re.I) is not None
            brows.append(dict(bill_id=r.bill_id, date=r.date, hres=f"HRES{hn}", final_step_action=final,
                              title_only=bool(re.search(r"amendment to the title", t, re.I)) and not re.search(r"to the text|amendments? numbered|with an? amendment", t, re.I),
                              action=t[:500], adoption_roll=int(adv.rollnumber.iloc[0]) if len(adv) else None,
                              adoption_date=adv.date.iloc[0] if len(adv) else None))
    BA = pd.DataFrame(brows).drop_duplicates(["bill_id", "hres", "action"])
    BF = BA[BA.final_step_action].copy()
    vv = F.sort_values("date").groupby("bill_id").last()
    mem = pd.read_csv(VV / "HSall_members.csv", low_memory=False)
    mem = mem[mem.congress.isin(CONGRESSES) & (mem.chamber == "House")]
    pty = {c: dict(zip(g.icpsr, g.party_code)) for c, g in mem.groupby("congress")}
    cache, out = {}, []
    for b in sorted(set(BF.bill_id) | set(F.bill_id)):
        bs = BF[BF.bill_id == b].sort_values("date")
        if b in vv.index:
            v = vv.loc[b]
            hr_, roll, dte = v.hres, int(v.rollnumber), v.date
        else:
            x = bs.iloc[-1]
            hr_ = x.hres
            if pd.notna(x.adoption_roll):
                roll, dte = int(x.adoption_roll), x.adoption_date
            else:
                roll, dte = None, x.date
        o = own_last.loc[b] if b in own_last.index else None
        later = roll is not None and (o is None or pd.Timestamp(dte) > o.date)
        title_only = bool(len(bs)) and bool(bs.title_only.all())
        if later and not title_only:
            rec = dict(bill_id=b, chamber="House", rollnumber=roll, date=dte, vote_question=f"{hr_} final step", source="H.Res. final step")
            rec.update(_house_party_tally(int(b.rsplit("-", 1)[1]), [roll], cache, pty))
            out.append(rec)
    return pd.DataFrame(out)


def companion_votes():
    mem = pd.read_csv(VV / "HSall_members.csv", low_memory=False)
    mem = mem[mem.chamber == "House"]
    pty = {c: dict(zip(g.icpsr, g.party_code)) for c, g in mem[mem.congress.isin(CONGRESSES)].groupby("congress")}
    cache, rows = {}, []
    for b, (cong, roll) in COMPANION_ROLLS.items():
        rec = dict(bill_id=b, chamber="House", rollnumber=roll, date="", vote_question="companion bill roll call", source="companion")
        rec.update(_house_party_tally(cong, [roll], cache, pty))
        rows.append(rec)
    return pd.DataFrame(rows)


# USED IN CHAPTER 4 SECTION Bill Categories
# USED IN CHAPTER 4 SECTION The Deviation Index
def final_vote_categories(fp):
    dev = pd.read_csv(WORK / "deviation_index.csv")
    uf = pd.read_csv(WORK / "universe_features.csv")
    pop = dev[["bill_id", "pool"]].copy()
    passed = uf[uf.bill_id.notna()].drop_duplicates("bill_id").set_index("bill_id").passed.to_dict()
    pop["passed"] = [bool(passed.get(b, False)) if p == "passed_universe" else False for b, p in zip(pop.bill_id, pop.pool)]
    fv = final_votes(population_rollcalls(pop, fp), billstatus_recorded_votes())
    fv["source"] = "final vote"
    add = pd.concat([hres_final_steps(pop, fv), companion_votes()], ignore_index=True)
    rows = fv[~(fv.bill_id.isin(set(add.bill_id)) & (fv.chamber == "House"))]
    rows = pd.concat([rows, add], ignore_index=True).sort_values(["bill_id", "chamber"], kind="stable").reset_index(drop=True)
    rows["low"] = [_low(a, b, c, d) for a, b, c, d in zip(rows.D_yea, rows.D_nay, rows.R_yea, rows.R_nay)]
    rows = rows[["bill_id", "chamber", "rollnumber", "date", "vote_question", "source", "D_yea", "D_nay", "R_yea", "R_nay", "low"]]
    max_low = rows.dropna(subset=["low"]).groupby("bill_id").low.max()
    pop["max_low"] = pop.bill_id.map(max_low)
    pop["category"] = [("uncategorized" if pd.isna(m) else ("bipartisan-" if m > RULE1_MAJORITY + _EPS else "contested-") + ("passed" if p else "failed"))
                       for m, p in zip(pop.max_low, pop.passed)]
    return rows, pop


TL_MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
TL_DATE_RE = re.compile(rf"\b({TL_MONTHS})\s+(\d{{1,2}}),\s+(\d{{4}})\b")
TL_ACTION_KEYS = [
    ("introduced", r"introduced the following|introduced|Introduced in"),
    ("reported", r"Reported|reported (?:adversely|favorably|with|without|the following|an original|by)|Committed to the Committee of the Whole"),
    ("received", r"Received|Read twice|Read the first time|read twice"),
    ("calendar", r"(?i:placed on the calendar)|Ordered to be placed on the calendar"),
    ("passed", r"Resolved, That the bill|Resolved, That the joint resolution|Amendment: That the bill|Amendment: That the joint|do pass|passed the Senate|passed the House|Passed the"),
    ("referred", r"referred to the Committee|Referred to the Committee"),
]
TL_HEADER_END = re.compile(r"Be it enacted|Be it resolved|Resolved by the|Resolved,\s+That|AMENDMENT:\s+That|Strike all after the enacting clause|That the following sums", re.I)
TL_CHAMBER_LINE = re.compile(r"IN THE (?:HOUSE OF REPRESENTATIVES|SENATE OF THE UNITED STATES)", re.I)


def tl_mkdate(mm):
    try:
        return datetime.datetime.strptime(f"{mm.group(1)} {mm.group(2)} {mm.group(3)}", "%B %d %Y").date()
    except Exception:
        return None


def tl_kind(desc):
    d = desc or ""
    for k, pat in TL_ACTION_KEYS:
        if re.search(pat, d):
            return k
    return "other"


def tl_scan_text_header(head):
    head = re.sub(r"\s+", " ", head)
    m = TL_HEADER_END.search(head)
    if m:
        head = head[: m.start() + 60]
    cm = TL_CHAMBER_LINE.search(head)
    start = cm.start() if cm else 0
    acts = []
    pos = [(m.start(), tl_mkdate(m)) for m in TL_DATE_RE.finditer(head) if m.start() >= start]
    if not pos:
        pos = [(m.start(), tl_mkdate(m)) for m in TL_DATE_RE.finditer(head)]
    for i, (p, d) in enumerate(pos):
        nxt = pos[i + 1][0] if i + 1 < len(pos) else len(head)
        seg = re.sub(r"\s+", " ", head[p:nxt]).strip()
        acts.append({"date": d, "desc": seg[:300], "kind": tl_kind(seg)})
    return acts


def tl_print_header(path):
    raw = path.read_text(errors="ignore")
    if path.suffix == ".xml":
        out = []
        form = raw.split("<legis-body", 1)[0][:60000]
        form_txt = re.sub(r"<[^>]+>", " ", form)
        for mdate in re.finditer(r'<action-date[^>]*?(?:date="(\d{8})")?[^>]*>([^<]*)</action-date>\s*<action-desc>(.*?)</action-desc>', form, flags=re.S):
            d8, dtxt, desc = mdate.group(1), mdate.group(2), re.sub(r"<[^>]+>", " ", mdate.group(3))
            d = None
            if d8:
                d = datetime.date(int(d8[:4]), int(d8[4:6]), int(d8[6:]))
            else:
                mm = TL_DATE_RE.search(dtxt)
                d = tl_mkdate(mm) if mm else None
            out.append({"date": d, "desc": re.sub(r"\s+", " ", desc).strip()[:300], "kind": tl_kind(desc)})
        return out if out else tl_scan_text_header(form_txt)
    txt = re.sub(r"<[^>]+>", "", raw)
    mend = TL_HEADER_END.search(txt[:60000])
    head = txt[: mend.start() + 60] if mend else txt[:20000]
    return tl_scan_text_header(head)


def tl_rc_kind(q):
    q = str(q).lower() if isinstance(q, str) else ""
    if "conference report" in q or "conferees" in q:
        return "conference"
    if "concur" in q:
        return "concur"
    if "cloture" in q or "motion to proceed" in q:
        return "cloture"
    if ("on passage" in q or "passage of the bill" in q or "on the joint resolution" in q or "suspend the rules and pass" in q
            or "on the resolution" in q and "passage" in q):
        return "passage"
    if "recommit" in q:
        return "recommit"
    if "veto" in q:
        return "veto"
    if "amendment" in q:
        return "amendment"
    if "table" in q:
        return "table"
    return "other"


# USED IN CHAPTER 7 SECTION Performance across earlier and later bills
# USED IN APPENDIX H SECTION Performance Across Periods and Alternative Partitions
def terminal_dates(bl, fp):
    bills = list(bl.bill_id)
    vrows = []
    for b in bills:
        d = PRINTS / b
        if not d.exists():
            continue
        for f in sorted(d.iterdir()):
            if f.suffix not in (".xml", ".htm"):
                continue
            dates = [a for a in tl_print_header(f) if a["date"]]
            rec = dict(bill_id=b, version=f.stem, date_introduced=None, date_received=None, date_calendar=None, date_passed=None, date_last=None)
            for a in dates:
                k = a["kind"]
                if k == "introduced" and rec["date_introduced"] is None:
                    rec["date_introduced"] = a["date"]
                elif k == "referred" and rec["date_introduced"] is None:
                    rec["date_introduced"] = a["date"]
                elif k == "received":
                    rec["date_received"] = a["date"] if rec["date_received"] is None else rec["date_received"]
                elif k == "calendar":
                    rec["date_calendar"] = a["date"]
                elif k == "passed":
                    rec["date_passed"] = a["date"]
            if dates:
                rec["date_last"] = max(a["date"] for a in dates)
            vrows.append(rec)
    V = pd.DataFrame(vrows)
    lv = pd.read_csv(DATA / "lobbyview/bills.csv", usecols=["bill_id", "introduced_date"], low_memory=False).drop_duplicates("bill_id").set_index("bill_id")
    rc = pd.read_csv(VV / "HSall_rollcalls.csv", low_memory=False)
    rc = rc[rc.bill_number.notna()].copy()
    rc["bn"] = rc.bill_number.map(normbill)
    rc["dt"] = pd.to_datetime(rc["date"], errors="coerce")
    rc["kind"] = rc.vote_question.map(tl_rc_kind)
    rc["passed"] = rc.vote_result.astype(str).str.contains(r"Passed|Agreed|Confirmed|Invoked", case=False, regex=True) & ~rc.vote_result.astype(str).str.contains("Rejected|Failed|Not", case=False, regex=True)
    rc_idx = rc.set_index(["congress", "chamber", "rollnumber"]).dt
    fpi = fp.drop_duplicates("bill_id").set_index("bill_id")
    cat = bl.set_index("bill_id").draw_category
    out = []
    for b in bills:
        m = re.match(r"([a-z]+)(\d+)-(\d+)$", b)
        typ, num, cong = m.group(1), int(m.group(2)), int(m.group(3))
        orig = "House" if b.startswith("h") else "Senate"
        other = "Senate" if orig == "House" else "House"
        v = V[V.bill_id == b].set_index("version") if len(V) and (V.bill_id == b).any() else pd.DataFrame()

        def vdate(vers, col):
            for vv in vers:
                if vv in v.index and pd.notna(v.loc[vv, col]) and v.loc[vv, col] is not None:
                    return pd.Timestamp(v.loc[vv, col]).date()
            return None
        intro_print = vdate(["ih", "is"], "date_introduced") or vdate(["rh", "rs"], "date_introduced")
        intro_lv = pd.Timestamp(lv.loc[b, "introduced_date"]).date() if b in lv.index and pd.notna(lv.loc[b, "introduced_date"]) else None
        d_intro = intro_lv or intro_print
        other_recv = ["rfs", "rds", "pcs"] if orig == "House" else ["rfh", "rdh", "pch"]
        own_passed_print = ["cps", "es"] if orig == "Senate" else ["cph", "eh"]
        d_received = vdate(other_recv, "date_received") or vdate(other_recv, "date_calendar") or vdate(other_recv, "date_last")
        d_own_passed_print = vdate(own_passed_print[:1], "date_passed") or vdate(own_passed_print[:1], "date_last")
        other_ea = ["eas"] if orig == "House" else ["eah"]
        own_ea = ["eah"] if orig == "House" else ["eas"]
        d_eas = vdate(other_ea, "date_passed") or vdate(other_ea, "date_last")
        d_own_ea = vdate(own_ea, "date_passed") or vdate(own_ea, "date_last")
        sub = rc[(rc.congress == cong) & (rc.bn == normbill(typ.upper() + str(num)))].sort_values("dt")
        r = pd.DataFrame({"date": [x.date() for x in sub.dt], "chamber": sub.chamber.to_numpy(), "kind": sub.kind.to_numpy(), "passed": sub.passed.to_numpy(bool)})

        def first(kind, chamber, passed=None):
            s = r[(r.kind == kind) & (r.chamber == chamber)]
            if passed is not None:
                s = s[s.passed == passed]
            return s.date.min() if len(s) else None
        d_pass_origin = first("passage", orig, True)
        d_pass_other = first("passage", other, True)
        res = r[r.kind.isin(["concur", "conference"]) & r.passed]
        d_resolution = res.date.max() if len(res) else None
        enacted = cat.get(b) != "contested-failed"
        d_decisive_fail = None
        if not enacted and b in fpi.index:
            key = (cong, fpi.loc[b, "chamber"], int(fpi.loc[b, "rollnumber"]))
            if key in rc_idx.index:
                d_decisive_fail = pd.Timestamp(rc_idx.loc[key]).date() if not isinstance(rc_idx.loc[key], pd.Series) else pd.Timestamp(rc_idx.loc[key].iloc[0]).date()
        finals = r[(r.kind.isin(["passage", "concur", "conference"])) & r.passed]
        d_final_vote = finals.date.max() if len(finals) else None
        if d_pass_origin is None:
            proxy = min([x for x in (d_received, d_own_passed_print) if x], default=None)
            if proxy and (d_intro is None or proxy >= d_intro):
                d_pass_origin = proxy
        d_pass_other_src = "rollcall" if d_pass_other else None
        if d_pass_other is None and d_eas:
            d_pass_other, d_pass_other_src = d_eas, "proxy_engrossed_amendment_print"
        if d_final_vote is None and enacted:
            cand = [x for x in (d_pass_other, d_resolution, d_pass_origin) if x]
            if cand:
                d_final_vote = max(cand)
                d_final_src = "proxy_latest_dated_event"
            else:
                d_final_src = None
        else:
            d_final_src = "rollcall" if d_final_vote else None
        d_terminal, d_terminal_src = d_final_vote, d_final_src
        if enacted:
            cands = [(x, s_) for x, s_ in ((d_final_vote, "rollcall"), (d_pass_other, "other_passage_" + str(d_pass_other_src)), (d_eas, "print_other_chamber_amendment"),
                                           (d_own_ea, "print_origin_concurrence"), (d_resolution, "rollcall_resolution")) if x]
            if cands:
                d_terminal, d_terminal_src = max(cands, key=lambda z: z[0])
                if d_terminal == d_final_vote:
                    d_terminal_src = d_final_src
        out.append(dict(bill_id=b, date_terminal_event=(d_terminal if enacted else d_decisive_fail),
                        terminal_event_source=(d_terminal_src if enacted else ("rollcall_decisive_failed" if d_decisive_fail else None))))
    return pd.DataFrame(out)


PRINT_VERS = ["ih", "is", "rh", "rs", "eh", "es", "eas", "eah", "enr", "rfs", "rfh", "pcs", "cps", "ash", "ath", "rcs"]
PRINT_MIN_BYTES = 1000


def govinfo_index(bills, cache):
    fre = re.compile(r"^BILLS-(\d+)([a-z]+?)(\d+)([a-z]+)\.xml$")
    cache.mkdir(parents=True, exist_ok=True)
    want = {(int(r.congress), r.bill_type, int(r.bill_number)): r.bill_id for r in bills.itertuples()}
    pairs = sorted({(int(r.congress), r.bill_type) for r in bills.itertuples()})
    rows = []
    for cong, btype in pairs:
        for sess in (1, 2):
            cf = cache / f"{cong}_{sess}_{btype}.json"
            if cf.exists():
                data = cf.read_text()
            else:
                url = f"https://www.govinfo.gov/bulkdata/json/BILLS/{cong}/{sess}/{btype}"
                try:
                    req = urllib.request.Request(url, headers={"Accept": "application/json"})
                    data = urllib.request.urlopen(req, timeout=60).read().decode("utf-8", "ignore")
                    cf.write_text(data)
                except Exception:
                    continue
            try:
                files = json.loads(data).get("files", [])
            except Exception:
                files = []
            for fobj in files:
                m = fre.match(fobj.get("justFileName", ""))
                if not m:
                    continue
                key = (int(m.group(1)), m.group(2), int(m.group(3)))
                if key in want:
                    rows.append(dict(bill_id=want[key], version=m.group(4), session=sess, size_bytes=int(fobj.get("size", 0)), url=fobj.get("link", "")))
    man = pd.DataFrame(rows, columns=["bill_id", "version", "session", "size_bytes", "url"]).drop_duplicates(["bill_id", "version"])
    man["format"] = "xml"
    return man


def govinfo_download(bills, root):
    man = govinfo_index(bills, WORK / "govinfo_index_cache")
    root.mkdir(parents=True, exist_ok=True)

    def get(url, timeout=120):
        try:
            return urllib.request.urlopen(url, timeout=timeout).read()
        except Exception:
            return None

    tasks = [(r.bill_id, r.version, "xml", r.url) for r in man.itertuples()]
    for r in bills[~bills.bill_id.isin(set(man.bill_id))].itertuples():
        for v in PRINT_VERS:
            pkg = f"BILLS-{r.congress}{r.bill_type}{r.bill_number}{v}"
            tasks.append((r.bill_id, v, "htm", f"https://www.govinfo.gov/content/pkg/{pkg}/html/{pkg}.htm"))

    def work(t):
        bid, ver, fmt, url = t
        b = get(url)
        if not b or len(b) < PRINT_MIN_BYTES:
            return None
        d = root / bid
        d.mkdir(exist_ok=True)
        (d / f"{ver}.{fmt}").write_bytes(b)

    with ThreadPoolExecutor(max_workers=10) as ex:
        for fut in as_completed([ex.submit(work, t) for t in tasks]):
            fut.result()


def print_manifest(bills, root):
    rows = []
    for b in bills.bill_id:
        d = root / b
        if not d.is_dir():
            continue
        for p in d.iterdir():
            if p.suffix not in (".xml", ".htm") or os.path.getsize(p) < PRINT_MIN_BYTES:
                continue
            rows.append(dict(bill_id=b, version=p.stem, format=p.suffix[1:], bytes=os.path.getsize(p), written=os.stat(p).st_mtime_ns,
                             vrank=PRINT_VERS.index(p.stem) if p.stem in PRINT_VERS else len(PRINT_VERS)))
    pm = pd.DataFrame(rows).sort_values(["written", "vrank", "version"], kind="stable").reset_index(drop=True)
    return pm[["bill_id", "version", "format", "bytes"]]


def sha_text(t):
    return hashlib.sha256(t.encode()).hexdigest()


def normalize_space(s):
    return re.sub(r"\s+", " ", (s or "")).strip()


def tokenize_words(text):
    return re.findall(r"[A-Za-z0-9]+", (text or "").lower())


def jaccard_set(a, b):
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def _local(tag):
    return tag.split("}")[-1]


_QUOTED = {"quoted-block", "quoted-content"}


def similarity_matrix(removed_texts, added_texts):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    nr, na = len(removed_texts), len(added_texts)
    if nr == 0 or na == 0:
        return np.zeros((nr, na))
    vec = TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2), min_df=1)
    X = vec.fit_transform(list(removed_texts) + list(added_texts))
    return cosine_similarity(X[:nr], X[nr:])


SEC_RE = re.compile(r"^(\s*)(`{0,2})(SEC\.|SECTION)\s+(\d+[A-Za-z]?)\.\s*(.*)$")
USC_RE = re.compile(r"(\d{1,2})\s*U\.?\s*S\.?\s*C\.?\s*(?:App\.?\s*)?(?:§+\s*)?(\d+[A-Za-z0-9\-]*)", re.I)
OFTITLE_RE = re.compile(r"section\s+(\d+[A-Za-z0-9\-]*)\s+of\s+title\s+(\d{1,2})", re.I)


def extract_usc(text):
    out = set()
    for t, s in USC_RE.findall(text):
        out.add((int(t), s))
    for s, t in OFTITLE_RE.findall(text):
        out.add((int(t), s))
    return out


VERSION_ORDER = ["enr", "eas", "eah", "es", "eh", "pcs", "cps", "rs", "rh", "is", "ih"]
WORDCOUNT_BAND_HI, WORDCOUNT_BAND_LO = 1.05, 0.95
WORDCOUNT_BANDS = {1: (1.01, 0.99), 3: (1.03, 0.97), 5: (1.05, 0.95), 10: (1.10, 0.90)}
SINGLE_VERSION_STATUS, SINGLE_VERSION_SIDE = "single_version", "none"


def _wc(text):
    return len(tokenize_words(text))


def _endpoints(versions_present):
    ranked = [v for v in VERSION_ORDER if v in versions_present]
    if not ranked:
        return None, None
    return ranked[-1], ranked[0]


def _pid_factory(early_usc, late_usc):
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

ORDER = VERSION_ORDER
TAG = re.compile(r"<[^>]+>"); WSP = re.compile(r"\s+")
GPO_HDR = re.compile(r"(?m)^\s*\[[^\]\n]*\]\s*$")
PRE = re.compile(r"<pre>(.*)</pre>", re.S)
LABEL_TRUNC = 24
LOW_RE = re.compile(r"^(\s{3,5})Sec\.\s+(\d+[A-Za-z]?)\.\s+(.*)$")
DIV_RE = re.compile(r"^\s*DIVISION\s+([A-Z]{1,3})\s*--")
ACT_PRINTS = {("s1639-110", "pcs")}
UNRESOLVED = {("hr1947-113", "rh"): {"1461", "1601", "2608"}, ("hr1065-109", "rh"): {"4", "8", "14"}}
ALT_TEXT_PRINTS = {("hr1065-109", "rh")}


def clean(s):
    return WSP.sub(" ", s).strip()


_TERM = re.compile(r"\.(?:--|\s+(?=\(a\)|[A-Z])|\s*$)")


def runin_caption(rest):
    rest = normalize_space(rest)
    if not rest or rest[0] == "(":
        return ""
    for m in _TERM.finditer(rest):
        cand = rest[:m.start()]
        last = cand.split()[-1] if cand.split() else ""
        if re.fullmatch(r"[A-Za-z]", last) or re.fullmatch(r"(?:[A-Za-z]\.)+[A-Za-z]", last):
            continue
        if len(cand) > 200:
            return ""
        words = re.findall(r"[A-Za-z]{4,}", cand)
        if words and cand[0].isupper() and all(w[0].isupper() for w in words):
            return cand
        return ""
    return ""


def text_units(text, runin, acts):
    lines = text.split("\n")
    hdr = []
    for i, l in enumerate(lines):
        m = SEC_RE.match(l)
        if m:
            if (not m.group(2)) and len(m.group(1)) <= 4:
                hdr.append((i, m.group(4), m.group(5), "upper", m.group(3) == "SECTION"))
            continue
        if runin:
            m2 = LOW_RE.match(l)
            if m2:
                hdr.append((i, m2.group(2), m2.group(3), "runin", False))
    divline = {}
    for i, l in enumerate(lines):
        m = DIV_RE.match(l)
        if m:
            divline[m.group(1)] = i
    divs = sorted((i, d) for d, i in divline.items())
    up = [h for h in hdr if h[3] == "upper"]
    up_bounds = [h[0] for h in up] + [len(lines)]
    legacy_wc = {}
    for k, h in enumerate(up):
        legacy_wc[h[0]] = len(tokenize_words(normalize_space("\n".join(lines[h[0]:up_bounds[k + 1]]))))
    bounds = [h[0] for h in hdr] + [len(lines)]
    units, act = [], 0
    for k, (i, num, rest, kind, is_section_word) in enumerate(hdr):
        if kind == "upper" and is_section_word and num == "1":
            act += 1
        body = normalize_space("\n".join(lines[i:bounds[k + 1]]))
        if kind == "upper":
            heading, hk = normalize_space(rest), "header line"
        else:
            cap = runin_caption(" ".join([rest] + lines[i + 1:min(i + 6, bounds[k + 1])]))
            heading, hk = cap, ("run-in caption" if cap else "none (run-in Section without a caption)")
        d = ""
        for li, dd in divs:
            if li < i:
                d = "D" + dd
        ctx = d or (f"A{max(act, 1)}" if acts else "")
        units.append(dict(order=k, line=i, num=num, kind=kind, heading=heading, heading_kind=hk, text=body,
                          wc=len(tokenize_words(body)), legacy_wc=legacy_wc.get(i), ctx=ctx, superseded=False, why_superseded=""))
    return units


def xml_units(xml_path):
    root = ET.parse(str(xml_path)).getroot()
    bodies = [e for e in root.iter() if _local(e.tag) in ("legis-body", "resolution-body")]
    added_bodies = [b for b in bodies if b.attrib.get("changed") == "added"]
    units = []

    def walk(elem, div, sub, body, deleted):
        for child in list(elem):
            ln = _local(child.tag)
            if ln in _QUOTED:
                continue
            d2, s2, b2 = div, sub, body
            del2 = deleted or child.attrib.get("changed") == "deleted"
            if ln in ("legis-body", "resolution-body"):
                b2 = child
            if ln in ("division", "subdivision"):
                en = next((c for c in list(child) if _local(c.tag) == "enum"), None)
                e = re.sub(r"[^0-9A-Za-z]+", "", normalize_space("".join(en.itertext()))) if en is not None else ""
                if ln == "division":
                    d2, s2 = e, ""
                else:
                    s2 = e
            if ln == "section":
                enum_el = next((c for c in list(child) if _local(c.tag) == "enum"), None)
                if enum_el is not None:
                    enum_clean = re.sub(r"[^0-9A-Za-z]+", "", normalize_space("".join(enum_el.itertext())))
                    if enum_clean:
                        header_el = next((c for c in list(child) if _local(c.tag) == "header"), None)
                        heading = normalize_space("".join(header_el.itertext())) if header_el is not None else ""
                        text = normalize_space(" ".join(child.itertext()))
                        wc = len(tokenize_words(text))
                        sup, why = False, ""
                        if del2:
                            sup, why = True, "struck through (changed=\"deleted\")"
                        elif len(bodies) == 2 and len(added_bodies) == 1 and b2 is not added_bodies[0]:
                            sup, why = True, "body not marked changed=\"added\" in a print with a committee substitute"
                        ctx = (("D" + d2) if d2 else "") + (("S" + s2) if s2 else "")
                        units.append(dict(order=len(units), line=None, num=enum_clean, kind="xml", heading=heading,
                                          heading_kind="header element" if heading else "none (no header element)",
                                          text=text, wc=wc, legacy_wc=wc, ctx=ctx, superseded=sup, why_superseded=why))
            walk(child, d2, s2, b2, del2)

    walk(root, "", "", None, False)
    return units


def legacy_primary(group):
    best = None
    for j, u in enumerate(group):
        if u["legacy_wc"] is None:
            continue
        if best is None or u["legacy_wc"] > group[best]["legacy_wc"]:
            best = j
    return best


def assign_keys_legacy(units):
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


def assign_keys_corrected(units, canon_map=None, bare_ctx=None, unresolved=frozenset(), alt_text=False, canon_repeated=frozenset()):
    groups = {}
    for u in units:
        groups.setdefault(u["num"], []).append(u)
    keyed, superseded = {}, []
    for num, grp in groups.items():
        lp = legacy_primary(grp)
        if num in unresolved or alt_text:
            if lp is not None:
                keyed[id(grp[lp])] = (f"SEC_{num}", "UNRESOLVED: today's text kept" if num in unresolved else "copies identical; today's copy kept")
                for j, u in enumerate(grp):
                    if j != lp:
                        superseded.append((num, u, "alternative text of the same Section (not emitted)"))
            continue
        live = [u for u in grp if not u["superseded"]]
        for u in grp:
            if u["superseded"]:
                superseded.append((num, u, u["why_superseded"]))
        if not live:
            continue
        used, done = set(), {}
        r3 = canon_map is not None and (len(live) > 1 or num in canon_repeated)
        if r3:
            for u in live:
                if u["ctx"].startswith("D") and (num, u["ctx"]) in canon_map and canon_map[(num, u["ctx"])] not in used:
                    done[id(u)] = (canon_map[(num, u["ctx"])], "key of the same number and division in the canonical print")
                    used.add(canon_map[(num, u["ctx"])])
        rest = [u for u in live if id(u) not in done]
        bare = f"SEC_{num}"
        if rest and bare not in used:
            lpu = grp[lp] if (lp is not None and not grp[lp]["superseded"] and id(grp[lp]) not in done) else None
            if lpu is None:
                cand = None
                for u in rest:
                    if cand is None or u["wc"] > cand["wc"]:
                        cand = u
                lpu = cand
            blocked = (r3 and bare_ctx is not None and bare_ctx.get(num, "").startswith("D")
                       and lpu["ctx"].startswith("D") and lpu["ctx"] != bare_ctx[num])
            if not blocked:
                role = "bare key: the copy the original rule kept" if lpu["legacy_wc"] is not None and lp is not None \
                    and lpu is grp[lp] else "bare key: only or longest live copy"
                done[id(lpu)] = (bare, role)
                used.add(bare)
        for u in live:
            if id(u) in done:
                continue
            base = bare + (f"_{u['ctx']}" if u["ctx"] else "")
            key, n = base, 1
            while key in used:
                n += 1
                key = f"{base}_{n}"
            done[id(u)] = (key, "new key: further copy of a repeated number" if u["kind"] != "runin" or len(live) > 1 else "new key")
            used.add(key)
        keyed.update(done)
    first = {}
    for u in units:
        first.setdefault(u["num"], u["order"])

    def pos(u):
        return first[u["num"]] if (alt_text or u["num"] in unresolved) else u["order"]
    rows = sorted([(keyed[id(u)][0], u, keyed[id(u)][1]) for u in units if id(u) in keyed], key=lambda t: (pos(t[1]), t[1]["order"]))
    return rows, superseded


def read_units(fmt, path, corrected, bill, version):
    units = None
    if fmt == "xml":
        try:
            units = xml_units(Path(path))
        except Exception:
            units = None
        if units:
            return units, "xml"
        units = None
    raw = Path(path).read_text(encoding="utf-8", errors="ignore")
    m = PRE.search(raw)
    text = m.group(1) if m else html.unescape(TAG.sub("", raw))
    units = text_units(text, runin=(corrected and fmt == "htm"), acts=(corrected and (bill, version) in ACT_PRINTS))
    if units:
        return units, ("htm" if fmt == "htm" else "xml_parse_fell_back_to_htm")
    return None, "FULL_TEXT"


def full_text_row(path):
    raw = Path(path).read_text(encoding="utf-8", errors="ignore")
    t = html.unescape(TAG.sub("", raw))
    t = GPO_HDR.sub("", t)
    return clean(t)[:200000]


def rows_for_print(bill, version, fmt, path, corrected, canon_map=None, bare_ctx=None, canon_repeated=frozenset()):
    units, route = read_units(fmt, path, corrected, bill, version)
    rows, superseded, keyed = [], [], []
    if units is None:
        body = full_text_row(path)
        if body:
            rows.append(dict(bill_id=bill, version=version, fmt=fmt, seq=0, sec_label="FULL_TEXT", char_len=len(body),
                             heading=(" ".join(body.split()[:12]))[:200], text=body,
                             **({"sec_num": "", "ctx": "", "kind": "fulltext", "heading_kind": "none (whole print)",
                                 "key_role": "whole-print unit"} if corrected else {})))
        return rows, superseded, keyed
    if not corrected:
        keyed = [(k, u, "legacy") for k, u in assign_keys_legacy(units)]
    else:
        keyed, superseded = assign_keys_corrected(units, canon_map, bare_ctx, unresolved=UNRESOLVED.get((bill, version), frozenset()),
                                                  alt_text=(bill, version) in ALT_TEXT_PRINTS, canon_repeated=canon_repeated)
    for seq, (label, u, role) in enumerate(keyed):
        body = u["text"]
        if not body:
            continue
        heading = u["heading"]
        if not (corrected and u["kind"] == "runin"):
            heading = heading or " ".join(body.split()[:12])
        row = dict(bill_id=bill, version=version, fmt=fmt, seq=seq, sec_label=str(label)[:LABEL_TRUNC], char_len=len(body),
                   heading=heading[:200], text=body)
        if corrected:
            row.update(sec_num=u["num"], ctx=u["ctx"], kind=u["kind"], heading_kind=u["heading_kind"], key_role=role)
        rows.append(row)
    return rows, superseded, keyed


SEC_COLS = ["bill_id", "version", "fmt", "seq", "sec_label", "char_len", "heading", "text", "is_canon"]


def canon_of(versions):
    vs = list(versions)
    return next((v for v in ORDER if v in set(vs)), vs[0])

def status_of(iw, ew):
    if iw and ew:
        return ("expanded", "supporter") if ew > iw * WORDCOUNT_BAND_HI else ("reduced", "opponent") if ew < iw * WORDCOUNT_BAND_LO else ("unchanged", "neutral")
    if iw and not ew:
        return ("removed", "opponent")
    return ("added", "supporter")

def regenerate(bills, sec):
    rows = []
    for b in bills:
        g = sec[sec.bill_id == b]
        early, late = _endpoints(set(g.version))
        if early == late:
            for k in g[g.version == late].sec_label:
                rows.append(dict(bill_id=b, section_key=k, provision_id=f"KEY:{k}", status=SINGLE_VERSION_STATUS, side=SINGLE_VERSION_SIDE, print_of_label=late, iw=None, ew=None))
            continue
        ge, gl = g[g.version == early], g[g.version == late]
        e_wc = {r.sec_label: _wc(r.text) for r in ge.itertuples()}; l_wc = {r.sec_label: _wc(r.text) for r in gl.itertuples()}
        e_usc = {r.sec_label: sorted(extract_usc(r.text)) for r in ge.itertuples()}; l_usc = {r.sec_label: sorted(extract_usc(r.text)) for r in gl.itertuples()}
        pid = _pid_factory(e_usc, l_usc)
        e_ids = {k: pid(u, k) for k, u in e_usc.items()}; l_ids = {k: pid(u, k) for k, u in l_usc.items()}
        ew_, lw_ = defaultdict(float), defaultdict(float)
        for k, w in e_wc.items():
            ew_[e_ids[k]] += w
        for k, w in l_wc.items():
            lw_[l_ids[k]] += w
        for k in sorted(set(e_ids) | set(l_ids)):
            if k in l_ids:
                p, pr = l_ids[k], late
            else:
                p, pr = e_ids[k], early
            st, sd = status_of(ew_.get(p), lw_.get(p))
            rows.append(dict(bill_id=b, section_key=k, provision_id=p, status=st, side=sd, print_of_label=pr, iw=ew_.get(p), ew=lw_.get(p)))
    return pd.DataFrame(rows)


JAC_NOT_SAME, COS_RESEMBLE, COS_NEAR_IDENTICAL = 0.20, 0.50, 0.92
TRACKED = ("expanded", "reduced", "unchanged")


def nh(h):
    return " ".join(tokenize_words(h or ""))


def bill_rows(b, g, fix=True, extra=(), survey_added=False):
    early, late = _endpoints(set(g.version))
    rows = []
    if early == late:
        for k in g[g.version == late].sec_label:
            rows.append(dict(bill_id=b, section_key=k, provision_id=f"KEY:{k}", status=SINGLE_VERSION_STATUS, side=SINGLE_VERSION_SIDE, print_of_label=late, iw=None, ew=None))
        return rows, [], []
    ge, gl = g[g.version == early], g[g.version == late]
    e_wc = {r.sec_label: _wc(r.text) for r in ge.itertuples()}; l_wc = {r.sec_label: _wc(r.text) for r in gl.itertuples()}
    e_usc = {r.sec_label: sorted(extract_usc(r.text)) for r in ge.itertuples()}; l_usc = {r.sec_label: sorted(extract_usc(r.text)) for r in gl.itertuples()}
    pid = _pid_factory(e_usc, l_usc)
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
        st, sd = status_of(ew_.get(p), lw_.get(p))
        base[k] = (p, st, sd, pr)
        rows.append(dict(bill_id=b, section_key=k, provision_id=p, status=st, side=sd, print_of_label=pr, iw=ew_.get(p), ew=lw_.get(p)))
    if not fix and not survey_added:
        return rows, [], []
    e_lab, l_lab = list(ge.sec_label), list(gl.sec_label)
    e_txt = dict(zip(ge.sec_label, ge.text)); l_txt = dict(zip(gl.sec_label, gl.text))
    e_head = {k: nh(h) for k, h in zip(ge.sec_label, ge.heading)}; l_head = {k: nh(h) for k, h in zip(gl.sec_label, gl.heading)}

    def by_label(k):
        return (k in l_ids and k in e_ids and l_ids[k] == f"KEY:{k}" and e_ids[k] == f"KEY:{k}" and k != "FULL_TEXT" and base[k][1] in TRACKED)
    pairs = [k for k in l_lab if by_label(k)]
    jac = {k: jaccard_set(tokenize_words(e_txt[k]), tokenize_words(l_txt[k])) for k in pairs}
    low = [k for k in pairs if jac[k] < JAC_NOT_SAME]
    added = [k for k in l_lab if l_ids[k] == f"KEY:{k}" and base[k][1] == "added" and k != "FULL_TEXT"] if survey_added else []
    cand = low + [k for k in extra if k in l_ids and k not in low]
    todo = cand + [k for k in added if k not in cand]
    if not todo:
        return rows, [], []
    S = similarity_matrix([e_txt[k] for k in e_lab], [l_txt[k] for k in l_lab])
    ep = {k: i for i, k in enumerate(e_lab)}; lp = {k: i for i, k in enumerate(l_lab)}
    e_hcount = pd.Series(list(e_head.values())).value_counts().to_dict(); l_hcount = pd.Series(list(l_head.values())).value_counts().to_dict()

    def not_same(k):
        return (k in low and (not l_head[k] or l_head[k] != e_head[k]) and float(S[ep[k], lp[k]]) < COS_RESEMBLE)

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
                if ev["heading_twin_cosine"] >= COS_RESEMBLE:
                    jh = js[0]
        if j1 is not None and c1 >= COS_NEAR_IDENTICAL and not (c2 >= COS_NEAR_IDENTICAL) and int(np.argmax(S[ep[j1], :])) == lp[k]:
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
            st, sd = status_of(e_wc[j], l_wc[k])
            rec.update(new_status=st, new_side=sd, new_iw=e_wc[j], new_ew=l_wc[k])
        if k in cand:
            evidence.append(rec)
            if fix and j:
                rowidx[k].update(status=st, side=sd, matched_early_label=j, iw=e_wc[j], ew=l_wc[k])
                if j in rowidx and rowidx[j]["print_of_label"] == early:
                    rowidx[j]["renumbered_to"] = k
        else:
            survey.append(rec)
    return rows, evidence, survey


def regenerate_renum(bills, sec, fix=True, extra=None, survey_added=False):
    rows, evid, surv = [], [], []
    for b in bills:
        r, e, s = bill_rows(b, sec[sec.bill_id == b], fix=fix, extra=(extra or {}).get(b, ()), survey_added=survey_added)
        rows += r; evid += e; surv += s
    R = pd.DataFrame(rows)
    for c in ("matched_early_label", "renumbered_to"):
        if c not in R.columns:
            R[c] = np.nan
    sc = ["bill_id", "section_key", "decision", "rule", "counterpart", "new_status", "new_side", "new_iw", "new_ew"]
    return R, pd.DataFrame(evid, columns=sc), pd.DataFrame(surv, columns=sc)
GPO_LINE = re.compile(r"^\s*\[[^\]\n]*\]\s*$")
_W = lambda s: r"\s+".join(re.escape(x) for x in s.split())
CLAUSE = re.compile(r"(?:" + _W("Be it enacted") + "|" + _W("Resolved") + r")\s+" + _W("by the Senate and House of Representatives of the United States of America in Congress assembled")
                    + r"(?:\s*\(\s*" + _W("two-thirds of each House concurring therein") + r"\s*\))?\s*,?", re.I)
CAL = re.compile(r"^\s*(?:Union\s+|House\s+|Private\s+|Senate\s+)?Calendar\s+No\.\s*\d+")
ATT = re.compile(r"^\s*(?:Passed\s+the\s+(?:House\s+of\s+Representatives|Senate)\b|Attest:|Speaker\s+of\s+the\s+House\s+of\s+Representatives|Vice\s+President\s+of\s+the\s+United\s+States\s+and)")
RULE_LINE = re.compile(r"^[\s_\-]*[_\-]{5,}[\s_\-]*$")
END_ALL = re.compile(r"^\s*<all>\s*$")
BODY_TAGS = {"legis-body", "resolution-body", "preamble"}


def legislative_text(fmt, path):
    path = Path(path)
    if fmt == "xml":
        try:
            root = ET.parse(path).getroot()
        except Exception:
            root = None
        if root is not None and any(_local(c.tag) in BODY_TAGS for c in root):
            body = []
            for c in root:
                t = clean("".join(c.itertext()))
                if _local(c.tag) in BODY_TAGS:
                    body.append(t)
            return clean(" ".join(body))
    raw = path.read_text(encoding="utf-8", errors="ignore")
    text = html.unescape(TAG.sub("", raw))
    m = CLAUSE.search(text)
    rest = text[m.end():] if m else text
    body, lines = [], rest.split("\n")
    i = 0
    while i < len(lines):
        ln = lines[i]
        if CAL.match(ln) or ATT.match(ln):
            break
        if END_ALL.match(ln) or GPO_LINE.match(ln) or RULE_LINE.match(ln):
            pass
        else:
            body.append(ln)
        i += 1
    return clean(" ".join(body))
_CACHE = {}
MIN_LEN, MAX_DF, KMIN = 4, 0.25, 2
LINK_K_SENSITIVITY = (3, 4)
SECTION_DFMAX_FLOOR, SECTION_DFMAX_FRAC = 3, 0.20
SEMANTIC_COSINE_THRESHOLD, SEMANTIC_TFIDF_MIN_DF, SEMANTIC_TFIDF_MAX_DF, SEMANTIC_TFIDF_NGRAM_RANGE = 0.08, 2, 0.5, (1, 2)
MODULE_STOPWORDS = {
    "act", "acts", "section", "sections", "subtitle", "subtitles", "title", "part",
    "chapter", "subchapter", "amendment", "amendments", "conforming", "technical",
    "general", "miscellaneous", "authorization", "authorize", "fund", "funds",
    "funding", "appropriation", "appropriations", "program", "programs", "grant",
    "grants", "assistance", "report", "reports", "plan", "plans", "data",
    "requirements", "requirement", "definition", "definitions", "authority",
    "authorities", "administration", "department", "agency", "office", "secretary",
    "and", "or", "of", "the", "to", "in", "for", "on", "by", "with", "as", "at",
    "from", "into", "within", "under",
    "highway", "highways", "transportation", "transit", "infrastructure", "federal",
}


def _reports():
    if "reports" not in _CACHE:
        r = pd.read_csv(DATA / "lobbyview/reports.csv", usecols=["report_uuid", "lob_id", "amount", "is_amendment", "filing_year"], low_memory=False).drop_duplicates("report_uuid")
        amend = r["is_amendment"].astype(str).str.strip().str.lower().isin(["true", "1", "t", "yes"])
        _CACHE["reports"] = r.loc[~amend, ["report_uuid", "lob_id", "amount", "filing_year"]]
    return _CACHE["reports"]


def _clients():
    if "clients" not in _CACHE:
        _CACHE["clients"] = pd.read_csv(DATA / "lobbyview/lobbyview_clients.csv", usecols=["lob_id", "client_name"]).dropna(subset=["client_name"])
    return _CACHE["clients"]


def _filings():
    return _CACHE["filings"]


def bill_client_docs(bill_id):
    fb = _filings()
    fb = fb[fb.bill_id == bill_id]
    if not len(fb):
        return pd.Series(dtype=object), pd.Series(dtype=float), 0, 0
    m = fb.merge(_reports(), on="report_uuid", how="left").merge(_clients(), on="lob_id", how="left")
    m = m.dropna(subset=["client_name"])
    docs = m.dropna(subset=["issue_text"]).groupby("client_name")["issue_text"].apply(lambda s: " ".join(map(str, s)))
    spend = m.drop_duplicates(["client_name", "report_uuid"]).groupby("client_name").amount.sum()
    return docs, spend, int(fb.report_uuid.nunique()), int(m.client_name.nunique())


def congress_window(bill_id):
    congress = int(bill_id.rsplit("-", 1)[1])
    first = 1789 + 2 * (congress - 1)
    return {first, first + 1}


def windowed_docs(bill_id):
    fb = _filings()
    fb = fb[fb.bill_id == bill_id]
    m = fb.merge(_reports(), on="report_uuid", how="left").merge(_clients(), on="lob_id", how="left")
    m = m.dropna(subset=["client_name"])
    win = congress_window(bill_id)
    n_rows = len(m)
    m = m[m.filing_year.isin(win)]
    docs = m.dropna(subset=["issue_text"]).groupby("client_name")["issue_text"].apply(lambda s: " ".join(map(str, s)))
    spend = m.drop_duplicates(["client_name", "report_uuid"]).groupby("client_name").amount.sum()
    return docs, spend, n_rows, len(m)


_BODY_SPILL = re.compile(r"^\s*\d+[A-Za-z]?\.\s")


def bill_sections(bill_id):
    s = _CACHE["sections"]
    sb = s[(s.bill_id == bill_id) & (s.is_canon)].copy()
    sb = sb.rename(columns={"sec_label": "section_key", "heading": "section_heading"})
    sb["section_heading"] = sb["section_heading"].where(~sb["section_heading"].fillna("").str.match(_BODY_SPILL), "")
    return sb[["section_key", "section_heading", "text", "fmt", "version"]]


def heading_tokens(heading, min_len):
    toks = [t.lower() for t in re.findall(rf"[A-Za-z]{{{min_len},}}", heading or "")]
    return [t for t in toks if t not in MODULE_STOPWORDS]


def section_token_map(sections_df, min_len):
    sec_tokens, vocab = {}, set()
    for _, r in sections_df.iterrows():
        toks = set(heading_tokens(str(r.get("section_heading", "")), min_len))
        if toks:
            sec_tokens[r["section_key"]] = toks
            vocab |= toks
    return sec_tokens, sorted(vocab)


def build_matrix(sections_df, client_docs, min_len, max_df_frac, k):
    from sklearn.feature_extraction.text import CountVectorizer
    sec_tokens, vocab = section_token_map(sections_df, min_len)
    if not vocab:
        return pd.DataFrame(), {"vocab": 0}
    cv = CountVectorizer(vocabulary=vocab, binary=True, lowercase=True, token_pattern=rf"(?u)[A-Za-z]{{{min_len},}}")
    X = cv.transform(client_docs.values).toarray().astype(int)
    clients = list(client_docs.index)
    V = list(cv.get_feature_names_out())
    vidx = {t: i for i, t in enumerate(V)}
    nsec = max(1, len(sec_tokens))
    sec_df = np.zeros(len(V), dtype=int)
    for toks in sec_tokens.values():
        for t in toks:
            j = vidx.get(t)
            if j is not None:
                sec_df[j] += 1
    dfmax = max(SECTION_DFMAX_FLOOR, int(SECTION_DFMAX_FRAC * nsec))
    distinctive = sec_df <= dfmax
    sec_keys = list(sec_tokens.keys())
    S = np.zeros((len(sec_keys), len(V)), dtype=int)
    for si, sk in enumerate(sec_keys):
        for t in sec_tokens[sk]:
            j = vidx.get(t)
            if j is not None and distinctive[j]:
                S[si, j] = 1
    counts = S @ X.T
    hit = (counts >= k).astype(int)
    return pd.DataFrame(hit.T, index=clients, columns=sec_keys), {"vocab": len(V), "distinctive_vocab": int(distinctive.sum())}


def semantic_stake_matrix(section_texts, client_docs, threshold=SEMANTIC_COSINE_THRESHOLD, min_df=SEMANTIC_TFIDF_MIN_DF,
                          max_df=SEMANTIC_TFIDF_MAX_DF, ngram_range=SEMANTIC_TFIDF_NGRAM_RANGE):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    secs = list(section_texts.keys())
    clients = list(client_docs.index)
    if not secs or not clients:
        return pd.DataFrame(index=clients, columns=secs, dtype=int)
    corpus = list(client_docs.values) + [section_texts[k] for k in secs]
    vec = TfidfVectorizer(stop_words="english", min_df=min_df, max_df=max_df, ngram_range=ngram_range)
    X = vec.fit_transform(corpus)
    sim = cosine_similarity(X[:len(clients)], X[len(clients):])
    return pd.DataFrame((sim >= threshold).astype(int), index=clients, columns=secs)


def links(b, docs_fn=windowed_docs):
    docs, spend, n_all, n_win = docs_fn(b)
    secs = bill_sections(b)
    if len(secs) == 1:
        m = pd.DataFrame(1, index=list(docs.index), columns=[str(secs.iloc[0]["section_key"])]); how = "one-Section rule"
    else:
        m, info = build_matrix(secs, docs, MIN_LEN, MAX_DF, KMIN); how = "keyword"
        if int((m.sum(axis=1) > 0).sum()) == 0:
            if len(secs) <= 3:
                m = pd.DataFrame(1, index=list(docs.index), columns=[str(k) for k in secs["section_key"]]); how = "fallback: all Sections (<=3)"
            else:
                m = semantic_stake_matrix({str(r.section_key): str(r.text) for _, r in secs.iterrows()}, docs); how = "fallback: semantic full text"
    return m.astype("int8"), how, len(secs)

SERVE_BUDGET, MAX_SECS = 60_000, 15


def build_bill(bill, notes, no_v3_filter=False, mat=None, label=None, v3=None):
    label = label or bill
    docs, _s, _nr, _nc = bill_client_docs(bill)
    secs = bill_sections(bill)
    sectext = dict(zip(secs.section_key, secs.text))
    if no_v3_filter:
        clients = list(mat.index)
    else:
        v3clients = v3[bill]
        clients = [c for c in mat.index if c in v3clients]
    lines, idx, n_items, total_chars = [], 0, 0, 0
    for c in clients:
        if c not in docs or not docs[c]:
            notes["no_filing_text"][bill] = notes["no_filing_text"].get(bill, 0) + 1
            continue
        filing = docs[c]
        row = mat.loc[c]
        staked = [s for s in mat.columns if row[s] > 0]
        items = []
        for s_ in staked:
            txt = sectext.get(s_)
            if not txt:
                notes["missing_section_text"][bill] = notes["missing_section_text"].get(bill, 0) + 1
                continue
            items.append({"client": f"{c}{SEP}{s_}", "section_key": s_, "text": str(txt)})
        if not items:
            continue
        chunks, cur, cur_chars = [], [], len(filing)
        for it in items:
            L = len(it["text"])
            if cur and (cur_chars + L > SERVE_BUDGET or len(cur) >= MAX_SECS):
                chunks.append(cur)
                cur, cur_chars = [], len(filing)
            cur.append(it); cur_chars += L
        if cur:
            chunks.append(cur)
        for k, ch in enumerate(chunks, 1):
            rec = {"batch": f"{label}#{idx:03d}", "client_name": c, "chunk": k, "chunks": len(chunks),
                   "clients": [it["client"] for it in ch], "filing_text": filing, "items": ch}
            lines.append(json.dumps(rec))
            total_chars += len(filing) + sum(len(it["text"]) for it in ch)
            idx += 1
        n_items += sum(len(ch) for ch in chunks)
    text = "\n".join(lines) + "\n"
    return text, {"n_clients": n_items, "n_orgs": len(clients), "n_batches": idx, "sha256": sha_text(text), "serve_chars": total_chars}


SESSION_BUDGET = 500_000
MAX_ITEMS = 90
CHUNK = 15


def filing_once(bill, text):
    frozen_rows = [json.loads(l) for l in text.splitlines() if l]
    per_client, order = {}, []
    for r in frozen_rows:
        c = r["client_name"]
        if c not in per_client:
            per_client[c] = {"filing": r["filing_text"], "items": []}
            order.append(c)
        per_client[c]["items"].extend(r["items"])
    lines, idx, n_items, total_chars = [], 0, 0, 0
    for c in order:
        filing = per_client[c]["filing"]
        items = per_client[c]["items"]
        groups, cur, cur_chars = [], [], len(filing)
        for it in items:
            L = len(it["text"])
            if cur and (cur_chars + L > SESSION_BUDGET
                        or len(cur) >= MAX_ITEMS):
                groups.append(cur)
                cur, cur_chars = [], len(filing)
            cur.append(it); cur_chars += L
        if cur:
            groups.append(cur)
        for g in groups:
            plan = [[d["client"] for d in g[i:i + CHUNK]]
                    for i in range(0, len(g), CHUNK)]
            rec = {"batch": f"{bill}#c{idx:04d}", "client_name": c,
                   "chunk": 1, "chunks": 1,
                   "clients": [d["client"] for d in g],
                   "chunk_plan": plan, "filing_text": filing, "items": g}
            lines.append(json.dumps(rec))
            total_chars += len(filing) + sum(len(d["text"]) for d in g)
            n_items += len(g)
            idx += 1
    text = "\n".join(lines) + "\n"
    return text, {"n_clients": n_items, "n_orgs": len(order), "n_batches": idx, "sha256": sha_text(text), "serve_chars": total_chars}


NAACP = "NATIONAL ASSOCIATION FOR THE ADVANCEMENT OF COLORED PEOPLE"
NAACP_SECS = ["SEC_1402", "SEC_1411", "SEC_1415", "SEC_1431", "SEC_1432", "SEC_1481", "SEC_1482", "SEC_1486", "SEC_1501", "SEC_1607",
              "SEC_1613", "SEC_2001", "SEC_2007", "SEC_2301", "SEC_2401"]


def section_status_resplit(old, new):
    unres = {(b, f"SEC_{n}") for (b, v), nums in UNRESOLVED.items() for n in nums}
    st = {}
    for b in AFFECTED:
        o = old[(old.bill_id == b) & old.is_canon]
        n = new[(new.bill_id == b) & new.is_canon]
        ot = dict(zip(o.sec_label, o.text))
        for k, t in zip(n.sec_label, n.text):
            if k in ot:
                st[(b, k)] = "unresolved" if (b, k) in unres else ("unchanged" if ot[k] == t else "text changed")
            else:
                st[(b, k)] = "new"
    return st


def pairs_resplit(old, new, read_v4b, link_mats):
    sec_status = section_status_resplit(old, new)
    pairs, mats = [], {}
    for b in AFFECTED:
        m = link_mats[b]
        pos = read_v4b[b]
        read = set(zip(pos.client_name, pos.section_key))
        todo = pd.DataFrame(0, index=m.index, columns=m.columns, dtype="int8")
        for c in m.index:
            row = m.loc[c]
            for s in m.columns:
                if row[s] <= 0:
                    continue
                stt = sec_status[(b, s)]
                reason = None
                if stt == "new":
                    reason = "new Section"
                elif stt == "text changed":
                    reason = "text changed"
                elif stt == "unresolved":
                    if (c, s) not in read:
                        reason = "UNRESOLVED Section, never read"
                elif b == "hr1947-113" and c == NAACP and s in NAACP_SECS:
                    reason = "NAACP re-read"
                elif (c, s) in read:
                    pass
                else:
                    reason = "new link on an existing Section"
                if reason and not reason.startswith("UNRESOLVED"):
                    todo.loc[c, s] = 1
                    pairs.append(dict(bill=b, client_name=c, section_key=s, reason=reason))
        mats[b] = todo.loc[todo.sum(axis=1) > 0, todo.sum(axis=0) > 0]
    return pd.DataFrame(pairs), mats


def pairs_b1b8():
    rows = []
    for f in sorted((DATA / "answers" / "v4b").glob("agent_*.jsonl")):
        worker = f.name[len("agent_"):-len(".jsonl")]
        if worker.split("-")[0] not in {f"b{i}" for i in range(1, 9)}:
            continue
        for line in open(f):
            line = line.strip()
            if line:
                r = json.loads(line)
                c, s = r["client"].split(SEP, 1)
                rows.append((r["batch"].split("#", 1)[0], c, s, r["batch"]))
    return pd.DataFrame(rows, columns=["bill", "client_name", "section_key", "original_batch"])

SYSTEM_PROMPT = """You are an experienced political-science analyst who covers lobbying and Congress. Each
batch is ONE organization's LDA filing text for one bill, followed by the full text of
specific SECTIONS of that bill.

Your task, for EACH section item: estimate the POSITION THE ORGANIZATION HELD toward
that section, as a careful analyst would have estimated it AT THE TIME THE BILL WAS
PENDING, before anyone knew the outcome. This is an analyst's judgment, not a
text-extraction task. The filing text is your primary evidence of what the organization
was working on and how it framed that work; you SHOULD combine it with what you know
about the organization — its mission, industry, membership, and institutional
interests — to judge where it stood on this section's specific policy content.

TIME DISCIPLINE: reason only from what could be known while the bill was pending. Do
not use the bill's eventual outcome, the section's fate, later amendments, later public
statements, or anything else that happened afterward. Judge as if the vote has not yet
occurred.

For each section, answer a CONTINUOUS strength in [0,1]: 0.0 = strong opposition to
this section, 0.5 = neutral, 1.0 = strong support. Use the full scale — a careful
analyst distinguishes 0.80 from 0.95 — and do not snap to 0/0.5/1. Set amend=true when
the organization's goal is best described as MODIFYING this section rather than passing
or defeating it (amend is a distinct stance, not weak support). Weak
evidence with clear interests can still be a directional estimate.

unclear=true means: even a careful analyst could NOT form a directional estimate for
this organization on THIS section — its interests are genuinely ambiguous or orthogonal
to what the section does, and the filing gives no help. Use it honestly, but do NOT set
it merely because the filing text is silent on the section: when the organization's
known interests clearly point somewhere on this section's content, give the directional
estimate. Never default to support, and never assign
everything 0.5.

The "client" field of each answer object is the ITEM id, copied VERBATIM from the
item's "### ITEM" line (organization name, two vertical bars, section key). Answer ONLY
a JSON array, one object per section item, same order as served, no prose outside JSON.
"""
WRAP_COLS = 1000
MODEL = "claude-sonnet-5"
ALLOWED_TOOLS = ['Bash(python3:*)', 'Bash(echo:*)', 'Bash(cat:*)', 'Bash(grep:*)', 'Bash(date:*)', 'Bash(sleep:*)', 'Bash(ls:*)', 'Read', 'Write', 'Edit']


def _wrap(text, cols=WRAP_COLS):
    out = []
    for line in text.split("\n"):
        while len(line) > cols:
            out.append(line[:cols])
            line = line[cols:]
        out.append(line)
    return "\n".join(out)


# USED IN CHAPTER 5 SECTION Deriving Position Data
def user_message(rec):
    if rec.get("chunk_plan"):
        by_id = {d["client"]: d for d in rec["items"]}
        k = len(rec["chunk_plan"])
        head = (f"==== ORGANIZATION: {rec['client_name']} — COMPLETE LDA FILING TEXT for this bill ({len(rec['filing_text']):,} "
                "chars), served ONCE for this whole client-batch ====\n"
                f"{rec['filing_text']}\n\n"
                f"==== SECTIONS TO SCORE ({len(rec['items'])} items in {k} chunks) — per the SYSTEM PROMPT: an analyst's estimate for "
                "EACH specific section, filing text as primary evidence plus the organization's institutional interests; differentiate "
                "section by section — a bill-level stance is not by itself evidence about any specific section. Work CHUNK BY CHUNK: "
                "answer and record each chunk (record.py --chunk) before starting the next ====\n\n")
        body = ""
        for ci, ids in enumerate(rec["chunk_plan"], 1):
            body += f"== CHUNK {ci} of {k} ({len(ids)} items) ==\n\n"
            body += "".join(f"### ITEM {by_id[i]['client']}\n[SECTION {by_id[i]['section_key']}]\n{by_id[i]['text']}\n\n" for i in ids)
        return head + body
    head = (f"==== ORGANIZATION: {rec['client_name']} — COMPLETE LDA FILING TEXT for this bill ({len(rec['filing_text']):,} chars) ====\n"
            f"{rec['filing_text']}\n\n"
            f"==== SECTIONS TO SCORE ({len(rec['items'])}) — per the SYSTEM PROMPT: an analyst's estimate for EACH specific section, filing "
            "text as primary evidence plus the organization's institutional interests; differentiate section by section — a bill-level "
            "stance is not by itself evidence about any specific section ====\n\n")
    body = "".join(f"### ITEM {d['client']}\n[SECTION {d['section_key']}]\n{d['text']}\n\n" for d in rec["items"])
    return head + body


def serve_file_text(rec, prompt=SYSTEM_PROMPT):
    um = user_message(rec)
    return ("---- SYSTEM PROMPT (verbatim, queue/system_prompt.txt) ----\n" + prompt
            + "\n\n---- USER MESSAGE (FULL text; long lines wrapped at " f"{WRAP_COLS} cols for your Read tool — wrapping only inserts newlines) ----\n"
            + _wrap(um) + "\n---- END ----\n")


def _unit_float(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and 0.0 <= v <= 1.0


def check_record(rec):
    base = {"client", "batch", "strength", "amend", "unclear"}
    assert isinstance(rec, dict) and base <= set(rec) <= base | {"dup_count"}, rec
    assert _unit_float(rec["strength"]) and isinstance(rec["amend"], bool) and isinstance(rec["unclear"], bool), rec


def parse_answers_v3():
    out = defaultdict(set)
    for f in sorted((DATA / "answers" / "v3").glob("agent_*.jsonl")):
        for line in open(f):
            line = line.strip()
            if line:
                r = json.loads(line)
                out[r["batch"].split("#", 1)[0]].add(r["client"])
    return dict(out)


def extract_filings(bills):
    billre = re.compile(r"\b([a-z]+\d+-\d+)\b")
    rows = []
    for ch in pd.read_csv(DATA / "lobbyview/lobbyview_issue_text/lobbyview_issue_text.csv", usecols=["report_uuid", "general_issue_code", "bill_id_agg", "issue_text"],
                          dtype=str, chunksize=300_000, on_bad_lines="skip"):
        ch = ch.dropna(subset=["bill_id_agg"])
        for ru, gic, agg, txt in zip(ch.report_uuid, ch.general_issue_code, ch.bill_id_agg, ch.issue_text):
            for b in set(billre.findall(agg.lower())) & bills:
                rows.append((b, ru, gic, txt))
    return pd.DataFrame(rows, columns=["bill_id", "report_uuid", "general_issue_code", "issue_text"])


def print_path(bill, version, fmt):
    return PRINTS / bill / f"{version}.{fmt}"


# USED IN CHAPTER 5 SECTION Classifying Section Outcomes
# USED IN APPENDIX B SECTION Legislative Text Preparation
def stage_outcomes(old, new, pm, bills_all, bills90):
    b0 = regenerate(bills_all, old)
    f1, e1, s1 = regenerate_renum(bills90, old, fix=True, survey_added=True)
    s184 = set(zip(e1.bill_id, e1.section_key))
    m = f1.merge(b0[b0.bill_id.isin(bills90)], on=K, how="outer", suffixes=("", "_stored"), indicator=True)
    diff = m[(m.status != m.status_stored) | (m.side != m.side_stored) | (m.provision_id != m.provision_id_stored) | (m.print_of_label != m.print_of_label_stored)]
    dk = set(zip(diff.bill_id, diff.section_key))
    c0, _, _ = regenerate_renum(AFFECTED, new, fix=False)
    _, e_probe, _ = regenerate_renum(AFFECTED, new, fix=True)
    scr_c = set(zip(e_probe.bill_id, e_probe.section_key))
    extra = {}
    for b, s in sorted((b, s) for (b, s) in s184 if b in AFFECTED and (b, s) not in scr_c):
        extra.setdefault(b, []).append(s)
    f2, e2, s2 = regenerate_renum(AFFECTED, new, fix=True, extra=extra, survey_added=True)
    other = sorted({b for b, s in dk if b not in AFFECTED})
    cols = K + ["status", "side", "iw", "ew"]
    T = pd.concat([f2[f2.bill_id.isin(AFFECTED)][cols], f1[f1.bill_id.isin(other)][cols]], ignore_index=True)
    T = T.sort_values(K).reset_index(drop=True)
    pmi = pm.set_index(["bill_id", "version"])
    ft = old[(old.sec_label == "FULL_TEXT") & old.bill_id.isin(bills_all)]
    body = {(r.bill_id, r.version): legislative_text(r.fmt, print_path(r.bill_id, r.version, pmi.loc[(r.bill_id, r.version), "format"])) for r in ft.itertuples()}
    ftb = sorted({b for b, g in old[old.bill_id.isin(bills_all)].groupby("bill_id") if "FULL_TEXT" in set(g[g.version.isin(_endpoints(set(g.version)))].sec_label)})
    ftb = [b for b in ftb if b not in AFFECTED]
    mod = old[old.bill_id.isin(ftb)].copy()
    mod["text"] = [body.get((b, v), t) if lab == "FULL_TEXT" else t for b, v, lab, t in zip(mod.bill_id, mod.version, mod.sec_label, mod.text)]
    base = regenerate(ftb, old[old.bill_id.isin(ftb)])
    fixd = regenerate(ftb, mod)
    mm = fixd.merge(base, on=K, how="outer", suffixes=("", "_before"))
    mm["changed"] = (mm.status != mm.status_before) | (mm.side != mm.side_before)
    bad = sorted(set(mm[mm.changed & (mm.section_key != "FULL_TEXT")].bill_id))
    if bad:
        mm.loc[mm.bill_id.isin(bad), ["status", "side", "provision_id"]] = mm.loc[mm.bill_id.isin(bad), ["status_before", "side_before", "provision_id_before"]].values
        mm.loc[mm.bill_id.isin(bad), ["iw", "ew"]] = mm.loc[mm.bill_id.isin(bad), ["iw_before", "ew_before"]].values
        mm["changed"] = (mm.status != mm.status_before) | (mm.side != mm.side_before)
    add = mm[mm.bill_id.isin(set(mm[mm.changed].bill_id))][cols]
    T = pd.concat([T, add], ignore_index=True).sort_values(K).reset_index(drop=True)
    rest = b0[~b0.bill_id.isin(set(T.bill_id))][cols]
    T = pd.concat([T, rest], ignore_index=True)
    sv = pd.concat([s1[~s1.bill_id.isin(AFFECTED)], s2], ignore_index=True)
    sv = sv[sv.decision == "re-matched"]
    new_st = {(b, k): (st, sd, a, e) for b, k, st, sd, a, e in zip(sv.bill_id, sv.section_key, sv.new_status, sv.new_side, sv.new_iw, sv.new_ew)}
    counterparts = set(zip(sv.bill_id, sv.counterpart))
    keys = list(zip(T.bill_id, T.section_key))
    drop = np.array([k in counterparts for k in keys]) & (T.status == "removed").to_numpy()
    T["status"] = [new_st[k][0] if k in new_st else s for k, s in zip(keys, T.status)]
    T["side"] = [new_st[k][1] if k in new_st else s for k, s in zip(keys, T.side)]
    T["iw"] = [new_st[k][2] if k in new_st else s for k, s in zip(keys, T.iw)]
    T["ew"] = [new_st[k][3] if k in new_st else s for k, s in zip(keys, T.ew)]
    return T[~drop].reset_index(drop=True)


# USED IN CHAPTER 5 SECTION Classifying Section Outcomes
# USED IN APPENDIX J SECTION Width of the Neutral Band
def stage_outcome_bands(old, new, pm, bills_all, bills90):
    global WORDCOUNT_BAND_HI, WORDCOUNT_BAND_LO
    out = {}
    for pct, (hi, lo) in WORDCOUNT_BANDS.items():
        WORDCOUNT_BAND_HI, WORDCOUNT_BAND_LO = hi, lo
        out[pct] = stage_outcomes(old, new, pm, bills_all, bills90)
    WORDCOUNT_BAND_HI, WORDCOUNT_BAND_LO = WORDCOUNT_BANDS[5]
    return out


def keyword_matrix(b, k):
    docs, _s, _a, _w = windowed_docs(b)
    m, info = build_matrix(bill_sections(b), docs, MIN_LEN, MAX_DF, k)
    return m.astype("int8") if len(m) else m


def keyword_links(b):
    m = keyword_matrix(b, KMIN)
    return int(m.values.sum()) if len(m) else 0


# USED IN CHAPTER 5 SECTION Section Linkage
# USED IN CHAPTER 5 SECTION Data, Actor Links, and Section Outcomes
def stage_links(sec, bills):
    _CACHE["sections"] = sec
    mats, rules, kw = {}, {}, {}
    for b in bills:
        mats[b], rules[b], _ = links(b)
        kw[b] = keyword_links(b)
    return mats, rules, kw


def records_frame(recs):
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(PC)
    for r in recs:
        cn, _, sk = r["client"].partition(SEP)
        w.writerow([cn, sk, r["strength"], r["amend"], r["unclear"]])
    buf.seek(0)
    return pd.read_csv(buf)


def old_readings(store, b):
    if b not in store:
        return None
    return records_frame(store[b])


def stake_long(mat):
    s = mat.reset_index().melt(id_vars="index", var_name="section_key", value_name="v")
    s = s[s.v == 1].rename(columns={"index": "client_name"})
    return s[["client_name", "section_key"]]


# USED IN CHAPTER 5 SECTION Deriving Position Data
# USED IN CHAPTER 5 SECTION Data, Actor Links, and Section Outcomes
# USED IN APPENDIX A SECTION Sources, Access, and Data Use
def readings_in_force(b, v4b, SRC):
    cur = old_readings(v4b, b)
    if cur is None:
        return None
    cur = cur[PC].copy()
    assert not cur.duplicated(["client_name", "section_key"]).any()
    cur["_ord"] = np.arange(len(cur), dtype=float)
    cur["reading"] = "existing"
    nxt = float(len(cur))
    for nm, q, store, suffix in SRC:
        qb = q[q.bill == b]
        qset = set(zip(qb.client_name, qb.section_key))
        lab = b + suffix
        if not qset and lab not in store:
            continue
        in_q = np.array([p in qset for p in zip(cur.client_name, cur.section_key)], bool)
        new = records_frame(store[lab])[PC] if lab in store else cur.iloc[0:0][PC].copy()
        assert not new.duplicated(["client_name", "section_key"]).any()
        assert set(zip(new.client_name, new.section_key)) == qset, (b, nm)
        new = new.merge(cur[["client_name", "section_key", "_ord"]].rename(columns={"_ord": "_o"}), on=["client_name", "section_key"], how="left")
        new["reading"] = np.where(new._o.notna(), f"{nm}, replaces an earlier reading", nm)
        new["_ord"] = np.where(new._o.notna(), new._o, nxt + np.arange(len(new), dtype=float))
        nxt += len(new)
        cur = pd.concat([cur[~in_q], new.drop(columns="_o")], ignore_index=True).sort_values("_ord", kind="stable").reset_index(drop=True)
    assert not cur.duplicated(["client_name", "section_key"]).any()
    return cur[PC + ["reading"]]


def coalition_matrix(b):
    m, how, n = links(b, docs_fn=bill_client_docs)
    return m.loc[m.sum(axis=1) > 0]


def section_key_map(old, new):
    kmap = []
    for b in AFFECTED:
        o = old[(old.bill_id == b) & old.is_canon].reset_index(drop=True)
        n = new[(new.bill_id == b) & new.is_canon].reset_index(drop=True)
        ot = dict(zip(o.sec_label, o.text))
        for r in n.itertuples():
            k = r.sec_label
            if k in ot:
                same = ot[k] == r.text
                kmap.append(dict(bill_id=b, old_key=k, new_key=k, relation="same key", text_unchanged="yes" if same else "no"))
    return pd.DataFrame(kmap)


def stage_queue(old, sec, todo, excl, v4b_bills, v3, fo_bills, write_dir=None):
    notes = {"no_filing_text": {}, "missing_section_text": {}}
    rows, texts = [], {}

    def run(folder, b, mat, label, no_v3):
        text, e = build_bill(b, notes, no_v3_filter=no_v3, mat=mat, label=label, v3=v3)
        if folder == "v4b" and label in fo_bills:
            text, e = filing_once(label, text)
        for line in text.splitlines():
            if line:
                r = json.loads(line)
                for it in r["items"]:
                    rows.append((folder, label, r["batch"], r["client_name"], it["section_key"]))
        if write_dir is not None:
            (write_dir / folder / "queue").mkdir(parents=True, exist_ok=True)
            (write_dir / folder / "queue" / f"{label}.jsonl").write_text(text)
            texts.setdefault(folder, {})[label] = e

    _CACHE["sections"] = old
    for b in v4b_bills:
        run("v4b", b, coalition_matrix(b), b, b not in v3)
    _CACHE["sections"] = sec
    for b in AFFECTED:
        if b in todo and todo[b].size:
            run("READ_resplit", b, todo[b], b + "resplit", False)
    _CACHE["sections"] = old
    for b in sorted({b for b, c, s in excl["bills"]}):
        mat = coalition_matrix(b)
        for (bb, c, s) in excl["pairs"]:
            if bb == b and c in mat.index and s in mat.columns:
                mat.loc[c, s] = 0
        run("READ_b1b8", b, mat, b + "b1b8", b not in v3)
    return pd.DataFrame(rows, columns=["folder", "label", "batch", "client_name", "section_key"]), texts


WORKER_BLOCK = """You are WORKER <ID> for the position_pull_v4b ANALYST-ELICITATION reading of re-split Sections, in
<FOLDER> (read START_HERE.md
there, WORKER section, before starting).

YOU are the analyst AND the model: you read one organization's complete LDA
filing text and the text of specific bill sections, and ESTIMATE the
organization's position on EACH SECTION yourself, in-session, per the system
prompt: filing text as primary evidence PLUS the organization's known
institutional interests, judged as of when the bill was pending, NEVER using
the outcome or anything that happened after. Do NOT call any API, do NOT look for or
use any API key, do NOT install or import any SDK, do NOT make any network
model call. Zero spend is a hard requirement. Never read
outputs/position_pull_v3 or any other repository files for hints — the served batch plus your own knowledge of the
organization is your entire world.

FIRST ACTION: append one line to results/RUN_INFO.txt: your id <ID>, the
model name/version you are running as, the date. If your model is not the
Sonnet 5 family, STOP and report to the orchestrator instead of working.

Your agent id is <ID>. Loop, one batch at a time:

1. python3 next_batch.py --bill <BILL> --agent <ID>
   (atomically claims the next unanswered batch; prints the organization,
   the SECTION ITEMS list with char counts, and writes the full batch —
   system prompt + complete filing text + every section's text — to
   work/serve_<ID>.txt)
2. READ work/serve_<ID>.txt with your file-Read tool — ALL of it, in
   offset/limit chunks if long. ESTIMATE every section item per the system
   prompt: the analyst's judgment of the organization's position on THIS
   SECTION, from the filing evidence plus the organization's known
   interests, as of when the bill was pending. strength is CONTINUOUS in
   [0,1] (full scale; do not snap to 0/0.5/1); amend=true when the goal is
   modifying this section; unclear=true ONLY when even a careful analyst
   could not form a directional estimate (interests genuinely ambiguous or
   orthogonal AND the filing gives no help — filing silence alone is NOT
   unclear when the organization's interests clearly point somewhere).
3. Write ONLY the JSON array — one
   {"client": "<ITEM id copied VERBATIM, including the two | characters>",
    "strength": ..., "amend": ..., "unclear": ...}
   object per section item, same order as the SECTION ITEMS list — to
   answers_<ID>.json with your file-Write tool (NO heredocs, NO inline JSON
   in shell).
4. python3 record.py --batch '<the batch id from step 1>' --file answers_<ID>.json --agent <ID>
   If it errors, nothing was written: fix answers_<ID>.json and rerun it.
5. Repeat from 1. Stop when next_batch.py says every item of <BILL> is
   recorded (bill COMPLETE), or when your orchestrator recalls you. If only
   other agents' unexpired claims remain, wait a few minutes and re-run
   step 1. NEVER drop the --bill pin.

Never edit queue/, claims/, or another agent's files. When done or recalled,
report: batches recorded, anything you could not record, and roughly how
much of your context the work consumed (the pilot measures cost).

After appending your RUN_INFO line, read results/RUN_INFO.txt back and re-append if your
line is missing. Never read any other folder of the repository (other readings, outputs/,
earlier answers). You judge blind.
"""


def claude_command(folder, label, worker_no):
    wid = f"rs-{label}-w{worker_no:03d}"
    p = WORKER_BLOCK.replace("<FOLDER>", str(folder)).replace("<ID>", wid).replace("<BILL>", label)
    return wid, ["claude", "--model", MODEL, "-p", p, "--allowedTools", *ALLOWED_TOOLS]


def call_model(run_root, texts, api_key, workers_per_label=1):
    if not api_key:
        sys.exit("no API key; nothing was sent")
    env = dict(os.environ, ANTHROPIC_API_KEY=api_key)
    procs = []
    for folder, labels in texts.items():
        d = run_root / folder
        for sub in ("results", "claims", "work", "logs"):
            (d / sub).mkdir(parents=True, exist_ok=True)
        (d / "queue" / "system_prompt.txt").write_text(SYSTEM_PROMPT)
        man = {"prompt_sha256": sha_text(SYSTEM_PROMPT), "per_bill": {l: e for l, e in labels.items()}, "bill_order_fixed": list(labels),
               "total_items": sum(e["n_clients"] for e in labels.values())}
        (d / "queue" / "MANIFEST.json").write_text(json.dumps(man, indent=1) + "\n")
        for label in labels:
            for n in range(1, workers_per_label + 1):
                wid, cmd = claude_command(d, label, n)
                procs.append(subprocess.Popen(cmd, cwd=d, stdout=open(d / "logs" / f"{wid}.log", "w"), stderr=subprocess.STDOUT, env=env))
    for p in procs:
        p.wait()


def stage_sections_legacy(pm):
    rows = []
    for r in pm.itertuples():
        rr, _, _ = rows_for_print(r.bill_id, r.version, r.format, print_path(r.bill_id, r.version, r.format), corrected=False)
        rows.extend(rr)
    old = pd.DataFrame(rows)
    cv = {b: canon_of(g.version) for b, g in old.groupby("bill_id", sort=False)}
    old["is_canon"] = [cv[b] == v for b, v in zip(old.bill_id, old.version)]
    return old[SEC_COLS], cv


def has_usable_position(b, v4b):
    if b not in v4b:
        return False
    m, _, _ = links(b)
    cur = old_readings(v4b, b)
    return len(cur[~cur.unclear.astype(bool)].merge(stake_long(m), on=["client_name", "section_key"], how="inner")) > 0


def recut_bills(pm, old, cv, bills90, v4b):
    changed = set()
    for b, g in pm[pm.bill_id.isin(bills90)].groupby("bill_id", sort=False):
        used = {cv[b], *_endpoints(set(g.version))}
        for r in g[g.version.isin(used)].itertuples():
            rr, _, _ = rows_for_print(b, r.version, r.format, print_path(b, r.version, r.format), corrected=True)
            o = old[(old.bill_id == b) & (old.version == r.version)]
            if sorted(zip(o.sec_label, o.text)) != sorted((x["sec_label"], x["text"]) for x in rr):
                changed.add(b)
    _CACHE["sections"] = old
    hand = {b for b, v in set(ACT_PRINTS) | set(UNRESOLVED) | set(ALT_TEXT_PRINTS)}
    return sorted({b for b in changed if has_usable_position(b, v4b)} | hand)


# USED IN CHAPTER 4 SECTION The Ninety Bill Sample
# USED IN CHAPTER 5 SECTION Data, Actor Links, and Section Outcomes
# USED IN APPENDIX B SECTION Legislative Text Preparation
def stage_sections_corrected(pm, old, cv):
    crows = []
    for b in AFFECTED:
        g = pm[pm.bill_id == b]
        cvb = cv[b]
        canon_map, bare_ctx, canon_rep = None, None, frozenset()
        for v in [cvb] + [v for v in g.version if v != cvb]:
            r = g[g.version == v].iloc[0]
            rr, sup, keyed = rows_for_print(b, v, r.format, print_path(b, v, r.format), corrected=True,
                                            canon_map=canon_map, bare_ctx=bare_ctx, canon_repeated=canon_rep)
            if v == cvb:
                canon_map = {(u["num"], u["ctx"]): k for k, u, _ in keyed}
                bare_ctx = {u["num"]: u["ctx"] for k, u, _ in keyed if k == f"SEC_{u['num']}"}
                cnt = pd.Series([u["num"] for k, u, _ in keyed]).value_counts()
                canon_rep = frozenset(cnt[cnt > 1].index)
            for x in rr:
                x["is_canon"] = (v == cvb)
            crows.extend(rr)
    cor = pd.DataFrame(crows)[SEC_COLS + ["sec_num", "ctx", "kind", "heading_kind", "key_role"]]
    sec = pd.concat([old[~old.bill_id.isin(AFFECTED)], cor[SEC_COLS]], ignore_index=True)
    return cor, sec


def parse_folder(folder):
    records = {}
    for f in sorted(folder.glob("agent_*.jsonl")):
        for line in open(f):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            check_record(rec)
            records.setdefault((rec["batch"].split("#", 1)[0], rec["client"]), []).append(rec)
    merged = {}
    for key, occ in records.items():
        canon = json.dumps(occ[0], sort_keys=True)
        assert all(json.dumps(r, sort_keys=True) == canon for r in occ[1:]), key
        merged[key] = occ[0]
    by_label = defaultdict(list)
    for key in sorted(merged, key=lambda k: (k[0], merged[k]["batch"], k[1])):
        by_label[key[0]].append(merged[key])
    return dict(by_label)


def parse_answers(folder):
    return parse_folder(DATA / "answers" / folder)


# USED IN APPENDIX J SECTION Consistency Across Repeated Readings
def parse_rereads():
    out = []
    for d in sorted((DATA / "answers" / "rereads").iterdir()):
        for b, recs in parse_folder(d).items():
            out.append(records_frame(recs).assign(reread=d.name, bill_id=b))
    return pd.concat(out, ignore_index=True)[["reread", "bill_id"] + PC]


def jev_parse(variant, resp):
    out = dict(position=None, p_unclear=None, p_amend=None, refusal=[], model_returned=resp.get("model"),
               input_tokens=(resp.get("usage") or {}).get("input_tokens"), cost=(resp.get("usage") or {}).get("cost"))
    ans = resp.get("answers") or {}
    get = lambda k: ans.get(k) or {}
    pos, unc, amd = get("position"), get("unclear"), get("amend")
    score = pos.get("score") if pos.get("type") == "score" else None
    pu = unc.get("noul") if unc.get("type") == "noul" else None
    pa = amd.get("noul") if amd.get("type") == "noul" else None
    for k, a in (("position", pos), ("unclear", unc), ("amend", amd)):
        if a.get("type") == "refusal" or not a:
            out["refusal"].append(k)
    if score is not None:
        out["position"] = score / 6 if variant == "main" else 1 - score / 6
    if pu is not None:
        out["p_unclear"] = pu if variant == "main" else 1 - pu
    if pa is not None:
        out["p_amend"] = pa if variant == "main" else 1 - pa
    return out


def jev_cls(position, unclear):
    if unclear:
        return "unclear"
    if position is None:
        return None
    return "support" if position >= .55 else "oppose" if position <= .45 else "mid"


# USED IN APPENDIX A SECTION Sources, Access, and Data Use
def parse_jev():
    rows = []
    for stage in sorted(p.name for p in (DATA / "answers" / "jev").iterdir()):
        for variant in sorted(p.name for p in (DATA / "answers" / "jev" / stage).iterdir()):
            for f in sorted((DATA / "answers" / "jev" / stage / variant).glob("*.json")):
                rec = json.load(open(f))
                pr = jev_parse(variant, rec["response"])
                u = pr["p_unclear"] is not None and pr["p_unclear"] >= .5
                c = jev_cls(pr["position"], u) if (pr["position"] is not None or u) else None
                org, sk = rec["pair"].split(SEP)
                rows.append(dict(stage=stage, variant=variant, pair_id=f.stem, client_name=org, section_key=sk, position=pr["position"],
                                 p_unclear=pr["p_unclear"], p_amend=pr["p_amend"], cls=c, refusal=";".join(pr["refusal"]),
                                 model_returned=pr["model_returned"], input_tokens=pr["input_tokens"], cost_usd=rec.get("cost_usd")))
    return pd.DataFrame(rows)


def main():
    global PRINTS
    t0 = time.time()
    call = "--call-model" in sys.argv
    api_key = sys.argv[sys.argv.index("--api-key") + 1] if "--api-key" in sys.argv else ""
    if call and not api_key:
        sys.exit("--call-model needs --api-key KEY; nothing was sent")
    WORK.mkdir(parents=True, exist_ok=True)
    counts = scan_filing_counts()
    counts.to_csv(WORK / "bill_filing_counts.csv", index=False)
    universe_features().to_csv(WORK / "universe_features.csv", index=False)
    fp = failed_pool()
    comp, dev = deviation_index(fp)
    comp.to_csv(WORK / "vote_model_comparison.csv", index=False)
    dev.to_csv(WORK / "deviation_index.csv", index=False)
    order = draw_order(fp, pd.read_csv(WORK / "bill_filing_counts.csv"), pd.read_csv(WORK / "deviation_index.csv"))
    bill_list = select_bills(order, DEAD)
    rows, cats = final_vote_categories(fp)
    rows.to_csv(WORK / "final_votes.csv", index=False)
    cats.to_csv(WORK / "categories.csv", index=False)
    bill_list["category"] = bill_list.bill_id.map(dict(zip(cats.bill_id, cats.category)))
    bill_list.to_csv(WORK / "bill_list.csv", index=False)
    print(f"bill list: {len(bill_list)} bills ({len(DEAD)} replaced, kept as drawn), {time.time() - t0:.0f}s", flush=True)
    if "--download" in sys.argv:
        PRINTS = WORK / "billtext"
        govinfo_download(bill_list, PRINTS)
    pm = print_manifest(bill_list, PRINTS)
    pm.to_csv(WORK / "print_manifest.csv", index=False)
    terminal_dates(bill_list[~bill_list.bill_id.isin(DEAD)], fp).to_csv(WORK / "bill_terminal_dates.csv", index=False)
    print(f"prints: {len(pm)} on {pm.bill_id.nunique()} bills, {time.time() - t0:.0f}s", flush=True)
    bills_all = sorted(set(pm.bill_id))
    bills90 = [b for b in bills_all if b not in DEAD]
    _CACHE["filings"] = extract_filings(set(bills_all))
    print(f"filings: {len(_CACHE['filings']):,} rows, {time.time() - t0:.0f}s", flush=True)
    v4b = parse_answers("v4b")
    old, cv = stage_sections_legacy(pm)
    AFFECTED.extend(recut_bills(pm, old, cv, bills90, v4b))
    pd.DataFrame({"bill_id": AFFECTED}).to_csv(WORK / "recut_bills.csv", index=False)
    cor, sec = stage_sections_corrected(pm, old, cv)
    sec.to_parquet(WORK / "sections.parquet", index=False)
    print(f"sections: {len(sec):,} rows, {len(AFFECTED)} re-cut bills, {time.time() - t0:.0f}s", flush=True)
    outcomes = stage_outcome_bands(old, cor, pm, bills_all, bills90)
    outcomes[5].to_csv(WORK / "outcome_rows.csv", index=False)
    for pct in (1, 3, 10):
        outcomes[pct].to_csv(WORK / f"outcome_rows_band{pct}.csv", index=False)
    print(f"outcome rows: {len(outcomes[5]):,} (neutral bands 1, 3, 5, 10 percent), {time.time() - t0:.0f}s", flush=True)
    mats, rules, kw = stage_links(sec, bills90)
    (WORK / "links").mkdir(exist_ok=True)
    for b, m in mats.items():
        m.to_parquet(WORK / "links" / f"{b}.parquet")
    pd.DataFrame({"bill_id": list(rules), "rule": list(rules.values()), "keyword_links": [kw[b] for b in rules]}).to_csv(WORK / "link_rules.csv", index=False)
    # USED IN CHAPTER 5 SECTION Section Linkage
    for k in LINK_K_SENSITIVITY:
        (WORK / f"links_k{k}").mkdir(exist_ok=True)
        for b in bills90:
            (keyword_matrix(b, k) if rules[b] == "keyword" else mats[b]).to_parquet(WORK / f"links_k{k}" / f"{b}.parquet")
    print(f"links: {len(mats)} bills, {time.time() - t0:.0f}s", flush=True)
    section_key_map(old, cor).to_csv(WORK / "section_key_map.csv", index=False)
    _CACHE["sections"] = old
    for b in bills90:
        d = WORK / "coalitions" / b
        d.mkdir(parents=True, exist_ok=True)
        coalition_matrix(b).to_parquet(d / "client_section_matrix.parquet")
    _CACHE["sections"] = sec
    for b in bills90:
        coalition_matrix(b).to_parquet(WORK / "coalitions" / b / "client_section_matrix_corrected.parquet")
    v3 = parse_answers_v3()
    resplit = parse_answers("READ_resplit")
    b1b8 = parse_answers("READ_b1b8")
    print(f"answers: v4b {sum(map(len, v4b.values())):,}, READ_resplit {sum(map(len, resplit.values())):,}, READ_b1b8 {sum(map(len, b1b8.values())):,}, {time.time() - t0:.0f}s", flush=True)
    read_v4b = {b: records_frame(v4b[b]) for b in AFFECTED}
    PR, todo = pairs_resplit(old, cor, read_v4b, mats)
    A = pairs_b1b8()
    sec_status = section_status_resplit(old, cor)
    requeued = set(zip(PR.bill, PR.client_name, PR.section_key))
    retired = {(b, k) for b in AFFECTED for k in set(old[(old.bill_id == b) & old.is_canon].sec_label) - set(cor[(cor.bill_id == b) & cor.is_canon].sec_label)}
    changed = {k for k, v in sec_status.items() if v in ("text changed", "unresolved")}
    allA = set(zip(A.bill, A.client_name, A.section_key))
    excl = {(b, c, s) for (b, c, s) in allA if (b, c, s) in requeued or (b, s) in retired or (b, s) in changed}
    A = A[[(b, c, s) not in excl for b, c, s in zip(A.bill, A.client_name, A.section_key)]].drop_duplicates(["bill", "client_name", "section_key"])
    PR.to_csv(WORK / "pairs_READ_resplit.csv", index=False)
    A.to_csv(WORK / "pairs_READ_b1b8.csv", index=False)
    print(f"pairs to read: READ_resplit {len(PR):,}, READ_b1b8 {len(A):,} (excluded {len(excl):,}), {time.time() - t0:.0f}s", flush=True)
    if "--queue" in sys.argv or call:
        Q, texts = stage_queue(old, sec, todo, {"bills": allA, "pairs": excl}, [b for b in bills90 if b in v4b], v3,
                               {lab for lab, rs in v4b.items() if any("#c" in r["batch"] for r in rs)},
                               write_dir=WORK / "read_run" if call else None)
        Q.to_csv(WORK / "queue_pairs.csv", index=False)
        print(f"queue: {len(Q):,} pairs, {time.time() - t0:.0f}s", flush=True)
        if call:
            call_model(WORK / "read_run", texts, api_key)
    SRC = [("READ_resplit", PR, resplit, "resplit"), ("READ_b1b8", A, b1b8, "b1b8")]
    store, pos_rows = [], []
    for b in bills90:
        cur = readings_in_force(b, v4b, SRC)
        if cur is None:
            continue
        store.append(cur.assign(bill_id=b))
        pos = cur[~cur.unclear.astype(bool)].merge(stake_long(mats[b]), on=["client_name", "section_key"], how="inner")
        pos_rows.append(pos.assign(bill_id=b))
    pd.concat(store, ignore_index=True)[["bill_id"] + PC + ["reading"]].to_parquet(WORK / "readings_in_force.parquet", index=False)
    P = pd.concat(pos_rows, ignore_index=True)[["bill_id"] + PC + ["reading"]]
    P.to_parquet(WORK / "positions.parquet", index=False)
    print(f"positions: {len(P):,} actor-Section positions on {P[K].drop_duplicates().shape[0]:,} Sections of {P.bill_id.nunique()} bills, {time.time() - t0:.0f}s", flush=True)
    # USED IN APPENDIX A SECTION Sources, Access, and Data Use
    records_frame(v4b[CASE_STUDY]).to_csv(WORK / f"readings_{CASE_STUDY}.csv", index=False)
    parse_rereads().to_csv(WORK / "rereads.csv", index=False)
    J = parse_jev()
    J.to_csv(WORK / "jev_answers.csv", index=False)
    print(f"Chapter 3 readings: {len(v4b[CASE_STUDY]):,}; Jev answers: {len(J):,}, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
