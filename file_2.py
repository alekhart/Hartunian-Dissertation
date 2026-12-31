import argparse
import csv
import io
import hashlib
import json
import os
import re
import sys
import time
from dataclasses import dataclass, field
import pickle
from multiprocessing import Pool
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
import pandas as pd

DATA = Path("/home/USER/projects/Thesis/repo_final_work_2026-12-23/DATA")
WORK = Path("/home/USER/projects/Thesis/repo_final_work_2026-12-23/WORK")


K = ["bill_id", "section_key"]
POL = dict(rule="tolerance", tol=0.01, consec=2, max_rounds=100)
M7 = ["compromise", "mean_voter", "weighted_median", "prince", "butler", "nbs", "challenge"]
CONVS = ["record_newstop", "pair_newstop", "cfadded_newstop", "salE_newstop", "salP_newstop"]
PRED_COLS = ["bill_id", "section_key", "contested", "target", "category", "compromise", "mean_voter", "weighted_median", "prince", "butler",
             "nbs", "challenge", "scs", "scs_converged", "scs_rounds", "n_actors", "n_actors_salience_defined"]
REC_COLS = ["bill_id", "section_key", "specification", "org_index", "org", "base_point", "base_converged",
            "base_rounds", "sub_point", "sub_converged", "sub_rounds", "leverage", "status", "engine_params"]
BILL_RE = re.compile(r"\b([a-z]+)(\d+)-(\d+)\b")
BILLRE_06 = re.compile(r"\b([a-z]+\d+-\d+)\b")
ISSUE_TEXT = DATA / "lobbyview/lobbyview_issue_text/lobbyview_issue_text.csv"
LINK_SHARE_THRESHOLD = 0.005
AVAIL_PAS2 = {(1900 if int(p.stem[4:]) > 50 else 2000) + int(p.stem[4:]) for p in (DATA / "fec").glob("pas2*.zip")}
_CACHE = {}
D1_CONFIGS = {"current": dict(rule="current", max_rounds=10),
              "reference": dict(rule="current", max_rounds=100),
              "tol010": dict(rule="tolerance", tol=0.10, consec=2, max_rounds=100),
              "tol005": dict(rule="tolerance", tol=0.05, consec=2, max_rounds=100),
              "tol001": dict(rule="tolerance", tol=0.01, consec=2, max_rounds=100)}
D1_BANDS = [(1, 5, "01-05"), (6, 10, "06-10"), (11, 20, "11-20"), (21, 40, "21-40"), (41, 100, "41-100"), (101, 10**6, "101+")]



def csv_trip(df):
    return pd.read_csv(io.StringIO(df.to_csv(index=False)))


def as_str(df):
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    buf.seek(0)
    return pd.read_csv(buf, dtype=str, keep_default_na=False)


def congress_window(bill_id):
    congress = int(bill_id.rsplit("-", 1)[1])
    first = 1789 + 2 * (congress - 1)
    return {first, first + 1}


def congress_of_year(y):
    return (int(y) - 1787) // 2


def _reports():
    if "reports" not in _CACHE:
        r = pd.read_csv(DATA / "lobbyview/reports.csv", usecols=["report_uuid", "lob_id", "amount", "is_amendment", "filing_year"], low_memory=False).drop_duplicates("report_uuid")
        amend = r["is_amendment"].astype(str).str.strip().str.lower().isin(["true", "1", "t", "yes"])
        _CACHE["reports"] = r.loc[~amend, ["report_uuid", "lob_id", "amount", "filing_year"]]
    return _CACHE["reports"]


def _reports_full():
    if "reports_full" not in _CACHE:
        r = pd.read_csv(DATA / "lobbyview/reports.csv", usecols=["report_uuid", "lob_id", "amount", "is_amendment", "filing_year", "filing_period_code"],
                        low_memory=False).drop_duplicates("report_uuid")
        r["amend"] = r["is_amendment"].astype(str).str.strip().str.lower().isin(["true", "1", "t", "yes"])
        _CACHE["reports_full"] = r
    return _CACHE["reports_full"]


def _clients():
    if "clients" not in _CACHE:
        _CACHE["clients"] = pd.read_csv(DATA / "lobbyview/lobbyview_clients.csv", usecols=["lob_id", "client_name"]).dropna(subset=["client_name"])
    return _CACHE["clients"]


def scan_issue_text(bills):
    rows, pairs, text = [], [], []
    for ch in pd.read_csv(ISSUE_TEXT, usecols=["report_uuid", "general_issue_code", "bill_id_agg", "issue_text"], dtype=str, chunksize=300_000, on_bad_lines="skip"):
        has_text = ch.issue_text.fillna("").str.strip().str.len() > 0
        text.append(ch.assign(has_text=has_text).groupby("report_uuid").has_text.sum())
        c2 = ch.dropna(subset=["bill_id_agg"])
        for ru, gic, agg, txt in zip(c2.report_uuid, c2.general_issue_code, c2.bill_id_agg, c2.issue_text):
            low = agg.lower()
            for b in set(BILLRE_06.findall(low)) & bills:
                rows.append((b, ru, gic, txt))
            for a, n, c in BILL_RE.findall(low):
                pairs.append((ru, f"{a}{n}-{c}"))
    fil = pd.DataFrame(rows, columns=["bill_id", "report_uuid", "general_issue_code", "issue_text"])
    P = pd.DataFrame(pairs, columns=["report_uuid", "bill_id"]).drop_duplicates()
    T = pd.concat(text).groupby(level=0).sum()
    return fil, P, T


def issue_rows(years):
    rep = _reports_full()
    keep = set(rep[rep.filing_year.isin(years)].report_uuid)
    parts, n0 = [], 0
    for ch in pd.read_csv(ISSUE_TEXT, usecols=["report_uuid", "general_issue_code", "bill_id_agg", "issue_text"], dtype=str, chunksize=300_000, on_bad_lines="skip"):
        ch = ch.copy()
        ch["src_row"] = range(n0, n0 + len(ch))
        n0 += len(ch)
        parts.append(ch[ch.report_uuid.isin(keep)])
    it = pd.concat(parts, ignore_index=True)
    it = it.merge(rep[["report_uuid", "filing_year", "filing_period_code", "amend"]], on="report_uuid", how="left")
    it = it[it.filing_year.isin(years)].sort_values("src_row").reset_index(drop=True)
    it["issue_text_f"] = it.issue_text.fillna("")
    return it


def number_pattern(bill_id):
    typ, num = re.match(r"([a-z]+)(\d+)-\d+$", bill_id).groups()
    if typ == "hr":
        return rf"\bH\.?\s*R\.?\s*{num}\b"
    if typ == "s":
        return rf"(?<![A-Za-z.])S\.?\s*{num}\b"
    raise ValueError(f"no search rule written for bill type {typ}")


def searched_reports(bill, years):
    it = _CACHE["issue_rows"]
    y = it[it.filing_year.isin(list(years))]
    hit = y.issue_text_f.str.contains(number_pattern(bill), flags=re.I, regex=True)
    return y[hit & ~y.amend][["report_uuid", "filing_year", "filing_period_code"]].drop_duplicates("report_uuid").reset_index(drop=True)


def unlinked_years(P, T):
    rep = _reports().copy()
    rep["fy"] = pd.to_numeric(rep.filing_year, errors="coerce")
    rep = rep.dropna(subset=["fy"])
    rep["congress"] = rep.fy.map(congress_of_year)
    rep["linked"] = rep.report_uuid.isin(set(P.report_uuid))
    rep["text"] = rep.report_uuid.map(T).fillna(0) > 0
    out = {}
    for (c, y), d in rep.groupby(["congress", "fy"]):
        if d.linked.mean() < LINK_SHARE_THRESHOLD and 105 <= c <= 117:
            out[int(y)] = bool(d.text.mean() >= .5)
    return out


def correction(b, unlinked):
    miss = [y for y in congress_window(b) if y in unlinked]
    if not miss:
        return "none"
    if all(unlinked[y] for y in miss):
        return "search"
    return "sameyears"


# USED IN CHAPTER 5 SECTION Capability
# USED IN APPENDIX C SECTION Capability
def docs_spend(bill_id, windowed):
    fb = _CACHE["filings"]
    fb = fb[fb.bill_id == bill_id]
    m = fb.merge(_reports(), on="report_uuid", how="left").merge(_clients(), on="lob_id", how="left")
    m = m.dropna(subset=["client_name"])
    if windowed:
        m = m[m.filing_year.isin(congress_window(bill_id))]
    docs = m.dropna(subset=["issue_text"]).groupby("client_name")["issue_text"].apply(lambda s: " ".join(map(str, s)))
    spend = m.drop_duplicates(["client_name", "report_uuid"]).groupby("client_name").amount.sum()
    return docs, spend


# USED IN CHAPTER 5 SECTION Capability
def capability_table(b):
    docs, spend_all = docs_spend(b, windowed=False)
    clients = sorted(set(spend_all.index))
    _, spend_win = docs_spend(b, windowed=True)
    cl = pd.DataFrame({"client_name": clients, "bill_spend_windowed": spend_win.reindex(clients).to_numpy()})
    return csv_trip(cl).set_index("client_name"), list(docs.index)


def _client_total_spend(congress):
    key = f"cts_{congress}"
    if key not in _CACHE:
        m = _reports().merge(_clients(), on="lob_id", how="inner")
        years = {2 * congress + 1787, 2 * congress + 1788}
        m = m[pd.to_numeric(m.filing_year, errors="coerce").isin(years)]
        _CACHE[key] = m.groupby("client_name").amount.sum()
    return _CACHE[key]


# USED IN CHAPTER 5 SECTION Salience
def capability_salience(bill_spend, congress):
    total = _client_total_spend(congress)
    clients = sorted(set(bill_spend.index))
    rows = []
    for c in clients:
        bs = float(bill_spend.get(c, 0.0))
        ts = float(total.get(c, np.nan))
        sal = (bs / ts) if (ts and ts > 0) else np.nan
        sal = min(sal, 1.0) if sal == sal else np.nan
        rows.append({"client_name": c, "bill_spend": bs, "salience": sal})
    return pd.DataFrame(rows, columns=["client_name", "bill_spend", "salience"])


# USED IN CHAPTER 5 SECTION Salience
# USED IN APPENDIX C SECTION Salience and effective capability
def c2_salience(bills, P):
    rep = _reports()
    rep = rep.assign(nb=rep.report_uuid.map(P.groupby("report_uuid").size()).fillna(0).astype(np.int64))
    m = rep.merge(_clients(), on="lob_id", how="inner")
    m["year"] = pd.to_numeric(m.filing_year, errors="coerce")
    by_bill = P.groupby("bill_id").report_uuid.apply(set)
    out, win = {}, {}
    for b in bills:
        cong = int(b.rsplit("-", 1)[1])
        if cong not in win:
            mw = m[m.year.isin({2 * cong + 1787, 2 * cong + 1788})]
            win[cong] = (mw, mw.groupby("client_name").nb.sum())
        mw, denom = win[cong]
        focal = by_bill.get(b, set())
        num = mw[mw.report_uuid.isin(focal)].groupby("client_name").size() if focal else pd.Series(dtype=int)
        out[b] = (num, denom)
    return out


# USED IN CHAPTER 5 SECTION Salience
# USED IN APPENDIX C SECTION Salience and effective capability
def salience_measures(b, clients, num_den, how_b, unlinked):
    rep, cli, fil = _reports(), _clients(), _CACHE["filings"]
    if "rc" not in _CACHE:
        rc = rep.merge(cli, on="lob_id", how="inner")
        rc["fy"] = pd.to_numeric(rc.filing_year, errors="coerce")
        _CACHE["rc"] = rc.drop_duplicates(["client_name", "report_uuid"])
    rc = _CACHE["rc"]
    win = congress_window(b)
    if how_b == "sameyears":
        win = {y for y in win if y not in unlinked}
    den = rc[rc.fy.isin(win)].groupby("client_name").amount.agg(den_sum="sum", den_n="size", den_n_amount="count")
    fb = fil[fil.bill_id == b][["report_uuid"]].drop_duplicates()
    if how_b == "search":
        miss = [y for y in congress_window(b) if y in unlinked]
        fb = pd.concat([fb, searched_reports(b, miss)[["report_uuid"]]], ignore_index=True).drop_duplicates()
    m = fb.merge(rep, on="report_uuid", how="left").merge(cli, on="lob_id", how="left").dropna(subset=["client_name"])
    m = m[pd.to_numeric(m.filing_year, errors="coerce").isin(win)].drop_duplicates(["client_name", "report_uuid"])
    num = m.groupby("client_name").amount.agg(num_sum="sum", num_n="size", num_n_amount="count")
    fnum, fden = num_den
    sc2 = pd.DataFrame({"client_name": clients})
    a = sc2.client_name.map(fden).fillna(0).astype(int)
    f = sc2.client_name.map(fnum).fillna(0).astype(int)
    sc2["salience_c2"] = np.where(a > 0, f / a.replace(0, np.nan), np.nan)
    sc2 = pd.read_csv(io.StringIO(sc2.to_csv(index=False)), float_precision="round_trip")
    S = sc2.set_index("client_name")[["salience_c2"]].join(num).join(den).reset_index()
    reason = np.full(len(S), "", dtype=object)
    reason[(S.num_n.isna()).values] = "no windowed bill-linked report"
    reason[((S.num_n > 0) & (S.num_n_amount == 0)).values] = "every bill-linked windowed report lacks an amount"
    reason[(~(S.den_sum > 0)).values & (reason == "")] = "no positive windowed total expenditure"
    S["s_E"] = np.where(reason == "", S.num_sum / S.den_sum, np.nan)
    S["s_M"] = S.salience_c2
    S["s_P"] = S.s_M * S.s_E
    S["s_E_reason"] = reason
    return S


# USED IN CHAPTER 5 SECTION Capability
# USED IN APPENDIX C SECTION Capability
def completed_spend(b, cl, unlinked):
    rep, cli, fil = _reports(), _clients(), _CACHE["filings"]
    win = congress_window(b)
    miss = [y for y in win if y in unlinked]

    def spend_of(report_rows):
        m = report_rows.merge(rep, on="report_uuid", how="left").merge(cli, on="lob_id", how="left").dropna(subset=["client_name"])
        m = m[m.filing_year.isin(win)]
        d = m.drop_duplicates(["client_name", "report_uuid"])
        return d.groupby("client_name").amount.sum(), d
    fb = fil[fil.bill_id == b]
    _, d_link = spend_of(fb[["report_uuid"]])
    sr = searched_reports(b, miss)[["report_uuid"]]
    _, d_comp = spend_of(pd.concat([fb[["report_uuid"]], sr], ignore_index=True))
    linked_pairs = set(zip(d_link.client_name, d_link.report_uuid))
    new = d_comp[[p not in linked_pairs for p in zip(d_comp.client_name, d_comp.report_uuid)]]
    add = new.groupby("client_name").amount.sum()
    x = pd.DataFrame({"client_name": cl.index.values})
    x["stored_dollars"] = cl.bill_spend_windowed.fillna(0.0).values
    x["searched_dollars"] = add.reindex(x.client_name).fillna(0.0).values
    x["completed_dollars"] = x.stored_dollars + x.searched_dollars
    x = csv_trip(x).set_index("client_name")
    st = cl.bill_spend_windowed.fillna(0.0)
    comp = x.completed_dollars.astype(float).reindex(cl.index)
    ch = comp.notna().to_numpy() & (comp.to_numpy() != st.to_numpy(float))
    out = st.astype(float).copy()
    out[ch] = comp.to_numpy()[ch]
    return out, int(ch.sum()), x.searched_dollars.astype(float).reindex(cl.index)


def _rollcalls():
    if "rc_votes" not in _CACHE:
        rc = pd.read_csv(DATA / "voteview/HSall_rollcalls.csv", low_memory=False)
        rc = rc[rc.bill_number.notna()].copy()
        rc["bn"] = rc.bill_number.map(lambda s: re.sub(r"[^A-Z0-9]", "", str(s).upper()))
        rc["vt"] = rc.vote_question.map(_vt)
        rc["dt"] = pd.to_datetime(rc["date"], errors="coerce")
        _CACHE["rc_votes"] = rc
    return _CACHE["rc_votes"]


_PASS = ["on passage", "passage of the bill", "on the joint resolution", "suspend the rules and pass",
         "concur in senate amendment", "concur in the senate amendment"]
_CLOT = ["cloture", "motion to proceed"]
_EXCLUDE = ["recommit", "table", "amendment", "previous question", "instruct", "adjourn"]


def _vt(q):
    ql = str(q).lower()
    if any(e in ql for e in _EXCLUDE):
        return "other"
    if any(p in ql for p in _PASS):
        return "passage"
    if any(p in ql for p in _CLOT):
        return "cloture"
    return "other"


def _members():
    if "mem" not in _CACHE:
        _CACHE["mem"] = pd.read_csv(DATA / "voteview/HSall_members.csv", low_memory=False)
    return _CACHE["mem"]


def decisive_roster(bill_id):
    prefix = "".join(ch for ch in bill_id.split("-")[0] if not ch.isdigit())
    num = "".join(ch for ch in bill_id.split("-")[0] if ch.isdigit())
    congress = int(bill_id.split("-")[-1])
    target = (prefix + num).upper()
    rc = _rollcalls()
    cand = rc[(rc.congress == congress) & (rc.bn == target)]
    g = cand[cand.vt == "passage"]
    if not len(g):
        g = cand[cand.vt == "cloture"]
    if not len(g):
        return pd.DataFrame()
    dec = g.sort_values("dt").iloc[-1]
    code = "H" if dec.chamber == "House" else "S"
    try:
        v = pd.read_csv(DATA / f"voteview/{code}{congress}_votes.csv", low_memory=False, usecols=["rollnumber", "icpsr", "cast_code"])
    except Exception:
        return pd.DataFrame()
    v0 = v[v.rollnumber == dec.rollnumber]
    mem = _members()
    mc = mem[mem.congress == congress][["icpsr", "bioname", "state_abbrev", "party_code"]]
    r = v0.merge(mc, on="icpsr", how="left").dropna(subset=["bioname"])
    r["surname"] = r["bioname"].str.split(",").str[0].str.upper().str.strip()
    r["office"] = "H" if dec.chamber == "House" else "S"
    return r[["icpsr", "bioname", "surname", "state_abbrev", "office"]]


PAS2_COLS = ["CMTE_ID", "AMNDT_IND", "RPT_TP", "TRANSACTION_PGI", "IMAGE_NUM", "TRANSACTION_TP",
             "ENTITY_TP", "NAME", "CITY", "STATE", "ZIP_CODE", "EMPLOYER", "OCCUPATION",
             "TRANSACTION_DT", "TRANSACTION_AMT", "OTHER_ID", "CAND_ID", "TRAN_ID", "FILE_NUM",
             "MEMO_CD", "MEMO_TEXT", "SUB_ID"]
CM_COLS = ["CMTE_ID", "CMTE_NM", "TRES_NM", "CMTE_ST1", "CMTE_ST2", "CMTE_CITY", "CMTE_ST",
           "CMTE_ZIP", "CMTE_DSGN", "CMTE_TP", "CMTE_PTY_AFFILIATION", "CMTE_FILING_FREQ",
           "ORG_TP", "CONNECTED_ORG_NM", "CAND_ID"]
WEBALL_COLS = ["CAND_ID", "CAND_NAME", "CAND_ICI", "PTY_CD", "CAND_PTY_AFFILIATION", "TTL_RECEIPTS",
               "TRANS_FROM_AUTH", "TTL_DISB", "TRANS_TO_AUTH", "COH_BOP", "COH_COP", "CAND_CONTRIB",
               "CAND_LOANS", "OTHER_LOANS", "CAND_LOAN_REPAY", "OTHER_LOAN_REPAY", "DEBTS_OWED_BY",
               "TTL_INDIV_CONTRIB", "CAND_OFFICE_ST", "CAND_OFFICE_DISTRICT", "SPEC_ELECTION",
               "PRIM_ELECTION", "RUN_ELECTION", "GEN_ELECTION", "GEN_ELECTION_PCT",
               "OTHER_POL_CMTE_CONTRIB", "POL_PTY_CONTRIB", "CVG_END_DT", "INDIV_REFUNDS", "CMTE_REFUNDS"]
_SUFFIX = {"INC", "LLC", "CORP", "CO", "COMPANY", "PAC", "FUND", "FEDERAL", "POLITICAL", "ACTION",
           "COMMITTEE", "THE", "OF", "AND", "ASSOCIATION", "ASSN", "NATIONAL", "AMERICAN", "US",
           "USA", "CONGRESSIONAL", "LP", "LTD", "GROUP", "HOLDINGS", "EMPLOYEES"}
_GENERIC = {"ENERGY", "HEALTH", "RESOURCES", "CHEMICAL", "SERVICES", "COMPANIES", "INSTITUTE",
            "ALLIANCE", "COUNCIL", "CORPORATION", "INTERNATIONAL", "SYSTEMS", "INDUSTRIES",
            "PRODUCTS", "MANAGEMENT", "ENTERPRISES", "GLOBAL", "SOLUTIONS", "CLIENT", "AMERICA",
            "AMERICAS", "AMERICANS", "CENTER", "BUREAU", "UNION", "WORKERS", "FOUNDATION",
            "POLICY", "RURAL"}
_STATES = {"ALABAMA", "ALASKA", "ARIZONA", "ARKANSAS", "CALIFORNIA", "COLORADO", "CONNECTICUT",
           "DELAWARE", "FLORIDA", "GEORGIA", "HAWAII", "IDAHO", "ILLINOIS", "INDIANA", "IOWA",
           "KANSAS", "KENTUCKY", "LOUISIANA", "MAINE", "MARYLAND", "MICHIGAN", "MINNESOTA",
           "MISSISSIPPI", "MISSOURI", "MONTANA", "NEBRASKA", "NEVADA", "HAMPSHIRE", "JERSEY",
           "MEXICO", "YORK", "CAROLINA", "DAKOTA", "OHIO", "OKLAHOMA", "OREGON", "TENNESSEE",
           "TEXAS", "UTAH", "VERMONT", "VIRGINIA", "WASHINGTON", "WISCONSIN", "WYOMING"}


def norm_tokens(name):
    toks = re.findall(r"[A-Za-z]{3,}", str(name).upper())
    return set(t for t in toks if t not in _SUFFIX)


def _distinctive(name):
    return {t for t in norm_tokens(name) if t not in _GENERIC and t not in _STATES and len(t) >= 3}


def committee_matcher(client_names):
    cd = {c: _distinctive(c) for c in client_names}
    cd = {c: d for c, d in cd.items() if d}

    def match(cmte_nm, org_nm):
        ct = norm_tokens(cmte_nm) | norm_tokens(org_nm)
        for c, d in cd.items():
            if d <= ct:
                return c
        return None
    return match


def cycle_suffixes(congress):
    y = 2 * congress + 1788
    return [str(c)[-2:] for c in (y - 2, y) if c in AVAIL_PAS2]


def _load_fec(kind, suffixes):
    key = (kind, tuple(suffixes))
    if key in _CACHE:
        return _CACHE[key]
    if kind == "weball":
        wb = pd.concat([pd.read_csv(DATA / f"election/weball{s}.zip", sep="|", header=None, names=WEBALL_COLS, compression="zip", low_memory=False)
                        for s in suffixes], ignore_index=True)
        wb["surname"] = wb["CAND_NAME"].astype(str).str.split(",").str[0].str.upper().str.strip()
        wb["first"] = wb["CAND_NAME"].astype(str).str.split(",").str[1].fillna("").str.strip().str.upper()
        wb["office"] = wb["CAND_ID"].astype(str).str[0]
        out = wb
    elif kind == "cm":
        cm = pd.concat([pd.read_csv(DATA / f"election/cm{s}.zip", sep="|", header=None, names=CM_COLS, compression="zip", low_memory=False)
                        for s in suffixes], ignore_index=True)
        out = cm.drop_duplicates("CMTE_ID")[["CMTE_ID", "CMTE_NM", "CONNECTED_ORG_NM", "ORG_TP"]]
    else:
        frames = []
        for s in suffixes:
            df = pd.read_csv(DATA / f"fec/pas2{s}.zip", sep="|", header=None, names=PAS2_COLS, compression="zip",
                             usecols=["CMTE_ID", "TRANSACTION_TP", "TRANSACTION_AMT", "CAND_ID"],
                             dtype={"CAND_ID": str, "CMTE_ID": str, "TRANSACTION_TP": str}, low_memory=False)
            frames.append(df[df.TRANSACTION_AMT > 0])
        out = pd.concat(frames, ignore_index=True)
    _CACHE[key] = out
    return out


def match_roster_to_fec(roster, wb):
    out = []
    for r in roster.itertuples():
        c = wb[(wb.surname == r.surname) & (wb.CAND_OFFICE_ST == r.state_abbrev) & (wb.office == r.office)]
        if c.CAND_ID.nunique() > 1:
            parts = str(getattr(r, "bioname", "")).split(",")
            mfirst = parts[1].strip().upper().split()[0] if len(parts) > 1 and parts[1].strip() else ""
            if mfirst:
                c2 = c[c["first"].str.startswith(mfirst)]
                if len(c2):
                    c = c2
        if len(c):
            best = c.sort_values("TTL_RECEIPTS", ascending=False).iloc[0]
            out.append({"icpsr": r.icpsr, "bioname": r.bioname, "CAND_ID": best.CAND_ID})
    return pd.DataFrame(out)


# USED IN CHAPTER 5 SECTION Campaign Finance and Lobbying Disclosures
def fec_client_money(bill_id, clients):
    congress = int(bill_id.split("-")[-1])
    suffixes = cycle_suffixes(congress)
    if not suffixes or not clients:
        return None
    roster = decisive_roster(bill_id)
    if not len(roster):
        return None
    cands = match_roster_to_fec(roster, _load_fec("weball", suffixes))
    if not len(cands):
        return None
    pas2 = _load_fec("pas2", suffixes)
    contribs = pas2[pas2.CAND_ID.isin(set(cands.CAND_ID))].copy()
    contribs = contribs.merge(_load_fec("cm", suffixes), on="CMTE_ID", how="left").merge(cands, on="CAND_ID", how="left")
    match = committee_matcher(clients)
    contribs["client"] = [match(n, o) for n, o in zip(contribs.CMTE_NM, contribs.CONNECTED_ORG_NM)]
    linked = contribs.dropna(subset=["client"])
    FOR = linked[linked.TRANSACTION_TP.isin(["24K", "24E"])]
    per_client = FOR.groupby("client").TRANSACTION_AMT.sum().rename("for_amount").reset_index()
    return csv_trip(per_client).set_index("client")["for_amount"]


# USED IN CHAPTER 5 SECTION Effective Capability
# USED IN APPENDIX C SECTION Salience and effective capability
def stake_frames(pos, cs_spend, sal):
    p = pos.copy()
    p["spend"] = cs_spend.reindex(p.client_name).to_numpy()
    p["sal"] = sal.reindex(p.client_name).to_numpy()
    frames = {}
    for sec, gg in p.groupby("section_key"):
        f = pd.DataFrame({"client_name": gg.client_name.values,
                          "x": gg.strength.astype(float).values,
                          "spend": gg.spend.astype(float).values,
                          "s": gg.sal.astype(float).values})
        f["c"] = np.log1p(f["spend"])
        sides = set(np.where(gg.strength < 0.5, "o", "s"))
        frames[sec] = (f, len(sides) == 2)
    return frames


# USED IN CHAPTER 5 SECTION Classifying Section Outcomes
# USED IN CHAPTER 5 SECTION Model Rules
def main_inputs(log=print):
    t0 = time.time()
    P1 = pd.read_parquet(WORK / "positions.parquet")
    outc = pd.read_csv(WORK / "outcome_rows.csv")
    cat = pd.read_csv(WORK / "bill_list.csv").drop_duplicates("bill_id").set_index("bill_id").category
    pop = pd.read_csv(WORK / "categories.csv")
    pm = pd.read_csv(WORK / "print_manifest.csv")
    fil, Pall, Text = scan_issue_text(set(pm.bill_id))
    _CACHE["filings"] = fil
    unlinked = unlinked_years(Pall, Text)
    Puniv = Pall[Pall.report_uuid.isin(set(_reports().report_uuid))]
    log(f"issue text scanned: {len(fil):,} filing rows, {len(Pall):,} report-bill pairs; years without bill links (text held): {unlinked}; {time.time() - t0:.0f}s")
    bills = sorted(set(P1.bill_id) & set(cat.index))
    how = {b: correction(b, unlinked) for b in bills}
    yrs = sorted({y for b in bills if how[b] == "search" for y in congress_window(b) if y in unlinked})
    _CACHE["issue_rows"] = issue_rows(yrs) if yrs else None
    c2 = c2_salience(bills, Puniv)
    side = {(b, s): (st, sd) for b, s, st, sd in zip(outc.bill_id, outc.section_key, outc.status, outc.side)}
    frames, kmap, salv, fec_clients, notes, caps, comp = {}, {}, [], {}, {}, {}, []
    for b in bills:
        cl, docs_clients = capability_table(b)
        caps[b] = capability_salience(docs_spend(b, windowed=False)[1], int(b.rsplit("-", 1)[1]))
        fec_clients[b] = docs_clients
        S = salience_measures(b, list(cl.index), c2[b], how[b], unlinked)
        S["bill_id"] = b
        salv.append(S[["bill_id", "client_name", "s_M", "s_E", "s_P", "num_sum", "den_sum", "s_E_reason"]])
        sal = csv_trip(S[["client_name", "salience_c2"]].rename(columns={"salience_c2": "salience"})).set_index("client_name").salience
        if how[b] == "search":
            spend, n_ch, srch = completed_spend(b, cl, unlinked)
            notes[b] = n_ch
            comp.append(pd.DataFrame({"bill_id": b, "client_name": spend.index, "completed_dollars": spend.to_numpy(),
                                      "searched_dollars": srch.to_numpy()}))
        else:
            spend = cl.bill_spend_windowed.fillna(0.0)
        pos = P1[(P1.bill_id == b)]
        pos = pos[~pos.unclear.astype(bool)]
        pos = pos[pos.client_name.isin(cl.index)][["client_name", "section_key", "strength", "amend", "unclear"]]
        fb = stake_frames(pos, spend, sal) if len(pos) else {}
        kb = {}
        for s in fb:
            st, sd = side.get((b, s), (None, None))
            if st is not None and st == st and st != "single_version":
                kb[s] = sd
            else:
                kb[s] = "opponent" if cat.get(b) == "contested-failed" else "supporter"
        for s in sorted(fb):
            frames[(b, s)] = fb[s]
        kmap[b] = kb
    kw = pd.read_csv(WORK / "link_rules.csv").set_index("bill_id").keyword_links
    frames = {k: frames[k] for k in sorted(frames, key=lambda k: (bool(kw.get(k[0], 0) == 0), k[0], k[1]))}
    SV = pd.concat(salv, ignore_index=True)
    log(f"frames: {len(frames):,} Sections of {len({b for b, _ in frames})} bills; completed capability: {notes}; {time.time() - t0:.0f}s")
    return frames, kmap, dict(zip(pop.bill_id, pop.category)), SV, fec_clients, caps, pd.concat(comp, ignore_index=True)


_EPS = 1e-12
_KIND_PRIORITY = {"confrontation": 0, "compromise": 1, "capitulation": 2}


@dataclass(frozen=True)
class Actor:
    name: str
    position: float
    capability: float
    salience: float

    def __post_init__(self):
        if not 0.0 <= self.position <= 1.0:
            raise ValueError(f"{self.name}: position {self.position} outside [0, 1]")
        if self.capability < 0.0:
            raise ValueError(f"{self.name}: capability {self.capability} must be >= 0")
        if not 0.0 <= self.salience <= 1.0:
            raise ValueError(f"{self.name}: salience {self.salience} outside [0, 1]")

    @property
    def weight(self) -> float:
        return self.capability * self.salience


def _weighted_median(positions, weights):
    total = sum(weights)
    if total <= 0.0:
        weights = [1.0] * len(positions)
        total = float(len(positions))
    order = sorted(range(len(positions)), key=lambda k: positions[k])
    cum = 0.0
    for k in order:
        cum += weights[k]
        if cum >= total / 2.0 - _EPS:
            return positions[k]
    return positions[order[-1]]


def _validate(actors):
    if not actors:
        raise ValueError("at least one actor is required")
    names = [a.name for a in actors]
    if len(set(names)) != len(names):
        dupes = sorted({n for n in names if names.count(n) > 1})
        raise ValueError(f"duplicate actor names: {dupes}")


def _risk_exponents_vec(eu):
    n = len(eu)
    security = eu.sum(axis=0)
    hi, lo = float(security.max()), float(security.min())
    if hi - lo < _EPS:
        return np.ones(n)
    big_r = (2.0 * security - hi - lo) / (hi - lo)
    return (1.0 - big_r / 3.0) / (1.0 + big_r / 3.0)


def _vote_mats(x, w):
    xv = np.asarray(x, float); wv = np.asarray(w, float)
    n = len(xv)
    D = np.abs(xv[:, None] - xv[None, :])
    num = np.empty((n, n)); den_pair = np.empty((n, n))
    for j in range(n):
        V = wv[None, :] * (D[j][None, :] - D)
        num[:, j] = np.where(V > 0.0, V, 0.0).sum(axis=1)
        den_pair[:, j] = np.abs(V).sum(axis=1)
    return D, num, den_pair


def _eu_from(D, num, den_pair, s, r, rng, global_den):
    sv = np.asarray(s, float); rv = np.asarray(r, float)
    n = len(sv)
    if global_den is not None:
        den = np.full((n, n), global_den)
    else:
        den = den_pair
    with np.errstate(invalid="ignore", divide="ignore"):
        p = np.where(den == 0.0, 0.5, num / np.where(den == 0.0, 1.0, den))
    d = D / rng
    ri = rv[:, None]
    u_success = 2.0 - 4.0 * np.maximum(0.0, 0.5 - 0.5 * d) ** ri
    u_failure = 2.0 - 4.0 * (0.5 + 0.5 * d) ** ri
    u_sq = 2.0 - 4.0 * 0.5 ** ri
    sj = sv[None, :]
    eu = sj * (p * u_success + (1.0 - p) * u_failure) + (1.0 - sj) * u_success - u_sq
    np.fill_diagonal(eu, 0.0)
    np.fill_diagonal(p, 0.5)
    return eu, p


def round_matrices(x, w, s, rng, p_norm, risk=None):
    n = len(x)
    D, num, den_pair = _vote_mats(x, w)
    global_den = float(np.sum(den_pair)) if p_norm == "global" else None
    eu1, _ = _eu_from(D, num, den_pair, s, np.ones(n), rng, global_den)
    r = _risk_exponents_vec(eu1) if risk is None else np.full(n, float(risk))
    eu, p = _eu_from(D, num, den_pair, s, r, rng, global_den)
    return eu, p, r, eu1, global_den, den_pair


# USED IN CHAPTER 6 SECTION Risk Orientation and Perception in H.R. 3684
# USED IN CHAPTER 6 SECTION Risk Orientation and Perception Across the Sample
# USED IN APPENDIX D SECTION Prediction Models
def attributed_eu(D, num, den_pair, s, r, rng, gden):
    sv = np.asarray(s, float); rv = np.asarray(r, float); n = len(sv)
    den = np.full((n, n), gden) if gden is not None else den_pair
    with np.errstate(invalid="ignore", divide="ignore"):
        p = np.where(den == 0.0, 0.5, num / np.where(den == 0.0, 1.0, den))
    d = D / rng
    rc = rv[None, :]
    u_success = 2.0 - 4.0 * np.maximum(0.0, 0.5 - 0.5 * d) ** rc
    u_failure = 2.0 - 4.0 * (0.5 + 0.5 * d) ** rc
    u_sq = 2.0 - 4.0 * 0.5 ** rc
    sj = sv[None, :]
    q = sj * (p * u_success + (1.0 - p) * u_failure) + (1.0 - sj) * u_success - u_sq
    np.fill_diagonal(q, 0.0)
    return q


def round_newx_fast(x, w, s, rng, p_norm, risk=None, perceived=False, tally=None):
    eu, p, r, eu1, gden, den_pair = round_matrices(x, w, s, rng, p_norm, risk)
    xv = np.asarray(x, float)
    n = len(xv)
    I, J = np.triu_indices(n, 1)
    ei = eu[I, J]; ej = eu[J, I]
    both = (ei > 0.0) & (ej > 0.0)
    c1 = both & (ei > ej)
    c2 = both & (ej > ei)
    c3 = (ei > 0.0) & (ej <= 0.0)
    c4 = (ej > 0.0) & (ei <= 0.0)
    if perceived:
        D, num, den_pair = _vote_mats(x, w)
        Q = attributed_eu(D, num, den_pair, s, r, rng, gden)
        gi = ei > Q[J, I]
        gj = ej > Q[I, J]
        n_all = int(c1.sum() + c2.sum() + c3.sum() + c4.sum())
        c1 = c1 & gi; c2 = c2 & gj; c3 = c3 & gi; c4 = c4 & gj
        if tally is not None:
            tally.append((n_all, int(c1.sum() + c2.sum() + c3.sum() + c4.sum())))
    ch = np.concatenate([I[c1], J[c2], I[c3], J[c4]])
    tg = np.concatenate([J[c1], I[c2], J[c3], I[c4]])
    with np.errstate(divide="ignore", invalid="ignore"):
        f3 = np.minimum(1.0, np.abs(ej[c3]) / ei[c3])
        f4 = np.minimum(1.0, np.abs(ei[c4]) / ej[c4])
    frac = np.concatenate([np.ones(c1.sum()), np.ones(c2.sum()), f3, f4])
    prio = np.concatenate([np.zeros(c1.sum() + c2.sum(), int),
                           np.where(f3 >= 1.0, 2, 1), np.where(f4 >= 1.0, 2, 1)])
    n_off = len(ch)
    new_x = list(x)
    if n_off:
        xt = xv[tg]; xc = xv[ch]
        prop = xt + frac * (xc - xt)
        mov = np.abs(prop - xt)
        euc = eu[ch, tg]
        order = np.lexsort((ch, -euc, mov, prio, tg))
        tg_o = tg[order]
        first = np.ones(len(order), bool); first[1:] = tg_o[1:] != tg_o[:-1]
        for k in order[first]:
            new_x[int(tg[k])] = float(prop[k])
    return new_x, n_off


# USED IN CHAPTER 5 SECTION Bargaining in the BDM Model
# USED IN APPENDIX D SECTION BDM Rounds
# USED IN APPENDIX D SECTION BDM Stopping Rules
def forecast_fast(actors, *, rule="current", tol=None, consec=2, max_rounds=10,
                  p_norm="global", utility_range=None, risk=None, perceived=False, tally=None):
    _validate(actors)
    input_names = [a.name for a in actors]
    canon = sorted(range(len(actors)), key=lambda k: actors[k].name)
    x = [actors[k].position for k in canon]
    w = [actors[k].weight for k in canon]
    s = [actors[k].salience for k in canon]
    n = len(x)
    median_history = [_weighted_median(x, w)]
    moves = []
    rng = (float(utility_range) if utility_range else max(x) - min(x))
    converged = "static"; streak = 0
    if n > 1 and rng > _EPS:
        converged = "max_rounds"
        seen_states = {tuple(round(v, 12) for v in x)}
        for round_no in range(1, max_rounds + 1):
            new_x, _ = round_newx_fast(x, w, s, rng, p_norm, risk, perceived, tally)
            moved = max((abs(a - b) for a, b in zip(new_x, x)), default=0.0)
            x = new_x
            moves.append(moved)
            median_history.append(_weighted_median(x, w))
            if moved < _EPS:
                converged = "stalemate"; break
            state = tuple(round(v, 12) for v in x)
            if state in seen_states:
                converged = "cycle"; break
            seen_states.add(state)
            if rule == "tolerance":
                streak = streak + 1 if moved < tol else 0
                if streak >= consec:
                    converged = "tolerance"; break
    final_positions = [None] * n
    for slot, input_idx in enumerate(canon):
        final_positions[input_idx] = x[slot]
    return {"forecast": median_history[-1], "median_history": median_history,
            "final_positions": final_positions, "moves": moves, "n_rounds": len(moves),
            "converged": converged, "actor_names": input_names}


def frame_actors(f):
    ff = f[f["s"].notna()]
    if not len(ff):
        return None, "no finite-salience actor"
    if (ff["c"] * ff["s"]).sum() <= 0:
        return None, "zero total c*s weight"
    return [Actor(name=f"a{k}", position=float(r.x), capability=float(r.c), salience=float(r.s))
            for k, r in enumerate(ff.itertuples())], None


def run_frame_fast(f, **kw):
    actors, why = frame_actors(f)
    if actors is None:
        return {"point": np.nan, "reason": why, "converged": "undefined", "n_rounds": 0, "moves": []}
    out = forecast_fast(actors, **kw)
    return {"point": float(out["forecast"]), "converged": out["converged"],
            "n_rounds": out["n_rounds"], "moves": out["moves"],
            "final_positions": out["final_positions"]}


NBS_DISAGREEMENT = 0.0
NBS_GRID_N = 1001
CHALLENGE_TOL = 1e-4
CHALLENGE_MAX_ITER = 100
CHALLENGE_STEP = 0.5


# USED IN APPENDIX D SECTION Prediction Models
def m_compromise(f):
    ff = f[f["s"].notna() & np.isfinite(f["s"])]
    den = float((ff["c"] * ff["s"]).sum())
    if not len(ff) or den <= 0:
        return {"point": np.nan}
    return {"point": float((ff["c"] * ff["s"] * ff["x"]).sum() / den)}


def group_mass(f_sub):
    if not len(f_sub):
        return 0.0
    m = float(np.log1p(f_sub["spend"].sum()) * f_sub["s"].mean())
    return m if np.isfinite(m) else 0.0


def weighted_median(x, w):
    order = np.argsort(x, kind="stable")
    xs, ws = np.asarray(x, float)[order], np.asarray(w, float)[order]
    cum = np.cumsum(ws)
    return float(xs[np.searchsorted(cum, 0.5 * cum[-1])])


# USED IN APPENDIX D SECTION Prediction Models
def m_mean_voter(f):
    return {"point": float(f["x"].mean())}


# USED IN APPENDIX D SECTION Prediction Models
def m_weighted_median(f):
    ff = f[f["s"].notna()]
    if not len(ff):
        return {"point": np.nan, "reason": "no finite-salience actor"}
    w = (ff["c"] * ff["s"]).values
    if w.sum() <= 0:
        return {"point": np.nan, "reason": "zero total c*s weight"}
    return {"point": weighted_median(ff["x"].values, w)}


# USED IN APPENDIX D SECTION Prediction Models
def m_prince(f):
    sup, opp, amd = f[f.x > 0.5], f[f.x < 0.5], f[f.x == 0.5]
    m_sup, m_opp, m_amd = group_mass(sup), group_mass(opp), group_mass(amd)
    S, O = m_sup + 0.5 * m_amd, m_opp + 0.5 * m_amd
    if S + O <= 0:
        return {"point": np.nan, "prob": np.nan, "reason": "zero total side mass"}
    P = S / (S + O)
    return {"point": P * 1.0 + (1.0 - P) * 0.0, "prob": P,
            "S": S, "O": O, "m_sup": m_sup, "m_opp": m_opp, "m_amd": m_amd}


def butler_eq3(g, P):
    w = (g.c * g.s).to_numpy(float); x = g.x.to_numpy(float)
    ok = np.isfinite(w) & (w > 0)
    sup, opp, mid = (x > 0.5) & ok, (x < 0.5) & ok, (x == 0.5) & ok
    out = {}
    for lab, side in (("S", sup), ("O", opp)):
        ww = np.concatenate([w[side], 0.5 * w[mid]]); xx = np.concatenate([x[side], x[mid]])
        if ww.sum() > 0:
            out[lab] = float((xx * ww).sum() / ww.sum())
        else:
            pure = (x > 0.5) if lab == "S" else (x < 0.5)
            out[lab] = float(x[pure].mean()) if pure.any() else 0.0
    return P * out["S"] + (1 - P) * out["O"]


# USED IN CHAPTER 5 SECTION Prediction Models
# USED IN APPENDIX D SECTION Prediction Models
def m_butler(f):
    pr = m_prince(f)
    P = pr.get("prob", np.nan)
    if pd.isna(P):
        return {"point": np.nan, "reason": "zero total side mass"}
    return {"point": butler_eq3(f, P), "prob": P}

# USED IN APPENDIX D SECTION Prediction Models
def m_nbs(f):
    ff = f[f["s"].notna()]
    if not len(ff):
        return {"point": np.nan, "reason": "no finite-salience actor"}
    x, s = ff["x"].values, ff["s"].values
    z = np.linspace(0.0, 1.0, NBS_GRID_N)
    g = np.abs(x - NBS_DISAGREEMENT)[None, :] - np.abs(z[:, None] - x[None, :])
    feas = (g >= -1e-12).all(axis=1)
    pos = s[None, :] > 0
    prodpos = feas & np.where(pos, g > 0, True).all(axis=1)
    if not prodpos.any():
        return {"point": float(NBS_DISAGREEMENT), "agreement": False}
    logobj = np.where(prodpos[:, None] & pos, s[None, :] * np.log(np.clip(g, 1e-300, None)), 0.0).sum(axis=1)
    logobj[~prodpos] = -np.inf
    return {"point": float(z[int(np.argmax(logobj))]), "agreement": True}


def m_challenge(f):
    ff = f[f["s"].notna()]
    if not len(ff):
        return {"point": np.nan, "reason": "no finite-salience actor"}
    v = (ff["c"] * ff["s"]).values.astype(float)
    x = ff["x"].values.astype(float).copy()
    if v.sum() <= 0:
        return {"point": np.nan, "reason": "zero total c*s weight"}
    converged, iters = False, 0
    for iters in range(1, CHALLENGE_MAX_ITER + 1):
        M = weighted_median(x, v)
        vals, inv = np.unique(np.round(x, 12), return_inverse=True)
        W = np.zeros(len(vals))
        np.add.at(W, inv, v)
        m = len(vals)
        if m == 1:
            converged = True
            break
        chal = np.zeros(m, bool)
        EU = np.full((m, m), np.nan)
        for i in range(m):
            for j in range(m):
                if i == j:
                    continue
                di = np.abs(vals - vals[i]); dj = np.abs(vals - vals[j])
                votes_i = W[di < dj].sum() + 0.5 * W[di == dj].sum()
                votes_j = W[dj < di].sum() + 0.5 * W[di == dj].sum()
                tot = votes_i + votes_j
                p = votes_i / tot if tot > 0 else 0.5
                EU[i, j] = (2 * p - 1) * abs(vals[i] - vals[j])
        for j in range(m):
            for i in range(m):
                if i != j and EU[i, j] > 0 and EU[j, i] <= 0:
                    chal[j] = True
                    break
        moved = chal[inv]
        if not moved.any():
            converged = True
            break
        newx = x.copy()
        newx[moved] = x[moved] + CHALLENGE_STEP * (M - x[moved])
        if np.max(np.abs(newx - x)) < CHALLENGE_TOL:
            x = newx
            converged = True
            break
        x = newx
    return {"point": weighted_median(x, v), "converged": converged, "iters": iters}


MODELS = {"compromise": m_compromise, "mean_voter": m_mean_voter,
          "weighted_median": m_weighted_median, "prince": m_prince,
          "butler": m_butler, "nbs": m_nbs, "challenge": m_challenge}

_G = {}


def _init(state):
    _G.update(state)


def predict_one(task):
    b, s, f, con, target, category = task
    sv, C_STAR = _G["sv"], _G["c_star"]
    out = {}
    g = f.copy(); g["c"] = f["c"] / C_STAR; g["s"] = np.array([sv["s_P"].get((b, n), np.nan) for n in f.client_name], float)
    r = dict(bill_id=b, section_key=s, contested=bool(con), target=target, category=category,
             n_actors=len(g), n_s_defined=int(g.s.notna().sum()))
    for m in M7:
        try:
            r[m] = float(MODELS[m](g).get("point", np.nan))
        except Exception:
            r[m] = np.nan
    o = run_frame_fast(g, **POL)
    r.update(scs=float(o["point"]), scs_stop=str(o["converged"]), scs_rounds=int(o["n_rounds"]))
    out["product"] = r
    for name, col in (("mention", None), ("spending", "s_E")):
        g = f.copy(); g["c"] = f["c"] / C_STAR
        if col:
            g["s"] = np.array([sv[col].get((b, n), np.nan) for n in f.client_name], float)
        r = dict(bill_id=b, section_key=s, contested=bool(con), target=target, category=category)
        for m in M7:
            try:
                r[m] = float(MODELS[m](g).get("point", np.nan))
            except Exception:
                r[m] = np.nan
        o = run_frame_fast(g, **POL); pt = float(o["point"])
        r.update(scs=pt, scs_converged=o["converged"] if np.isfinite(pt) else "undefined", scs_rounds=int(o["n_rounds"]), n_actors=len(g),
                 n_actors_salience_defined=int(g.s.notna().sum()))
        out[name] = r
    return out


# USED IN CHAPTER 5 SECTION Comparing Prediction Models
# USED IN APPENDIX F SECTION Prediction Sensitivity to Salience
def predict_one_common(task):
    b, s, f, con, target, category = task
    sv, C_STAR = _G["sv"], _G["c_star"]
    g0 = f.copy(); g0["c"] = f["c"] / C_STAR
    sM = g0["s"].to_numpy(float)
    sE = np.array([sv["s_E"].get((b, n), np.nan) for n in f.client_name], float)
    sP = np.array([sv["s_P"].get((b, n), np.nan) for n in f.client_name], float)
    common = np.isfinite(sM) & np.isfinite(sE) & np.isfinite(sP)
    out = {}
    for name, vals in (("mention", sM), ("spending", sE), ("product", sP)):
        g = g0.copy(); g["s"] = np.where(common, vals, np.nan)
        r = dict(bill_id=b, section_key=s, contested=bool(con), target=target, category=category)
        for m in M7:
            try:
                r[m] = float(MODELS[m](g).get("point", np.nan))
            except Exception:
                r[m] = np.nan
        o = run_frame_fast(g, **POL); pt = float(o["point"])
        r.update(scs=pt, scs_converged=o["converged"] if np.isfinite(pt) else "undefined", scs_rounds=int(o["n_rounds"]), n_actors=len(g),
                 n_actors_salience_defined=int(g.s.notna().sum()))
        out[name] = r
    return out


def predict(tasks, state, procs, fn=predict_one):
    tasks = list(tasks)
    order = sorted(range(len(tasks)), key=lambda i: -len(tasks[i][2]))
    if procs > 1 and len(tasks) > 8:
        with Pool(procs, initializer=_init, initargs=(state,)) as pool:
            res = pool.map(fn, [tasks[i] for i in order], chunksize=1)
    else:
        _init(state)
        res = [fn(tasks[i]) for i in order]
    back = [None] * len(tasks)
    for i, r in zip(order, res):
        back[i] = r
    out = {m: pd.DataFrame([r[m] for r in back]) for m in ("product", "mention", "spending")}
    out["product"] = out["product"].rename(columns={"scs_stop": "scs_converged", "n_s_defined": "n_actors_salience_defined"})
    return out


# USED IN CHAPTER 7 SECTION Actor-Removal Leverage
# USED IN APPENDIX I SECTION Leverage and Favorable Outcomes
def frames_for(conv, fr, sv, fec, c_star):
    keys = sorted(k for k, (f, c) in fr.items() if c)
    out = {}
    if conv.startswith("cfadded"):
        allf = {}
        for k2, (f2, c2) in fr.items():
            f2 = f2.copy()
            fm = fec.get(k2[0])
            if fm is not None:
                addv = f2.client_name.map(fm).fillna(0.0).astype(float)
                if (addv > 0).any():
                    f2["c"] = np.log1p(f2["spend"].astype(float) + addv.values)
            allf[k2] = f2
        cstar = max(float(f.c.max()) for f in allf.values())
        for k in keys:
            f = allf[k]; f["c"] = f["c"] / cstar; out[k] = f
    else:
        for k in keys:
            f = fr[k][0].copy(); f["c"] = f["c"] / c_star; out[k] = f
        if conv.startswith("sal"):
            var = {"salE_newstop": "s_E", "salP_newstop": "s_P"}[conv]
            m = sv[var]
            for k, f in out.items():
                f["s"] = [m.get((k[0], n), np.nan) for n in f.client_name]
    return out


def kw(conv):
    k = dict(POL)
    if conv.startswith("pair"):
        k["p_norm"] = "pair"
    return k


def lev_base(task):
    conv, b, s = task
    r = run_frame_fast(_G["F"][conv][(b, s)], **kw(conv))
    return conv, b, s, r["point"], r["converged"], r["n_rounds"]


def lev_rem(task):
    conv, b, s, i = task
    f = _G["F"][conv][(b, s)]
    sub = f[f.index != i]
    if conv.startswith("sal") and not np.isfinite(f.s.loc[i]):
        return conv, b, s, i, np.nan, "not_in_model", 0, "NOT IN MODEL - salience undefined under this measure"
    if not len(sub) or (sub.c * sub.s).sum() <= 0:
        return conv, b, s, i, np.nan, "undefined", 0, "UNDEFINED - NOT ZERO: residual empty or zero total c*s"
    r = run_frame_fast(sub, **kw(conv))
    st = "DEFINED" if np.isfinite(r["point"]) else f"UNDEFINED - NOT ZERO: {r.get('reason')}"
    return conv, b, s, i, r["point"], r["converged"], r["n_rounds"], st


# USED IN CHAPTER 7 SECTION Actor-Removal Leverage
# USED IN APPENDIX I SECTION Leverage and Favorable Outcomes
def run_removals(F, wanted, procs, outd, log=print):
    convs = sorted({c for c, *_ in wanted}, key=CONVS.index)
    need = sorted({(c, b, s) for c, b, s, i in wanted}, key=lambda t: -len(F[t[0]][(t[1], t[2])]))
    tasks = sorted(wanted, key=lambda t: -len(F[t[0]][(t[1], t[2])]))
    state = {"F": F}
    with Pool(procs, initializer=_init, initargs=(state,)) as pool:
        bases = {(c, b, s): (pt, cv, it) for c, b, s, pt, cv, it in pool.imap_unordered(lev_base, need, chunksize=1)}
        log(f"removal bases: {len(bases):,}")
        params = {c: ";".join(f"{k}={v}" for k, v in {**kw(c), "q": 1.0, "utility_range": None, "fast": "vectorized-gated", "capability": "c/C*"}.items()) for c in convs}
        fhs = {c: open(outd / f"removal_records_{c}.csv", "w", newline="") for c in convs}
        writers = {c: csv.writer(fhs[c]) for c in convs}
        for w in writers.values():
            w.writerow(REC_COLS)
        n = 0
        for c, b, s, i, pt, cv, it, st in pool.imap_unordered(lev_rem, tasks, chunksize=4):
            bpnt, bcv, bit = bases[(c, b, s)]
            lev = abs(bpnt - pt) if st == "DEFINED" else np.nan
            writers[c].writerow([b, s, c, i, F[c][(b, s)].client_name.iloc[i], repr(bpnt), bcv, bit, repr(pt), cv, it, repr(lev), st, params[c]])
            n += 1
            if n % 2000 == 0:
                log(f"{n:,}/{len(tasks):,} removals")
        for h in fhs.values():
            h.close()
    for c in convs:
        d = pd.read_csv(outd / f"removal_records_{c}.csv")
        d[d.status == "DEFINED"][["bill_id", "section_key", "org", "leverage"]].to_csv(outd / f"leverage_{c}.csv", index=False)



# USED IN CHAPTER 5 SECTION Effective Capability
# USED IN APPENDIX C SECTION Salience and effective capability
def effective_capability(frames, sv, c_star):
    e = pd.concat([f.assign(bill_id=b, section_key=s, contested=bool(c)) for (b, s), (f, c) in frames.items()], ignore_index=True)
    e["c_norm"] = e["c"] / c_star
    e = e.rename(columns={"s": "s_M"}).merge(sv[["s_E", "s_P"]].reset_index(), on=["bill_id", "client_name"], how="left")
    for m in ("M", "E", "P"):
        e[f"ec_{m}"] = e.c_norm * e[f"s_{m}"]
    return e[["bill_id", "section_key", "contested", "client_name", "x", "spend", "c_norm", "s_M", "s_E", "s_P", "ec_M", "ec_E", "ec_P"]]


def d1_stop_one(task):
    b, s = task
    r = run_frame_fast(_G["FR"][(b, s)][0], rule="current", max_rounds=10)
    return dict(bill_id=b, section_key=s, contested=True, scs=r["point"], scs_converged=r["converged"], scs_rounds=r["n_rounds"])


# USED IN APPENDIX D SECTION BDM Stopping Rules
def d1_stop_reasons(fr, keys, procs):
    with Pool(procs, initializer=_init, initargs=({"FR": fr},)) as pool:
        rows = pool.map(d1_stop_one, keys, chunksize=4)
    return pd.DataFrame(rows).sort_values(["bill_id", "section_key"])


# USED IN APPENDIX D SECTION BDM Stopping Rules
def d1_select(fr, p):
    p = p[p.contested].copy()
    p["n_actors"] = [len(fr[(b, s)][0]) for b, s in zip(p.bill_id, p.section_key)]
    p["band"] = [next(l for a, b, l in D1_BANDS if a <= n <= b) for n in p.n_actors]
    p["h"] = [hashlib.sha256(f"{b}|{s}".encode()).hexdigest() for b, s in zip(p.bill_id, p.section_key)]
    sel = []
    for _, _, lab in D1_BANDS:
        g = p[p.band == lab].sort_values("h")
        want = {"max_rounds": 4, "stalemate": 3, "cycle": 3}
        avail = {k: g[g.scs_converged == k] for k in want}
        take = {k: min(want[k], len(avail[k])) for k in want}
        short = 10 - sum(take.values())
        for k in ("max_rounds", "stalemate", "cycle"):
            extra = min(short, len(avail[k]) - take[k]); take[k] += extra; short -= extra
        for k in want:
            sel.append(avail[k].head(take[k]).assign(stratum=f"{lab}|{k}"))
    sel = pd.concat(sel)[["stratum", "band", "bill_id", "section_key", "n_actors", "scs_converged", "scs_rounds", "h"]]
    sel = sel.rename(columns={"scs_converged": "current_rule_stop", "scs_rounds": "current_rule_rounds"})
    rem = []
    for r in sel.itertuples():
        f = fr[(r.bill_id, r.section_key)][0].copy()
        f["w"] = f.c * f.s
        ff = f[f.w > 0].sort_values(["w", "client_name"], ascending=[False, True])
        names = list(ff.client_name)
        picks = []
        for lab, idx in (("largest_weight", 0), ("median_weight", len(names) // 2),
                         ("smallest_positive_weight", len(names) - 1)):
            if len(names) and names[idx] not in [x[1] for x in picks]:
                picks.append((lab, names[idx]))
        for lab, nm in picks:
            rem.append({"bill_id": r.bill_id, "section_key": r.section_key, "n_actors": r.n_actors,
                        "removal_role": lab, "removed_actor": nm})
    return sel, pd.DataFrame(rem)


def d1_run_one(task):
    tid, b, s, removed, cfg = task
    f = _G["FR"][(b, s)][0]
    if removed is not None:
        f = f[f.client_name != removed]
    t = time.process_time(); w0 = time.time()
    r = run_frame_fast(f, **D1_CONFIGS[cfg])
    rec = {"task": tid, "bill_id": b, "section_key": s, "removed_actor": removed, "config": cfg,
           "n_actors": int(len(f)), "point": r["point"], "converged": r["converged"],
           "n_rounds": r["n_rounds"], "moves": r["moves"], "cpu_s": time.process_time() - t,
           "wall_s": time.time() - w0}
    if removed is None and "final_positions" in r:
        ff = f[f["s"].notna()]
        rec["final_positions"] = dict(zip(ff.client_name, r["final_positions"]))
    return rec


# USED IN APPENDIX D SECTION BDM Stopping Rules
def d1_runs(fr, sel, rem, out, procs, configs, log=print):
    done = set()
    if out.exists():
        done = {json.loads(l)["task"] for l in open(out)}
    tasks = []
    for cfg in configs:
        for r in sel.itertuples():
            tasks.append((f"{r.bill_id}|{r.section_key}|INTACT|{cfg}", r.bill_id, r.section_key, None, cfg, r.n_actors))
        for r in rem.itertuples():
            tasks.append((f"{r.bill_id}|{r.section_key}|{r.removed_actor}|{cfg}", r.bill_id, r.section_key, r.removed_actor, cfg, r.n_actors))
    tasks = [t for t in tasks if t[0] not in done]
    tasks.sort(key=lambda t: -t[5] * (100 if D1_CONFIGS[t[4]]["max_rounds"] == 100 else 10))
    log(f"stopping comparison: {len(tasks)} runs to do")
    with Pool(procs, initializer=_init, initargs=({"FR": fr},)) as pool, open(out, "a") as fh:
        for rec in pool.imap_unordered(d1_run_one, [t[:5] for t in tasks]):
            fh.write(json.dumps(rec, default=float) + "\n"); fh.flush()


# USED IN APPENDIX D SECTION BDM Stopping Rules
def d1_summary(R):
    recs = [json.loads(l) for l in open(R / "pilot_runs.jsonl")]
    df = pd.DataFrame(recs)
    df["removed_actor"] = df.removed_actor.fillna("INTACT")
    band = lambda p: np.where(p > .55, "S", np.where(p < .45, "O", "N"))
    ref = df[df.config == "reference"].set_index(["bill_id", "section_key", "removed_actor"])
    rows = []
    for cfg, g in df.groupby("config"):
        g = g.set_index(["bill_id", "section_key", "removed_actor"])
        r = ref.loc[g.index]
        dpred = (g.point - r.point).abs()
        flip = band(g.point.values) != band(r.point.values)
        g = g.assign(dpred=dpred, flip=flip, ref_conv=r.converged, ref_rounds=r.n_rounds)
        rows.append(g.reset_index().assign(config=cfg))
    long = pd.concat(rows)
    intact = long[long.removed_actor == "INTACT"].set_index(["config", "bill_id", "section_key"]).point
    rem = long[long.removed_actor != "INTACT"].copy()
    rem["lev"] = (rem.set_index(["config", "bill_id", "section_key"]).index.map(intact) - rem.point).abs().values
    reflev = rem[rem.config == "reference"].set_index(["bill_id", "section_key", "removed_actor"]).lev
    rem["dlev"] = (rem.lev.values - reflev.reindex(rem.set_index(["bill_id", "section_key", "removed_actor"]).index).values)
    rem["dlev_abs"] = rem.dlev.abs()
    pos = {(r["config"], r["bill_id"], r["section_key"]): r.get("final_positions") for r in recs if r["removed_actor"] is None}

    def maxposdiff(row):
        a = pos.get((row.config, row.bill_id, row.section_key)); b = pos.get(("reference", row.bill_id, row.section_key))
        if not a or not b:
            return np.nan
        return max(abs(a[k] - b[k]) for k in a)
    it = long[long.removed_actor == "INTACT"].copy()
    it["max_actor_pos_diff"] = it.apply(maxposdiff, axis=1)
    long.to_csv(R / "pilot_long.csv", index=False)
    it.to_csv(R / "pilot_intact_positions.csv", index=False)
    rem.to_csv(R / "pilot_removals_leverage.csv", index=False)
    summ = []
    for cfg in ["current", "tol010", "tol005", "tol001", "reference"]:
        a = long[(long.config == cfg) & (long.removed_actor == "INTACT")]
        b = long[(long.config == cfg) & (long.removed_actor != "INTACT")]
        rv = rem[(rem.config == cfg) & rem.dlev_abs.notna()]
        ia = it[it.config == cfg]
        s = {"config": cfg,
             "intact_n": len(a), "removal_n": len(b),
             "mean_rounds_intact": a.n_rounds.mean(), "median_rounds_intact": a.n_rounds.median(), "max_rounds_intact": a.n_rounds.max(),
             "mean_rounds_removal": b.n_rounds.mean(),
             "cpu_s_total": long[long.config == cfg].cpu_s.sum(),
             "stop_intact": a.converged.value_counts().to_dict(), "stop_removal": b.converged.value_counts().to_dict(),
             "S1_intact_share_dpred_le_.01": (a.dpred <= .01).mean(), "S1_removal_share_dpred_le_.01": (b.dpred <= .01).mean(),
             "mean_abs_dpred_intact": a.dpred.mean(), "max_abs_dpred_intact": a.dpred.max(), "max_abs_dpred_removal": b.dpred.max(),
             "S2_intact_same_call": 1 - a.flip.mean(), "S2_removal_same_call": 1 - b.flip.mean(),
             "n_call_changes_intact": int(a.flip.sum()), "n_call_changes_removal": int(b.flip.sum()),
             "S3_share_dlev_le_.01": (rv.dlev_abs <= .01).mean(), "mean_abs_dlev": rv.dlev_abs.mean(), "max_abs_dlev": rv.dlev_abs.max(),
             "S4_median_max_actor_pos_diff": ia.max_actor_pos_diff.median(), "mean_max_actor_pos_diff": ia.max_actor_pos_diff.mean(),
             "p90_max_actor_pos_diff": ia.max_actor_pos_diff.quantile(.9)}
        s["ADEQUATE"] = bool(s["S1_intact_share_dpred_le_.01"] >= .95 and s["S1_removal_share_dpred_le_.01"] >= .95 and
                             s["S2_intact_same_call"] >= .98 and s["S2_removal_same_call"] >= .98 and
                             s["S3_share_dlev_le_.01"] >= .95 and s["S4_median_max_actor_pos_diff"] <= .01)
        summ.append(s)
    S = pd.DataFrame(summ)
    S["cpu_rel_reference"] = S.cpu_s_total / float(S.loc[S.config == "reference", "cpu_s_total"].iloc[0])
    S["cpu_rel_current"] = S.cpu_s_total / float(S.loc[S.config == "current", "cpu_s_total"].iloc[0])
    S.to_csv(R / "STOPPING_PILOT_SUMMARY.csv", index=False)
    return S


HR3684 = "hr3684-117"
SIX_SECTIONS = ["80603", "70921", "70922", "60102", "60504", "40105"]
SAL_COLS = [("mention", "s_M"), ("spending", "s_E"), ("product", "s_P")]
PERTURB_SEED = 20261202
PERTURB_STATIC = ["compromise", "mean_voter", "weighted_median", "prince", "butler", "nbs"]
PERTURB_CELLS = {"base": 0, "pos02": 1, "pos05": 2, "pos10": 3, "amt25": 4, "time1q": 5}
PERTURB_SIG = {"pos02": .02, "pos05": .05, "pos10": .10}
ROUND_KS = [0, 1, 2, 3, 4, 5, 7, 10, 20, 100]
SCEN_SHIFTS = [0.05, 0.10, 0.20]
SCEN_MULTS = [0.5, 2.0, 5.0, 10.0]
SCEN_PERTURB = 1e-6
SCEN_TOL_DIFF = 1e-9
SCEN_TOL_JUMP = 1e-4
SCEN_TOL_SUBST = 0.01
SCEN_FOCAL = {"SEC_80603": [("CUBAVISION LLC", "CUBAVISION"), ("U.S. CHAMBER OF COMMERCE", "US_CHAMBER"), ("COINBASE, INC.", "COINBASE"),
                            ("NATIONAL TREASURY EMPLOYEES UNION", "NTEU")],
              "SEC_40105": [("DOMINION RESOURCES", "DOMINION"), ("U.S. CHAMBER OF COMMERCE", "US_CHAMBER")]}
_PB = {}


def pb_frames():
    if "frames" not in _PB:
        with open(WORK / "frames_actor_C2_final.pkl", "rb") as fh:
            _PB["frames"] = pickle.load(fh)
        _PB["c_star"] = max(float(f.c.max()) for f, c in _PB["frames"]["frames"].values())
    return _PB["frames"]


def pb_c_star():
    pb_frames()
    return _PB["c_star"]


def pb_salience():
    if "sv" not in _PB:
        _PB["sv"] = pd.read_csv(WORK / "salience_measures.csv").set_index(["bill_id", "client_name"])
    return _PB["sv"]


def pb_predictions(m):
    key = f"pred_{m}"
    if key not in _PB:
        _PB[key] = pd.read_csv(WORK / f"predictions_actor_{m}_newstop_final.csv", float_precision="round_trip")
    return _PB[key]


def spec_frame(b, s, measure="product"):
    f, con = pb_frames()["frames"][(b, s)]
    g = f.copy()
    g["c"] = f["c"] / pb_c_star()
    if measure != "mention":
        col = dict(SAL_COLS)[measure]
        g["s"] = np.array([pb_salience()[col].get((b, n), np.nan) for n in f.client_name], float)
    return g, bool(con)


def band_call(v):
    if pd.isna(v):
        return "none"
    return "supporter" if v > .55 else ("opponent" if v < .45 else "neutral")


@dataclass(frozen=True)
class Offer:
    round_no: int
    challenger: str
    target: str
    kind: str
    eu_challenger: float
    eu_target: float
    p_success: float
    fraction: float
    proposed_position: float
    movement: float


def resolve_offers(offers):
    accepted = {}
    by_target = {}
    for o in offers:
        by_target.setdefault(o.target, []).append(o)
    for target, received in by_target.items():
        received.sort(key=lambda o: (_KIND_PRIORITY[o.kind], o.movement, -o.eu_challenger, o.challenger))
        accepted[target] = received[0]
    return accepted


def round_offers(round_no, x, w, s, names, rng, p_norm, keep=None):
    eu, p, r, eu1, gden, den_pair = round_matrices(x, w, s, rng, p_norm)
    if keep is not None:
        keep.update(eu=eu, p=p, r=r, eu1=eu1, global_den=gden, den_pair=den_pair)
    eu = eu.tolist()
    p = p.tolist()
    offers = []

    def make(ch, tg, kind, fraction):
        proposed = x[tg] + fraction * (x[ch] - x[tg])
        offers.append(Offer(round_no=round_no, challenger=names[ch], target=names[tg], kind=kind, eu_challenger=eu[ch][tg], eu_target=eu[tg][ch],
                            p_success=p[ch][tg], fraction=fraction, proposed_position=proposed, movement=abs(proposed - x[tg])))
    n = len(x)
    for i in range(n):
        for j in range(i + 1, n):
            ei, ej = eu[i][j], eu[j][i]
            if ei > 0.0 and ej > 0.0:
                if ei > ej:
                    make(i, j, "confrontation", 1.0)
                elif ej > ei:
                    make(j, i, "confrontation", 1.0)
            elif ei > 0.0 >= ej:
                f = min(1.0, abs(ej) / ei)
                make(i, j, "capitulation" if f >= 1.0 else "compromise", f)
            elif ej > 0.0 >= ei:
                f = min(1.0, abs(ei) / ej)
                make(j, i, "capitulation" if f >= 1.0 else "compromise", f)
    return offers


def forecast_recorded(actors, *, rule="current", tol=None, consec=2, max_rounds=10, p_norm="global", utility_range=None, record=None):
    _validate(actors)
    input_names = [a.name for a in actors]
    canon = sorted(range(len(actors)), key=lambda k: actors[k].name)
    names = [actors[k].name for k in canon]
    x = [actors[k].position for k in canon]
    w = [actors[k].weight for k in canon]
    s = [actors[k].salience for k in canon]
    n = len(x)
    median_history = [_weighted_median(x, w)]
    tracks = [[xi] for xi in x]
    moves = []
    rng = (float(utility_range) if utility_range else max(x) - min(x))
    converged = "static"
    streak = 0
    if n > 1 and rng > _EPS:
        converged = "max_rounds"
        seen_states = {tuple(round(v, 12) for v in x)}
        for round_no in range(1, max_rounds + 1):
            keep = {} if record is not None else None
            offers = round_offers(round_no, x, w, s, names, rng, p_norm, keep)
            accepted = resolve_offers(offers)
            new_x = list(x)
            for idx, name in enumerate(names):
                if name in accepted:
                    new_x[idx] = accepted[name].proposed_position
            moved = max((abs(a - b) for a, b in zip(new_x, x)), default=0.0)
            if record is not None:
                record(round_no, names, list(x), keep, offers, accepted, w, s)
            x = new_x
            moves.append(moved)
            for idx in range(n):
                tracks[idx].append(x[idx])
            median_history.append(_weighted_median(x, w))
            if moved < _EPS:
                converged = "stalemate"
                break
            state = tuple(round(v, 12) for v in x)
            if state in seen_states:
                converged = "cycle"
                break
            seen_states.add(state)
            if rule == "tolerance":
                streak = streak + 1 if moved < tol else 0
                if streak >= consec:
                    converged = "tolerance"
                    break
    final_positions = [None] * n
    for slot, input_idx in enumerate(canon):
        final_positions[input_idx] = tracks[slot][-1]
    return {"forecast": median_history[-1], "median_history": median_history, "final_positions": final_positions, "moves": moves,
            "n_rounds": len(moves), "converged": converged, "actor_names": input_names}


def round_one(g):
    actors, why = frame_actors(g)
    if actors is None:
        return None
    gg = g[g.s.notna()].reset_index(drop=True)
    canon = sorted(range(len(actors)), key=lambda k: actors[k].name)
    x = np.array([actors[k].position for k in canon])
    w = np.array([actors[k].weight for k in canon])
    s = np.array([actors[k].salience for k in canon])
    names = [gg.client_name[k] for k in canon]
    n = len(x)
    rng = float(x.max() - x.min())
    if n < 2 or rng <= _EPS:
        return dict(names=names, x=x, w=w, s=s, n=n, degenerate=True)
    D, num, den_pair = _vote_mats(list(x), list(w))
    gden = float(np.sum(den_pair))
    eu1, _ = _eu_from(D, num, den_pair, list(s), np.ones(n), rng, gden)
    r = _risk_exponents_vec(eu1)
    eu, p = _eu_from(D, num, den_pair, list(s), r, rng, gden)
    return dict(names=names, x=x, w=w, s=s, r=np.asarray(r, float), eu=np.asarray(eu, float), p=np.asarray(p, float), n=n, rng=rng, degenerate=False,
                engine_names=[actors[k].name for k in canon], spend=[float(gg.spend[k]) for k in canon], D=D, num=num, den_pair=den_pair, gden=gden)


def pair_relation(ei, ej):
    if ei > 0 and ej > 0:
        return "conflict"
    if ei > 0 >= ej:
        return "capitulation" if min(1.0, abs(ej) / ei) >= 1.0 else "compromise"
    if ej > 0 >= ei:
        return "capitulation" if min(1.0, abs(ei) / ej) >= 1.0 else "compromise"
    return "no challenge"


def pair_relation_tol(ei, ej, tol=1e-12):
    a, b = ei > tol, ej > tol
    if a and b:
        return "conflict"
    if a and not b:
        return "capitulation" if min(1.0, abs(ej) / ei) >= 1.0 else "compromise"
    if b and not a:
        return "capitulation" if min(1.0, abs(ei) / ej) >= 1.0 else "compromise"
    return "no challenge"


# USED IN CHAPTER 3 SECTION Section 80603: Digital-Asset Reporting
# USED IN CHAPTER 3 SECTION Section 70921: Domestic Sourcing
# USED IN CHAPTER 3 SECTION Section 60504: Broadband Consumer Labels
# USED IN CHAPTER 3 SECTION Section 40105: Transmission Siting
def ch3_section_tables(out=WORK):
    fr = pb_frames()["frames"]
    sv = pd.read_csv(WORK / "salience_measures.csv", float_precision="round_trip")
    sv = sv[sv.bill_id == HR3684].set_index("client_name")
    pos = pd.read_parquet(WORK / "positions.parquet")
    pos = pos[pos.bill_id == HR3684]
    key = pd.read_csv(WORK / "outcome_rows.csv")
    key = key[key.bill_id == HR3684].set_index("section_key")
    preds = {m: pb_predictions(m).query("bill_id == @HR3684").set_index("section_key") for m, _ in SAL_COLS}
    A, F = [], []
    for sec in SIX_SECTIONS:
        sk = "SEC_" + sec
        f, con = fr[(HR3684, sk)]
        a = f[["client_name", "x", "spend"]].copy()
        a["c"] = f.c.to_numpy(float) / pb_c_star()
        for m, col in SAL_COLS:
            a[col] = [sv[col].get(n, np.nan) for n in a.client_name]
        p = pos[(pos.section_key == sk) & ~pos.unclear.astype(bool)][["client_name", "amend"]]
        a = a.merge(p, on="client_name", how="left", validate="one_to_one")
        a["side"] = np.where(a.x < .5, "opponent", "supporter")
        a.insert(0, "section", sec)
        for m, col in SAL_COLS:
            w = (a.c * a[col]).fillna(0.0)
            a["w_" + m] = w
            a["share_" + m] = 100 * w / w.sum() if w.sum() > 0 else np.nan
        A.append(a)
        for m, col in SAL_COLS:
            r = preds[m].loc[sk]
            w = a["w_" + m]
            opp = 100 * w[a.side == "opponent"].sum() / w.sum()
            F.append(dict(section=sec, measure=m, n_actors=len(a), n_supporters=int((a.side == "supporter").sum()), n_opponents=int((a.side == "opponent").sum()),
                          n_amending=int(a.amend.astype(bool).sum()), opponent_share_weight=opp, largest_actor_share=float((100 * w / w.sum()).max()),
                          initial=float(r.weighted_median), dynamic=float(r.scs), initial_call=band_call(r.weighted_median), dynamic_call=band_call(r.scs),
                          achen=float(r.compromise), unweighted_mean=float(r.mean_voter), stop=r.scs_converged, rounds=int(r.scs_rounds),
                          outcome=key.loc[sk, "side"], status=key.loc[sk, "status"], contested=bool(con)))
    A = pd.concat(A, ignore_index=True)
    F = pd.DataFrame(F)
    F["initial_matches"] = F.initial_call == F.outcome
    F["dynamic_matches"] = F.dynamic_call == F.outcome
    F["moved"] = F.dynamic - F.initial
    A.to_csv(out / "ch3_section_actors.csv", index=False)
    F.to_csv(out / "ch3_section_forecasts.csv", index=False)
    return A, F


def conflict_pairs(R):
    rows = []
    n = R["n"]
    eu, x, w = R["eu"], R["x"], R["w"]
    W = w.sum()
    for i in range(n):
        for j in range(i + 1, n):
            ei, ej = eu[i, j], eu[j, i]
            rel = pair_relation(ei, ej)
            fav = "" if rel == "no challenge" else (R["names"][i] if (ei > ej) else R["names"][j])
            rows.append(dict(actor_i=R["names"][i], actor_j=R["names"][j], x_i=x[i], x_j=x[j], side_i="opponent" if x[i] < .5 else "supporter",
                             side_j="opponent" if x[j] < .5 else "supporter", share_i=100 * w[i] / W, share_j=100 * w[j] / W, r_i=R["r"][i], r_j=R["r"][j],
                             eu_i_challenges_j=ei, eu_j_challenges_i=ej, relation=rel, favored=fav, pair_weight=w[i] * w[j]))
    return pd.DataFrame(rows)


def conflict_detail(sk):
    R = round_one(spec_frame(HR3684, sk, "product")[0])
    if R is None or R.get("degenerate"):
        return None, None, None
    P = conflict_pairs(R)
    n = R["n"]
    eu = R["eu"]
    W = R["w"].sum()
    A = pd.DataFrame({"actor": R["names"], "x": R["x"], "share": 100 * R["w"] / W, "r": R["r"], "exposure": eu.sum(axis=0)})
    A["would_challenge_most"] = [R["names"][int(np.argmax(np.where(np.arange(n) == i, -9, eu[i])))] for i in range(n)]
    A["conflicts"] = [int((P[(P.actor_i == a) | (P.actor_j == a)].relation == "conflict").sum()) for a in A.actor]
    P["pairing"] = np.where(P.side_i != P.side_j, "Supporter and opponent", np.where(P.side_i == "opponent", "Two opponents", "Two supporters"))
    P["strength"] = np.minimum(P.eu_i_challenges_j, P.eu_j_challenges_i)
    fav_i = P.eu_i_challenges_j > P.eu_j_challenges_i
    P["favored_side"] = np.where(P.relation == "conflict", np.where(fav_i, P.side_i, P.side_j), "")
    P["favored_is_heavier_actor"] = np.where(P.relation == "conflict", np.where(fav_i, P.share_i > P.share_j, P.share_j > P.share_i), np.nan)
    opp_w = A.share[A.x < .5].sum()
    P["favored_on_heavier_side"] = np.where((P.relation == "conflict") & (P.side_i != P.side_j), (P.favored_side == ("opponent" if opp_w > 50 else "supporter")), np.nan)
    return R, P, A.sort_values("x").reset_index(drop=True)


# USED IN CHAPTER 3 SECTION Section 80603: Digital-Asset Reporting
# USED IN CHAPTER 3 SECTION Section 70921: Domestic Sourcing
# USED IN CHAPTER 3 SECTION Section 60504: Broadband Consumer Labels
# USED IN CHAPTER 3 SECTION Section 40105: Transmission Siting
def ch3_section_pairs(out=WORK):
    for sec in SIX_SECTIONS:
        R, P, A = conflict_detail("SEC_" + sec)
        P.to_csv(out / f"ch3_conflict_pairs_{sec}.csv", index=False)
        A.to_csv(out / f"ch3_conflict_actors_{sec}.csv", index=False)


# USED IN CHAPTER 3 SECTION Predicted Conflict among Actors
def ch3_whole_bill_pairs(out=WORK, sections=None):
    cols = ["section_key", "contested", "measure", "actor_i", "actor_j", "x_i", "x_j", "s_i", "s_j", "r_i", "r_j", "eu_i_challenges_j", "eu_j_challenges_i",
            "relation", "distance_share_of_range"]
    rows = {"product": [], "spending": []}
    secs = []
    for (b, sk), (f, con) in pb_frames()["frames"].items():
        if b != HR3684 or (sections is not None and sk not in sections):
            continue
        for m in ("product", "spending"):
            R = round_one(spec_frame(b, sk, m)[0])
            usable = R is not None and not R.get("degenerate")
            if m == "product":
                secs.append(dict(section_key=sk, contested=bool(con), usable=usable, actors=R["n"] if R else 0))
            if not usable:
                continue
            n = R["n"]
            eu, x, s = R["eu"], R["x"], R["s"]
            for i in range(n):
                for j in range(i + 1, n):
                    ei, ej = eu[i, j], eu[j, i]
                    rows[m].append((sk, bool(con), m, R["names"][i], R["names"][j], x[i], x[j], s[i], s[j], R["r"][i], R["r"][j], ei, ej,
                                    pair_relation(ei, ej), abs(x[i] - x[j]) / R["rng"]))
    for m in ("product", "spending"):
        P = pd.DataFrame(rows[m], columns=cols)
        P["relation_tol"] = [pair_relation_tol(a, b) for a, b in zip(P.eu_i_challenges_j, P.eu_j_challenges_i)]
        P["same_position"] = np.abs(P.x_i - P.x_j) < 1e-12
        P.to_csv(out / f"ch3_pairs_{'combined' if m == 'product' else m}_hr3684.csv.gz", index=False)
    pd.DataFrame(secs).to_csv(out / "ch3_sections_hr3684.csv", index=False)


def conflict_measures(R):
    if R is None or R.get("degenerate"):
        return None
    eu, x, w, s = R["eu"], R["x"], R["w"], R["s"]
    n = R["n"]
    iu = np.triu_indices(n, 1)
    ei = eu[iu]
    ej = eu.T[iu]
    pw = (w[:, None] * w[None, :])[iu]
    mutual = np.maximum(0.0, np.minimum(ei, ej))
    cross = ((x[:, None] < .5) != (x[None, :] < .5))[iu]
    opp_fav = np.where(cross & (np.minimum(ei, ej) > 0), ((ei > ej) == (x[iu[0]] < .5)), np.nan)
    return dict(actors=n, median_salience=float(np.median(s)), max_salience=float(s.max()), conflict_share=100 * float(((ei > 0) & (ej > 0)).mean()),
                intensity=float((mutual * pw).sum() / pw.sum()) if pw.sum() > 0 else np.nan, intensity_unweighted=float(mutual.mean()),
                cross_intensity=float((mutual * pw)[cross].sum() / pw[cross].sum()) if cross.any() and pw[cross].sum() > 0 else np.nan, cross_pairs=int(cross.sum()),
                cross_conflicts=int((cross & (np.minimum(ei, ej) > 0)).sum()),
                opponent_favored_in_cross_conflicts=float(np.nanmean(opp_fav) * 100) if np.isfinite(opp_fav).any() else np.nan,
                r_min=float(R["r"].min()), r_max=float(R["r"].max()))


# USED IN CHAPTER 3 SECTION Predicted Conflict among Actors
def ch3_conflict_all_contested(out=WORK, sections=None):
    rows = []
    for (b, sk), (f, con) in pb_frames()["frames"].items():
        if not con or (sections is not None and (b, sk) not in sections):
            continue
        for m, col in SAL_COLS:
            r = conflict_measures(round_one(spec_frame(b, sk, m)[0]))
            if r:
                rows.append(dict(bill_id=b, section_key=sk, measure=m, **r))
    C = pd.DataFrame(rows)
    C.to_csv(out / "ch3_conflict_all_contested.csv", index=False)
    return C


def octant_of(ex, ey):
    ex = np.asarray(ex, float)
    ey = np.asarray(ey, float)
    o = np.full(ex.shape, 6, int)
    o[np.abs(ex) >= np.abs(ey)] = 5
    both = (ex > 0) & (ey > 0)
    o[both & (ex >= ey)] = 1
    o[both & (ey > ex)] = 2
    a = (ex > 0) & (ey <= 0)
    o[a & (np.abs(ey) < ex)] = 8
    o[a & (np.abs(ey) >= ex)] = 7
    c = (ey > 0) & (ex <= 0)
    o[c & (np.abs(ex) < ey)] = 3
    o[c & (np.abs(ex) >= ey)] = 4
    return o


def perceived_eu(R, v):
    eu_v, _ = _eu_from(R["D"], R["num"], R["den_pair"], list(R["s"]), np.full(R["n"], R["r"][v]), R["rng"], R["gden"])
    return eu_v


# USED IN CHAPTER 5 SECTION Bargaining in the BDM Model
def ch5_22309_views(out=WORK, section="SEC_22309", focals=("NORFOLK SOUTHERN CORPORATION", "BRIGHTLINE HOLDINGS LLC")):
    g, _ = spec_frame(HR3684, section, "mention")
    R = round_one(g)
    allv = []
    for focal in focals:
        f = R["names"].index(focal)
        eu = R["eu"]
        euf = perceived_eu(R, f)
        rows = []
        for k in range(R["n"]):
            if k == f:
                continue
            euk = perceived_eu(R, k)
            rows.append(dict(focal=focal, rival=R["names"][k], x_focal=R["x"][f], x_rival=R["x"][k], s_focal=R["s"][f], s_rival=R["s"][k],
                             r_focal=R["r"][f], r_rival=R["r"][k], A_x=euf[f, k], A_y=euf[k, f], B_x=euk[f, k], B_y=euk[k, f], C_x=eu[f, k], C_y=eu[k, f]))
        df = pd.DataFrame(rows)
        for p in "ABC":
            df[f"{p}_octant"] = octant_of(df[f"{p}_x"], df[f"{p}_y"])
        allv.append(df)
    V = pd.concat(allv, ignore_index=True)
    V.to_csv(out / "ch5_22309_round1_views.csv", index=False)
    return V


# USED IN CHAPTER 5 SECTION Bargaining in the BDM Model
def ch5_22309_offers(out=WORK, section="SEC_22309"):
    g, _ = spec_frame(HR3684, section, "mention")
    R = round_one(g)
    names = R["names"]
    x, w, s = list(R["x"]), list(R["w"]), list(R["s"])
    offers = round_offers(1, x, w, s, names, R["rng"], "global")
    acc = resolve_offers(offers)
    rows = []
    for o in offers:
        sel = acc.get(o.target)
        rows.append(dict(challenger=o.challenger, target=o.target, kind=o.kind, eu_ch=o.eu_challenger, eu_tg=o.eu_target, fraction=o.fraction,
                         x_target=x[names.index(o.target)], proposed=o.proposed_position, movement=o.movement,
                         selected=(sel is not None and sel.challenger == o.challenger)))
    D = pd.DataFrame(rows)
    D.to_csv(out / "ch5_22309_round1_offers.csv", index=False)
    return D


# USED IN CHAPTER 5 SECTION Accuracy by Bill Category
def ch5_stakes_sections(out=WORK, sections=None):
    rows = []
    for (b, s) in sorted(pb_frames()["frames"]):
        if sections is not None and (b, s) not in sections:
            continue
        g, con = spec_frame(b, s, "product")
        R = round_one(g)
        if R is None or R.get("degenerate"):
            continue
        n = R["n"]
        rows.append(dict(bill_id=b, section_key=s, con=int(con), n=n, stakes=float(R["eu"][~np.eye(n, dtype=bool)].sum())))
    S = pd.DataFrame(rows)
    S = S[S.stakes > 0].copy()
    S["ls"] = np.log10(S.stakes)
    S["ln"] = np.log10(S.n)
    S.to_csv(out / "ch5_stakes_sections.csv", index=False)
    return S


def actors_and_names(g):
    ff = g[g["s"].notna()].reset_index(drop=True)
    actors, why = frame_actors(g)
    if actors is None:
        return None, None, why
    return actors, {f"a{k}": ff.client_name[k] for k in range(len(ff))}, None


# USED IN CHAPTER 6 SECTION Inside the BDM Model on Section 80603
# USED IN CHAPTER 6 SECTION From Pairwise Offers to Movement
def ch7_replay(bill=HR3684, sec="SEC_80603", measure="product", out=WORK):
    g, contested = spec_frame(bill, sec, measure)
    actors, a2client, why = actors_and_names(g)
    ff = g[g["s"].notna()].reset_index(drop=True)
    a2c = {f"a{k}": float(ff.c[k]) for k in range(len(ff))}
    prow, orow, rrow = [], [], []

    def hook(round_no, names, x, keep, offers, accepted, w, s):
        r = keep["r"]
        after = {nm: (accepted[nm].proposed_position if nm in accepted else x[k]) for k, nm in enumerate(names)}
        recv = {}
        for o in offers:
            recv.setdefault(o.target, []).append(o)
        for o in offers:
            sel = accepted.get(o.target) is o
            rank = sorted(recv[o.target], key=lambda z: (_KIND_PRIORITY[z.kind], z.movement, -z.eu_challenger, z.challenger)).index(o) + 1
            orow.append(dict(round=round_no, challenger=o.challenger, target=o.target, challenger_name=a2client[o.challenger], target_name=a2client[o.target],
                             kind=o.kind, fraction=o.fraction, eu_challenger_to_target=o.eu_challenger, eu_target_to_challenger=o.eu_target,
                             p_success_all_pairs=o.p_success, target_position_before=x[names.index(o.target)], proposed_position=o.proposed_position,
                             movement=o.movement, offers_received_by_target=len(recv[o.target]), rank_among_offers_to_target=rank, selected=sel))
        for k, nm in enumerate(names):
            acc = accepted.get(nm)
            prow.append(dict(round=round_no, actor=nm, client_name=a2client[nm], position_before=x[k], position_after=after[nm], moved=after[nm] - x[k],
                             risk_r=r[k], capability_c=a2c[nm], salience_s=s[k], weight_cs=w[k], offers_received=len(recv.get(nm, [])),
                             selected_from=(a2client[acc.challenger] if acc else ""), selected_kind=(acc.kind if acc else ""),
                             selected_fraction=(acc.fraction if acc else np.nan)))
        rrow.append(dict(round=round_no, n_offers=len(offers), n_selected=len(accepted), global_den=keep["global_den"],
                         max_move=max(abs(after[nm] - x[k]) for k, nm in enumerate(names)), weighted_median_before=_weighted_median(list(x), list(w)),
                         weighted_median_after=_weighted_median([after[nm] for nm in names], list(w))))

    res = forecast_recorded(actors, record=hook, **POL)
    tag = f"ch7_replay_{measure}_{bill}__{sec}"
    pd.DataFrame(prow).to_csv(out / f"{tag}_positions_by_round.csv", index=False)
    pd.DataFrame(orow).to_csv(out / f"{tag}_offers_by_round.csv", index=False)
    pd.DataFrame(rrow).to_csv(out / f"{tag}_rounds.csv", index=False)
    ff.assign(actor=[f"a{k}" for k in range(len(ff))]).to_csv(out / f"{tag}_actors.csv", index=False)
    summ = {"bill_id": bill, "section_key": sec, "measure": measure, "n_actors_in_model": len(actors), "forecast": res["forecast"], "converged": res["converged"],
            "n_rounds": res["n_rounds"], "median_history": res["median_history"], "moves": res["moves"], "contested": bool(contested)}
    json.dump(summ, open(out / f"{tag}.json", "w"), indent=1, default=float)
    return summ


def scen_spend_inputs(spend, num, den, s_m, m, consistent, c_star):
    c = float(np.log1p(spend * m) / c_star)
    if not consistent:
        return c, None
    num2 = num * m
    den2 = den + (num2 - num)
    return c, float(s_m * (num2 / den2))


def scen_plan():
    c_star = pb_c_star()
    Vb = pd.read_csv(WORK / "salience_measures.csv")
    Vb = Vb[Vb.bill_id == HR3684].set_index("client_name")
    plan = {"sections": {}, "runs": []}
    frames_out, focal_out = [], []
    for sec, focal in SCEN_FOCAL.items():
        f = pb_frames()["frames"][(HR3684, sec)][0]
        g, contested = spec_frame(HR3684, sec, "product")
        x = g.x.tolist()
        c = g.c.tolist()
        s = g.s.tolist()
        w = [ci * si for ci, si in zip(c, s)]
        n = len(x)
        canon = sorted(range(n), key=lambda k: f"a{k}")
        wm0 = _weighted_median([x[k] for k in canon], [w[k] for k in canon])
        order = np.argsort(-np.asarray(w), kind="stable")
        rank = np.empty(len(w), int)
        rank[order] = np.arange(1, len(w) + 1)
        s_med = float(np.median(s))
        s_max = float(np.max(s))
        for k in range(len(g)):
            frames_out.append(dict(section_key=sec, client_name=g.client_name[k], x=x[k], spend=float(f.spend[k]), c_over_Cstar=c[k], s_P=s[k],
                                   weight_cs=w[k], weight_share=w[k] / sum(w), weight_rank=int(rank[k])))
        plan["sections"][sec] = {"n_actors": len(g), "contested": bool(contested), "initial_weighted_median": wm0, "s_P_median": s_med, "s_P_max": s_max,
                                 "focal": [a for a, _ in focal]}
        plan["runs"].append(dict(run_id=f"{sec}|BASELINE", section_key=sec, kind="baseline", focal=None, family="baseline", label="baseline",
                                 value=None, inputs=None, perturbation_of=None, identical_to=None))
        for nm, sh in focal:
            k = int(np.flatnonzero(g.client_name.values == nm)[0])
            x0, c0, s0 = x[k], c[k], s[k]
            spend, num, den, s_m = float(f.spend[k]), float(Vb.num_sum[nm]), float(Vb.den_sum[nm]), float(Vb.s_M[nm])
            focal_out.append(dict(section_key=sec, client_name=nm, x0=x0, spend=spend, num_sum=num, den_sum=den, s_M=s_m, s_E=float(Vb.s_E[nm]), s_P=s0,
                                  c_over_Cstar=c0, weight_cs=w[k], weight_rank=int(rank[k]), n_actors=len(g), weight_share=w[k] / sum(w), initial_weighted_median=wm0))
            base = (x0, c0, s0)
            seen = {base: f"{sec}|BASELINE"}
            scen = []
            if x0 == wm0:
                dirs = [("down", -1.0), ("up", 1.0)]
            else:
                t = 1.0 if wm0 > x0 else -1.0
                dirs = [("toward", t), ("away", -t)]
            for lab, sg in dirs:
                for dl in SCEN_SHIFTS:
                    raw = x0 + sg * dl
                    xv = min(1.0, max(0.0, round(raw, 2)))
                    scen.append(("position", f"{lab} {dl:.2f}", round(sg * dl, 2), (xv, c0, s0)))
            for m in SCEN_MULTS:
                cc, ss = scen_spend_inputs(spend, num, den, s_m, m, True, c_star)
                scen.append(("spend_consistent", f"spend x{m:g}", m, (x0, cc, ss)))
            for m in SCEN_MULTS:
                cc, _ = scen_spend_inputs(spend, num, den, s_m, m, False, c_star)
                scen.append(("spend_capability_only", f"capability-only x{m:g}", m, (x0, cc, s0)))
            for lv, sv in (("section_median", s_med), ("section_max", s_max)):
                scen.append(("salience_level", f"s_P = Section {lv.split('_')[1]}", sv, (x0, c0, sv)))
            for fam, lab, val, inp in scen:
                rid = f"{sec}|{sh}|{fam}|{lab}"
                dup = seen.get(inp)
                plan["runs"].append(dict(run_id=rid, section_key=sec, kind="scenario", focal=nm, family=fam, label=lab, value=val,
                                         inputs=dict(x=inp[0], c=inp[1], s=inp[2]), perturbation_of=None, identical_to=dup))
                if dup is None:
                    seen[inp] = rid
                    for sgn in (+1, -1):
                        eps = sgn * SCEN_PERTURB
                        if fam == "position":
                            xv = min(1.0, max(0.0, inp[0] + eps))
                            pin = (xv, inp[1], inp[2])
                            pval = xv
                            if xv == inp[0]:
                                pin = None
                        elif fam == "spend_consistent":
                            cc, ss = scen_spend_inputs(spend, num, den, s_m, val + eps, True, c_star)
                            pin = (x0, cc, ss)
                            pval = val + eps
                        elif fam == "spend_capability_only":
                            cc, _ = scen_spend_inputs(spend, num, den, s_m, val + eps, False, c_star)
                            pin = (x0, cc, s0)
                            pval = val + eps
                        else:
                            sv = min(1.0, max(0.0, inp[2] + eps))
                            pin = (x0, c0, sv)
                            pval = sv
                            if sv == inp[2]:
                                pin = None
                        plan["runs"].append(dict(run_id=f"{rid}|{'+' if sgn > 0 else '-'}1e-6", section_key=sec, kind="perturbation", focal=nm, family=fam,
                                                 label=lab, value=pval, perturbation_of=rid, identical_to=None,
                                                 inputs=(dict(x=pin[0], c=pin[1], s=pin[2]) if pin else None)))
            for inp_name, idx in (("x", 0), ("c", 1), ("s", 2)):
                for sgn in (+1, -1):
                    v = list(base)
                    v[idx] = base[idx] + sgn * SCEN_PERTURB
                    plan["runs"].append(dict(run_id=f"{sec}|{sh}|baseline_perturbation|{inp_name}{'+' if sgn > 0 else '-'}1e-6", section_key=sec,
                                             kind="baseline_perturbation", focal=nm, family=f"baseline_{inp_name}", label=f"baseline {inp_name} {'+' if sgn > 0 else '-'}1e-6",
                                             value=v[idx], perturbation_of=f"{sec}|BASELINE", identical_to=None, inputs=dict(x=v[0], c=v[1], s=v[2])))
    return plan, pd.DataFrame(frames_out), pd.DataFrame(focal_out)


# USED IN CHAPTER 6 SECTION Position, Salience, and Capability
def ch7_scenarios(out=WORK):
    plan, BF, FOC = scen_plan()
    base_g, x_orig = {}, {}
    for sec in plan["sections"]:
        base_g[sec] = spec_frame(HR3684, sec, "product")[0]
        x_orig[sec] = dict(zip(base_g[sec].client_name, base_g[sec].x))

    def build(sec, focal, inputs):
        g = base_g[sec].copy()
        if focal is not None:
            k = int(np.flatnonzero(g.client_name.values == focal)[0])
            g.loc[k, "x"] = inputs["x"]
            g.loc[k, "c"] = inputs["c"]
            g.loc[k, "s"] = inputs["s"]
        return g

    rows, results, base_U = [], {}, {}
    for spec in plan["runs"]:
        sec, rid, kind, focal = spec["section_key"], spec["run_id"], spec["kind"], spec["focal"]
        row = {k: spec.get(k) for k in ("run_id", "section_key", "kind", "focal", "family", "label", "value", "perturbation_of", "identical_to")}
        if kind == "scenario" and spec["identical_to"] is not None:
            res_d = results[spec["identical_to"]]
            row.update(status="reused (identical input)")
        elif spec["inputs"] is None and kind != "baseline":
            row.update(status="not run (perturbation clipped onto scenario input)")
            rows.append(row)
            continue
        else:
            g = build(sec, focal, spec["inputs"]) if kind != "baseline" else base_g[sec]
            actors, a2client, why = actors_and_names(g)
            res = forecast_recorded(actors, **POL)
            fin = dict(zip([a2client[a.name] for a in actors], res["final_positions"]))
            res_d = {"forecast": float(res["forecast"]), "converged": res["converged"], "n_rounds": res["n_rounds"], "median_history": list(res["median_history"]),
                     "moves_list": list(res["moves"]), "final": fin, "range_initial": float(g.x.max() - g.x.min()), "initial_wm": float(res["median_history"][0]),
                     "weights": dict(zip(g.client_name, (g.c * g.s).to_numpy())), "frame": g}
            results[rid] = res_d
            row.update(status="run")
        g = res_d["frame"]
        fc = res_d["forecast"]
        row.update(forecast=fc, converged=res_d["converged"], n_rounds=res_d["n_rounds"], initial_weighted_median=res_d["initial_wm"],
                   initial_position_range=res_d["range_initial"], wm_path=" ".join(f"{v:.2f}" for v in res_d["median_history"]))
        if focal is not None:
            k = int(np.flatnonzero(g.client_name.values == focal)[0])
            wv = np.array([res_d["weights"][n] for n in g.client_name])
            row.update(focal_x_in=float(g.x[k]), focal_c_in=float(g.c[k]), focal_s_in=float(g.s[k]), focal_weight_in=float(wv[k]),
                       focal_weight_share_in=float(wv[k] / wv.sum()), focal_weight_rank_in=int((wv > wv[k]).sum() + 1), focal_x_original=x_orig[sec][focal],
                       focal_final_position=res_d["final"][focal], focal_U_original=1 - abs(x_orig[sec][focal] - fc))
        U_all = {a: 1 - abs(xo - fc) for a, xo in x_orig[sec].items()}
        if kind == "baseline":
            base_U[sec] = U_all
        dU = {a: U_all[a] - base_U[sec][a] for a in U_all}
        row.update(n_actors_U_up=int(sum(v > 1e-9 for v in dU.values())), n_actors_U_down=int(sum(v < -1e-9 for v in dU.values())))
        rows.append(row)
    R = pd.DataFrame(rows)
    R.to_csv(out / "ch7_scenario_runs.csv", index=False)
    R = pd.read_csv(out / "ch7_scenario_runs.csv", float_precision="round_trip")
    Rr = R.set_index("run_id")
    base_fc = {sec: float(Rr.loc[f"{sec}|BASELINE", "forecast"]) for sec in plan["sections"]}
    x0 = {(r.section_key, r.client_name): r.x for r in BF.itertuples()}
    foc = FOC.set_index(["section_key", "client_name"])
    P = R[R.kind.isin(["perturbation", "baseline_perturbation"])].copy()
    P["sign_input"] = P.run_id.str.split("|").str[-1]
    P["parent_forecast"] = P.perturbation_of.map(Rr.forecast)
    P["parent_stop"] = P.perturbation_of.map(Rr.converged)
    P["parent_rounds"] = P.perturbation_of.map(Rr.n_rounds)
    P["jump"] = (P.forecast - P.parent_forecast).abs()
    P["unstable"] = P.jump > SCEN_TOL_JUMP
    P["unstable_substantive"] = P.jump >= SCEN_TOL_SUBST
    P["stop_or_rounds_changed"] = (P.converged != P.parent_stop) | (P.n_rounds != P.parent_rounds)
    P["focal_U_pert"] = [1 - abs(x0[(s, f)] - fc) if isinstance(f, str) and pd.notna(fc) else np.nan for s, f, fc in zip(P.section_key, P.focal, P.forecast)]
    P[["run_id", "section_key", "focal", "family", "label", "sign_input", "value", "status", "perturbation_of", "parent_forecast", "forecast", "jump",
       "unstable", "unstable_substantive", "parent_stop", "converged", "parent_rounds", "n_rounds", "stop_or_rounds_changed", "focal_U_pert", "wm_path"]
      ].to_csv(out / "ch7_scenario_perturbations.csv", index=False)
    Pe = P[P.status == "run"]
    fam_base = {"position": ["x"], "spend_consistent": ["c", "s"], "spend_capability_only": ["c"], "salience_level": ["s"]}

    def effect(du):
        return "helps" if du > SCEN_TOL_DIFF else ("hurts" if du < -SCEN_TOL_DIFF else "no effect")
    T = []
    for sec, meta in plan["sections"].items():
        for nm in meta["focal"]:
            xo = x0[(sec, nm)]
            Ub = 1 - abs(xo - base_fc[sec])
            specs = [("baseline", f"{sec}|BASELINE")] + [(s["family"], s["run_id"]) for s in plan["runs"]
                                                         if s["kind"] == "scenario" and s["focal"] == nm and s["section_key"] == sec]
            for fam, rid in specs:
                r = Rr.loc[rid]
                src = r.identical_to if (isinstance(r.identical_to, str) and fam != "baseline") else rid
                fc = float(r.forecast)
                if fam == "baseline":
                    pp = Pe[(Pe.perturbation_of == rid) & (Pe.focal == nm)]
                    val, bval, shift = np.nan, np.nan, np.nan
                else:
                    pp = Pe[Pe.perturbation_of == src]
                    val = r.focal_x_in if fam == "position" else r.value
                    shift = r.value if fam == "position" else np.nan
                    bval = {"position": xo, "spend_consistent": 1.0, "spend_capability_only": 1.0, "salience_level": foc.loc[(sec, nm), "s_P"]}[fam]
                    if fam in ("spend_consistent", "spend_capability_only", "salience_level") and isinstance(r.identical_to, str) and "BASELINE" in r.identical_to:
                        pp = Pe[(Pe.perturbation_of == r.identical_to) & (Pe.focal == nm) & Pe.family.isin([f"baseline_{i}" for i in fam_base[fam]])]
                U = 1 - abs(xo - fc)
                jumps = pp.jump.to_numpy()
                plus = pp[pp.sign_input.str.contains(r"\+")]
                minus = pp[pp.sign_input.str.contains("-1e-6") & ~pp.sign_input.str.contains(r"\+")]
                eff = effect(U - Ub) if fam != "baseline" else "reference"
                pert_eff = {effect(u - Ub) for u in pp.focal_U_pert} if len(pp) else set()
                T.append(dict(section_key=sec, focal_actor=nm, family=fam, scenario_label=r.label, varied_input_value=val, baseline_input_value=bval,
                              position_shift_signed=shift, focal_x_original=xo, n_actors=meta["n_actors"], initial_weighted_median=r.initial_weighted_median,
                              forecast=fc, baseline_forecast=base_fc[sec], forecast_change=fc - base_fc[sec],
                              forecast_differs_from_baseline=bool(abs(fc - base_fc[sec]) > SCEN_TOL_DIFF), stop_reason=r.converged, rounds=int(r.n_rounds),
                              weighted_median_path=r.wm_path, U_focal_original=U, U_focal_baseline=Ub, dU_focal=U - Ub, effect_for_focal=eff,
                              n_actors_U_up=r.n_actors_U_up, n_actors_U_down=r.n_actors_U_down,
                              perturb_plus_forecast=(plus.forecast.iloc[0] if (len(plus) == 1 and fam != "baseline") else np.nan),
                              perturb_minus_forecast=(minus.forecast.iloc[0] if (len(minus) == 1 and fam != "baseline") else np.nan),
                              n_perturbation_runs=len(pp), max_abs_perturbation_jump=(float(jumps.max()) if len(jumps) else np.nan),
                              unstable=bool((jumps > SCEN_TOL_JUMP).any()) if len(jumps) else False,
                              unstable_substantive=bool((jumps >= SCEN_TOL_SUBST).any()) if len(jumps) else False,
                              effect_class_changes_under_perturbation=(bool(len(pert_eff - {eff})) if fam != "baseline" else np.nan),
                              status=r.status, identical_to=(r.identical_to if isinstance(r.identical_to, str) else "")))
    T = pd.DataFrame(T)
    T.to_csv(out / "ch7_scenarios.csv", index=False)
    S = T[T.family != "baseline"]
    summ = {"scenario_rows": int(len(S)), "scenario_rows_engine_run": int((S.status == "run").sum()),
            "forecast_differs_from_baseline": int(S.forecast_differs_from_baseline.sum()), "helps": int((S.effect_for_focal == "helps").sum()),
            "hurts": int((S.effect_for_focal == "hurts").sum()), "no_effect": int((S.effect_for_focal == "no effect").sum()),
            "unstable_scenario_rows_jump_gt_1e-4": int(S.unstable.sum()), "unstable_scenario_rows_jump_ge_.01": int(S.unstable_substantive.sum()),
            "scenario_rows_whose_effect_class_flips_under_perturbation": int((S.effect_class_changes_under_perturbation == True).sum()),
            "baseline_perturbation_runs": int((Pe.kind == "baseline_perturbation").sum()), "perturbation_runs": int((Pe.kind == "perturbation").sum()),
            "perturbation_runs_jump_gt_1e-4": int(Pe[Pe.kind == "perturbation"].unstable.sum())}
    json.dump(summ, open(out / "ch7_scenario_summary.json", "w"), indent=1)
    return T, P, summ



def perturb_setup(reps):
    fr = pb_frames()["frames"]
    keys = sorted(fr)
    sv = pb_salience()
    c_star = pb_c_star()
    base = []
    for (b, s) in keys:
        f = fr[(b, s)][0]
        idx = list(zip([b] * len(f), f.client_name))
        g = pd.DataFrame({"client_name": f.client_name.values, "x": f.x.to_numpy(float), "spend": f.spend.to_numpy(float),
                          "s": np.array([sv.s_P.get(k, np.nan) for k in idx], float), "c": f.c.to_numpy(float) / c_star})
        g["sM"] = np.array([sv.s_M.get(k, np.nan) for k in idx], float)
        g["den"] = np.array([sv.den_sum.get(k, np.nan) for k in idx], float)
        g["num"] = np.array([sv.num_sum.get(k, np.nan) for k in idx], float)
        base.append(g)
    ab = pd.concat([pd.DataFrame({"bill_id": k[0], "client_name": g.client_name, "spend": g.spend}) for k, g in zip(keys, base)]).drop_duplicates(["bill_id", "client_name"])
    fb = pd.read_parquet(WORK / "filings.parquet")
    fb = fb[fb.bill_id.isin(set(ab.bill_id))][["bill_id", "report_uuid"]].drop_duplicates()
    m = fb.merge(_reports(), on="report_uuid", how="left").merge(_clients(), on="lob_id", how="left").dropna(subset=["client_name"])
    m = m.drop_duplicates(["bill_id", "client_name", "report_uuid"])
    m["first"] = 1789 + 2 * (m.bill_id.str.rsplit("-", n=1).str[1].astype(int) - 1)
    m["rel"] = m.filing_year - m["first"]
    m = m[m.rel.isin([0, 1, 2])].merge(ab[["bill_id", "client_name"]], on=["bill_id", "client_name"], how="inner")
    m["amount"] = m.amount.fillna(0.0)
    win = m[m.rel < 2].groupby(["bill_id", "client_name"]).amount.sum()
    chk = ab.set_index(["bill_id", "client_name"]).spend
    rec = win.reindex(chk.index).fillna(0.0)
    resid = (chk - rec).where(np.abs(chk - rec) >= 0.5, 0.0)
    dollars = {}
    for rep in range(reps):
        rng = np.random.default_rng([PERTURB_SEED, PERTURB_CELLS["amt25"], rep])
        z = rng.standard_normal(len(ab))
        dollars[("amt25", rep)] = dict(zip(zip(ab.bill_id, ab.client_name), ab.spend.to_numpy() * np.exp(.25 * z)))
        rng = np.random.default_rng([PERTURB_SEED, PERTURB_CELLS["time1q"], rep])
        u = rng.random(len(m))
        keep = np.where(m.rel.to_numpy() == 0, u >= .25, np.where(m.rel.to_numpy() == 1, True, u < .25))
        sh = m[keep].groupby(["bill_id", "client_name"]).amount.sum().reindex(chk.index).fillna(0.0) + resid
        dollars[("time1q", rep)] = dict(zip(sh.index, sh.to_numpy()))
    _PB["perturb"] = dict(keys=keys, base=base, dollars=dollars, con=[bool(fr[k][1]) for k in keys], c_star=c_star)
    return _PB["perturb"]


def perturb_frame(cell, rep, i):
    G = _PB["perturb"]
    g = G["base"][i]
    f = g[["client_name", "x", "spend", "s", "c"]].copy()
    if cell == "base":
        return f
    if cell in PERTURB_SIG:
        rng = np.random.default_rng([PERTURB_SEED, PERTURB_CELLS[cell], rep, i])
        f["x"] = np.clip(g.x.to_numpy() + PERTURB_SIG[cell] * rng.standard_normal(len(g)), 0.0, 1.0)
        return f
    b = G["keys"][i][0]
    D = G["dollars"][(cell, rep)]
    new = np.array([D[(b, n)] for n in g.client_name], float)
    old = g.spend.to_numpy()
    den = g.den.to_numpy() + (new - old)
    extra = np.nan_to_num(g.num.to_numpy() - old, nan=0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        sE = np.where(den > 0, np.minimum(1.0, (new + extra) / den), np.nan)
    f["spend"] = new
    f["c"] = np.log1p(new) / G["c_star"]
    f["s"] = np.where(np.isfinite(g.s.to_numpy()), g.sM.to_numpy() * sE, np.nan)
    return f


def perturb_one(t):
    cell, rep, i, with_bdm = t
    f = perturb_frame(cell, rep, i)
    out = {}
    for m in PERTURB_STATIC:
        try:
            out[m] = MODELS[m](f).get("point", np.nan)
        except Exception:
            out[m] = np.nan
    if with_bdm:
        r = run_frame_fast(f, **POL)
        out.update(scs=r["point"], scs_converged=(r["converged"] if np.isfinite(r["point"]) else "undefined"), scs_rounds=r["n_rounds"])
    return cell, rep, i, out


def rounds_one(t):
    cell, rep, i = t
    actors, why = frame_actors(perturb_frame(cell, rep, i))
    if actors is None:
        return cell, rep, i, [np.nan] * len(ROUND_KS), 0
    o = forecast_fast(actors, **POL)
    mh = o["median_history"]
    return cell, rep, i, [float(mh[min(k, len(mh) - 1)]) for k in ROUND_KS], o["n_rounds"]


# USED IN APPENDIX J SECTION Sensitivity to Changes in Model Inputs
# USED IN APPENDIX J SECTION Bargaining Rounds
def appj_perturbations(out=WORK, reps=3, bdm_reps=3, procs=1, sections=None):
    G = perturb_setup(reps)
    idx = list(range(len(G["keys"]))) if sections is None else [i for i, k in enumerate(G["keys"]) if k in sections]
    size = {i: len(G["base"][i]) for i in idx}
    order = sorted(idx, key=lambda i: -size[i])
    passes = [("base", 0)] + [(c, r) for c in PERTURB_CELLS if c != "base" for r in range(reps)]
    tasks = [(c, r, i, (c == "base") or r < bdm_reps) for c, r in passes for i in order]
    if procs > 1:
        with Pool(procs) as pool:
            res = list(pool.imap_unordered(perturb_one, tasks, chunksize=3))
    else:
        res = [perturb_one(t) for t in tasks]
    rows = [dict(cell=c, rep=r, bill_id=G["keys"][i][0], section_key=G["keys"][i][1], contested=G["con"][i], **o) for c, r, i, o in res]
    D = pd.DataFrame(rows).sort_values(["cell", "rep", "bill_id", "section_key"]).reset_index(drop=True)
    D.to_csv(out / "appj_perturbation_predictions.csv.gz", index=False)
    rtasks = [(c, r, i) for c, r in [("base", 0)] + [(c, r) for c in ("pos05", "amt25") for r in range(reps)] for i in order]
    if procs > 1:
        with Pool(procs) as pool:
            rres = list(pool.imap_unordered(rounds_one, rtasks, chunksize=3))
    else:
        rres = [rounds_one(t) for t in rtasks]
    rows = [dict(cell=c, rep=r, bill_id=G["keys"][i][0], section_key=G["keys"][i][1], contested=G["con"][i], n_rounds=nr,
                 **{f"k{k}": v[j] for j, k in enumerate(ROUND_KS)}) for c, r, i, v, nr in rres]
    K2 = pd.DataFrame(rows).sort_values(["cell", "rep", "bill_id", "section_key"]).reset_index(drop=True)
    K2.to_csv(out / "appj_rounds_by_k.csv.gz", index=False)
    return D, K2


def hr3684_client_inputs():
    cap = pd.read_csv(WORK / "capability_completed.csv")
    cap = cap[cap.bill_id == HR3684].set_index("client_name").completed_dollars.astype(float)
    sal = pb_salience().s_M.loc[HR3684].reindex(cap.index)
    return cap, sal


def predict_alt(f, con, measure):
    g = f.copy()
    g["c"] = f["c"] / pb_c_star()
    if measure != "mention":
        col = dict(SAL_COLS)[measure]
        g["s"] = np.array([pb_salience()[col].get((HR3684, n), np.nan) for n in f.client_name], float)
    r = {"contested": bool(con), "n_actors": len(g), "n_support": int((g.x >= .5).sum()), "n_oppose": int((g.x < .5).sum()), "mean_x": float(g.x.mean())}
    for m in MODELS:
        try:
            r[m] = float(MODELS[m](g).get("point", np.nan))
        except Exception:
            r[m] = np.nan
    b = run_frame_fast(g, **POL)
    r.update(scs=float(b["point"]), scs_converged=str(b["converged"]), scs_rounds=int(b["n_rounds"]))
    return r


# USED IN APPENDIX J SECTION Consistency Across Repeated Readings
def appj_reread_predictions(out=WORK, secs=("SEC_80603", "SEC_60504")):
    spend, sal = hr3684_client_inputs()
    pos = pd.read_csv(WORK / f"readings_{HR3684}.csv")
    rr = pd.read_csv(WORK / "rereads.csv")
    readings = [("original", pos)] + [(k, rr[(rr.reread == k) & (rr.bill_id == HR3684)]) for k in sorted(rr.reread.unique())]
    rows = []
    for name, p in readings:
        p = p[~p.unclear.astype(bool) & p.section_key.isin(secs) & p.client_name.isin(spend.index)]
        fr = stake_frames(p, spend, sal)
        for s in secs:
            if s not in fr:
                continue
            f, con = fr[s]
            r = predict_alt(f, con, "product")
            rows.append(dict(reading=name, section=s, **r, **{m + "_call": band_call(r[m]) for m in list(MODELS) + ["scs"]}))
    T = pd.DataFrame(rows)
    T.to_csv(out / "appj_reread_predictions.csv", index=False)
    return T


# USED IN APPENDIX J SECTION Consistency Across Repeated Readings
def appj_jev_predictions(out=WORK, sections=None):
    spend, sal = hr3684_client_inputs()
    pos = pd.read_csv(WORK / f"readings_{HR3684}.csv")
    J = pd.read_csv(WORK / "jev_answers.csv", float_precision="round_trip")
    J = J[(J.stage == "bill") & (J.variant == "main")][["client_name", "section_key", "position", "p_unclear"]]
    J = pos[["client_name", "section_key", "unclear"]].merge(J, on=["client_name", "section_key"], how="left", validate="one_to_one")
    J["strength"] = J.position
    jev = J[J.p_unclear < .5][["client_name", "section_key", "strength"]]
    jev_same = J[~J.unclear.astype(bool)][["client_name", "section_key", "strength"]]
    orig = pos[~pos.unclear.astype(bool)][["client_name", "section_key", "strength"]]
    secs = [s for (b, s) in pb_frames()["frames"] if b == HR3684 and (sections is None or s in sections)]
    res = {}
    for name, p in (("orig", orig), ("jev", jev), ("jev_same", jev_same)):
        fr = stake_frames(p[p.client_name.isin(spend.index)], spend, sal)
        for measure in ("product", "mention", "spending"):
            rows = []
            for s in secs:
                if s not in fr:
                    continue
                f, con = fr[s]
                rows.append(dict(section_key=s, **predict_alt(f, con, measure)))
            res[(name, measure)] = pd.DataFrame(rows)
            res[(name, measure)].to_csv(out / f"appj_jev_predictions_{name}_{measure}.csv", index=False)
    return res


PRODUCTS = {"ch3_tables": ch3_section_tables, "ch3_pairs": ch3_section_pairs, "ch3_whole_bill": ch3_whole_bill_pairs,
            "ch3_all_contested": ch3_conflict_all_contested, "ch5_views": ch5_22309_views, "ch5_offers": ch5_22309_offers,
            "ch5_stakes": ch5_stakes_sections, "ch7_replay": ch7_replay, "ch7_scenarios": ch7_scenarios, "appj_perturb": appj_perturbations,
            "appj_rereads": appj_reread_predictions, "appj_jev": appj_jev_predictions}


STRAT_FRAMES_FILE = WORK / "frames_actor_C2_final.pkl"
STRAT_PRED_FILE = WORK / "predictions_actor_product_newstop_final.csv"
STRAT_SALIENCE_FILE = WORK / "salience_measures.csv"
STRAT_BILL_LIST_FILE = WORK / "bill_list.csv"
STRAT_OUT = WORK / "strategy"
STRAT_SEED = 20260728
STRAT_SECOND_DRAW = ["hr1158-116", "hr2176-110", "hr6190-112", "s2039-112", "sjres20-109"]
STRAT_SPEND_SAMPLE_FILE = DATA / "strategy/actor_bill_pairs_2026-11-06.csv"
STRAT_E_MAX = 995_700_000.0
STRAT_EXAMPLE = ("hr4173-111", "SEC_622", "sup")
STRAT_POL = dict(rule="tolerance", tol=0.01, consec=2, max_rounds=100)
STRAT_TAU = 0.01
STRAT_DELTAS = [-0.30, -0.20, -0.10, -0.05, 0.05, 0.10, 0.20, 0.30]
STRAT_RECRUIT = "HYPOTHETICAL_RECRUIT_"
STRAT_SALIENCE_LEVELS = (0.50, 0.75, 1.00)
STRAT_MULTIPLIERS = (0.5, 2.0, 5.0, 10.0)
STRAT_PROCS = 2
STRAT_KEY = ["bill_id", "section_key", "focal_side"]
STRAT_GROUP_NAMES = {"low": "closest", "mid": "middle", "high": "farthest"}
_STRAT = {}


def strategy_inputs():
    if not _STRAT:
        frames = pickle.load(open(STRAT_FRAMES_FILE, "rb"))["frames"]
        pred = pd.read_csv(STRAT_PRED_FILE, float_precision="round_trip")
        pred["contested"] = pred.contested.astype(str).str.lower().eq("true")
        if str(STRAT_SALIENCE_FILE).endswith(".parquet"):
            sal = pd.read_parquet(STRAT_SALIENCE_FILE)
        else:
            sal = pd.read_csv(STRAT_SALIENCE_FILE)
        V = sal.set_index(["bill_id", "client_name"])
        secs_of = {}
        for (b, s), (f, con) in frames.items():
            for n in f.client_name:
                secs_of.setdefault((b, n), set()).add(s)
        _STRAT.update(frames=frames, pred=pred.set_index(["bill_id", "section_key"]), V=V, sP=V["s_P"], secs_of=secs_of, base={},
                      c_star=max(float(f.c.max()) for f, con in frames.values()))
    return _STRAT


def strategy_frame(bill, sec):
    D = strategy_inputs()
    k = (bill, sec)
    if k not in D["base"]:
        f, con = D["frames"][k]
        g = f.copy()
        g["c"] = f["c"] / D["c_star"]
        g["s"] = np.array([D["sP"].get((bill, n), np.nan) for n in f.client_name], float)
        D["base"][k] = g.reset_index(drop=True)
    return D["base"][k]


def strategy_modeled(g):
    return g[g["s"].notna()].reset_index(drop=True)


def strategy_side(x):
    return "opp" if float(x) < 0.5 else "sup"


def strategy_apply(g, mods):
    h = g.copy()
    for m in mods:
        if m[0] == "add":
            h = pd.concat([h, pd.DataFrame(m[1])[list(g.columns)]], ignore_index=True)
            continue
        k = np.flatnonzero(h.client_name.values == m[1])
        if len(k) != 1:
            raise KeyError(f"{m[1]!r}: {len(k)} rows in frame")
        k = int(k[0])
        if m[0] == "x":
            h.loc[k, "x"] = float(m[2])
        elif m[0] == "cs":
            h.loc[k, "c"] = float(m[2])
            h.loc[k, "s"] = float(m[3])
        else:
            raise ValueError(m[0])
    return h


def strategy_bdm(g):
    actors, why = frame_actors(g)
    if actors is None:
        return dict(point=np.nan, converged="undefined", n_rounds=0)
    out = forecast_fast(actors, p_norm="global", utility_range=None, **STRAT_POL)
    return dict(point=float(out["forecast"]), converged=out["converged"], n_rounds=int(out["n_rounds"]))


def strategy_initial_wm(g):
    actors, why = frame_actors(g)
    if actors is None:
        return np.nan
    canon = sorted(range(len(actors)), key=lambda k: actors[k].name)
    return float(_weighted_median([actors[k].position for k in canon], [actors[k].weight for k in canon]))


def strategy_gain(x_ref, z, z0):
    if z is None or z0 is None or not (np.isfinite(z) and np.isfinite(z0)):
        return np.nan
    return (1.0 - abs(float(x_ref) - float(z))) - (1.0 - abs(float(x_ref) - float(z0)))


def _strategy_task(task):
    bill, sec, mods = task
    return strategy_bdm(strategy_apply(strategy_frame(bill, sec), mods))


def strategy_engine(tasks, procs=STRAT_PROCS):
    D = strategy_inputs()
    order = sorted(range(len(tasks)), key=lambda i: -len(D["frames"][(tasks[i][0], tasks[i][1])][0]))
    out = [None] * len(tasks)
    if procs > 1 and len(tasks) > 1:
        with Pool(procs) as pool:
            for i, r in zip(order, pool.imap(_strategy_task, [tasks[i] for i in order], chunksize=1)):
                out[i] = r
    else:
        for i in order:
            out[i] = _strategy_task(tasks[i])
    return out


# USED IN CHAPTER 6 SECTION When Changing an Actor’s Position May Affect the Outcome
# USED IN APPENDIX D SECTION Strategic Simulation Procedure
def strategy_split():
    D = strategy_inputs()
    P = D["pred"].reset_index()
    con = P[P.contested].drop_duplicates("bill_id")[["bill_id"]]
    bl = pd.read_csv(STRAT_BILL_LIST_FILE)
    con = con.merge(bl[["bill_id", "draw_category"]], on="bill_id", how="left").rename(columns={"draw_category": "category"})

    def draw(g):
        out = []
        for c, gg in g.sort_values("bill_id").groupby("category"):
            sh = gg.bill_id.sample(frac=1, random_state=STRAT_SEED).tolist()
            k = len(sh) // 2
            out += [(b, c, "rule generating" if i < k else "rule validating") for i, b in enumerate(sh)]
        return pd.DataFrame(out, columns=["bill_id", "category", "role"])
    first = draw(con[~con.bill_id.isin(STRAT_SECOND_DRAW)])
    second = draw(con[con.bill_id.isin(STRAT_SECOND_DRAW)])
    return pd.concat([first, second], ignore_index=True)


def strategy_focal_slots():
    D = strategy_inputs()
    rows = []
    for (b, s), (f, con) in D["frames"].items():
        g = f.copy()
        g["bill_id"], g["section_key"] = b, s
        rows.append(g)
    A = pd.concat(rows, ignore_index=True)
    A = A.merge(D["pred"].reset_index()[["bill_id", "section_key", "contested", "scs"]], on=["bill_id", "section_key"], how="left", validate="m:1")
    A = A.merge(D["V"].reset_index()[["bill_id", "client_name", "s_P"]], on=["bill_id", "client_name"], how="left", validate="m:1")
    A["w_cs_P"] = A.c * A.s_P
    c = A[A.contested].copy()
    c["side"] = np.where(c.x < .5, "opp", "sup")
    out = []
    for (b, s), g in c.groupby(["bill_id", "section_key"]):
        for side, gg in g.groupby("side"):
            gg = gg.sort_values(["w_cs_P", "client_name"])
            n = len(gg)
            r = gg.iloc[(n - 1) // 2]
            out.append(dict(bill_id=b, section_key=s, focal_side=side, focal_name=r.client_name, n_side=n, x=float(r.x), spend=float(r.spend),
                            s_P=float(r.s_P), z0=float(r.scs)))
    F = pd.DataFrame(out)
    F["eligible"] = (F.spend > 0) & F.s_P.notna()
    F["dist_to_z0"] = (F.x - F.z0).abs()
    return F


def strategy_terciles(s):
    s = pd.to_numeric(s, errors="coerce")
    r = s.rank(method="first")
    q = pd.qcut(r, 3, labels=["low", "mid", "high"])
    return q.astype(str).where(s.notna(), "undefined")


def strategy_spend_cutoffs(split):
    D = strategy_inputs()
    S = pd.read_csv(STRAT_SPEND_SAMPLE_FILE)
    rg = set(split[split.role == "rule generating"].bill_id)
    dist = []
    for b, n in zip(S.bill_id, S.client_name):
        if b not in rg:
            continue
        info = actor_bill_info(b, n)
        if not info["eligible"]:
            continue
        for s, ps in info["per_sec"].items():
            if ps["contested"] and ps["modeled"]:
                dist.append(abs(ps["x"] - float(D["pred"].loc[(b, s)].scs)))
    d = pd.Series(dist, dtype=float)
    t = strategy_terciles(d)
    return float(d[t == "low"].max()), float(d[t == "mid"].max())


def strategy_levels(dist, b1, b2):
    dist = pd.to_numeric(dist, errors="coerce")
    return pd.Series(np.where(dist.isna(), "undefined", np.where(dist <= b1, "low", np.where(dist <= b2, "mid", "high"))), index=dist.index)


# USED IN CHAPTER 6 SECTION When Changing an Actor’s Position May Affect the Outcome
# USED IN CHAPTER 7 SECTION Recruit an ally when existing support leaves an unfavorable prediction
# USED IN CHAPTER 8 SECTION Spreading One Side’s Expenditure
# USED IN APPENDIX D SECTION Strategic Simulation Procedure
def strategy_pairs():
    split = strategy_split()
    F = strategy_focal_slots().merge(split[["bill_id", "role"]], on="bill_id", how="left", validate="m:1")
    rg = F[(F.role == "rule generating") & F.eligible]
    t = strategy_terciles(rg.dist_to_z0)
    b1 = float(rg.dist_to_z0[t == "low"].max())
    b2 = float(rg.dist_to_z0[t == "mid"].max())
    F["tercile"] = t.reindex(F.index).fillna("")
    F["level"] = np.where(F.eligible, strategy_levels(F.dist_to_z0, b1, b2), "")
    F["group"] = F.level.map(STRAT_GROUP_NAMES).fillna("")
    c1, c2 = strategy_spend_cutoffs(split)
    F["spend_level"] = np.where(F.eligible, strategy_levels(F.dist_to_z0, c1, c2), "")
    F["spend_group"] = F.spend_level.map(STRAT_GROUP_NAMES).fillna("")
    cut = pd.DataFrame([dict(cutoff="closest group, upper end (rule generating bills)", value=b1),
                        dict(cutoff="middle group, upper end (rule generating bills)", value=b2),
                        dict(cutoff="own-expenditure closest group, upper end", value=c1),
                        dict(cutoff="own-expenditure middle group, upper end", value=c2)])
    return F, cut


def position_moves(x_ref):
    seen = {round(x_ref, 2)}
    scen = []
    for d in STRAT_DELTAS:
        raw = x_ref + d
        xr = min(1.0, max(0.0, round(raw, 2)))
        if xr in seen:
            continue
        seen.add(xr)
        scen.append(dict(grid_delta=d, x_rep=xr, clipped=bool(raw < 0 or raw > 1), is_endpoint=False))
    for ep in (0.0, 1.0):
        if ep not in seen:
            seen.add(ep)
            scen.append(dict(grid_delta=np.nan, x_rep=ep, clipped=False, is_endpoint=True))
    return scen


def position_long(pairs):
    rows = []
    for p in pairs.itertuples(index=False):
        g = strategy_frame(p.bill_id, p.section_key)
        gm = strategy_modeled(g)
        x_ref = float(gm.x[np.flatnonzero(gm.client_name.values == p.focal_name)[0]])
        m0 = strategy_initial_wm(g)
        for sc in position_moves(x_ref):
            xr = sc["x_rep"]
            gd = sc["grid_delta"]
            endp = bool(sc["is_endpoint"]) or not np.isfinite(gd)
            rows.append(dict(bill_id=p.bill_id, section_key=p.section_key, focal_side=p.focal_side, focal_name=p.focal_name, x_ref=x_ref, z0=float(p.z0), m0=m0,
                             grid_delta=gd, x_rep=xr, clipped=sc["clipped"], is_endpoint=endp, actual_step=xr - x_ref, resource=abs(xr - x_ref),
                             choice_id=(f"end point {xr:.2f}" if endp else f"step {gd:+.2f}"),
                             half_class=("more_extreme" if abs(xr - 0.5) > abs(x_ref - 0.5) else ("less_extreme" if abs(xr - 0.5) < abs(x_ref - 0.5) else "same_extremity")),
                             m0_class=("away_from_m0" if abs(xr - m0) > abs(x_ref - m0) else ("toward_m0" if abs(xr - m0) < abs(x_ref - m0) else "same_distance_to_m0"))))
    return pd.DataFrame(rows)


def position_families(long):
    key = STRAT_KEY + ["focal_name"]
    rows = []
    sup = long.focal_side.eq("sup").to_numpy()
    step = long.actual_step.to_numpy(float)
    gd = long.grid_delta.to_numpy(float)
    xr = long.x_rep.to_numpy(float)
    endp = long.is_endpoint.to_numpy(bool)
    dirs = {"up": step > 0, "down": step < 0, "own pole": (sup & (step > 0)) | (~sup & (step < 0)), "toward .5": long.half_class.eq("less_extreme").to_numpy(),
            "toward m0": long.m0_class.eq("toward_m0").to_numpy(), "away from m0": long.m0_class.eq("away_from_m0").to_numpy()}
    for size in (0.05, 0.1, 0.2, 0.3, "end"):
        smask = (np.isclose(np.abs(gd), size) & ~endp) if size != "end" else ((xr == 0) | (xr == 1))
        for dname, dmask in dirs.items():
            if size == "end" and dname == "toward .5":
                continue
            f = long[smask & dmask].copy()
            f["family_id"] = f"{'step ' + format(size, '.2f') if size != 'end' else 'end point'} | {dname}"
            f["size"] = size if size != "end" else 1.0
            f["direction"] = dname
            rows.append(f)
    fam = pd.concat(rows, ignore_index=True)
    dup = fam.duplicated(key + ["family_id"], keep=False)
    if dup.any():
        fam = fam.sort_values(key + ["family_id", "resource"]).drop_duplicates(key + ["family_id"], keep="first")
    return fam


def position_run(long, only=None, procs=STRAT_PROCS):
    long = long.copy()
    run = np.ones(len(long), bool) if only is None else np.asarray(only, bool)
    idx = np.flatnonzero(run)
    tasks = [(long.bill_id.iat[i], long.section_key.iat[i], [("x", long.focal_name.iat[i], float(long.x_rep.iat[i]))]) for i in idx]
    res = strategy_engine(tasks, procs)
    long["z"] = np.nan
    long["stop"] = ""
    long["rounds"] = np.nan
    for i, r in zip(idx, res):
        long.iat[i, long.columns.get_loc("z")] = r["point"]
        long.iat[i, long.columns.get_loc("stop")] = r["converged"]
        long.iat[i, long.columns.get_loc("rounds")] = r["n_rounds"]
    long["G"] = [strategy_gain(x, z, z0) if r else np.nan for x, z, z0, r in zip(long.x_ref, long.z, long.z0, run)]
    return long


def strategy_pick(train, action_col, gcol, resource_col):
    g = pd.to_numeric(train[gcol], errors="coerce")
    t = train.assign(_net=((g >= STRAT_TAU).astype(float) - (g <= -STRAT_TAU).astype(float)))
    net = t.groupby(action_col)["_net"].mean()
    if len(net) == 0:
        return "do nothing"
    best = net.max()
    cands = net[net >= best - 0.005].index.tolist()
    if resource_col and resource_col in train.columns:
        res = train.groupby(action_col)[resource_col].first().reindex(cands)
        res = pd.to_numeric(res, errors="coerce").fillna(np.inf)
        cands = sorted(cands, key=lambda a: (float(res.get(a, np.inf)), a != "do nothing", a))
    else:
        cands = sorted(cands, key=lambda a: (a != "do nothing", a))
    return cands[0]


def strategy_apply_choice(long, chosen, condcol, resource_col):
    out = []
    for key, ts in long.groupby(STRAT_KEY):
        lv = ts[condcol].iloc[0]
        a = chosen.get(lv, "do nothing")
        row = ts[ts.action == a]
        fell = row.empty
        gval = 0.0 if fell else float(pd.to_numeric(row.G.iloc[0], errors="coerce"))
        if np.isnan(gval):
            gval, fell = 0.0, True
        out.append(dict(zip(STRAT_KEY, key), cond_level=lv, chosen_action=(a if not fell else "do nothing (fallback)"), G=gval, fallback=fell))
    return pd.DataFrame(out)


def position_menu(fam, pairs, condcol):
    A = fam[STRAT_KEY + ["family_id", "G", "resource"]].rename(columns={"family_id": "action"})
    N = fam.drop_duplicates(STRAT_KEY)[STRAT_KEY].assign(action="do nothing", G=0.0, resource=0.0)
    return pd.concat([A, N], ignore_index=True).merge(pairs[STRAT_KEY + [condcol]], on=STRAT_KEY, how="inner")


# USED IN CHAPTER 6 SECTION When Changing an Actor’s Position May Affect the Outcome
# USED IN CHAPTER 9 SECTION Protect a favorable starting position
def position_rule_search(fam_rule_generating, pairs):
    el = pairs[(pairs.role == "rule generating") & pairs.eligible]
    PL = position_menu(fam_rule_generating, el, "tercile")
    chosen = {lv: strategy_pick(tr, "action", "G", "resource") for lv, tr in PL.groupby("tercile")}
    return chosen, pd.DataFrame([dict(level=lv, group=STRAT_GROUP_NAMES.get(lv, lv), chosen_action=a) for lv, a in sorted(chosen.items())])


# USED IN CHAPTER 6 SECTION When Changing an Actor’s Position May Affect the Outcome
def position_rule_pairs(fam_rule_validating, pairs, chosen):
    el = pairs[(pairs.role == "rule validating") & pairs.eligible]
    PL = position_menu(fam_rule_validating, el, "level")
    out = strategy_apply_choice(PL, chosen, "level", "resource")
    out["group"] = out.cond_level.map(STRAT_GROUP_NAMES)
    return out


def recruit_profile(bill, sec, side):
    D = strategy_inputs()
    V = D["V"]
    g = strategy_frame(bill, sec)
    gm = strategy_modeled(g)
    side_mask = gm.x.apply(strategy_side) == side
    names = list(gm.client_name[side_mask])
    sM = np.array([V.loc[(bill, n)].s_M for n in names], float)
    sE = np.array([V.loc[(bill, n)].s_E for n in names], float)
    E = gm.spend[side_mask].to_numpy(float)
    sE_def = sE[np.isfinite(sE)]
    E_r = float(np.median(E))
    sM_r = float(np.nanmedian(sM))
    sE_r = float(np.median(sE_def)) if len(sE_def) else np.nan
    c_r = float(np.log1p(E_r) / D["c_star"])
    sP_r = sM_r * sE_r if np.isfinite(sE_r) else np.nan
    return dict(E_r=E_r, sM_r=sM_r, sE_r=sE_r, c_r=c_r, sP_r=sP_r, defined=bool(np.isfinite(sP_r)), names=names, E=E,
                T=np.array([V.loc[(bill, n)].den_sum for n in names], float), sM=sM, x=gm.x[side_mask].to_numpy(float))


def offset_position(x):
    if x >= 1.0:
        return 0.99
    if x <= 0.0:
        return 0.01
    return round(min(1.0, x + 0.01), 2) if x >= 0.5 else round(max(0.0, x - 0.01), 2)


# USED IN CHAPTER 7 SECTION Recruit an ally when existing support leaves an unfavorable prediction
# USED IN CHAPTER 7 SECTION Favor an issue-focused ally over additional spending
# USED IN CHAPTER 9 SECTION Recruit one closely aligned actor
# USED IN CHAPTER 9 SECTION Favor an issue-focused ally over increasing expenditure
# USED IN CHAPTER 9 SECTION Recruiting an Ally and Maintaining Support
def ally_pairs(pairs, procs=STRAT_PROCS):
    opts = [("G_typical_offset", "offset", None), ("G_typical_same", "same", None)] + [(f"G_salience_{int(round(L * 100)):03d}", "level", L) for L in STRAT_SALIENCE_LEVELS]
    rows, tasks, where = [], [], []
    for p in pairs.itertuples(index=False):
        x_ref = float(p.x)
        prof = recruit_profile(p.bill_id, p.section_key, p.focal_side)
        r = dict(bill_id=p.bill_id, section_key=p.section_key, focal_side=p.focal_side, focal_name=p.focal_name, group=p.group, x=x_ref, z0=float(p.z0),
                 E_r_section=prof["E_r"], c_r=prof["c_r"], sP_r=prof["sP_r"], profile_defined=prof["defined"])
        for col, kind, L in opts:
            r[col] = np.nan
            if kind == "level":
                add = dict(client_name=STRAT_RECRUIT + "1", x=float(x_ref), spend=float(prof["E_r"]), s=float(L), c=float(prof["c_r"]))
            elif not prof["defined"]:
                continue
            else:
                add = dict(client_name=STRAT_RECRUIT + "1", x=float(offset_position(x_ref) if kind == "offset" else x_ref), spend=prof["E_r"], s=prof["sP_r"], c=prof["c_r"])
            tasks.append((p.bill_id, p.section_key, [("add", [add])]))
            where.append((len(rows), col))
        rows.append(r)
    for (i, col), res in zip(where, strategy_engine(tasks, procs)):
        rows[i][col] = strategy_gain(rows[i]["x"], res["point"], rows[i]["z0"])
        rows[i][col.replace("G_", "z_")] = res["point"]
    return pd.DataFrame(rows)


@dataclass
class ActorBill:
    client_name: str
    E: float
    T: float
    s_M: float
    c_star: float
    s_E: float = field(init=False)
    s_P: float = field(init=False)
    c: float = field(init=False)
    w: float = field(init=False)
    s_P_defined: bool = field(init=False)

    def __post_init__(self):
        if self.E < 0 or self.T < 0:
            raise ValueError(f"{self.client_name}: negative amount E={self.E} T={self.T}")
        if self.E == 0.0:
            self.s_E = float("nan")
        else:
            E, T = np.asarray(self.E, dtype=float), np.asarray(self.T, dtype=float)
            with np.errstate(divide="ignore", invalid="ignore"):
                self.s_E = float(np.where(T > 0, E / np.where(T > 0, T, 1.0), np.nan))
        self.s_P = float(np.asarray(self.s_M, dtype=float) * np.asarray(self.s_E, dtype=float)) if (np.isfinite(self.s_E) and np.isfinite(self.s_M)) else float("nan")
        self.s_P_defined = bool(np.isfinite(self.s_P))
        self.c = float(np.log1p(np.asarray(self.E, dtype=float)) / self.c_star)
        self.w = self.c * self.s_P if self.s_P_defined else float("nan")


def actor_bill_info(bill, client):
    D = strategy_inputs()
    v = D["V"].loc[(bill, client)]
    E, T, sM, sP = float(v.num_sum), float(v.den_sum), float(v.s_M), float(v.s_P)
    per = {}
    for s in sorted(D["secs_of"].get((bill, client), set())):
        gm = strategy_modeled(strategy_frame(bill, s))
        con = bool(D["frames"][(bill, s)][1])
        kk = np.flatnonzero(gm.client_name.values == client)
        if len(kk) == 0:
            per[s] = dict(modeled=False, x=np.nan, side="", contested=con)
            continue
        x = float(gm.x[int(kk[0])])
        per[s] = dict(modeled=True, x=x, side=strategy_side(x), contested=con)
    return dict(bill_id=bill, client_name=client, E=E, T=T, s_M=sM, s_P=sP, per_sec=per, eligible=bool(E > 0 and np.isfinite(sP)))


def actor_bill_typical_amount(info):
    vals = [recruit_profile(info["bill_id"], s, ps["side"])["E_r"] for s, ps in info["per_sec"].items() if ps["contested"] and ps["modeled"]]
    return float(np.median(vals)) if vals else np.nan


def spending_levels(info, E_r, c_star):
    E, T, sM, nm = info["E"], info["T"], info["s_M"], info["client_name"]
    out = []
    for m in STRAT_MULTIPLIERS:
        base = ActorBill(nm, float(E), float(T), float(sM), c_star)
        E1 = m * base.E
        T1 = base.T + (m - 1.0) * base.E
        new = ActorBill(nm, E1, T1, base.s_M, c_star)
        feas = bool(E1 <= STRAT_E_MAX and base.E > 0.0)
        out.append(dict(level=f"m{m:g}", E_prime=E1, feasible=feas, reason=("" if feas else f"E' = {E1:,.0f} exceeds the largest observed actor-bill amount {STRAT_E_MAX:,.0f}"),
                        c=new.c, s_P=new.s_P))
    if np.isfinite(E_r):
        E1 = E + E_r
        T1 = T + E_r
        feas = bool(E1 <= STRAT_E_MAX)
        ab = ActorBill(nm, E1, T1, sM, c_star) if feas else None
        out.append(dict(level="plus_E_r", E_prime=E1, feasible=feas, reason=("" if feas else f"E + E_r = {E1:,.0f} exceeds {STRAT_E_MAX:,.0f}"),
                        c=(ab.c if ab else np.nan), s_P=(ab.s_P if ab else np.nan)))
    else:
        out.append(dict(level="plus_E_r", E_prime=np.nan, feasible=False, reason="E_r undefined", c=np.nan, s_P=np.nan))
    return out


def spending_flags(P):
    small = P[["G_m2", "G_typical_bill"]].max(axis=1)
    P = P.copy()
    P["step_small_gives_full_m10_gain"] = (small >= .01) & P["G_m10"].notna() & (small >= P["G_m10"] - .005)
    P["step_small_gain_any"] = small >= .01
    P["threshold_only_m10_helps"] = (P["G_m10"] >= .01) & (P["G_m2"].fillna(0) < .01) & (P["G_m5"].fillna(0) < .01) & (P["G_typical_bill"].fillna(0) < .01) & (P["G_m0.5"].fillna(0) < .01)
    P["any_added_gain"] = P[["G_m2", "G_m5", "G_m10", "G_typical_bill"]].max(axis=1) >= .01
    return P


# USED IN CHAPTER 7 SECTION Favor an issue-focused ally over additional spending
# USED IN CHAPTER 7 SECTION Use a targeted increase rather than a blanket spending escalation
# USED IN CHAPTER 9 SECTION Lobbying expenditure has decreasing marginal returns in our logarithmic capability measure
def spending_pairs(pairs, procs=STRAT_PROCS):
    D = strategy_inputs()
    rows, tasks, where = [], [], []
    for p in pairs.itertuples(index=False):
        info = actor_bill_info(p.bill_id, p.focal_name)
        ps = info["per_sec"][p.section_key]
        E_r_bill = actor_bill_typical_amount(info)
        E_r_sec = recruit_profile(p.bill_id, p.section_key, p.focal_side)["E_r"]
        r = dict(bill_id=p.bill_id, section_key=p.section_key, focal_side=p.focal_side, focal_name=p.focal_name, group=p.group, spend_group=p.spend_group,
                 x=ps["x"], z0=float(p.z0), E=info["E"], T=info["T"], E_r_bill=E_r_bill, E_r_section=E_r_sec)
        levels = [(f"G_{lv['level']}", lv) for lv in spending_levels(info, E_r_bill, D["c_star"])]
        levels = [(("G_typical_bill" if c == "G_plus_E_r" else c), lv) for c, lv in levels]
        levels += [("G_matched", [lv for lv in spending_levels(info, E_r_sec, D["c_star"]) if lv["level"] == "plus_E_r"][0])]
        for col, lv in levels:
            r[col] = np.nan
            r[col.replace("G_", "E_prime_")] = lv["E_prime"] if lv["feasible"] else np.nan
            r[col.replace("G_", "reason_")] = ("" if info["eligible"] else "pair not eligible") if lv["feasible"] else lv["reason"]
            if not (info["eligible"] and lv["feasible"] and ps["modeled"]):
                continue
            tasks.append((p.bill_id, p.section_key, [("cs", p.focal_name, lv["c"], lv["s_P"])]))
            where.append((len(rows), col))
        rows.append(r)
    for (i, col), res in zip(where, strategy_engine(tasks, procs)):
        rows[i][col] = strategy_gain(rows[i]["x"], res["point"], rows[i]["z0"])
        rows[i][col.replace("G_", "z_")] = res["point"]
    return spending_flags(pd.DataFrame(rows))


def coalition_members(prof):
    return pd.DataFrame(dict(client_name=list(prof["names"]), E=np.asarray(prof["E"], float), T=np.asarray(prof["T"], float),
                             s_M=np.asarray(prof["sM"], float), x=np.asarray(prof["x"], float)))


def coalition_allocation(M, allocation, focal, c_star):
    M = M.reset_index(drop=True)
    n = len(M)
    B = float(M.E.sum())
    if allocation == "concentrated":
        E1 = np.where(M.client_name.to_numpy() == focal, B, 0.0)
    elif allocation == "spread":
        E1 = np.full(n, B / n)
    else:
        raise ValueError(allocation)
    base = [ActorBill(r.client_name, float(r.E), float(r.T), float(r.s_M), c_star) for r in M.itertuples()]
    new = [ActorBill(b.client_name, float(e1), b.T + (float(e1) - b.E), b.s_M, c_star) for b, e1 in zip(base, E1)]
    return pd.DataFrame([dict(client_name=a.client_name, E_new=a.E, c_new=a.c, s_P_new=a.s_P, s_P_defined_new=a.s_P_defined, w_new=a.w) for a in new])


def coalition_distinct(M, alloc, focal):
    E = M.E.to_numpy(float)
    n = len(M)
    if alloc == "concentrated":
        return bool(n >= 2 and focal in set(M.client_name) and not np.all(E[M.client_name.to_numpy() != focal] == 0))
    if alloc == "spread":
        return bool(n >= 2 and not np.allclose(E, E.mean()))
    return False


# USED IN CHAPTER 8 SECTION Spreading One Side’s Expenditure
# USED IN CHAPTER 9 SECTION Equalize existing expenditure across coordinated allies
def spread_pairs(pairs, procs=STRAT_PROCS):
    D = strategy_inputs()
    rows, tasks, where = [], [], []
    for p in pairs.itertuples(index=False):
        prof = recruit_profile(p.bill_id, p.section_key, p.focal_side)
        M = coalition_members(prof)
        present = set(strategy_frame(p.bill_id, p.section_key).client_name)
        r = dict(bill_id=p.bill_id, section_key=p.section_key, focal_side=p.focal_side, focal_name=p.focal_name, group=p.group, x=float(p.x), z0=float(p.z0),
                 n_members=len(M), B=float(M.E.sum()))
        for alloc, nm in (("spread", "spread"), ("concentrated", "conc")):
            r[f"G_{nm}"] = np.nan
            distinct = coalition_distinct(M, alloc, p.focal_name)
            r[f"identical_{nm}"] = not distinct
            r[f"reason_{nm}"] = "" if distinct else ("the side has one modeled member: concentrating or spreading changes nothing" if len(M) < 2 else
                                                     ("the other members already hold zero" if alloc == "concentrated" else "the members' amounts are already equal"))
            if not distinct:
                r[f"G_{nm}"] = strategy_gain(r["x"], r["z0"], r["z0"])
                continue
            tb = coalition_allocation(M, alloc, p.focal_name, D["c_star"]).set_index("client_name")
            mods = [("cs", name, float(tb.loc[name, "c_new"]), (float(tb.loc[name, "s_P_new"]) if bool(tb.loc[name, "s_P_defined_new"]) else np.nan))
                    for name in tb.index if name in present]
            tasks.append((p.bill_id, p.section_key, mods))
            where.append((len(rows), f"G_{nm}"))
        rows.append(r)
    for (i, col), res in zip(where, strategy_engine(tasks, procs)):
        rows[i][col] = strategy_gain(rows[i]["x"], res["point"], rows[i]["z0"])
        rows[i][col.replace("G_", "z_")] = res["point"]
    return pd.DataFrame(rows)


# USED IN CHAPTER 6 SECTION When Changing an Actor’s Position May Affect the Outcome
def position_example(long_validating):
    b, s, side = STRAT_EXAMPLE
    return long_validating[(long_validating.bill_id == b) & (long_validating.section_key == s) & (long_validating.focal_side == side)].copy()


def strategy_main(procs=STRAT_PROCS, out=None, log=print, pairs=None):
    t0 = time.time()
    out = Path(out) if out else STRAT_OUT
    out.mkdir(parents=True, exist_ok=True)
    strategy_split().to_csv(out / "strategy_split.csv", index=False)
    F, cut = strategy_pairs()
    F.to_csv(out / "strategy_pairs.csv", index=False)
    cut.to_csv(out / "strategy_cutoffs.csv", index=False)
    rg = F[(F.role == "rule generating") & F.eligible].reset_index(drop=True)
    va = F[(F.role == "rule validating") & F.eligible].reset_index(drop=True)
    if pairs is not None:
        va = va[va.set_index(STRAT_KEY).index.isin(pairs)].reset_index(drop=True)
        if va.empty:
            sys.exit("--pairs: none of the listed pairs is an eligible rule validating pair; the limit applies to rule validating pairs only, and the rule search always uses every rule generating pair")
    log(f"strategy pairs: rule generating {len(rg):,}, rule validating {len(va):,}; {time.time() - t0:.0f}s")
    long_rg = position_run(position_long(rg), procs=procs)
    long_va = position_run(position_long(va), procs=procs)
    long_rg.assign(role="rule generating").to_csv(out / "position_moves_rule_generating.csv", index=False)
    long_va.assign(role="rule validating").to_csv(out / "position_moves_rule_validating.csv", index=False)
    fam_rg, fam_va = position_families(long_rg), position_families(long_va)
    fam_va = fam_va.merge(va[STRAT_KEY + ["group"]], on=STRAT_KEY, how="left")
    fam_va.to_csv(out / "position_families_rule_validating.csv", index=False)
    chosen, rule = position_rule_search(fam_rg, F)
    rule.to_csv(out / "position_rule.csv", index=False)
    position_rule_pairs(fam_va, F, chosen).to_csv(out / "position_rule_pairs.csv", index=False)
    position_example(long_va).to_csv(out / "position_example.csv", index=False)
    log(f"position changes done; {time.time() - t0:.0f}s")
    ally_pairs(va, procs).to_csv(out / "ally_pairs.csv", index=False)
    log(f"allies done; {time.time() - t0:.0f}s")
    spending_pairs(va, procs).to_csv(out / "spending_pairs.csv", index=False)
    log(f"own expenditure done; {time.time() - t0:.0f}s")
    spread_pairs(va, procs).to_csv(out / "spread_pairs.csv", index=False)
    log(f"spread and concentrate done; {time.time() - t0:.0f}s")


CH6_YEA, CH6_NAY = {1, 2, 3}, {4, 5, 6}
CH6_CONGRESSES = list(range(104, 119))
CH6_RW_ALPHA = 0.05
CH6_RW_DRIFT_MIN_CONGRESSES = 2
CH6_PASSAGE = ["on passage", "passage of the bill", "on the joint resolution", "joint resolution defeated",
               "conference report", "overriding the veto", "over the veto", "suspend the rules and pass",
               "concur in senate amendment", "concur in the senate amendment", "concurring in the senate"]
CH6_CLOTURE = ["cloture", "motion to proceed"]
CH6_NAMED = ["house_passage", "senate_passage", "senate_cloture", "house_concur_senate_amdt", "senate_concur", "conference"]
CH6_BILL_TITLE_PREFIXES = ("a bill", "an act", "a joint resolution", "an original bill")
CH6_AMENDMENT_DESC_PREFIXES = ("in the nature of a substitute", "to provide a substitute", "to provide a complete substitute",
                               "to improve the bill", "to ", "no statement of purpose")
CH6_COMPANION = {"s1-108": [("House", 667), ("Senate", 459)]}
CH6_CLUSTER = {"hr1-108": "hr1-108+s1-108", "s1-108": "hr1-108+s1-108"}


def ch6_sample_bills():
    return sorted(pd.read_csv(WORK / "link_rules.csv").bill_id)


def ch6_categories():
    return pd.read_csv(WORK / "bill_list.csv").drop_duplicates("bill_id").set_index("bill_id").category


def ch6_frozen_beta():
    v = pd.read_csv(WORK / "vote_model_comparison.csv").set_index("variant").loc["V2_nominate_party"]
    return np.array([float(v.coef_x1_nominate), float(v.coef_x2_party)])


def ch6_normbill(s):
    return re.sub(r"[^A-Z0-9]", "", str(s).upper())


def ch6_vote_type(q):
    ql = str(q).lower()
    if any(p in ql for p in CH6_PASSAGE):
        return "passage"
    if any(p in ql for p in CH6_CLOTURE):
        return "cloture"
    if "amendment" in ql:
        return "amendment"
    return "procedural"


def ch6_oc_cut(x, y):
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


def ch6_member_tables():
    if "ch6_T" in _CACHE:
        return _CACHE["ch6_T"]
    hs = pd.read_csv(DATA / "voteview/HSall_members.csv", low_memory=False)
    hs1 = hs[hs.congress.isin(CH6_CONGRESSES) & hs.chamber.isin(["House", "Senate"])].copy()
    dim1 = {c: dict(zip(g.icpsr, g.nominate_dim1)) for c, g in hs1.groupby("congress")}
    party = {c: dict(zip(g.icpsr, g.party_code)) for c, g in hs1.groupby("congress")}
    state = {c: dict(zip(g.icpsr, g.state_abbrev)) for c, g in hs1.groupby("congress")}
    pmed = hs1.groupby(["congress", "chamber", "party_code"]).nominate_dim1.median().to_dict()
    house = hs1[(hs1.chamber == "House") & (hs1.state_abbrev != "USA")]
    homog = {}
    for (c, st), g in house.groupby(["congress", "state_abbrev"]):
        homog[(c, st)] = float(g.party_code.value_counts().max() / len(g))
    homog_fb = {c: float(np.median([v for (cc, _), v in homog.items() if cc == c])) for c in CH6_CONGRESSES}
    g = hs.groupby("icpsr")["nokken_poole_dim1"]
    dsd, dn = g.std(), g.count()
    drift = {i: float(s) for i, s, n in zip(dsd.index, dsd, dn) if n >= CH6_RW_DRIFT_MIN_CONGRESSES and pd.notna(s) and s > 0}
    ch_med = {}
    for ch in ["House", "Senate"]:
        ids = set(hs1[hs1.chamber == ch].icpsr)
        ch_med[ch] = float(np.median([drift[i] for i in ids if i in drift]))
    _CACHE["ch6_T"] = {"dim1": dim1, "party": party, "state": state, "pmed": pmed, "homog": homog, "homog_fb": homog_fb, "drift": drift, "ch_med": ch_med}
    return _CACHE["ch6_T"]


def ch6_vote_loader():
    cache = {}

    def vg(cong, ch, rn):
        key = (cong, ch)
        if key not in cache:
            code = "H" if ch == "House" else "S"
            try:
                v = pd.read_csv(DATA / f"voteview/{code}{cong}_votes.csv", low_memory=False, usecols=["rollnumber", "icpsr", "cast_code"])
                cache[key] = {r: g for r, g in v.groupby("rollnumber")}
            except Exception:
                cache[key] = {}
        return cache[key].get(rn)

    return vg


def ch6_score_rollcall(g, cong, chamber, T):
    from scipy.stats import norm
    d1m, ptm, stm = T["dim1"].get(cong, {}), T["party"].get(cong, {}), T["state"].get(cong, {})
    icpsr = g.icpsr.to_numpy()
    y = g.cast_code.map(lambda c: 1 if c in CH6_YEA else (0 if c in CH6_NAY else np.nan)).to_numpy()
    d1 = np.array([d1m.get(i, np.nan) for i in icpsr])
    keep = ~(np.isnan(y) | np.isnan(d1))
    icpsr, y, d1 = icpsr[keep], y[keep].astype(int), d1[keep]
    n = len(y)
    if n == 0 or y.sum() == 0 or y.sum() == n:
        return None
    best, _, cut, pol = ch6_oc_cut(d1, y)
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
    return {"n": n, "icpsr": icpsr.astype(int), "d1": d1, "party": np.array([ptm.get(i, np.nan) for i in icpsr]), "y": y,
            "X": np.column_stack([x1, x2, x3]), "rw": p_actual < CH6_RW_ALPHA, "oc_correct": int(best), "cut": cut, "pol": pol}


def ch6_predict(X, beta):
    eta = np.clip(np.asarray(X, float) @ beta, -30, 30)
    return 1.0 / (1.0 + np.exp(-eta))


def ch6_decisive_rollcall(b):
    prefix = "".join(c for c in b.split("-")[0] if not c.isdigit())
    num = "".join(c for c in b.split("-")[0] if c.isdigit())
    congress = int(b.split("-")[-1])
    rc = _rollcalls()
    cand = rc[(rc.congress == congress) & (rc.bn == (prefix + num).upper())]
    g = cand[cand.vt == "passage"]
    basis = "passage"
    if not len(g):
        g, basis = cand[cand.vt == "cloture"], "cloture"
    if not len(g):
        return None, None
    return g.sort_values("dt").iloc[-1], basis


# USED IN CHAPTER 5 SECTION Actors Linked to Legislators
# USED IN APPENDIX E SECTION Actor-Legislator Connections
def ch6_vote_price(out=WORK):
    import statsmodels.api as sm
    mem = _members()
    rows = []
    for b in ch6_sample_bills():
        congress = int(b.split("-")[-1])
        dec, basis = ch6_decisive_rollcall(b)
        if dec is None:
            continue
        code = "H" if dec.chamber == "House" else "S"
        v = pd.read_csv(DATA / f"voteview/{code}{congress}_votes.csv", low_memory=False, usecols=["rollnumber", "icpsr", "cast_code"])
        v0 = v[v.rollnumber == dec.rollnumber].copy()
        v0["yea"] = np.where(v0.cast_code.isin(CH6_YEA), 1.0, np.where(v0.cast_code.isin(CH6_NAY), 0.0, np.nan))
        v0 = v0.dropna(subset=["yea"])
        mc = mem[(mem.congress == congress)][["icpsr", "bioname", "party_code", "chamber", "nominate_dim1"]].dropna(subset=["nominate_dim1"])
        mc = mc[mc.chamber == dec.chamber]
        pm = mc.groupby("party_code").nominate_dim1.median().rename("party_median").reset_index()
        mc = mc.merge(pm, on="party_code")
        d = v0.merge(mc, on="icpsr", how="inner")
        if len(d) < 50 or d.yea.nunique() < 2:
            continue
        X = sm.add_constant(d[["nominate_dim1", "party_median"]])
        try:
            fit = sm.Logit(d.yea, X).fit(disp=0, maxiter=200)
            d["p_hat"] = fit.predict(X).clip(0.001, 0.999)
        except Exception:
            d["p_hat"] = d.yea.mean()
        d["bind"] = (d.p_hat - 0.5).abs()
        d["wrong"] = ((d.p_hat >= 0.5) != (d.yea == 1.0)).astype(int)
        d["bill_id"] = b
        d["basis"] = basis
        d["vote_date"] = str(dec.date)
        d["chamber_"] = dec.chamber
        rows.append(d[["bill_id", "icpsr", "bioname", "yea", "p_hat", "bind", "wrong", "basis", "vote_date", "chamber_"]])
    pd.concat(rows, ignore_index=True).to_csv(out / "ch6_vote_price_schedule.csv", index=False)


def ch6_classify(chamber, q, desc, result, vt):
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
            elif dl.startswith(CH6_AMENDMENT_DESC_PREFIXES) and not dl.startswith(CH6_BILL_TITLE_PREFIXES):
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
    if chamber == "Senate" and q == "On the Motion" and result == "Motion Agreed to" and dl.startswith(CH6_BILL_TITLE_PREFIXES):
        return "senate_motion_candidate", "other", "senate_motion_bill_title_agreed_possible_concurrence", None
    return None, None, None, None


def ch6_logloss(y, p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(-np.mean(np.where(y == 1, np.log(p), np.log(1 - p))))


# USED IN CHAPTER 5 SECTION Departures from Expected Votes
# USED IN APPENDIX E SECTION Chamber Support
def ch6_rollcalls(out=WORK):
    beta = ch6_frozen_beta()
    bills = ch6_sample_bills()
    cat = ch6_categories()
    ex = pd.DataFrame({"bill_id": bills, "congress": [int(b.split("-")[-1]) for b in bills]})
    ex["category"] = ex.bill_id.map(cat)
    ex["bn"] = ex.bill_id.str.split("-").str[0].map(ch6_normbill)
    rcall = pd.read_csv(DATA / "voteview/HSall_rollcalls.csv", low_memory=False)
    rc = rcall[rcall.congress.between(104, 118) & rcall.bill_number.notna()].copy()
    rc["bn"] = rc.bill_number.map(ch6_normbill)
    m = ex.merge(rc, on=["congress", "bn"], how="left")
    m["rollnumber"] = m.rollnumber.astype(int)
    m["repo_vote_type"] = m.vote_question.map(ch6_vote_type)
    m["matched_by"] = "bill_number"
    extra = pd.DataFrame([{"bill_id": b, "chamber": ch, "rollnumber": rn} for b, rr in CH6_COMPANION.items() for ch, rn in rr])
    e = extra.merge(ex, on="bill_id").merge(rcall, on=["congress", "chamber", "rollnumber"], how="left")
    e["bn"] = e.bill_id.str.split("-").str[0].map(ch6_normbill)
    e["repo_vote_type"] = e.vote_question.map(ch6_vote_type)
    e["matched_by"] = "companion_vehicle"
    m = pd.concat([m, e[m.columns]], ignore_index=True)
    cl = [ch6_classify(c, q, d, r, vt) for c, q, d, r, vt in zip(m.chamber, m.vote_question, m.vote_desc.fillna(""), m.vote_result.fillna(""), m.repo_vote_type)]
    m["included_by"] = [c[0] for c in cl]
    m["stage_label"] = [c[1] for c in cl]
    m["stage_detail"] = [c[2] for c in cl]
    m["yea_is_pro_bill"] = [c[3] for c in cl]
    inc = m[m.included_by.notna()].copy()
    inc["is_named_stage"] = inc.stage_label.isin(CH6_NAMED)
    inc = inc.sort_values(["bill_id", "date", "chamber", "rollnumber"]).reset_index(drop=True)
    inc["stage_seq_in_bill"] = inc.groupby("bill_id").cumcount() + 1
    inc["seq_within_bill_stage"] = inc.groupby(["bill_id", "chamber", "stage_label"]).cumcount() + 1
    inc["n_rollcalls_in_bill_stage"] = inc.groupby(["bill_id", "chamber", "stage_label"]).rollnumber.transform("size")
    inc["is_last_in_bill_chamber_stage"] = inc.seq_within_bill_stage == inc.n_rollcalls_in_bill_stage
    T = ch6_member_tables()
    vg = ch6_vote_loader()
    rows, rc_rows = [], []
    for r in inc.itertuples():
        g = vg(int(r.congress), r.chamber, int(r.rollnumber))
        base = {"bill_id": r.bill_id, "congress": int(r.congress), "category": r.category, "chamber": r.chamber,
                "rollnumber": int(r.rollnumber), "vote_date": r.date, "stage_label": r.stage_label, "stage_detail": r.stage_detail,
                "is_named_stage": bool(r.is_named_stage), "included_by": r.included_by, "matched_by": r.matched_by, "repo_vote_type": r.repo_vote_type,
                "vote_question": r.vote_question, "vote_result": r.vote_result, "yea_is_pro_bill": r.yea_is_pro_bill,
                "stage_seq_in_bill": int(r.stage_seq_in_bill), "seq_within_bill_stage": int(r.seq_within_bill_stage),
                "n_rollcalls_in_bill_stage": int(r.n_rollcalls_in_bill_stage),
                "is_last_in_bill_chamber_stage": bool(r.is_last_in_bill_chamber_stage)}
        rc_extra = {"yea_count_voteview": int(r.yea_count), "nay_count_voteview": int(r.nay_count),
                    "yea_share_voteview": float(r.yea_count / (r.yea_count + r.nay_count)) if (r.yea_count + r.nay_count) else np.nan}
        sc = ch6_score_rollcall(g, int(r.congress), r.chamber, T) if g is not None else None
        if sc is None:
            rc_rows.append({**base, **rc_extra, "scored": False, "n_scored": 0})
            continue
        y = sc["y"]
        p = ch6_predict(sc["X"][:, [0, 1]], beta)
        rows.append(pd.DataFrame({**base, "icpsr": sc["icpsr"], "party_code": sc["party"], "nominate_dim1": sc["d1"], "yea": y.astype(int),
                                  "p_hat": p, "x1_signed_distance": sc["X"][:, 0], "x2_party_signed_distance": sc["X"][:, 1],
                                  "rw_beyond_drift": sc["rw"].astype(bool), "cutpoint": sc["cut"], "polarity": sc["pol"]}))
        pred = (p >= 0.5).astype(int)
        rc_rows.append({**base, **rc_extra, "scored": True, "n_scored": int(sc["n"]), "n_yea_scored": int(y.sum()),
                        "yea_share_scored": float(y.mean()), "mean_p_hat": float(p.mean()), "baseline_residual": float(y.mean() - p.mean()),
                        "accuracy": float((pred == y).mean()), "log_loss": ch6_logloss(y, p), "brier": float(np.mean((p - y) ** 2)),
                        "oc_correct_share": float(sc["oc_correct"] / sc["n"]), "cutpoint": sc["cut"], "polarity": sc["pol"],
                        "share_rw_beyond_drift": float(sc["rw"].mean()), "n_misclassified": int((pred != y).sum()),
                        "n_misclassified_beyond_drift": int(((pred != y) & sc["rw"]).sum())})
    mv = pd.concat(rows, ignore_index=True).sort_values(["bill_id", "vote_date", "chamber", "rollnumber", "icpsr"]).reset_index(drop=True)
    mv.to_parquet(out / "ch6_member_vote_probabilities.parquet", index=False)
    pd.DataFrame(rc_rows).sort_values(["bill_id", "vote_date", "chamber", "rollnumber"]).reset_index(drop=True).to_csv(out / "ch6_stage_rollcalls.csv", index=False)

CH6_LINK_FOR_TYPES = ["24K", "24E"]
CH6_LINK_FAMILY = "name_variant_same_org"
CH6_LINK_TRUE = {"true", "1", "t", "yes", "y"}
CH6_LINK_CHAIN_COLS = ["cycle_file", "SUB_ID", "CMTE_ID", "CAND_ID", "TRANSACTION_TP", "TRANSACTION_DT", "amt"]


def ch6_truthy(s):
    return s.astype(str).str.strip().str.lower().isin(CH6_LINK_TRUE)


def ch6_norm_cycle(x):
    s = str(x).strip()
    m = re.search(r"(?:pas2|cm|weball)(\d{2})(?:\.zip)?$", s)
    if m:
        return m.group(1)
    m = re.fullmatch(r"(?:cycle_?)?(\d{4})(?:\.0)?", s)
    if m:
        return m.group(1)[-2:]
    m = re.fullmatch(r"(\d{1,2})(?:\.0)?", s)
    if m:
        return f"{int(m.group(1)):02d}"
    raise ValueError(f"unrecognised cycle_file label {x!r}")


def ch6_cycle_year(s):
    return 2000 + int(s) if int(s) < 50 else 1900 + int(s)


def ch6_year_of(v):
    v = str(v).strip()
    if v == "" or v.lower() in ("nan", "none", "open"):
        return None
    m = re.fullmatch(r"(\d{4})(?:[-/]\d{1,2}[-/]\d{1,2}|\d{4})?(?:\.0)?", v)
    if m:
        return int(m.group(1))
    try:
        return ch6_cycle_year(ch6_norm_cycle(v))
    except ValueError:
        return "UNPARSED"


def ch6_raw_cycle(s):
    key = ("ch6_raw", s)
    if key not in _CACHE:
        parts = []
        for ch in pd.read_csv(DATA / f"fec/pas2{s}.zip", sep="|", header=None, names=PAS2_COLS, compression="zip", dtype=str,
                              keep_default_na=False, chunksize=250_000, usecols=["CMTE_ID", "TRANSACTION_TP", "TRANSACTION_DT", "TRANSACTION_AMT", "CAND_ID", "SUB_ID"]):
            ch = ch[ch.TRANSACTION_TP.isin(CH6_LINK_FOR_TYPES)]
            ch = ch.assign(amt=pd.to_numeric(ch.TRANSACTION_AMT, errors="coerce").astype(float))
            ch = ch[ch.amt > 0]
            ch.insert(0, "cycle_file", s)
            parts.append(ch[CH6_LINK_CHAIN_COLS])
        _CACHE[key] = pd.concat(parts, ignore_index=True)
    return _CACHE[key]


def ch6_link_inputs():
    X = pd.read_csv(DATA / "ch6_identity/actor_crosswalk.csv", dtype=str, keep_default_na=False,
                    usecols=["CMTE_ID", "cycle_file", "valid_from", "valid_to", "actor_name", "identity_class", "review_status", "adjudication_method", "unresolved_family"])
    X["bill_id"] = ""
    X["cyc"] = X.cycle_file.map(ch6_norm_cycle)
    X["identity_class"] = X.identity_class.str.strip().str.lower()
    X["review_status"] = X.review_status.str.strip()
    X["unresolved_family"] = X.unresolved_family.str.strip()
    yf, yt = X.valid_from.map(ch6_year_of), X.valid_to.map(ch6_year_of)
    unp = (yf == "UNPARSED") | (yt == "UNPARSED")
    cy = X.cyc.map(ch6_cycle_year)
    lo = yf.where(~unp & yf.notna(), -10**9).astype(float)
    hi = yt.where(~unp & yt.notna(), 10**9).astype(float)
    X["valid_own_cycle"] = unp | ((cy >= lo) & (cy - 1 <= hi))
    R = pd.read_csv(DATA / "ch6_identity/bill_rosters.csv", dtype=str, keep_default_na=False)
    ros = {b: set(g.actor_name) for b, g in R.groupby("bill_id")}
    pos = {b: set(g.loc[g.has_positions == "True", "actor_name"]) for b, g in R.groupby("bill_id")}
    pos_roster = {b: set(v) for b, v in pos.items()}
    d = pickle.load(open(WORK / "frames_actor_C2_final.pkl", "rb"))
    for (b, _s), (f, _c) in d["frames"].items():
        pos.setdefault(b, set()).update(f.client_name)
    for p in ("pairs_READ_resplit.csv", "pairs_READ_b1b8.csv"):
        q = pd.read_csv(WORK / p, usecols=["bill", "client_name"], dtype=str, keep_default_na=False)
        for b, a in zip(q.bill, q.client_name):
            pos.setdefault(b, set()).add(a)
    RX = pd.read_csv(DATA / "ch6_recipient/recipient_crosswalk.csv", dtype=str, keep_default_na=False,
                     usecols=["CAND_ID", "cycle_file", "icpsr_verified", "bioname", "correction_type"])
    RX["bill_id"] = ""
    RX["cyc"] = RX.cycle_file.map(ch6_norm_cycle)
    RX["icpsr_v"] = pd.to_numeric(RX.icpsr_verified, errors="coerce")
    blank = RX.icpsr_v.isna()
    RX["rstatus"] = np.where(~blank, "VERIFIED", np.where(RX.correction_type.str.strip().isin(["", "none"]), "UNRESOLVED", "VERIFIED_NONMEMBER"))
    Tf = pd.read_csv(DATA / "ch6_recipient/transaction_flags.csv.gz", dtype=str, keep_default_na=False,
                     usecols=["cycle_file", "SUB_ID", "flag_T1_repeat_itemization", "keep_in_group", "flag_memo_duplicate_of_counted"])
    Tf["cyc"] = Tf.cycle_file.map(ch6_norm_cycle)
    t1 = ch6_truthy(Tf.flag_T1_repeat_itemization)
    kig = Tf.keep_in_group.astype(str).str.strip()
    if kig.str.lower().isin(CH6_LINK_TRUE | {"false", "0", "f", "no", "n", ""}).all():
        kept = ch6_truthy(kig)
    else:
        kept = (kig == Tf.SUB_ID.astype(str).str.strip()) | (kig == "")
    drop = (t1 & ~kept) | ch6_truthy(Tf.flag_memo_duplicate_of_counted)
    txd = pd.MultiIndex.from_arrays([Tf.loc[drop, "cyc"], Tf.loc[drop, "SUB_ID"]])
    D = pd.read_csv(DATA / "ch6_recipient/transaction_flags_bill_dependent.csv", dtype=str, keep_default_na=False)
    D["cyc"] = D.cycle_file.map(ch6_norm_cycle)
    memo = ch6_truthy(D.flag_memo_duplicate_of_counted)
    t1b = ch6_truthy(D.flag_T1_repeat_itemization)
    if "keep_in_group" in D:
        t1b = t1b & (D.keep_in_group.astype(str).str.strip() != D.SUB_ID.astype(str).str.strip()) & (D.keep_in_group.astype(str).str.strip() != "")
    dd = D[memo | t1b]
    txd_bill = {b: pd.MultiIndex.from_arrays([g.cyc, g.SUB_ID]) for b, g in dd.groupby("bill_id")}
    vdate = pd.read_csv(WORK / "ch6_vote_price_schedule.csv").groupby("bill_id").vote_date.first()
    return {"XW": X, "ROS": ros, "POS": pos, "POS_ROSTER": pos_roster, "RX": RX, "TXD": txd, "TXD_BILL": txd_bill, "V": vdate}


def ch6_attribute(keys, X, roster_actors, bill_id, count_families=()):
    k = keys[["CMTE_ID", "cycle_file"]].drop_duplicates().rename(columns={"cycle_file": "cyc"})
    Xk = X[X.valid_own_cycle].merge(k, on=["CMTE_ID", "cyc"], how="inner")
    Xk = Xk[(Xk.bill_id == "") | (Xk.bill_id == bill_id)]
    Xk = Xk.assign(on_roster=Xk.actor_name.isin(roster_actors))
    cf = set(count_families)
    sup = Xk[Xk.on_roster & (Xk.identity_class == "supported")]
    unr = Xk[Xk.on_roster & (Xk.identity_class == "unresolved") & Xk.unresolved_family.isin(cf)]
    ns = sup.groupby(["CMTE_ID", "cyc"]).size().rename("n_supported_on_roster")
    nu = unr.groupby(["CMTE_ID", "cyc"]).size().rename("n_unresolved_counted_on_roster")
    out = k.set_index(["CMTE_ID", "cyc"]).join([ns, nu]).reset_index()
    for c in ("n_supported_on_roster", "n_unresolved_counted_on_roster"):
        out[c] = out[c].fillna(0).astype(int)
    s1 = sup.drop_duplicates(["CMTE_ID", "cyc"], keep=False)[["CMTE_ID", "cyc", "actor_name"]]
    u1 = unr.drop_duplicates(["CMTE_ID", "cyc"], keep=False)[["CMTE_ID", "cyc", "actor_name"]]
    out = out.merge(s1, on=["CMTE_ID", "cyc"], how="left")
    out = out.merge(u1.rename(columns={"actor_name": "actor_name_u"}), on=["CMTE_ID", "cyc"], how="left")
    use_u = (out.n_supported_on_roster == 0) & (out.n_unresolved_counted_on_roster == 1)
    out["actor_name"] = np.where(use_u, out.actor_name_u, out.actor_name)
    credited = (out.n_supported_on_roster == 1) | use_u
    out["actor"] = np.where(credited, out.actor_name, None)
    return out.rename(columns={"cyc": "cycle_file"})[["CMTE_ID", "cycle_file", "actor"]]


def ch6_rmap_corrected(b, sfx, office, roster_icpsr, roster_bioname, cands, RX, rm_def):
    rx = RX[RX.cyc.isin(sfx) & ((RX.bill_id == "") | (RX.bill_id == b))].copy()
    rx["office_ok"] = rx.CAND_ID.str[:1] == (office or "?")
    rx["on_roster"] = rx.icpsr_v.isin(roster_icpsr)
    unres = set(zip(rx.loc[rx.rstatus == "UNRESOLVED", "CAND_ID"], rx.loc[rx.rstatus == "UNRESOLVED", "cyc"]))
    rx = rx[~pd.Series(list(zip(rx.CAND_ID, rx.cyc)), index=rx.index).isin(unres)] if unres else rx
    prod = set(cands.CAND_ID) if len(cands) else set()
    is_corr = ~rx.correction_type.str.strip().isin(["", "none"])
    add_ok = rx.CAND_ID.isin(prod) | is_corr
    use = rx[(rx.rstatus == "VERIFIED") & rx.office_ok & rx.on_roster & add_ok].copy()
    use["icpsr"] = use.icpsr_v.astype(int)
    use["bioname_eff"] = np.where(use.bioname.str.strip() != "", use.bioname, use.icpsr.map(roster_bioname))
    m = (use.groupby(["CAND_ID", "cyc", "icpsr", "bioname_eff"], sort=False).size().rename("mult").reset_index()
         .rename(columns={"cyc": "cycle_file", "bioname_eff": "bioname"}))
    covered = set(zip(rx.CAND_ID, rx.cyc))
    fb = rm_def[[(c, s) not in covered for c, s in zip(rm_def.CAND_ID, rm_def.cycle_file)]]
    out = pd.concat([m, fb], ignore_index=True)
    out["icpsr"] = out.icpsr.astype(int)
    return out


def ch6_bill_chain(b, inp, pos):
    congress = int(b.rsplit("-", 1)[1])
    sfx = cycle_suffixes(congress)
    roster = decisive_roster(b)
    wb = _load_fec("weball", sfx)
    cands = match_roster_to_fec(roster, wb) if len(roster) else pd.DataFrame(columns=["icpsr", "bioname", "CAND_ID"])
    if len(cands):
        cands = cands.assign(icpsr=cands.icpsr.astype(int))
    if not len(cands) and not len(roster):
        return None
    office = roster.office.iloc[0] if len(roster) else None
    ros = roster.assign(icpsr=roster.icpsr.astype(int)) if len(roster) else roster
    roster_icpsr = set(ros.icpsr) if len(ros) else set()
    roster_bioname = ros.drop_duplicates("icpsr").set_index("icpsr").bioname.to_dict() if len(ros) else {}
    if len(cands):
        mm = cands.groupby(["CAND_ID", "icpsr", "bioname"], sort=False).size().rename("mult").reset_index()
        rm_def = pd.concat([mm.assign(cycle_file=s) for s in sfx], ignore_index=True)
    else:
        rm_def = pd.DataFrame(columns=["CAND_ID", "cycle_file", "icpsr", "bioname", "mult"])
    rm_cor = ch6_rmap_corrected(b, sfx, office, roster_icpsr, roster_bioname, cands, inp["RX"], rm_def)
    cid = set(cands.CAND_ID) | set(rm_cor.CAND_ID)
    parts = [ch6_raw_cycle(s) for s in sfx]
    parts = [r[r.CAND_ID.isin(cid)] for r in parts]
    ch = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=CH6_LINK_CHAIN_COLS)
    ch["dt"] = pd.to_datetime(ch.TRANSACTION_DT, format="%m%d%Y", errors="coerce")
    X = inp["XW"]
    nv_drop = ((X.identity_class == "unresolved") & (X.unresolved_family == CH6_LINK_FAMILY) & ~X.actor_name.isin(pos.get(b, set())))
    att = ch6_attribute(ch, X[~nv_drop], inp["ROS"].get(b, set()), b, (CH6_LINK_FAMILY,))
    ch = ch.merge(att.rename(columns={"actor": "a_nv"}), on=["CMTE_ID", "cycle_file"], how="left")
    mi = pd.MultiIndex.from_arrays([ch.cycle_file, ch.SUB_ID])
    drop = mi.isin(inp["TXD"])
    if b in inp["TXD_BILL"]:
        drop = drop | mi.isin(inp["TXD_BILL"][b])
    m = ch.a_nv.notna().to_numpy() & ~np.asarray(drop, bool)
    return {"ch": ch, "m": m, "rm_cor": rm_cor, "wb": wb, "congress": congress}


def ch6_link_rows(c, rm):
    ch, m = c["ch"], c["m"]
    L = ch.loc[m, ["cycle_file", "SUB_ID", "CMTE_ID", "CAND_ID", "TRANSACTION_TP", "amt", "dt"]].copy()
    L["actor"] = ch.a_nv.to_numpy()[m]
    L = L.merge(rm[["CAND_ID", "cycle_file", "icpsr", "bioname", "mult"]], on=["CAND_ID", "cycle_file"], how="inner")
    L["w"] = L.amt * L.mult
    return L


def ch6_bill_links(b, inp):
    V = inp["V"].get(b)
    c = ch6_bill_chain(b, inp, inp["POS"]) if V is not None else None
    if c is None:
        return None
    V = pd.Timestamp(V)
    L = ch6_link_rows(c, c["rm_cor"])
    cols = ["bill_id", "client", "icpsr", "pre_vote", "post_vote", "undated"]
    if not len(L):
        return pd.DataFrame(columns=cols)
    when = np.where(L.dt.isna(), "undated", np.where(L.dt <= V, "pre_vote", "post_vote"))
    g = L.assign(when=when).groupby(["actor", "icpsr", "when"]).w.sum().unstack(fill_value=0.0)
    for c_ in ("pre_vote", "post_vote", "undated"):
        if c_ not in g:
            g[c_] = 0.0
    g = g.reset_index().rename(columns={"actor": "client"})
    g["bill_id"] = b
    g["icpsr"] = g.icpsr.astype(int)
    return g[cols]


# USED IN CHAPTER 5 SECTION Actors Linked to Legislators
# USED IN APPENDIX E SECTION Actor-Legislator Connections
def ch6_links(out=WORK):
    inp = ch6_link_inputs()
    bills = sorted(ch6_sample_bills(), key=lambda b: (int(b.rsplit("-", 1)[1]), b))
    rows, keep = [], set()
    for b in bills:
        sfx = set(cycle_suffixes(int(b.rsplit("-", 1)[1])))
        for k in [k for k in _CACHE if isinstance(k, tuple) and k[0] == "ch6_raw" and k[1] not in sfx]:
            del _CACHE[k]
        f1 = ch6_bill_links(b, inp)
        if f1 is not None and len(f1):
            rows.append(f1)
    F = pd.concat(rows, ignore_index=True).sort_values(["bill_id", "client", "icpsr"], kind="mergesort")
    F[["client", "icpsr", "pre_vote", "post_vote", "undated", "bill_id"]].to_csv(out / "ch6_client_member_pairs.csv", index=False)


def ch6_final_one(task):
    b, s, f, con, sal, c_star = task
    g = f.copy(); g["c"] = f["c"] / c_star; g["s"] = np.array([sal.get((b, n), np.nan) for n in f.client_name], float)
    o = run_frame_fast(g, **POL)
    x0 = g["x"].to_numpy(float)
    sal_def = ~np.isnan(g["s"].to_numpy(float))
    xf = x0.copy()
    if o["converged"] != "undefined":
        xf[sal_def] = np.array(o["final_positions"], float)
    return pd.DataFrame({"bill_id": b, "section_key": s, "client_name": f.client_name.to_numpy(), "x_start": x0, "x_final": xf,
                         "c": f["c"].to_numpy(float), "capability": g["c"].to_numpy(float), "s_P": g["s"].to_numpy(float),
                         "w": g["c"].to_numpy(float) * g["s"].to_numpy(float), "in_model": sal_def & (o["converged"] != "undefined"),
                         "contested": bool(con), "stop_reason": str(o["converged"]), "n_rounds": int(o["n_rounds"])})


# USED IN CHAPTER 5 SECTION Actors Linked to Legislators
# USED IN APPENDIX E SECTION Actor-Legislator Connections
def ch6_final_positions(out=WORK, procs=2):
    d = pickle.load(open(WORK / "frames_actor_C2_final.pkl", "rb"))
    frames = d["frames"]
    sv = pd.read_csv(WORK / "salience_measures.csv").set_index(["bill_id", "client_name"])
    sal = sv["s_P"].to_dict()
    c_star = max(float(f.c.max()) for f, c in frames.values())
    salb = {}
    for k, v in sal.items():
        salb.setdefault(k[0], {})[k] = v
    tasks = [(b, s, f, con, salb.get(b, {}), c_star) for (b, s), (f, con) in frames.items()]
    with Pool(procs) as pool:
        res = pool.map(ch6_final_one, tasks, chunksize=8)
    pd.concat(res, ignore_index=True).to_parquet(out / "ch6_final_positions.parquet", index=False)

CH6_SEED_FOLDS, CH6_K_FOLDS = 20260930, 5
CH6_SIDE_TOL = 1e-12


def ch6_wmean(v, w):
    m = np.isfinite(v) & np.isfinite(w) & (w > 0)
    return float(np.sum(v[m] * w[m]) / np.sum(w[m])) if m.any() else np.nan


# USED IN CHAPTER 5 SECTION Actors Linked to Legislators
# USED IN APPENDIX E SECTION Actor-Legislator Connections
def ch6_votes(out=WORK):
    beta = ch6_frozen_beta()
    d = pickle.load(open(WORK / "frames_actor_C2_final.pkl", "rb"))
    frames = d["frames"]
    frame_bills = {b for b, _ in frames}
    T = ch6_member_tables()
    vg = ch6_vote_loader()
    rows = []
    for b in ch6_sample_bills():
        if b not in frame_bills:
            continue
        cong = int(b.split("-")[-1])
        dec, basis = ch6_decisive_rollcall(b)
        sc = ch6_score_rollcall(vg(cong, dec.chamber, int(dec.rollnumber)), cong, dec.chamber, T)
        rows.append(pd.DataFrame({"bill_id": b, "congress": cong, "chamber": dec.chamber, "rollnumber": int(dec.rollnumber),
                                  "vote_date": str(dec.date), "vote_question": dec.vote_question, "selector_basis": basis,
                                  "icpsr": sc["icpsr"], "party_code": sc["party"], "nominate_dim1": sc["d1"], "yea": sc["y"].astype(int),
                                  "p_R": ch6_predict(sc["X"][:, [0, 1]], beta), "x1_signed_distance": sc["X"][:, 0],
                                  "x2_party_signed_distance": sc["X"][:, 1], "rw_beyond_drift": sc["rw"].astype(bool),
                                  "cutpoint": sc["cut"], "polarity": sc["pol"]}))
    D = pd.concat(rows, ignore_index=True)
    D["vote_date"] = pd.to_datetime(D.vote_date)
    D["cluster_id"] = D.bill_id.map(lambda b: CH6_CLUSTER.get(b, b))
    D = D.sort_values(["vote_date", "bill_id", "icpsr"], kind="mergesort").reset_index(drop=True)
    D["row_id"] = np.arange(len(D))
    cl = np.array(sorted(D.cluster_id.unique()))
    perm = np.random.default_rng(CH6_SEED_FOLDS).permutation(len(cl))
    fold_of = {cl[j]: (i % CH6_K_FOLDS) for i, j in enumerate(perm)}
    D["fold"] = D.cluster_id.map(fold_of).astype(int)
    A = pd.concat([pd.DataFrame({"bill_id": b, "section_key": s, "client_name": f.client_name.to_numpy(), "x": f.x.to_numpy(float),
                                 "c": f.c.to_numpy(float), "spend": f.spend.to_numpy(float)}) for (b, s), (f, con) in frames.items()], ignore_index=True)
    E = pd.read_parquet(WORK / "ch6_final_positions.parquet")
    A = A.merge(E[["bill_id", "section_key", "client_name", "x_final"]], on=["bill_id", "section_key", "client_name"], how="left", validate="1:1")
    gg = A.groupby(["bill_id", "client_name"], sort=True)
    AB = pd.DataFrame({"c": gg.c.first(), "spend": gg.spend.first(), "pos_mean": gg.x.mean(), "pos_final_mean": gg.x_final.mean()}).reset_index()
    sv = pd.read_csv(WORK / "salience_measures.csv")
    AB = AB.merge(sv[["bill_id", "client_name", "s_P"]], on=["bill_id", "client_name"], how="left", validate="1:1")
    c_star = max(float(f.c.max()) for f, c in frames.values())
    AB["w"] = (AB.c / c_star) * AB.s_P
    AB["stance"] = AB.pos_mean - 0.5
    AB["stance_final"] = AB.pos_final_mean - 0.5
    AB["side"] = np.where(AB.stance > CH6_SIDE_TOL, 1, np.where(AB.stance < -CH6_SIDE_TOL, -1, 0))
    CF = pd.read_csv(WORK / "ch6_client_member_pairs.csv")
    CF["icpsr"] = CF.icpsr.astype(int)
    CF = CF[CF.bill_id.isin(set(D.bill_id))]
    pre = CF[CF.pre_vote > 0]
    scored = set(zip(AB.bill_id, AB.client_name))
    roster = set(zip(D.bill_id, D.icpsr))
    is_scored = np.array([(b, c) in scored for b, c in zip(pre.bill_id, pre.client)])
    on_roster = np.array([(b, i) in roster for b, i in zip(pre.bill_id, pre.icpsr)])
    TR = pre[is_scored & on_roster].rename(columns={"client": "client_name", "pre_vote": "dollars"})[["bill_id", "icpsr", "client_name", "dollars"]]
    TR = TR.merge(AB, on=["bill_id", "client_name"], how="left", validate="m:1")
    lc = []
    for (b, i), g in TR.groupby(["bill_id", "icpsr"], sort=True):
        dol = g.dollars.to_numpy(float)
        w = g.w.to_numpy(float)
        st, sf = g.stance.to_numpy(float), g.stance_final.to_numpy(float)
        side = g.side.to_numpy(float)
        cu = float(np.mean(st))
        cw, cb = ch6_wmean(st, w), ch6_wmean(sf, w)
        lc.append({"bill_id": b, "icpsr": int(i), "n_tied": int(len(g)), "linked_dollars": float(dol.sum()), "CU": cu, "CD": ch6_wmean(st, dol),
                   "CW": cw if np.isfinite(cw) else cu, "CB": cb if np.isfinite(cb) else cu,
                   "CF_raw": float(np.sum(side * dol)), "L_raw": float(np.sum(side * g.spend.to_numpy(float))),
                   "P3S": float(np.mean(st)), "P3L": float(np.mean(sf)),
                   "n_support": int((side > 0).sum()), "n_oppose": int((side < 0).sum())})
    LC = pd.DataFrame(lc)
    D = D.merge(LC, on=["bill_id", "icpsr"], how="left", validate="1:1")
    D["T"] = D.n_tied.notna().astype(int)
    for c in ["n_tied", "linked_dollars", "CU", "CD", "CW", "CB", "CF_raw", "L_raw", "P3S", "P3L", "n_support", "n_oppose"]:
        D[c] = D[c].fillna(0.0)
    for c in ["n_tied", "n_support", "n_oppose"]:
        D[c] = D[c].astype(int)
    cols = ["row_id", "bill_id", "cluster_id", "fold", "congress", "chamber", "rollnumber", "vote_date", "vote_question", "selector_basis",
            "icpsr", "party_code", "nominate_dim1", "yea", "p_R", "x1_signed_distance", "x2_party_signed_distance", "rw_beyond_drift",
            "cutpoint", "polarity", "T", "n_tied", "linked_dollars", "CU", "CD", "CW", "CB", "CF_raw", "L_raw", "P3S", "P3L", "n_support", "n_oppose"]
    D[cols].to_parquet(out / "ch6_vote_table.parquet", index=False)

CH6_STATIC = ["wmed_mean", "wmean_mean", "share_contested", "log_actors", "log_spend"]
CH6_BARGAIN = ["bdm_mean", "bdm_share_supporter", "bdm_margin", "lev_max_mean", "bdm_wm_agree"]
CH6_STAGE_CLUSTER = {"s1-108": "hr1-108|s1-108", "hr1-108": "hr1-108|s1-108"}


def ch6_band(v):
    if pd.isna(v):
        return None
    return "supporter" if v > 0.55 else ("opponent" if v < 0.45 else "neutral")


# USED IN APPENDIX E SECTION Chamber Support
def ch6_stage_frame(out=WORK):
    cat = ch6_categories()
    bills = pd.DataFrame({"bill_id": ch6_sample_bills()})
    bills["category"] = bills.bill_id.map(cat)
    d = pickle.load(open(WORK / "frames_actor_C2_final.pkl", "rb"))
    ar = pd.concat([pd.DataFrame({"bill_id": b, "client_name": f.client_name.values, "spend": f.spend.values})
                    for (b, s), (f, c) in d["frames"].items()], ignore_index=True)
    act = ar.groupby(["bill_id", "client_name"]).spend.max().reset_index()
    act_b = act.groupby("bill_id").agg(n_actors=("client_name", "nunique"), total_spend=("spend", lambda s: s.fillna(0).sum())).reset_index()
    act_b["log_actors"] = np.log(act_b.n_actors)
    act_b["log_spend"] = np.log1p(act_b.total_spend)
    outc = []
    for spec, pf, rf in (("primary_product", "predictions_actor_product_newstop_final.csv", "removal_records_salP_newstop.csv"),
                         ("mention_twin", "predictions_actor_mention_newstop_final.csv", "removal_records_record_newstop.csv")):
        p = pd.read_csv(WORK / pf)
        p["bdm_band"] = p.scs.map(ch6_band)
        p["wm_band"] = p.weighted_median.map(ch6_band)
        p["bdm_margin_sec"] = (p.scs - 0.5).abs()
        dfd = p[p.scs.notna()]
        a = p.groupby("bill_id").agg(n_sections_scored=("section_key", "size"), n_contested=("contested", "sum"),
                                     n_sections_bdm_defined=("scs", lambda s: int(s.notna().sum())),
                                     wmed_mean=("weighted_median", "mean"), wmean_mean=("compromise", "mean")).reset_index()
        a["share_contested"] = a.n_contested / a.n_sections_scored
        b = dfd.groupby("bill_id").agg(bdm_mean=("scs", "mean"), bdm_margin=("bdm_margin_sec", "mean"),
                                       bdm_share_supporter=("bdm_band", lambda s: float((s == "supporter").mean()))).reset_index()
        con = p[p.contested]
        agr = con.groupby("bill_id").apply(lambda g: float((g.bdm_band == g.wm_band).mean()), include_groups=False).rename("bdm_wm_agree").reset_index()
        rem = pd.read_csv(WORK / "leverage" / rf, usecols=["bill_id", "section_key", "leverage", "status"])
        remd = rem[rem.status == "DEFINED"]
        sec_max = remd.groupby(["bill_id", "section_key"]).leverage.max().reset_index()
        lev = sec_max.groupby("bill_id").agg(lev_max_mean=("leverage", "mean"), n_contested_with_defined_removal=("section_key", "size")).reset_index()
        t = bills.merge(a, on="bill_id", how="left").merge(b, on="bill_id", how="left").merge(agr, on="bill_id", how="left") \
                 .merge(lev, on="bill_id", how="left").merge(act_b, on="bill_id", how="left")
        t.insert(0, "spec", spec)
        t["has_predictions"] = t.n_sections_scored.notna()
        t["has_contested"] = t.n_contested.fillna(0) > 0
        outc.append(t)
    c = pd.concat(outc, ignore_index=True)
    r = pd.read_csv(WORK / "ch6_stage_rollcalls.csv")
    r = r[r.scored & r.is_named_stage].copy()
    keep = ["bill_id", "congress", "category", "chamber", "rollnumber", "vote_date", "stage_label", "stage_detail",
            "matched_by", "stage_seq_in_bill", "n_scored", "n_yea_scored", "yea_share_scored", "yea_share_voteview",
            "mean_p_hat", "baseline_residual", "accuracy", "log_loss"]
    r = r[keep].rename(columns={"n_scored": "n_member_votes", "yea_share_scored": "yea_share"})
    r["chamber_stage"] = r.chamber + ":" + r.stage_label
    prim = c[c.spec == "primary_product"].set_index("bill_id")
    twin = c[c.spec == "mention_twin"].set_index("bill_id")
    f = r.merge(prim[["has_predictions", "has_contested", "n_sections_scored", "n_contested", "n_actors", "total_spend"] + CH6_STATIC + CH6_BARGAIN],
                left_on="bill_id", right_index=True, how="left")
    f = f.merge(twin[CH6_STATIC + CH6_BARGAIN].add_suffix("__mention"), left_on="bill_id", right_index=True, how="left")
    f["cluster"] = f.bill_id.map(lambda b: CH6_STAGE_CLUSTER.get(b, b))
    f["in_primary_sample"] = f[CH6_STATIC + CH6_BARGAIN].notna().all(axis=1)
    f["in_coverage_sample"] = f[CH6_STATIC + ["bdm_mean", "bdm_share_supporter", "bdm_margin"]].notna().all(axis=1)
    f["in_mention_sample"] = f[[x + "__mention" for x in CH6_STATIC + CH6_BARGAIN]].notna().all(axis=1)
    f["n_rows_bill_primary"] = f.groupby("bill_id").rollnumber.transform("size")
    f = f.sort_values(["bill_id", "vote_date", "chamber", "rollnumber"]).reset_index(drop=True)
    f.insert(0, "row_id", np.arange(len(f)))
    f.to_csv(out / "ch6_stage_votes_frame.csv", index=False)


CH8_CF_WINDOWS = ["pre_origin", "trailing", "post", "undated"]
CH8_E1_COLS = ["bill_id", "congress", "decisive_chamber", "client_name", "icpsr", "cand_id", "bioname", "transaction_type", "window",
               "amount_legacy", "amount_dedup", "n_transactions", "n_rows_legacy"]


def ch8_dedup_cands(cands, wb):
    keep = []
    cands = cands.assign(icpsr=cands.icpsr.astype(int))
    fec_first = (wb.drop_duplicates("CAND_ID").set_index("CAND_ID")["first"]
                 .astype(str).str.split().str[0].fillna(""))
    for cid, g in cands.groupby("CAND_ID", sort=False):
        if len(g) == 1:
            keep.append(g)
            continue
        if g.icpsr.nunique() == 1:
            keep.append(g.iloc[[0]])
            continue
        ff = fec_first.get(cid, "")
        mfirst = (g.bioname.astype(str).str.split(",").str[1].fillna("").str.strip()
                  .str.upper().str.split().str[0].fillna(""))
        cand = g[(mfirst == ff) & (ff != "")]
        if cand.icpsr.nunique() == 1:
            keep.append(cand.iloc[[0]])
    return pd.concat(keep, ignore_index=True) if keep else cands.iloc[0:0]


def ch8_rmap_dedup(rmap, wb):
    out = []
    for s, g in rmap.groupby("cycle_file", sort=False):
        rows = g.loc[g.index.repeat(g.mult.astype(int)), ["icpsr", "bioname", "CAND_ID"]].reset_index(drop=True)
        if not len(rows):
            continue
        dd = ch8_dedup_cands(rows, wb)
        out.append(dd[["CAND_ID", "icpsr", "bioname"]].assign(cycle_file=s, mult=1))
    return pd.concat(out, ignore_index=True) if out else rmap.iloc[0:0]


def ch8_window(dt, origin, dec):
    return np.where(dt.isna(), "undated", np.where(dt < origin, "pre_origin", np.where(dt < dec, "trailing", "post")))


def ch8_bill_cf(b, inp):
    c = ch6_bill_chain(b, inp, inp["POS_ROSTER"])
    if c is None:
        return None
    dec, basis = ch6_decisive_rollcall(b)
    origin = pd.Timestamp(year=2 * c["congress"] + 1787, month=1, day=3)
    L = ch6_link_rows(c, c["rm_cor"])
    f3 = L.groupby("actor").w.sum().rename("for_amount").reset_index().rename(columns={"actor": "client"}).assign(bill_id=b)
    if dec is None or not len(L):
        return None, f3, None
    L["window"] = ch8_window(L["dt"], origin, dec["dt"])
    g = L.groupby(["actor", "window"]).w.sum().unstack(fill_value=0.0)
    for w in CH8_CF_WINDOWS:
        if w not in g:
            g[w] = 0.0
    f2 = g.reset_index().rename(columns={"actor": "client"}).assign(bill_id=b)[["bill_id", "client"] + CH8_CF_WINDOWS]
    Ld = ch6_link_rows(c, ch8_rmap_dedup(c["rm_cor"], c["wb"]))
    Ld["window"] = ch8_window(Ld["dt"], origin, dec["dt"])
    k = ["actor", "icpsr", "CAND_ID", "bioname", "TRANSACTION_TP", "window"]
    a = L.groupby(k, sort=True).agg(amount=("w", "sum"), n=("mult", "sum")).reset_index()
    d = Ld.groupby(k, sort=True).agg(amount=("w", "sum"), n=("mult", "sum")).reset_index()
    f4 = a.merge(d, how="outer", on=k, suffixes=("_legacy", "_dedup"))
    f4["amount_legacy"] = f4.amount_legacy.fillna(0.0)
    f4["amount_dedup"] = f4.amount_dedup.fillna(0.0)
    f4["n_rows_legacy"] = f4.n_legacy.fillna(0).astype(int)
    f4["n_transactions"] = f4.n_dedup.fillna(0).astype(int)
    f4 = f4.rename(columns={"actor": "client_name", "CAND_ID": "cand_id", "TRANSACTION_TP": "transaction_type"})
    f4["bill_id"], f4["congress"], f4["decisive_chamber"] = b, c["congress"], dec.chamber
    f4["icpsr"] = f4.icpsr.astype(int)
    return f2, f3, f4[CH8_E1_COLS]


# USED IN CHAPTER 7 SECTION Political Resources and Participation
# USED IN CHAPTER 7 SECTION Resources and Outcomes on a Common Scale
# USED IN APPENDIX H SECTION Participation
# USED IN APPENDIX H SECTION Common-Scale Resource Comparison
# USED IN APPENDIX H SECTION Participation Equations and Spending Changes
# USED IN APPENDIX H SECTION Committee Targeting
def ch8_campaign_finance(out=WORK):
    inp = ch6_link_inputs()
    bills = sorted(ch6_sample_bills(), key=lambda b: (int(b.rsplit("-", 1)[1]), b))
    F2, F3, F4 = [], [], []
    for b in bills:
        sfx = set(cycle_suffixes(int(b.rsplit("-", 1)[1])))
        for k in [k for k in _CACHE if isinstance(k, tuple) and k[0] == "ch6_raw" and k[1] not in sfx]:
            del _CACHE[k]
        r = ch8_bill_cf(b, inp)
        if r is None:
            continue
        F3.append(r[1])
        if r[0] is not None:
            F2.append(r[0])
            F4.append(r[2])
    pd.concat(F3, ignore_index=True).sort_values(["bill_id", "client"], kind="mergesort")[["bill_id", "client", "for_amount"]] \
        .to_csv(out / "campaign_finance_for_amount.csv", index=False)
    pd.concat(F2, ignore_index=True).sort_values(["bill_id", "client"], kind="mergesort")[["bill_id", "client"] + CH8_CF_WINDOWS] \
        .to_csv(out / "campaign_finance_pre_origin.csv", index=False)
    pd.concat(F4, ignore_index=True).to_csv(out / "campaign_finance_recipients_pre_origin.csv", index=False)


# USED IN CHAPTER 5 SECTION Actor Count and Spending
# USED IN APPENDIX F SECTION Organized Disagreement
def ch5_onset_capability(out=WORK):
    cc = pd.read_csv(WORK / "capability_completed.csv")
    for d in sorted((WORK / "coalitions").iterdir()):
        p = d / "client_capability_salience.csv"
        if not p.exists():
            continue
        st = pd.read_csv(p, dtype=str, keep_default_na=False)[["client_name", "bill_spend"]]
        t = cc[cc.bill_id == d.name].set_index("client_name")
        srch = t.searched_dollars.reindex(st.client_name).fillna(0.0).to_numpy(float)
        comp = t.completed_dollars.reindex(st.client_name).to_numpy(float)
        ch = srch > 0
        o = pd.DataFrame({"client_name": st.client_name, "bill_spend": st.bill_spend, "bill_spend_stored": st.bill_spend,
                          "searched_dollars": [repr(float(v)) for v in srch]})
        o.loc[ch, "bill_spend"] = [repr(float(v)) for v in comp[ch]]
        o.to_csv(out / "coalitions" / d.name / "client_capability_salience_completed.csv", index=False)


# USED IN APPENDIX F SECTION Prediction Sensitivity to Salience
def appf_common_predictions(out=WORK, procs=2, sections=None):
    d = pickle.load(open(WORK / "frames_actor_C2_final.pkl", "rb"))
    frames, kmap, cat = d["frames"], d["kmap"], d["cat"]
    sv = pd.read_csv(WORK / "salience_measures.csv").set_index(["bill_id", "client_name"])
    c_star = max(float(f.c.max()) for f, c in frames.values())
    keys = [k for k in frames if sections is None or k in sections]
    tasks = [(b, s, frames[(b, s)][0], frames[(b, s)][1], kmap[b][s], cat.get(b)) for b, s in keys]
    P = predict(tasks, {"sv": sv, "c_star": c_star}, procs, predict_one_common)
    for name in ("product", "mention", "spending"):
        as_str(P[name][PRED_COLS]).sort_values(K).reset_index(drop=True).to_csv(out / f"predictions_actor_{name}_newstop_common.csv", index=False)


CH6_PRODUCTS = {"appf_common": appf_common_predictions, "ch5_onset_capability": ch5_onset_capability, "ch6_vote_price": ch6_vote_price, "ch6_rollcalls": ch6_rollcalls,
                "ch6_links": ch6_links, "ch6_final_positions": ch6_final_positions, "ch6_votes": ch6_votes, "ch6_stage_frame": ch6_stage_frame,
                "ch8_campaign_finance": ch8_campaign_finance}
PRODUCTS.update(CH6_PRODUCTS)


RISK_ARMS = (("risk_100", 1.0), ("risk_050", 0.5), ("risk_200", 2.0))
PROPOSAL_VIEWS = (("SEC_80603", "product"), ("SEC_40105", "product"), ("SEC_22309", "mention"), ("SEC_80603", "mention"))
PROPOSAL_TOL = 1e-9
OWN_SALIENCE_MOVES = (("half", lambda s: 0.5 * s), ("double", lambda s: min(1.0, 2.0 * s)), ("050", lambda s: 0.50), ("075", lambda s: 0.75), ("100", lambda s: 1.00))


def contested_predictions(sections=None):
    P = pb_predictions("product")
    C = P[P.contested.astype(str).str.lower().eq("true")].sort_values(K).reset_index(drop=True)
    if sections is not None:
        C = C[C.set_index(K).index.isin(list(sections))].reset_index(drop=True)
    pb_frames(); pb_salience(); pb_c_star()
    return C


def contested_run(fn, C, procs):
    keys = [(r.bill_id, r.section_key) for r in C.sort_values("n_actors", ascending=False, kind="stable").itertuples()]
    if procs > 1:
        with Pool(procs) as pool:
            rows = pool.map(fn, keys, chunksize=4)
    else:
        rows = [fn(k) for k in keys]
    return C[K].merge(pd.DataFrame(rows), on=K, how="left", validate="one_to_one")


def risk_one(key):
    b, s = key
    g, _ = spec_frame(b, s, "product")
    r = dict(bill_id=b, section_key=s)
    for arm, v in RISK_ARMS:
        o = run_frame_fast(g, risk=v, **POL)
        r[arm] = float(o["point"]); r[arm + "_rounds"] = int(o["n_rounds"]); r[arm + "_label"] = band_call(o["point"])
    return r


# USED IN CHAPTER 6 SECTION Risk Orientation and Perception in H.R. 3684
# USED IN CHAPTER 6 SECTION Risk Orientation and Perception Across the Sample
# USED IN CHAPTER 7 SECTION Strategic Choices
def risk_fixed(out=WORK, procs=2, sections=None):
    C = contested_predictions(sections)
    R = contested_run(risk_one, C, procs)
    R.to_csv(out / "risk_fixed.csv", index=False)
    return R


def perceived_one(key):
    b, s = key
    g, _ = spec_frame(b, s, "product")
    tally = []
    o = run_frame_fast(g, perceived=True, tally=tally, **POL)
    return dict(bill_id=b, section_key=s, perceived=float(o["point"]), perceived_rounds=int(o["n_rounds"]), perceived_converged=str(o["converged"]),
                perceived_label=band_call(o["point"]), offers_all=sum(a for a, _ in tally), offers_kept=sum(k for _, k in tally))


# USED IN CHAPTER 6 SECTION Risk Orientation and Perception in H.R. 3684
# USED IN CHAPTER 6 SECTION Risk Orientation and Perception Across the Sample
# USED IN CHAPTER 7 SECTION Strategic Choices
def proposal_perceived(out=WORK, procs=2, sections=None):
    C = contested_predictions(sections)
    R = contested_run(perceived_one, C, procs)
    R.to_csv(out / "proposal_perceived.csv", index=False)
    return R


def proposal_round_one(b, s, measure, keep=False):
    g, _ = spec_frame(b, s, measure)
    R = round_one(g)
    if R is None or R.get("degenerate"):
        return None
    eu = R["eu"]; n = R["n"]
    P = np.empty((n, n))
    for f in range(n):
        P[f] = perceived_eu(R, f)[:, f]
    obj = eu.T
    off = ~np.eye(n, dtype=bool)
    wants = (eu > PROPOSAL_TOL) & off
    prop = wants & (eu > P + PROPOSAL_TOL)
    upper = wants & (eu > obj + PROPOSAL_TOL)
    held = wants & ~prop & upper
    over = prop & ~upper
    r = dict(bill_id=b, section_key=s, measure=measure, pairs=int(off.sum()), wants=int(wants.sum()), proposes_perceived=int(prop.sum()), upper_hand_objective=int(upper.sum()),
             held_back=int(held.sum()), overconfident=int(over.sum()))
    if not keep:
        return r
    rows = [dict(focal=R["names"][f], rival=R["names"][k], x_focal=R["x"][f], x_rival=R["x"][k], r_focal=R["r"][f], r_rival=R["r"][k], own=eu[f, k],
                 rival_as_focal_sees=P[f, k], rival_own=obj[f, k], kind="held back" if held[f, k] else "overconfident") for f, k in zip(*np.where(held | over))]
    return r, pd.DataFrame(rows)


# USED IN CHAPTER 6 SECTION Risk Orientation and Perception in H.R. 3684
def proposal_views(out=WORK, sections=None):
    note = []
    for s, m in PROPOSAL_VIEWS:
        r, V = proposal_round_one(HR3684, s, m, keep=True)
        note.append(r)
        V.to_csv(out / f"proposal_views_{s}_{m}.csv", index=False)
    C = contested_predictions(sections)
    rows = [proposal_round_one(b, s, "product") for b, s in zip(C.bill_id, C.section_key)]
    T = pd.DataFrame(note + [r for r in rows if r is not None]).drop_duplicates(K + ["measure"]).sort_values(K + ["measure"]).reset_index(drop=True)
    T.to_csv(out / "proposal_views_counts.csv", index=False)
    return T


PRODUCTS.update({"risk_fixed": risk_fixed, "proposal_perceived": proposal_perceived, "proposal_views": proposal_views})


# USED IN CHAPTER 6 SECTION When Changing an Actor’s Salience May Affect the Outcome
# USED IN CHAPTER 7 SECTION Strategic Choices
# USED IN CHAPTER 9 SECTION Choosing a Strategic Choice
def own_salience_pairs(pairs, procs=STRAT_PROCS):
    rows, tasks, where = [], [], []
    for p in pairs.itertuples(index=False):
        g = strategy_frame(p.bill_id, p.section_key)
        k = np.flatnonzero(g.client_name.values == p.focal_name)
        if len(k) != 1:
            raise KeyError(f"{p.focal_name!r}: {len(k)} rows in frame")
        c0, s0 = float(g.loc[int(k[0]), "c"]), float(g.loc[int(k[0]), "s"])
        r = dict(bill_id=p.bill_id, section_key=p.section_key, focal_side=p.focal_side, focal_name=p.focal_name, group=p.group, x=float(p.x), z0=float(p.z0), s0=s0, c0=c0)
        tasks.append((p.bill_id, p.section_key, []))
        where.append((len(rows), "base"))
        for name, f in OWN_SALIENCE_MOVES:
            r[f"s_{name}"] = float(f(s0))
            tasks.append((p.bill_id, p.section_key, [("cs", p.focal_name, c0, r[f"s_{name}"])]))
            where.append((len(rows), name))
        rows.append(r)
    for (i, name), res in zip(where, strategy_engine(tasks, procs)):
        rows[i][f"z_{name}"] = res["point"]
        rows[i][f"G_{name}"] = strategy_gain(rows[i]["x"], res["point"], rows[i]["z0"])
    return pd.DataFrame(rows)


def own_salience(procs=STRAT_PROCS, out=None, pairs=None):
    out = Path(out) if out else STRAT_OUT
    F = pd.read_csv(out / "strategy_pairs.csv", float_precision="round_trip")
    va = F[(F.role == "rule validating") & F.eligible.astype(str).str.lower().eq("true")].reset_index(drop=True)
    if pairs is not None:
        va = va[va.set_index(STRAT_KEY).index.isin(pairs)].reset_index(drop=True)
    R = own_salience_pairs(va, procs)
    R.to_csv(out / "own_salience_pairs.csv", index=False)
    return R


STAGES = ["inputs", "predictions", "removals", "stop_reasons", "stop_select", "stop_runs", "stop_summary"] + list(PRODUCTS) + ["strategy", "own_salience"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default=",".join(STAGES))
    ap.add_argument("--sections", default="")
    ap.add_argument("--removals", default="")
    ap.add_argument("--pairs", default="")
    ap.add_argument("--stop-configs", default=",".join(D1_CONFIGS))
    ap.add_argument("--procs", type=int, default=2)
    a = ap.parse_args()
    stages = a.stage.split(",")
    bad = [s for s in stages if s not in STAGES]
    if bad:
        sys.exit(f"unknown stage {bad}; stages: {','.join(STAGES)}")
    t0 = time.time()
    log = lambda m: print(m, flush=True)
    WORK.mkdir(parents=True, exist_ok=True)
    want = None
    if a.sections:
        q = pd.read_csv(a.sections)
        want = set(zip(q.bill_id, q.section_key))
    if "inputs" in stages:
        frames, kmap, cat, SV, fec_clients, caps, comp = main_inputs(log)
        for b, cs in caps.items():
            (WORK / "coalitions" / b).mkdir(parents=True, exist_ok=True)
            cs.to_csv(WORK / "coalitions" / b / "client_capability_salience.csv", index=False)
        comp.to_csv(WORK / "capability_completed.csv", index=False)
        pickle.dump({"frames": frames, "kmap": kmap, "cat": cat}, open(WORK / "frames_actor_C2_final.pkl", "wb"))
        SV.to_csv(WORK / "salience_measures.csv", index=False)
        _CACHE["filings"][["bill_id", "report_uuid"]].drop_duplicates().to_parquet(WORK / "filings.parquet", index=False)
        cf = []
        for b in sorted({b for b, _ in frames}):
            m = fec_client_money(b, fec_clients[b])
            if m is not None:
                cf.append(pd.DataFrame({"bill_id": b, "client": m.index, "for_amount": m.to_numpy()}))
        pd.concat(cf, ignore_index=True).to_parquet(WORK / "campaign_finance_client_money.parquet", index=False)
        log(f"inputs written; campaign finance: {len(cf)} bills; {time.time() - t0:.0f}s")
    if any(s in stages for s in ("predictions", "removals", "stop_reasons", "stop_select", "stop_runs")):
        d = pickle.load(open(WORK / "frames_actor_C2_final.pkl", "rb"))
        frames, kmap, cat = d["frames"], d["kmap"], d["cat"]
        sv = pd.read_csv(WORK / "salience_measures.csv").set_index(["bill_id", "client_name"])
        C_STAR = max(float(f.c.max()) for f, c in frames.values())
        log(f"C_STAR {C_STAR!r}; {time.time() - t0:.0f}s")
    if "predictions" in stages:
        effective_capability(frames, sv, C_STAR).to_parquet(WORK / "effective_capability.parquet", index=False)
        keys = list(frames)
        if want is not None:
            keys = [k for k in keys if k in want]
        tasks = [(b, s, frames[(b, s)][0], frames[(b, s)][1], kmap[b][s], cat.get(b)) for b, s in keys]
        P = predict(tasks, {"sv": sv, "c_star": C_STAR}, a.procs)
        for name in ("product", "mention", "spending"):
            fin = as_str(P[name][PRED_COLS]).sort_values(K).reset_index(drop=True)
            fin.to_csv(WORK / f"predictions_actor_{name}_newstop_final.csv", index=False)
        log(f"predictions: {len(keys):,} Sections x 3 measures; {time.time() - t0:.0f}s")
    if "removals" in stages:
        cf = pd.read_parquet(WORK / "campaign_finance_client_money.parquet")
        fec = {b: g.set_index("client")["for_amount"] for b, g in cf.groupby("bill_id")}
        F = {c: frames_for(c, frames, sv, fec, C_STAR) for c in CONVS}
        if a.removals:
            q = pd.read_csv(a.removals)
            wanted = [(c, b, s, int(i)) for c, b, s, i in zip(q.specification, q.bill_id, q.section_key, q.org_index)]
        else:
            wanted = [(c, b, s, i) for c in CONVS for (b, s), f in F[c].items() for i in f.index]
        (WORK / "leverage").mkdir(exist_ok=True)
        run_removals(F, wanted, a.procs, WORK / "leverage", log)
        log(f"removals: {len(wanted):,}; {time.time() - t0:.0f}s")
    R = WORK / "stopping"
    if any(s.startswith("stop_") for s in stages):
        R.mkdir(exist_ok=True)
    if "stop_reasons" in stages:
        keys = [k for k, v in frames.items() if v[1]]
        if want is not None:
            keys = [k for k in keys if k in want]
        d1_stop_reasons(frames, keys, a.procs).to_csv(R / "stop_reasons_10round.csv", index=False)
        log(f"stop reasons: {len(keys):,} contested Sections; {time.time() - t0:.0f}s")
    if "stop_select" in stages:
        sel, rem = d1_select(frames, pd.read_csv(R / "stop_reasons_10round.csv"))
        sel.to_csv(R / "STOPPING_PILOT_SELECTION.csv", index=False)
        rem.to_csv(R / "STOPPING_PILOT_REMOVALS.csv", index=False)
        log(f"stopping comparison: {len(sel)} Sections, {len(rem)} removals")
    if "stop_runs" in stages:
        sel = pd.read_csv(R / "STOPPING_PILOT_SELECTION.csv")
        rem = pd.read_csv(R / "STOPPING_PILOT_REMOVALS.csv")
        d1_runs(frames, sel, rem, R / "pilot_runs.jsonl", a.procs, a.stop_configs.split(","), log)
        log(f"stopping runs done; {time.time() - t0:.0f}s")
    if "stop_summary" in stages:
        d1_summary(R)
        log("stopping summary written")
    for name, fn in PRODUCTS.items():
        if name not in stages:
            continue
        if name in ("appj_perturb", "appf_common", "risk_fixed", "proposal_perceived"):
            fn(procs=a.procs, sections=want)
        elif name in ("ch3_all_contested", "ch5_stakes", "proposal_views"):
            fn(sections=want)
        elif name in ("ch3_whole_bill", "appj_jev"):
            fn(sections=None if want is None else {s for b, s in want if b == HR3684})
        else:
            fn()
        log(f"{name}: {time.time() - t0:.0f}s")
    keep = None
    if a.pairs:
        q = pd.read_csv(a.pairs)
        keep = list(zip(q.bill_id, q.section_key, q.focal_side))
    if "strategy" in stages:
        strategy_main(a.procs, log=log, pairs=keep)
        log(f"strategy: {time.time() - t0:.0f}s")
    if "own_salience" in stages:
        own_salience(a.procs, pairs=keep)
        log(f"own salience: {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
