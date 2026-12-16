"""Cluster-aware statistics for attendance results (replaces independence-based McNemar and
Clopper-Pearson, see notes/paper_notes.md R1.7, R1.8, R2.2).

Inputs
  --replay  CSV written by analysis.replay (one row per session, camera == "ALL" rows are used;
            columns used: session, rule, negative, faces, accepted_faces, ttc_by_id, confirmed_ids,
            plus the parameter columns for --rule selection).
  --truth   ground-truth CSV, one row per (session, identity) of the roster:
              session   same string as the replay "session" column
              identity  gallery label (as in confirmed_ids)
              present   1 / 0 (true / false): the student is visible to the cameras in the session
              cluster   optional; the resampling unit (clip, session-day, camera group ...)
            Sessions that replay marks negative (no gallery identity present) need no truth rows.
            A confirmed identity that is missing from the truth rows counts as not present.
  --cluster_by identity  resample students instead of sessions (protocol section 11): a student who
            is in several sessions is one cluster; identities must carry their class (X01, or
            class|id), otherwise it stops; --cluster_map and the truth "cluster" column are
            then ignored. Session-level counts (faces, negative sessions) are clusters of their own.
  --cluster_map  optional CSV (session, cluster) instead of the truth "cluster" column. Default:
            cluster = session. Faces, tracks and identities are never the resampling unit.
  --audit   optional CSV (session, identity[, rule, variant columns]) of confirmations that came from
            someone else's tracks (track-level audit; replay only knows identities). A blank or
            missing rule applies to every rule. Any further column (tau, hits, sample_interval,
            fad_prototypes, preset, class, gallery ...) must equal the replay row's value (blank
            equals blank), so one variant's bad set is not applied to other variants; columns the
            replay lacks are not compared. analysis.audit_confirmations writes these columns.
  --rule    "name:key=value,key=value", repeatable; picks one replay row per session (keys are
            replay columns: rule, tau, delta, rho, top_k ...). The first --rule is the reference.
            vote_norm (k | candidate: the vote is count / K or count / min(K, vectors of the candidate))
            is a replay column too; a spec that does not name it means vote_norm=k (blank and a missing
            column also mean k), so the normalised variant is only ever selected by naming it.

Definitions (per rule, counts summed over resampled clusters, i.e. micro-averaged)
  P = present identities, C = confirmed identities.
  roster completion:  TP = |C & P|, FP = |C - P|, FN = |P - C|.
  identity-correct:   a confirmation of a present student that the audit marks as caused by
                      another person is an error: TP' = TP - wrong, FP' = FP + wrong, FN' = |P| - TP'.
  recall = TP/(TP+FN), precision = TP/(TP+FP), F1 = 2TP/(2TP+FP+FN), for both versions.
  FPIR = accepted faces / faces over negative sessions only (a per-face rate; the cluster
  bootstrap still resamples whole negative clusters, so repeated faces of one recording do not
  count as independent).

Intervals: percentile cluster bootstrap (--n_boot draws, multinomial cluster weights, --seed).
Differences between rules use the same draws (paired). The "naive_*" columns are
Clopper-Pearson on pooled counts, shown only to expose how much independence understates the
uncertainty; do not report them as evidence.

Zero events: counts are reported per unit; the bound is at cluster level, P(a cluster has at
least one false attendance) <= x with confidence --conf (exact, 1-(1-conf)^(1/n) when no cluster
has an event; the "3/n" rule of three is given next to it). It says nothing about per-face or
per-student rates.

Time to confirm: ttc_by_id times as written by replay. Paired comparison uses (session, identity)
pairs correctly confirmed by both rules; the coverage curve is the share of present students
correctly confirmed by time t over all present students (missed students stay in the denominator).

Example:
  python -m analysis.stats --replay out.csv --truth truth.csv --rule B0:rule=B0 \
      --rule B2:rule=B2,tau=0.62 --out_dir stats_out --seed 0
"""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

COLS = [
    "tp", "fp", "fn", "tp_id", "fp_id", "fn_id", "n_present", "faces_neg", "acc_neg",
    "ka_units", "ka_events", "unk_events", "neg_sessions", "wrong",
]  # fmt: skip
CI = {c: i for i, c in enumerate(COLS)}
METRICS = [
    ("recall_roster", "roster"), ("precision_roster", "roster"), ("f1_roster", "roster"),
    ("recall_id", "identity-correct"), ("precision_id", "identity-correct"),
    ("f1_id", "identity-correct"), ("fpir", "per-face, negative sessions"),
]  # fmt: skip


# ---------------------------------------------------------------- small helpers
def clopper_pearson(k, n, conf=0.95):
    """Exact binomial interval (independence assumed); (nan, nan) when n == 0."""
    if n <= 0:
        return np.nan, np.nan
    a = (1 - conf) / 2
    lo = 0.0 if k == 0 else beta.ppf(a, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - a, k + 1, n - k)
    return float(lo), float(hi)


def upper_bound(k, n, conf=0.95):
    """One-sided exact upper bound for a proportion k/n (k = 0: 1-(1-conf)^(1/n))."""
    if n <= 0:
        return np.nan
    return 1.0 if k >= n else float(beta.ppf(conf, k + 1, n - k))


def rule_of_three(n):
    """Approximate 95% upper bound 3/n for zero events in n independent units."""
    return float("nan") if n <= 0 else min(1.0, 3.0 / n)


def _ratio(num, den):
    den = np.asarray(den, float)
    return np.where(den > 0, np.asarray(num, float) / np.where(den > 0, den, 1), np.nan)


def metric_values(S):
    """Metric name -> values for sums S of shape (..., len(COLS))."""
    S = np.asarray(S, float)
    g = lambda c: S[..., CI[c]]  # noqa: E731
    out = {}
    for sfx, tp, fp, fn in (("roster", "tp", "fp", "fn"), ("id", "tp_id", "fp_id", "fn_id")):
        t, p, n = g(tp), g(fp), g(fn)
        out[f"recall_{sfx}"] = _ratio(t, t + n)
        out[f"precision_{sfx}"] = _ratio(t, t + p)
        out[f"f1_{sfx}"] = _ratio(2 * t, 2 * t + p + n)
    out["fpir"] = _ratio(g("acc_neg"), g("faces_neg"))
    return out


def percentile_ci(x, conf=0.95):
    """Percentile interval of bootstrap draws, ignoring undefined (nan) draws."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return np.nan, np.nan
    a = 100 * (1 - conf) / 2
    return float(np.percentile(x, a)), float(np.percentile(x, 100 - a))


def boot_weights(n, n_boot, seed):
    """(n_boot, n) multinomial cluster multiplicities of a with-replacement resample."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(n, np.full(n, 1.0 / n), size=n_boot).astype(float)


# ---------------------------------------------------------------- inputs
def parse_ttc(text):
    """ "id@t;id@t" -> {id: t}."""
    out = {}
    if text is None or (isinstance(text, float) and np.isnan(text)) or str(text) == "":
        return out
    for part in str(text).split(";"):
        k, _, v = part.rpartition("@")
        out[k] = float(v)
    return out


def _bool(x):
    return str(x).strip().lower() in ("1", "1.0", "true", "t", "yes", "y")


def parse_spec(text):
    """ "name:key=val,key=val" -> (name, {key: val}); no colon -> name = the whole text."""
    name, sep, rest = text.partition(":")
    if not sep:
        name, rest = text, text
    spec = dict(kv.split("=", 1) for kv in rest.split(",") if "=" in kv)
    return name, spec


def select_rows(replay, spec):
    """One replay row per session (the "ALL" camera rows) matching spec; checks uniqueness."""
    d = replay[replay["camera"].astype(str) == "ALL"] if "camera" in replay else replay
    if "vote_norm" not in spec:
        spec = {**spec, "vote_norm": "k"}  # a spec that does not name the vote normalisation is the default rule
    for k, v in spec.items():
        if k == "vote_norm":  # blank, NaN or no column (replay tables of before the variant) mean "k"
            col = d[k].astype(object).where(d[k].notna(), "k").astype(str).replace("", "k") if k in d else "k"
            d = d[col == v] if k in d else (d if v == "k" else d.iloc[:0])
            continue
        col = d[k]
        if pd.api.types.is_numeric_dtype(col):
            d = d[np.isclose(col.astype(float), float(v))]
        else:
            d = d[col.astype(str) == v]
    if d.empty:
        raise ValueError(f"no replay rows match {spec}")
    if d["session"].duplicated().any():
        dup = d.loc[d["session"].duplicated(), "session"].iloc[0]
        raise ValueError(f"{spec} matches several rows for session {dup!r}; add parameters")
    return d.reset_index(drop=True)


def read_truth(truth, cluster_map=None):
    """(present, absent, cluster_of): dicts session -> set, session -> set, session -> cluster."""
    present, absent, clusters = {}, {}, {}
    for r in truth.to_dict("records"):
        s, i = str(r["session"]), str(r["identity"])
        (present if _bool(r["present"]) else absent).setdefault(s, set()).add(i)
        present.setdefault(s, set())
        absent.setdefault(s, set())
        if "cluster" in truth and not pd.isna(r.get("cluster")):
            clusters[s] = str(r["cluster"])
    if cluster_map is not None:
        clusters.update(
            dict(zip(cluster_map["session"].astype(str), cluster_map["cluster"].astype(str)))
        )
    return present, absent, clusters


def _norm(v):
    """Comparable form of a variant value: blank and NaN are None, numbers are rounded floats."""
    if v is None or (not isinstance(v, str) and pd.isna(v)) or v == "":
        return None
    try:
        return round(float(v), 9)
    except (TypeError, ValueError):
        return str(v)


def read_audit(audit):
    """DataFrame (session, identity[, rule, variant columns]) -> list of
    (session, identity, rule or None, {column: normalised value}).

    Every column besides session, identity and rule is a variant column (tau, hits, sample_interval,
    fad_prototypes, preset, class, gallery ...). The audit row applies to a replay row only if all of
    them equal that row's value (blank equals blank); columns the replay lacks are not compared. A
    blank or missing rule applies to every rule."""
    if audit is None:
        return []
    extra = [c for c in audit.columns if c not in ("session", "identity", "rule")]
    out = []
    for r in audit.to_dict("records"):
        rule = r.get("rule")
        out.append((str(r["session"]), str(r["identity"]),
                    None if rule is None or pd.isna(rule) or rule == "" else str(rule),
                    {c: _norm(r[c]) for c in extra}))  # fmt: skip
    return out


def audit_bad(audit, name, row):
    """Identities whose confirmation the audit marks as caused by someone else, for one replay row."""
    s = str(row["session"])
    out = set()
    for s2, i, ru, cond in audit:
        if s2 != s or not (ru is None or ru in (name, row.get("rule"))):
            continue
        if all(_norm(row[c]) == v for c, v in cond.items() if c in row):
            out.add(i)
    return out


def check_class_prefix(identities):
    """cluster_by identity merges equal IDs across sessions, so IDs must carry their class."""
    bad = sorted({i for i in identities if not re.match(r"^[A-Z][0-9]+$|^[^|]+\|.+$", str(i))})
    if bad:
        raise ValueError(
            f"cluster_by identity needs class-prefixed identities (X01, Y12 ... or class|id) so that "
            f"IDs of different classes cannot merge; offending: {bad[:5]}"
        )


# ---------------------------------------------------------------- per-rule tables
def rule_tables(sel, name, present, absent, clusters, audit=(), cluster_by="session"):
    """Per-cluster count table (DataFrame, columns COLS) and per-(session, identity) events.

    cluster_by "session": the cluster of a row is clusters[session] (default: the session).
    cluster_by "identity": the cluster of a student is the identity itself, so a student who is in
    several sessions of a class is one resampling unit. Student-level counts (tp, fp, fn, wrong,
    known-absent) go to the identity's cluster; session-level quantities (faces, accepted faces,
    confirmations of negative sessions) go to a cluster "session:<session>" of their own."""
    if cluster_by not in ("session", "identity"):
        raise ValueError(f"cluster_by must be session or identity, not {cluster_by!r}")
    if cluster_by == "identity":
        check_class_prefix(
            set().union(*present.values(), *absent.values())
            | {i for x in sel.get("confirmed_ids", []) for i in str(x or "").split(";") if i and i != "nan"}
        )
    rows, events = [], []
    for r in sel.to_dict("records"):
        s = str(r["session"])
        neg = _bool(r.get("negative", False))
        if not neg and s not in present:
            raise ValueError(f"session {s!r} is in the replay output but not in the truth file")
        P = set() if neg else present[s]
        A = set() if neg else absent[s]
        ttc = parse_ttc(r.get("ttc_by_id"))
        ids = [x for x in str(r.get("confirmed_ids", "") or "").split(";") if x and x != "nan"]
        conf = {i: ttc.get(i, np.nan) for i in ids}
        conf.update(ttc)
        C = set(conf)
        bad = audit_bad(audit, name, r)
        wrong = C & P & bad
        tp, fp, fn = len(C & P), len(C - P), len(P - C)
        faces, acc = (
            (float(r.get("faces", 0)), float(r.get("accepted_faces", 0))) if neg else (0, 0)
        )
        by_id = cluster_by == "identity"
        if by_id and not neg:
            for i in sorted(P | A | C):
                tp_i, fp_i, fn_i = int(i in C and i in P), int(i in C and i not in P), int(i in P and i not in C)
                w = int(i in wrong)
                rows.append((i, [
                    tp_i, fp_i, fn_i, tp_i - w, fp_i + w, int(i in P) - (tp_i - w), int(i in P),
                    0, 0, int(i in A), int(i in C and i in A), 0, 0, w,
                ]))  # fmt: skip
        else:
            rows.append((f"session:{s}" if by_id else clusters.get(s, s), [
                tp, fp, fn, tp - len(wrong), fp + len(wrong), len(P) - (tp - len(wrong)), len(P),
                faces, acc, len(A), len(C & A), len(C) if neg else 0, int(neg), len(wrong),
            ]))  # fmt: skip
        for i in sorted(P | A | C):
            events.append(dict(session=s, cluster=i if by_id and not neg else clusters.get(s, s),
                               identity=i, present=i in P, confirmed=i in C,
                               ttc=conf.get(i, np.nan),
                               correct=i in P and i in C and i not in bad))  # fmt: skip
    table = pd.DataFrame([v for _, v in rows], columns=COLS, index=[c for c, _ in rows])
    # explicit columns: a rule with no confirmation and an empty truth has no events at all
    ev_cols = ["session", "cluster", "identity", "present", "confirmed", "ttc", "correct"]
    return table.groupby(level=0).sum(), pd.DataFrame(events, columns=ev_cols).astype(
        dict(present=bool, confirmed=bool, correct=bool, ttc=float)
    )


def _align(tables):
    """Common sorted cluster index (zero-filled) for several count tables."""
    idx = sorted(set().union(*[set(t.index) for t in tables]))
    return [t.reindex(idx, fill_value=0) for t in tables]


# ---------------------------------------------------------------- analyses
def metrics_report(tables, W, conf=0.95):
    """Rows: rule, metric, definition, estimate, ci_lo, ci_hi, naive_lo, naive_hi, n, n_clusters."""
    out = []
    for name, t in tables.items():
        M = t[COLS].to_numpy(float)
        point, draws = metric_values(M.sum(0)), metric_values(W @ M)
        s = M.sum(0)
        naive = {
            "recall_roster": (s[CI["tp"]], s[CI["tp"] + 0] + s[CI["fn"]]),
            "precision_roster": (s[CI["tp"]], s[CI["tp"]] + s[CI["fp"]]),
            "recall_id": (s[CI["tp_id"]], s[CI["tp_id"]] + s[CI["fn_id"]]),
            "precision_id": (s[CI["tp_id"]], s[CI["tp_id"]] + s[CI["fp_id"]]),
            "fpir": (s[CI["acc_neg"]], s[CI["faces_neg"]]),
        }
        for m, definition in METRICS:
            lo, hi = percentile_ci(draws[m], conf)
            nlo, nhi = clopper_pearson(*naive[m], conf) if m in naive else (np.nan, np.nan)
            out.append(dict(rule=name, metric=m, definition=definition, estimate=float(point[m]),
                            ci_lo=lo, ci_hi=hi, naive_lo=nlo, naive_hi=nhi,
                            n_undefined_draws=int(np.isnan(draws[m]).sum()),
                            n_clusters=len(t)))  # fmt: skip
    return pd.DataFrame(out)


def diff_report(tables, W, conf=0.95):
    """Paired cluster-bootstrap differences (rule - first rule) of every metric."""
    names = list(tables)
    ref = names[0]
    M0 = tables[ref][COLS].to_numpy(float)
    p0, d0 = metric_values(M0.sum(0)), metric_values(W @ M0)
    out = []
    for name in names[1:]:
        M = tables[name][COLS].to_numpy(float)
        p, d = metric_values(M.sum(0)), metric_values(W @ M)
        for m, definition in METRICS:
            lo, hi = percentile_ci(d[m] - d0[m], conf)
            out.append(dict(rule=name, reference=ref, metric=m, definition=definition,
                            diff=float(p[m] - p0[m]), ci_lo=lo, ci_hi=hi,
                            ci_excludes_0=bool(not np.isnan(lo) and (lo > 0 or hi < 0))))  # fmt: skip
    return pd.DataFrame(out)


def zero_event_report(tables, conf=0.95):
    """Counts and cluster-level bounds for false attendance, by category (see module doc)."""
    out = []
    for name, t in tables.items():
        cats = [
            ("known_absent", "(session, student) pairs", "ka_units", "ka_events"),
            ("unknown_people", "negative sessions (confirmations)", "neg_sessions", "unk_events"),
            ("wrong_identity", "present students (confirmed)", "tp", "wrong"),
        ]
        for cat, unit, ucol, ecol in cats:
            units, events = int(t[ucol].sum()), int(t[ecol].sum())
            if cat == "unknown_people":
                units = int(t["neg_sessions"].sum())
            elif cat == "wrong_identity":
                units = int(t["tp"].sum())
            at_risk = t[t[ucol] > 0]
            n_cl, k_cl = len(at_risk), int((at_risk[ecol] > 0).sum())
            out.append(dict(
                rule=name, category=cat, unit=unit, n_units=units, n_events=events,
                bound_unit="clusters with >=1 event", n_clusters=n_cl, n_clusters_with_event=k_cl,
                cluster_upper=upper_bound(k_cl, n_cl, conf),
                rule_of_three_clusters=rule_of_three(n_cl) if k_cl == 0 else np.nan,
                naive_upper_units_independence=upper_bound(events, units, conf),
            ))  # fmt: skip
    return pd.DataFrame(out)


def _correct_events(events):
    e = events[events["correct"] & events["ttc"].notna()]
    return e.set_index(["session", "identity"])


def ttc_paired(events_a, events_b, clusters_index, W, conf=0.95):
    """Median of (b - a) time to confirm on pairs correct in both rules, paired cluster bootstrap.

    Returns (summary dict, pairs DataFrame)."""
    a, b = _correct_events(events_a), _correct_events(events_b)
    both = a.join(b, lsuffix="_a", rsuffix="_b", how="inner")
    pairs = both.reset_index()[["session", "identity", "cluster_a", "ttc_a", "ttc_b"]]
    pairs = pairs.rename(columns={"cluster_a": "cluster"})
    pairs["diff"] = pairs["ttc_b"] - pairs["ttc_a"]
    if pairs.empty:
        return dict(n_pairs=0, median_a=np.nan, median_b=np.nan, median_diff=np.nan,
                    ci_lo=np.nan, ci_hi=np.nan, n_clusters_with_pairs=0), pairs  # fmt: skip
    pos = pd.Index(clusters_index).get_indexer(pairs["cluster"])
    d = pairs["diff"].to_numpy(float)
    meds = np.empty(len(W))
    for i, w in enumerate(W):
        rep = w[pos].astype(int)
        meds[i] = np.median(np.repeat(d, rep)) if rep.sum() else np.nan
    lo, hi = percentile_ci(meds, conf)
    return dict(n_pairs=len(pairs), median_a=float(pairs["ttc_a"].median()),
                median_b=float(pairs["ttc_b"].median()), median_diff=float(np.median(d)),
                ci_lo=lo, ci_hi=hi, n_clusters_with_pairs=int(pairs["cluster"].nunique())), pairs  # fmt: skip


def coverage_curve(events, tables_index, W, times, conf=0.95):
    """Share of present students correctly confirmed by each time, cluster-bootstrap CI.

    events: per-(session, identity) table of one rule. Missed students stay in the denominator."""
    ev = events[events["present"]]
    pos = pd.Index(tables_index).get_indexer(ev["cluster"])
    n = len(tables_index)
    den = np.bincount(pos, minlength=n).astype(float)
    ok = (ev["correct"] & ev["ttc"].notna()).to_numpy()
    num = np.zeros((n, len(times)))
    for p, t in zip(pos[ok], ev["ttc"].to_numpy(float)[ok]):
        num[p] += times >= t
    tot_den = den.sum()
    est = num.sum(0) / tot_den if tot_den else np.full(len(times), np.nan)
    d = (W @ num) / np.where(W @ den > 0, (W @ den), np.nan)[:, None]
    lo = np.array([percentile_ci(d[:, j], conf)[0] for j in range(len(times))])
    hi = np.array([percentile_ci(d[:, j], conf)[1] for j in range(len(times))])
    return pd.DataFrame(dict(time=times, coverage=est, ci_lo=lo, ci_hi=hi, n_present=int(tot_den)))


def analyze(
    replay, truth, specs, cluster_map=None, audit=None, n_boot=2000, conf=0.95, seed=0, n_times=101,
    cluster_by="session",
):
    """Runs all analyses; returns a dict of DataFrames (keys: metrics, diffs, zero_events, ttc,
    ttc_pairs, coverage). cluster_by "identity" resamples students (see rule_tables). specs = [(name, {replay column: value})], the first is the reference."""
    present, absent, clusters = read_truth(truth, cluster_map)
    aud = read_audit(audit)
    raw = {}
    for name, spec in specs:
        raw[name] = rule_tables(select_rows(replay, spec), name, present, absent, clusters, aud, cluster_by)
    tabs = _align([raw[n][0] for n in raw])
    tables = dict(zip(raw, tabs))
    idx = list(tabs[0].index)
    W = boot_weights(len(idx), n_boot, seed)
    res = dict(metrics=metrics_report(tables, W, conf), diffs=diff_report(tables, W, conf),
               zero_events=zero_event_report(tables, conf))  # fmt: skip
    names = list(raw)
    ttc_rows, pair_frames = [], []
    for name in names[1:]:
        summ, pairs = ttc_paired(raw[names[0]][1], raw[name][1], idx, W, conf)
        ttc_rows.append(dict(rule=name, reference=names[0], **summ))
        pairs.insert(0, "rule", name)
        pair_frames.append(pairs)
    res["ttc"] = pd.DataFrame(ttc_rows)
    res["ttc_pairs"] = pd.concat(pair_frames, ignore_index=True) if pair_frames else pd.DataFrame()
    tmax = max([e["ttc"].max() for _, e in raw.values() if e["ttc"].notna().any()] or [0.0])
    times = np.linspace(0.0, float(tmax), n_times)
    cov = []
    for name in names:
        c = coverage_curve(raw[name][1], idx, W, times, conf)
        c.insert(0, "rule", name)
        cov.append(c)
    res["coverage"] = pd.concat(cov, ignore_index=True)
    return res


def plot_coverage(cov, path):
    """Coverage-over-time plot, one line and CI band per rule."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4))
    for name, g in cov.groupby("rule", sort=False):
        ax.step(g["time"], g["coverage"], where="post", label=name)
        ax.fill_between(g["time"], g["ci_lo"], g["ci_hi"], step="post", alpha=0.2)
    ax.set_xlabel("time since session start (s)")
    ax.set_ylabel("present students correctly confirmed")
    ax.set_ylim(0, 1.02)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--replay", required=True)
    ap.add_argument("--truth", required=True)
    ap.add_argument("--cluster_map")
    ap.add_argument(
        "--cluster_by", choices=["session", "identity"], default="session",
        help="resampling unit: session (default, or --cluster_map / truth cluster) or the student",
    )
    ap.add_argument("--audit")
    ap.add_argument("--rule", action="append", required=True, help="name:key=value,... (repeat)")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--conf", type=float, default=0.95)
    ap.add_argument("--n_times", type=int, default=101, help="points of the coverage curve")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_dir", required=True)
    a = ap.parse_args(argv)
    rd = lambda p: pd.read_csv(p) if p else None  # noqa: E731
    res = analyze(
        rd(a.replay), rd(a.truth), [parse_spec(r) for r in a.rule], rd(a.cluster_map), rd(a.audit),
        a.n_boot, a.conf, a.seed, a.n_times, a.cluster_by,
    )  # fmt: skip
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for k, df in res.items():
        df.to_csv(out / f"{k}.csv", index=False)
    plot_coverage(res["coverage"], out / "coverage.png")
    print(res["metrics"].round(3).to_string(index=False))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
