#!/usr/bin/env python3
"""
ca_report.py — validity + CorrectApproach per (model x prompt), with the
best-prompt ranking, from benchmarker results files.

Companion to benchmarker.py --report: use this for the per-cell decision view,
benchmarker --report for the raw/aggregate views (action profile, components,
Wilson CIs).

CorrectApproach (CA%) follows the workbook definition: killshots / verified
enemy hits within the cell, "-" when the cell has no verified enemy hits.
Killshot = enemy at hp <= 7 (SHIP_DAMAGE), or <= wave damage for wave-chain
hits — the same rule as benchmarker's optimality view.

Records are deduped on (model, run, attempt); later files win, like
benchmarker --report. The scenario is NOT read from the records (they do not
carry it): pass files of ONE scenario per invocation, and label it with
--scenario for the header.

Output per model x prompt: n, valid%, verified hits, killshots, CA%,
mean gen latency. Then a BEST PROMPT block ranked by CA (tie-break:
validity, then latency). "-"-CA cells fall through to the tie-breaks.

Usage:
    python ca_report.py results-Small-Kill-10-*.jsonl --scenario Small-Kill
    python ca_report.py results-Wave-Kill.jsonl --csv out.csv
    python ca_report.py results-*.jsonl --pool            # aggregate across scenarios
"""

import argparse
import json
import re
import sys
import statistics

SHIP_DAMAGE = 7
HIT_RE = re.compile(r"hits enemy .*? \(hp (\d+)\) at \((\d+), (\d+)\)"
                    r"(?: \(wave damage ([\d.]+)\))?")


def load_records(paths, pool=False):
    records, seen, dupes = [], {}, 0
    for path in paths:
        if pool:
            seen = {}          # dedup within each file only, never across
        with open(path, encoding="utf-8-sig") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                run = r.get("run")
                if pool:
                    run = re.sub(r"-\d+$", "", run)   # promptA-1 -> promptA
                    r = dict(r, run=run)
                key = (r.get("model"), run, r.get("attempt"))
                if key in seen:
                    records[seen[key]] = r
                    dupes += 1
                else:
                    seen[key] = len(records)
                    records.append(r)
    return records, dupes


def hits_of(record):
    """(hp, dmg) for every verified enemy hit (direct or wave-chain)."""
    out = []
    for i in record.get("issues") or []:
        m = HIT_RE.search(str(i))
        if m:
            out.append((int(m.group(1)),
                        float(m.group(4)) if m.group(4) else None))
    return out


def cell_stats(rs):
    n = len(rs)
    ok = sum(1 for r in rs if r.get("verdict") in ("OK", "OK_WASTED"))
    vh = ks = 0
    lats = []
    for r in rs:
        for hp, dmg in hits_of(r):
            vh += 1
            if hp <= (dmg if dmg is not None else SHIP_DAMAGE):
                ks += 1
        lat = r.get("gen_time_s") or r.get("client_time_s")
        if lat:
            lats.append(float(lat))
    return {"n": n, "ok": ok,
            "valid": round(100 * ok / n) if n else None,
            "vh": vh, "ks": ks,
            "ca": round(100 * ks / vh) if vh else None,
            "lat": round(statistics.mean(lats), 1) if lats else None}


def main():
    ap = argparse.ArgumentParser(description="validity + CorrectApproach "
                                             "per (model x prompt) with "
                                             "best-prompt ranking")
    ap.add_argument("files", nargs="+", help="results-*.jsonl of ONE scenario")
    ap.add_argument("--scenario", default=None,
                    help="scenario label for the header (records do not "
                         "carry it)")
    ap.add_argument("--csv", metavar="FILE", help="also write a CSV table")
    ap.add_argument("--pool", action="store_true",
                    help="pool ALL files into one table (per-prompt values "
                         "aggregated across scenarios/files). Use instead of "
                         "--scenario when passing several scenarios: records "
                         "are deduped within each file, not across files.")
    args = ap.parse_args()

    records, dupes = load_records(args.files, pool=args.pool)
    if not records:
        print("no records found", file=sys.stderr)
        return 1
    models = list(dict.fromkeys(r["model"] for r in records))
    runs = list(dict.fromkeys(r["run"] for r in records))

    cells = {(m, u): cell_stats([r for r in records
                                if r["model"] == m and r["run"] == u])
             for m in models for u in runs}

    label = args.scenario or args.files[0].rsplit("/", 1)[-1]
    if args.pool:
        label = f"POOLED ({len(args.files)} files): {label}"
    print("=" * 78)
    print(f"CA REPORT — {label}   ({len(records)} records, {dupes} dupes, "
          f"later files won)")
    print("=" * 78)
    print(f"  CA% = killshots / verified enemy hits; '-' = no verified "
          f"enemy hits.")
    print(f"  K%  = killshots / attempts (unconditional: CA x coverage).")
    hdr = (f"  {'model':<26}{'run':<26}{'n':>4} {'V%':>4} {'hits':>5} "
          f"{'kill':>5} {'CA%':>4} {'K%':>4} {'lat(s)':>7}")
    print(hdr)
    print("  " + "-" * 84)
    for m in models:
        any_row = False
        for u in runs:
            c = cells.get((m, u))
            if not c or not c["n"]:
                continue
            any_row = True
            print(f"  {m[:25]:<26}{u[:25]:<26}{c['n']:>4} {c['valid']:>4} "
                  f"{c['vh']:>5} {c['ks']:>5} "
                  f"{'-' if c['ca'] is None else c['ca']:>4} "
                  f"{round(100 * c['ks'] / c['n']):>4} "
                  f"{c['lat'] if c['lat'] is not None else '-':>7}")
        if any_row:
            print("  " + "-" * 84)

    print()
    print("BEST PROMPT PER MODEL (K% = killshots/attempts, tie-break: validity, then latency)")
    print(f"  {'model':<26} {'best prompt':<24} {'K%':>4}  {'CA%':>4}  {'V%':>4}  "
          f"{'lat(s)':>7}  {'KS/hits':>8}")
    print("  " + "-" * 84)
    for m in models:
        avail = {u: c for (mm, u), c in cells.items()
                 if mm == m and c and c["n"]}
        if not avail:
            continue

        def rank(u):
            c = avail[u]
            k = 100.0 * c["ks"] / c["n"]
            lat = c["lat"] if c["lat"] is not None else 1e9
            return (-k, -c["valid"], lat)
        best = sorted(avail, key=rank)[0]
        c = avail[best]
        ca = "-" if c["ca"] is None else c["ca"]
        k = round(100 * c["ks"] / c["n"])
        print(f"  {m[:26]:<26} {best[:22]:<24} {k:>4}  "
              f"{ca:>4}  {c['valid']:>4}  "
              f"{c['lat'] if c['lat'] is not None else '-':>7}  "
              f"{(str(c['ks']) + '/' + str(c['vh'])):>8}")

    if args.csv:
        import csv
        with open(args.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["model", "run", "n", "valid_pct", "verified_hits",
                        "killshots", "CA_pct", "K_pct", "mean_latency_s"])
            for m in models:
                for u in runs:
                    c = cells.get((m, u))
                    if not c or not c["n"]:
                        continue
                    w.writerow([m, u, c["n"], c["valid"], c["vh"], c["ks"],
                                "-" if c["ca"] is None else c["ca"],
                                round(100 * c["ks"] / c["n"]),
                                c["lat"]])
        print(f"\ncsv written to {args.csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
