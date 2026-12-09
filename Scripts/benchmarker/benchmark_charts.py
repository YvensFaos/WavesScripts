#!/usr/bin/env python3
"""
benchmark_charts.py — generate charts from benchmarker results jsonl files.

Feeds on one or more results-*.jsonl files (one per scenario) and renders
the round-5 chart set: validity per model, model x scenario, the prompt
ablation, killshare (CorrectApproach), latency, failure anatomy and
model x prompt heatmaps. Scenario names are derived from the filenames
(results-Wave-Kill-20.jsonl -> "Wave-Kill") or set explicitly with
--names.

Usage:
  python3 benchmark_charts.py results-*.jsonl --view all
  python3 benchmark_charts.py results-*.jsonl --view validity
  python3 benchmark_charts.py results-*.jsonl --view prompt \\
      --models gemma4-26b:q6,qwen3.6:27b
  python3 benchmark_charts.py results-Wave-Kill-20.jsonl --view grid
  python3 benchmark_charts.py results-*.jsonl --view overview --out charts

Views:
  overview   summary cards text (no image): pooled valid/active/killshare
  validity   valid% and active% per model, pooled across scenarios
  scenario   valid% per model per scenario (grouped bars)
  prompt     valid% per prompt family, grouped by model (collapsed scenarios)
  grid       heatmap valid% (active% with --active) model x prompt,
             across all scenarios or one with --scenario
  killshare  CorrectApproach% (killshots / verified enemy hits) per model
             per scenario
  latency    average generation seconds per model per scenario
  failures   verdict breakdown per model (stacked bars)
  all        render every chart view

Options:
  --models     comma-separated filter (substring match, e.g. gemma,qwen)
  --scenarios  comma-separated filter of scenario names
  --prompts    comma-separated filter of prompt families (A, B, ...)
  --scenario   for the grid view: one scenario, default collapses all
  --active     for the grid view: show active% instead of valid%
  --names      comma-separated scenario names, one per input file
  --out DIR    output directory for PNGs (default: charts)
  --dpi        PNG resolution (default 150)
  --no-save    do not write PNGs, only print the text summaries
"""

import argparse
import json
import csv
import os
import re
import sys

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAVE_MPL = True
except ImportError:   # tables still print; charts need matplotlib on the host
    HAVE_MPL = False

PROMPT_FAMILIES = ["promptA", "promptB", "promptB-no-list", "promptC", "promptC-no-list"]
FAMILY_SHORT = {"promptA": "A", "promptB": "B", "promptB-no-list": "B-nol",
                "promptC": "C", "promptC-no-list": "C-nol"}
HIT_RE = re.compile(r"hits enemy .*? \(hp (\d+)\) at \((\d+), (\d+)\)")
SHIP_DAMAGE = 7   # enemy at hp <= 7 dies this turn (killshot)

VERDICT_COLORS = {"OK": "#4caf50", "INVALID_ATTACK": "#e53935", "INVALID_MOVE": "#fb8c00",
                  "INVALID_JSON": "#8e24aa", "TIMEOUT": "#3949ab", "SERVER_DOWN": "#37474f"}
SERIES_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
                 "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"]


# ---------------------------------------------------------------- data ----

def family_of(run):
    """promptB-3 -> promptB (prompt families are per-scenario suffixed)."""
    return re.sub(r"-\d+$", "", run)


def scenario_from_filename(path, index, names):
    if names and index < len(names):
        return names[index]
    base = os.path.basename(path)
    base = re.sub(r"\.jsonl$", "", base)
    base = re.sub(r"^[^-]+-[0-9a-f]{8}-", "", base)   # library-<hash>- upload prefix
    base = re.sub(r"^results-", "", base)
    base = re.sub(r"-\d+$", "", base)
    return base or f"scenario-{index + 1}"


def batch_label(paths):
    """Output sub-label from the input file names, so separate runs never mix.

    single file   -> its stem (results-Wave-Kill-20.jsonl -> results-Wave-Kill-20)
    several files -> longest common stem prefix trimmed to a dash boundary;
                     if that is empty/generic (e.g. 'results'), the shared
                     parent folder name is used, else 'batch'.
    """
    stems = [re.sub(r"\.jsonl$", "", os.path.basename(p)) for p in paths]
    if len(stems) == 1:
        return stems[0]
    pref = os.path.commonprefix(stems)
    pref = re.sub(r"[^-\w]*$", "", pref)
    pref = re.sub(r"[-_ ]+$", "", pref)
    if pref and pref.lower() not in ("results", "library", "run", "batch"):
        return pref
    dirs = {os.path.dirname(os.path.abspath(p)) or "." for p in paths}
    if len(dirs) == 1:
        name = os.path.basename(next(iter(dirs)))
        if name and name not in (".", ".."):
            return name
    return "batch"


def load_records(paths, names):
    """-> (records, scenarios, models). Each record gains 'scenario'.
    Dedupes on (scenario, model, run, attempt); later files win."""
    records, seen, dupes = [], {}, 0
    scenarios = []
    for i, path in enumerate(paths):
        try:
            with open(path, encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    r["scenario"] = scenario_from_filename(path, i, names)
                    if r["scenario"] not in scenarios:
                        scenarios.append(r["scenario"])
                    key = (r["scenario"], r.get("model"), r.get("run"), r.get("attempt"))
                    if key in seen:
                        records[seen[key]] = r
                        dupes += 1
                    else:
                        seen[key] = len(records)
                        records.append(r)
        except (OSError, json.JSONDecodeError) as exc:
            print(f"ERROR: cannot read '{path}': {exc}", file=sys.stderr)
            sys.exit(1)
    if dupes:
        print(f"(deduped {dupes} repeated scenario/model/run/attempt records)")
    models = list(dict.fromkeys(r["model"] for r in records))
    return records, scenarios, models


def filter_records(records, models_f, scenarios_f, prompts_f):
    out = records
    if scenarios_f:
        out = [r for r in out if r["scenario"] in scenarios_f]
    if models_f:
        out = [r for r in out if any(f in r["model"] for f in models_f)]
    if prompts_f:
        out = [r for r in out if family_of(r.get("run", "")) in prompts_f]
    return out


def pct(ok, n):
    return 100.0 * ok / n if n else 0.0


def valid_active(rs):
    n = len(rs)
    ok = sum(1 for r in rs if r["verdict"] == "OK")
    act = sum(1 for r in rs if r["verdict"] == "OK" and r.get("ok_kind") == "active")
    return pct(ok, n), pct(act, n), n


def enemy_hits(rs):
    """(verified enemy hits, killshots) parsed from stored issues."""
    verified = kill = 0
    for r in rs:
        for hp in HIT_RE.findall(" ; ".join(r.get("issues") or [])):
            verified += 1
            if int(hp[0]) <= SHIP_DAMAGE:
                kill += 1
    return verified, kill


def latency(rs):
    ts = [r.get("gen_time_s") for r in rs if r.get("gen_time_s")]
    return sum(ts) / len(ts) if ts else 0.0


# ---------------------------------------------------------------- charts --

def style_axis(ax, title, xlabel=None, ylabel=None):
    ax.set_title(title)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.grid(axis="x", alpha=0.3)
    ax.set_axisbelow(True)


def save_chart(fig, out_dir, name, dpi, no_save):
    if no_save:
        plt.close(fig)
        return None
    os.makedirs(out_dir, exist_ok=True)
    # prefix every file with the run label (the sub-folder name) so exported
    # PNGs stay unique when pulled into e.g. one Overleaf media folder
    label = os.path.basename(os.path.normpath(out_dir))
    fname = f"{name}.png" if not label or label == "." else f"{label}_{name}.png"
    path = os.path.join(out_dir, fname)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path


def save_csv(out_dir, name, header, rows, no_save):
    """Write the chart's underlying numbers as CSV (mirrors save_chart naming)."""
    if no_save:
        return None
    os.makedirs(out_dir, exist_ok=True)
    label = os.path.basename(os.path.normpath(out_dir))
    fname = f"{name}.csv" if not label or label == "." else f"{label}_{name}.csv"
    path = os.path.join(out_dir, fname)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    return path


def chart_validity(records, models, scenarios, args):
    labels, valids, actives, ns = [], [], [], []
    print("\n== VALIDITY / ACTIVE per model (all scenarios pooled) ==")
    print(f"{'model':<26}{'n':>5}{'valid%':>9}{'active%':>9}")
    for m in models:
        rs = [r for r in records if r["model"] == m]
        v, a, n = valid_active(rs)
        labels.append(m)
        valids.append(v)
        actives.append(a)
        ns.append(n)
        print(f"{m:<26}{n:>5}{v:>8.1f}%{a:>8.1f}%")
    paths = [save_csv(args.out, "validity-per-model",
                      ["model", "n", "valid_pct", "active_pct"],
                      zip(labels, ns, valids, actives), args.no_save)]
    y = range(len(labels))
    if not HAVE_MPL:
        return paths
    fig, ax = plt.subplots(figsize=(9, max(3.5, 0.55 * len(labels))))
    ax.barh([i + 0.2 for i in y], valids, height=0.4, color=SERIES_COLORS[0], label="valid %")
    ax.barh([i - 0.2 for i in y], actives, height=0.4, color=SERIES_COLORS[1], label="active %")
    ax.set_yticks(list(y))
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 105)
    style_axis(ax, "Valid and active answers per model", "percent of answers")
    ax.legend(loc="lower right")
    return paths + [save_chart(fig, args.out, "validity-per-model", args.dpi, args.no_save)]


def chart_scenario(records, models, scenarios, args):
    print("\n== VALID% per model x scenario ==")
    print(f"{'model':<26}" + "".join(f"{s[:10]:>12}" for s in scenarios))
    matrix = {}
    for m in models:
        matrix[m] = [valid_active([r for r in records
                                   if r["model"] == m and r["scenario"] == s])[0]
                     for s in scenarios]
        print(f"{m:<26}" + "".join(f"{v:>11.0f}%" for v in matrix[m]))
    paths = [save_csv(args.out, "validity-per-scenario",
                      ["model"] + scenarios,
                      [[m] + matrix[m] for m in models], args.no_save)]
    if not HAVE_MPL:
        return paths
    fig, ax = plt.subplots(figsize=(11, 5))
    width = 0.8 / max(1, len(scenarios))
    for si, s in enumerate(scenarios):
        ax.bar([i - 0.4 + width * (si + 0.5) for i in range(len(models))],
               [matrix[m][si] for m in models],
               width=width, color=SERIES_COLORS[si % len(SERIES_COLORS)], label=s)
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels(models, rotation=30, ha="right")
    ax.set_ylim(0, 105)
    style_axis(ax, "Valid answers per model per scenario", "valid %")
    ax.legend(title="scenario")
    return paths + [save_chart(fig, args.out, "validity-per-scenario", args.dpi, args.no_save)]


def chart_prompt(records, models, scenarios, args):
    fams = [f for f in PROMPT_FAMILIES
            if any(family_of(r.get("run", "")) == f for r in records)]
    print("\n== VALID% per prompt family (scenarios collapsed) ==")
    print(f"{'model':<26}" + "".join(f"{FAMILY_SHORT[f]:>9}" for f in fams))
    matrix = {}
    for m in models:
        matrix[m] = [valid_active([r for r in records if r["model"] == m
                                   and family_of(r.get("run", "")) == f])[0] for f in fams]
        print(f"{m:<26}" + "".join(f"{v:>8.0f}%" for v in matrix[m]))
    paths = [save_csv(args.out, "validity-per-prompt",
                      ["model"] + fams,
                      [[m] + matrix[m] for m in models], args.no_save)]
    if not HAVE_MPL:
        return paths
    fig, ax = plt.subplots(figsize=(11, 5))
    width = 0.8 / max(1, len(fams))
    for fi, f in enumerate(fams):
        ax.bar([i - 0.4 + width * (fi + 0.5) for i in range(len(models))],
               [matrix[m][fi] for m in models],
               width=width, color=SERIES_COLORS[fi % len(SERIES_COLORS)], label=FAMILY_SHORT[f])
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels(models, rotation=30, ha="right")
    ax.set_ylim(0, 105)
    style_axis(ax, "Valid answers per prompt family (all scenarios)", "valid %")
    ax.legend(title="prompt")
    return paths + [save_chart(fig, args.out, "validity-per-prompt", args.dpi, args.no_save)]


def chart_grid(records, models, scenarios, args):
    fams = [f for f in PROMPT_FAMILIES
            if any(family_of(r.get("run", "")) == f for r in records)]
    scen = args.scenario
    metric = "active %" if args.active else "valid %"
    pool = [r for r in records if r["scenario"] == scen] if scen else records
    print(f"\n== {metric.upper()} heatmap model x prompt "
          f"({'scenario: ' + scen if scen else 'scenarios collapsed'}) ==")
    print(f"{'model':<26}" + "".join(f"{FAMILY_SHORT[f]:>9}" for f in fams))
    grid, annot = [], []
    for m in models:
        row, arow = [], []
        for f in fams:
            rs = [r for r in pool if r["model"] == m and family_of(r.get("run", "")) == f]
            v, a, n = valid_active(rs)
            val = a if args.active else v
            row.append(val)
            arow.append(f"{val:.0f}" if n else "-")
        grid.append(row)
        annot.append(arow)
        print(f"{m:<26}" + "".join(f"{c:>9}" for c in arow))
    name = f"grid-{'active' if args.active else 'valid'}" + (f"-{scen}" if scen else "")
    paths = [save_csv(args.out, name,
                      ["model"] + fams,
                      [[m] + grid[i] for i, m in enumerate(models)], args.no_save)]
    if not HAVE_MPL:
        return paths
    fig, ax = plt.subplots(figsize=(9, max(3, 0.6 * len(models))))
    im = ax.imshow(grid, cmap="RdYlGn", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(len(fams)))
    ax.set_xticklabels([FAMILY_SHORT[f] for f in fams])
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels(models)
    for i in range(len(models)):
        for j in range(len(fams)):
            ax.text(j, i, annot[i][j], ha="center", va="center", fontsize=9)
    title = f"{metric} — model x prompt" + (f" ({scen})" if scen else "")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, shrink=0.8)
    return paths + [save_chart(fig, args.out, name, args.dpi, args.no_save)]


def chart_killshare(records, models, scenarios, args):
    print("\n== CorrectApproach% (killshots / verified enemy hits) ==")
    print(f"{'model':<26}" + "".join(f"{s[:10]:>12}" for s in scenarios) + f"{'pooled':>18}")
    matrix = {}
    raw = {}
    for m in models:
        cells, row = [], []
        raw[m] = []
        for s in scenarios:
            v, k = enemy_hits([r for r in records
                               if r["model"] == m and r["scenario"] == s])
            pctv = 100.0 * k / v if v else None
            matrix[(m, s)] = pctv or 0.0
            row.append(f"{pctv:.0f}%" if pctv is not None else "-")
            cells.append(pctv)
            raw[m].append((v, k))
        v, k = enemy_hits([r for r in records if r["model"] == m])
        pooled = f"{100.0 * k / v:.0f}% ({k}/{v})" if v else "-"
        print(f"{m:<26}" + "".join(f"{c:>12}" for c in row) + f"{pooled:>18}")
        raw[m].append((v, k))
    csv_rows = [[m] + sum(([vk[1], vk[0]] for vk in raw[m][:-1]), [])
                + [raw[m][-1][1], raw[m][-1][0]] for m in models]
    paths = [save_csv(args.out, "killshare-per-model",
                      ["model"] + sum(([f"killshots_{s}", f"hits_{s}"] for s in scenarios), [])
                      + ["killshots_pooled", "hits_pooled"], csv_rows, args.no_save)]
    if not HAVE_MPL:
        return paths
    fig, ax = plt.subplots(figsize=(11, 5))
    width = 0.8 / max(1, len(scenarios))
    for si, s in enumerate(scenarios):
        ax.bar([i - 0.4 + width * (si + 0.5) for i in range(len(models))],
               [matrix[(m, s)] for m in models],
               width=width, color=SERIES_COLORS[si % len(SERIES_COLORS)], label=s)
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels(models, rotation=30, ha="right")
    ax.set_ylim(0, 105)
    style_axis(ax, "CorrectApproach: killshots / verified enemy hits per scenario", "%")
    ax.legend(title="scenario")
    return paths + [save_chart(fig, args.out, "killshare-per-model", args.dpi, args.no_save)]


def chart_latency(records, models, scenarios, args):
    print("\n== LATENCY (average generation seconds per answer) ==")
    print(f"{'model':<26}" + "".join(f"{s[:10]:>12}" for s in scenarios))
    matrix = {}
    for m in models:
        matrix[m] = [latency([r for r in records
                              if r["model"] == m and r["scenario"] == s])
                     for s in scenarios]
        print(f"{m:<26}" + "".join(f"{v:>11.1f}s" for v in matrix[m]))
    paths = [save_csv(args.out, "latency-per-model",
                      ["model"] + scenarios,
                      [[m] + matrix[m] for m in models], args.no_save)]
    if not HAVE_MPL:
        return paths
    fig, ax = plt.subplots(figsize=(11, 5))
    width = 0.8 / max(1, len(scenarios))
    for si, s in enumerate(scenarios):
        ax.bar([i - 0.4 + width * (si + 0.5) for i in range(len(models))],
               [matrix[m][si] for m in models],
               width=width, color=SERIES_COLORS[si % len(SERIES_COLORS)], label=s)
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels(models, rotation=30, ha="right")
    style_axis(ax, "Average generation time per answer", "seconds")
    ax.legend(title="scenario")
    return paths + [save_chart(fig, args.out, "latency-per-model", args.dpi, args.no_save)]


def chart_failures(records, models, scenarios, args):
    verdicts = ["OK", "INVALID_ATTACK", "INVALID_MOVE", "INVALID_JSON", "TIMEOUT", "SERVER_DOWN"]
    print("\n== VERDICT BREAKDOWN per model ==")
    counts = {}
    for m in models:
        rs = [r for r in records if r["model"] == m]
        c = {v: sum(1 for r in rs if r["verdict"] == v) for v in verdicts}
        c["other"] = len(rs) - sum(c.values())
        counts[m] = c
        print(f"{m:<26}" + "  ".join(f"{k}={v}" for k, v in c.items() if v))
    all_keys = verdicts + ["other"]
    paths = [save_csv(args.out, "verdict-breakdown",
                      ["model"] + all_keys,
                      [[m] + [counts[m][k] for k in all_keys] for m in models],
                      args.no_save)]
    if not HAVE_MPL:
        return paths
    fig, ax = plt.subplots(figsize=(11, 5))
    bottoms = [0.0] * len(models)
    for vi, v in enumerate(all_keys):
        vals = [100.0 * counts[m][v] / sum(counts[m].values()) for m in models]
        ax.bar(models, vals, bottom=bottoms,
               color=VERDICT_COLORS.get(v, "#bdbdbd"), label=v)
        bottoms = [b + val for b, val in zip(bottoms, vals)]
    ax.set_xticklabels(models, rotation=30, ha="right")
    style_axis(ax, "Verdict breakdown per model", "percent of answers")
    ax.legend(loc="upper left", fontsize=8)
    return paths + [save_chart(fig, args.out, "verdict-breakdown", args.dpi, args.no_save)]


def view_overview(records, models, scenarios, args):
    n = len(records)
    v, a, _ = valid_active(records)
    verified, kill = enemy_hits(records)
    ally = sum(1 for r in records
               if any("ALLY FIRE" in i for i in (r.get("issues") or [])))
    print("=" * 60)
    print("BENCHMARK OVERVIEW")
    print("=" * 60)
    print(f"records:            {n}")
    print(f"scenarios:          {', '.join(scenarios)}")
    print(f"models:             {len(models)}")
    print(f"valid:              {v:.1f}%")
    print(f"active:             {a:.1f}%")
    if verified:
        print(f"verified enemy hits: {verified} | killshots: {kill} "
              f"({100.0 * kill / verified:.1f}% CorrectApproach)")
    print(f"ally-fire answers:  {ally}")
    correct = f"{100.0 * kill / verified:.1f}" if verified else ""
    return save_csv(args.out, "overview", ["metric", "value"], [
        ["records", n],
        ["scenarios", "; ".join(scenarios)],
        ["models", len(models)],
        ["valid_pct", f"{v:.1f}"],
        ["active_pct", f"{a:.1f}"],
        ["verified_enemy_hits", verified],
        ["killshots", kill],
        ["correct_approach_pct", correct],
        ["ally_fire_answers", ally],
    ], args.no_save)


CHARTS = {"validity": chart_validity, "scenario": chart_scenario, "prompt": chart_prompt,
          "grid": chart_grid, "killshare": chart_killshare, "latency": chart_latency,
          "failures": chart_failures}


# ------------------------------------------------------------------ main --

def main():
    ap = argparse.ArgumentParser(
        description="Generate charts from benchmarker results jsonl files.",
        epilog="Views: " + ", ".join(list(CHARTS) + ["overview", "all"]))
    ap.add_argument("files", nargs="+", metavar="JSONL",
                    help="results jsonl files, one per scenario")
    ap.add_argument("--view", default="all",
                    help="validity | scenario | prompt | grid | killshare | latency | "
                         "failures | overview | all (default all)")
    ap.add_argument("--models", default=None,
                    help="comma-separated substrings to filter models")
    ap.add_argument("--scenarios", default=None,
                    help="comma-separated scenario names to keep")
    ap.add_argument("--prompts", default=None,
                    help="comma-separated prompt families to keep (A, B-no-list, ...)")
    ap.add_argument("--scenario", default=None,
                    help="grid view: restrict to one scenario (default collapses all)")
    ap.add_argument("--active", action="store_true",
                    help="grid view: show active%% instead of valid%%")
    ap.add_argument("--names", default=None,
                    help="comma-separated scenario names, one per input file")
    ap.add_argument("--out", default="charts",
                    help="output directory for PNGs (default charts); each run "
                         "writes to a sub-folder named after the input files")
    ap.add_argument("--label", default=None,
                    help="override the output sub-folder name (default: derived "
                         "from the input file names)")
    ap.add_argument("--dpi", type=int, default=150, help="PNG resolution (default 150)")
    ap.add_argument("--no-save", action="store_true",
                    help="print tables only, write no PNGs or CSVs")
    args = ap.parse_args()

    if not HAVE_MPL:
        print("NOTE: matplotlib not found - writing tables and CSVs only "
              "(install matplotlib for PNG charts).")

    label = args.label or batch_label(args.files)
    args.out = os.path.join(args.out, label)
    records, scenarios, models = load_records(
        args.files, args.names.split(",") if args.names else None)
    models_f = [m.strip() for m in args.models.split(",")] if args.models else None
    scen_f = [s.strip() for s in args.scenarios.split(",")] if args.scenarios else None
    fams_f = None
    if args.prompts:
        fams_f = []
        for p in args.prompts.split(","):
            p = p.strip()
            fams_f.append(p if p.startswith("prompt") else f"prompt{p}")
    records = filter_records(records, models_f, scen_f, fams_f)
    if not records:
        print("ERROR: no records left after the filters.", file=sys.stderr)
        return 1
    models = [m for m in models if any(r["model"] == m for r in records)]
    scenarios = [s for s in scenarios if any(r["scenario"] == s for r in records)]
    print(f"input files: {', '.join(os.path.basename(f) for f in args.files)}")
    print(f"output folder: {args.out}")
    print(f"loaded {len(records)} records | {len(models)} models | "
          f"scenarios: {', '.join(scenarios)}")

    views = list(CHARTS) + ["overview"] if args.view == "all" else [args.view]
    written = []
    for view in views:
        if view == "overview":
            path = view_overview(records, models, scenarios, args)
            if path:
                written.append(path)
            continue
        if view not in CHARTS:
            print(f"ERROR: unknown view '{view}'.", file=sys.stderr)
            return 1
        written.extend(p for p in CHARTS[view](records, models, scenarios, args) or [] if p)
    if written:
        print("\nwrote:")
        for p in written:
            print(f"  {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())