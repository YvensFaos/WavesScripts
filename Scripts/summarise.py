
#!/usr/bin/env python3
"""
Console summariser for compiled battle JSONL files.

Usage:
    python summarise.py battles.jsonl
    python summarise.py battles.jsonl --map BaseBattlegroundScene
    python summarise.py battles.jsonl --model phi3
    python summarise.py battles.jsonl --view wins
"""

import argparse
import json
import math
import sys
import statistics
from collections import Counter, defaultdict
from datetime import datetime

# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_battles(path):
    battles = []
    with open(path, "r", encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                battles.append(json.loads(line))
            except json.JSONDecodeError as exc:
                print(f"[warn] skipping line {line_no}: {exc}", file=sys.stderr)
    return battles


# ---------------------------------------------------------------------------
# Flattening
# ---------------------------------------------------------------------------

def human_records(battles):
    """One record per battle with a Human faction, from the Human's POV."""
    out = []
    for b in battles:
        s = b.get("summary", {})
        roles = s.get("faction_roles", {}) or {}
        human_side = next(
            (f for f, r in roles.items() if r == "Human"), None
        )
        if not human_side:
            continue

        opponent_side = next((f for f in roles if f != human_side), None)
        winner_side = s.get("winner_side")
        is_draw = bool(s.get("is_draw"))
        won = bool(winner_side and winner_side == human_side)

        rs = (s.get("decision_stats_by_faction", {}) or {}).get(human_side, {}) or {}
        invalid_dict = (s.get("invalid_by_faction", {}) or {}).get(human_side, {}) or {}
        invalid_total = sum(invalid_dict.values())

        # --- quality metrics ---
        my_side = human_side  # or llm_side in llm_records
        enemy = opponent_side
        fleet = s.get("fleet_sizes") or {}
        enemy_ships = fleet.get(enemy, 0) if enemy else 0
        enemy_hp = 15 * enemy_ships

        dmg_dealt = (s.get("damage_dealt_actual_by_faction") or {}).get(my_side, 0)
        dmg_taken = (s.get("damage_taken_by_faction") or {}).get(my_side, 0)
        kills = (s.get("kills_by_faction") or {}).get(my_side, 0)
        deaths = (s.get("deaths_by_faction") or {}).get(my_side, 0)

        combat_score = min(1.0, dmg_dealt / enemy_hp) if enemy_hp else 0.0
        damage_efficiency = (dmg_dealt / (dmg_dealt + dmg_taken)) if (dmg_dealt + dmg_taken) > 0 else 0.5
        kill_ratio = (kills / (kills + deaths)) if (kills + deaths) > 0 else 0.5

        my_ships = (s.get("fleet_sizes") or {}).get(my_side, 0)
        my_deaths = (s.get("deaths_by_faction") or {}).get(my_side, 0)
        survival_rate = ((my_ships - my_deaths) / my_ships) if my_ships else 0.0

        # --- activity / validity metrics ---
        ft = max(1, s.get("final_turn") or 1)
        attacks_total  = (s.get("attacks_by_faction")  or {}).get(my_side, 0)
        commands_total = (s.get("commands_by_faction") or {}).get(my_side, 0)
        invalid_inner  = (s.get("invalid_by_faction")  or {}).get(my_side, {}) or {}
        invalid_count  = sum(invalid_inner.values())

        attacks_per_turn = attacks_total / ft
        invalid_rate     = (
            invalid_count / max(1, commands_total + invalid_count)
        )

        # Turn of first kill by my side (None if no kills)
        kills_list = s.get("kills") or []
        my_kill_turns = [
            k["turn"] for k in kills_list
            if k.get("killer_faction") == my_side and k.get("turn") is not None
        ]
        turns_to_first_kill = min(my_kill_turns) if my_kill_turns else None

        out.append({
            "source": b.get("source_file"),
            "map": s.get("map"),
            "player_id": s.get("player_id"),
            "session_id": s.get("session_id"),
            "level_goal": s.get("level_goal"),
            "level_type": s.get("level_type"),
            "matchup_type": s.get("matchup_type"),
            "human_side": human_side,
            "opponent_side": opponent_side,
            "opponent_role": roles.get(opponent_side) if opponent_side else None,
            "opponent_model": (s.get("faction_models") or {}).get(opponent_side) if opponent_side else None,
            "opponent_variant": (s.get("faction_variants") or {}).get(opponent_side) if opponent_side else None,
            "opponent_variant_name": (s.get("faction_variant_names") or {}).get(opponent_side) if opponent_side else None,
            "winner_side": winner_side,
            "won": won,
            "is_draw": is_draw,
            "win_reason": s.get("win_reason"),
            "final_turn": s.get("final_turn"),
            "battle_duration": s.get("battle_duration"),
            "real_duration_s": s.get("real_duration_s"),
            "response_count": rs.get("count", 0),
            "response_mean": rs.get("mean"),
            "response_times": (
                (s.get("human_commit_times") or {}).get(human_side, []) or []
            ),
            "invalid_total": invalid_total,
            "invalid_by_type": dict(invalid_inner),
            "damage_dealt": (s.get("damage_dealt_actual_by_faction") or {}).get(human_side, 0),
            "damage_taken": (s.get("damage_taken_by_faction") or {}).get(human_side, 0),
            "off_turn_commit_count": sum(
                1 for c in (s.get("human_off_turn_commits") or [])
                if c.get("human_faction") == human_side
            ),
            "extra_text_raw": s.get("extra_text_raw"),
            "session_tag": s.get("session_tag"),
            # First-mover from the Human's point of view. In human battles
            # the parser's first_mover_faction refers to whichever faction
            # (Human or AU) moved first; llm_played_first is not meaningful
            # here. None if the parsed JSONL predates first_mover_faction.
            "human_played_first": (
                (s.get("first_mover_faction") == human_side)
                if s.get("first_mover_faction") else None
            ),
            # Present so that LLM-oriented views do not KeyError when
            # --human-only substitutes human records for LLM records.
            "model": None,
            "prompt": None,
            "human_metrics": (s.get("human_metrics") or {}).get(human_side, {}),
            "turn_summaries": _filter_filler_turns(
                s.get("turn_summaries") or [], human_side
            ),
            "turn_durations_s": s.get("turn_durations_s") or {},
            "turn_setup_snapshots": {
                int(k): v for k, v in (s.get("turn_setup_snapshots") or {}).items()
            },
            "kills": kills,
            "deaths": deaths,
            "enemy_ships": enemy_ships,
            "enemy_hp": enemy_hp,
            "combat_score": combat_score,
            "damage_efficiency": damage_efficiency,
            "kill_ratio": kill_ratio,
            "survival_rate": survival_rate,
            "distinct_targets": (s.get("distinct_targets_by_faction") or {}).get(my_side, 0),
            "attacks_per_target": (s.get("attacks_per_target_by_faction") or {}).get(my_side, 0.0),
            "top_target_share": (s.get("top_target_share_by_faction") or {}).get(my_side, 0.0),
            "enemy_attacks": (s.get("enemy_attacks_by_faction") or {}).get(my_side, 0),
            "attacks_per_kill": (s.get("attacks_per_kill_by_faction") or {}).get(my_side, None),
            "attacks_total": attacks_total,
            "commands_total": commands_total,
            "attacks_per_turn": attacks_per_turn,
            "invalid_rate": invalid_rate,
            "turns_to_first_kill": turns_to_first_kill,
        })
    return out

def llm_records(battles):
    """One record per battle in which an LLM participated, from the LLM's POV."""
    out = []
    for b in battles:
        s = b.get("summary", {})
        llm_side = s.get("llm_side")
        if not llm_side:
            continue

        roles = s.get("faction_roles", {}) or {}
        models = s.get("faction_models", {}) or {}
        prompts = s.get("faction_prompts", {}) or {}
        variants = s.get("faction_variants", {}) or {}
        variant_names = s.get("faction_variant_names", {}) or {}

        opponent_side = next((f for f in roles if f != llm_side), None)

        winner_side = s.get("winner_side")
        is_draw = bool(s.get("is_draw"))
        won = bool(winner_side and winner_side == llm_side)

        rs = (s.get("decision_stats_by_faction", {}) or {}).get(llm_side, {}) or {}
        wave_attacks = (s.get("wave_attacks_by_faction", {}) or {}).get(llm_side, 0)
        invalid_dict = (s.get("invalid_by_faction", {}) or {}).get(llm_side, {}) or {}
        invalid_total = sum(invalid_dict.values())
        damage_dealt = (s.get("damage_dealt_actual_by_faction", {}) or {}).get(llm_side, 0)
        damage_taken = (s.get("damage_taken_by_faction", {}) or {}).get(llm_side, 0)

        # --- quality metrics ---
        my_side = llm_side  # or llm_side in llm_records
        enemy = opponent_side
        fleet = s.get("fleet_sizes") or {}
        enemy_ships = fleet.get(enemy, 0) if enemy else 0
        # TODO(game_parser schema >= 1.1.0 + Unity): enemy HP is hardcoded to
        # 15 per ship. Once INFO emits per-actor "maxHealth" and game_parser
        # stores it, replace this with the real total enemy max HP
        # (Targets are 5 HP; ships are 15 today, but nothing enforces it).
        enemy_hp = 15 * enemy_ships

        # TODO: this quality-metric block is a near-duplicate of the one in
        # human_records() (same combat_score/damage_efficiency/kill_ratio/
        # survival code). Extract a shared _extract_quality(summary, my_side,
        # enemy_side) helper to keep human and LLM views from drifting apart
        # when new metrics are added.

        dmg_dealt = (s.get("damage_dealt_actual_by_faction") or {}).get(my_side, 0)
        dmg_taken = (s.get("damage_taken_by_faction") or {}).get(my_side, 0)
        kills = (s.get("kills_by_faction") or {}).get(my_side, 0)
        deaths = (s.get("deaths_by_faction") or {}).get(my_side, 0)

        combat_score = min(1.0, dmg_dealt / enemy_hp) if enemy_hp else 0.0
        damage_efficiency = (dmg_dealt / (dmg_dealt + dmg_taken)) if (dmg_dealt + dmg_taken) > 0 else 0.5
        kill_ratio = (kills / (kills + deaths)) if (kills + deaths) > 0 else 0.5

        my_ships = (s.get("fleet_sizes") or {}).get(my_side, 0)
        my_deaths = (s.get("deaths_by_faction") or {}).get(my_side, 0)
        survival_rate = ((my_ships - my_deaths) / my_ships) if my_ships else 0.0

        # --- activity / validity metrics ---
        ft = max(1, s.get("final_turn") or 1)
        attacks_total  = (s.get("attacks_by_faction")  or {}).get(my_side, 0)
        commands_total = (s.get("commands_by_faction") or {}).get(my_side, 0)
        invalid_inner  = (s.get("invalid_by_faction")  or {}).get(my_side, {}) or {}
        invalid_count  = sum(invalid_inner.values())

        attacks_per_turn = attacks_total / ft
        invalid_rate     = (
            invalid_count / max(1, commands_total + invalid_count)
        )

        # Turn of first kill by my side (None if no kills)
        kills_list = s.get("kills") or []
        my_kill_turns = [
            k["turn"] for k in kills_list
            if k.get("killer_faction") == my_side and k.get("turn") is not None
        ]
        turns_to_first_kill = min(my_kill_turns) if my_kill_turns else None

        out.append({
            "source": b.get("source_file"),
            "map": s.get("map"),
            "scenario_shape": s.get("scenario_shape"),
            "matchup_type": s.get("matchup_type"),
            "llm_side": llm_side,
            # NEW (game_parser schema >= 1.1.0): first-mover context.
            # None on JSONLs compiled with older game_parser versions —
            # re-run batch_parse.py to populate them.
            # TODO(human_records): mirror the same fields there (as
            # "played_first") when a human-first-mover analysis is needed.
            "first_mover_faction": s.get("first_mover_faction"),
            "llm_played_first": s.get("llm_played_first"),
            "model": models.get(llm_side),
            "prompt": prompts.get(llm_side),
            "opponent_side": opponent_side,
            "opponent_role": roles.get(opponent_side) if opponent_side else None,
            "opponent_model": models.get(opponent_side) if opponent_side else None,
            "opponent_variant": variants.get(opponent_side) if opponent_side else None,
            "opponent_variant_name": variant_names.get(opponent_side) if opponent_side else None,
            "llm_variant": variants.get(llm_side),
            "winner_side": winner_side,
            "won": won,
            "is_draw": is_draw,
            "win_reason": s.get("win_reason"),
            "final_turn": s.get("final_turn"),
            "battle_duration": s.get("battle_duration"),
            "response_count": rs.get("count", 0),
            "response_mean": rs.get("mean"),
            "response_min": rs.get("min"),
            "response_max": rs.get("max"),
            "response_stdev": rs.get("stdev"),
            "response_times": (
                    (s.get("response_times_by_faction", {}) or {}).get(llm_side, [])
                    or []
            ),
            "wave_attacks": wave_attacks,
            "invalid_total": invalid_total,
            "invalid_by_type": dict(invalid_inner),
            "damage_dealt": damage_dealt,
            "damage_taken": damage_taken,
            "kills": kills,
            "deaths": deaths,
            "enemy_ships": enemy_ships,
            "enemy_hp": enemy_hp,
            "combat_score": combat_score,
            "damage_efficiency": damage_efficiency,
            "kill_ratio": kill_ratio,
            "survival_rate": survival_rate,
            "distinct_targets": (s.get("distinct_targets_by_faction") or {}).get(my_side, 0),
            "attacks_per_target": (s.get("attacks_per_target_by_faction") or {}).get(my_side, 0.0),
            "top_target_share": (s.get("top_target_share_by_faction") or {}).get(my_side, 0.0),
            "enemy_attacks": (s.get("enemy_attacks_by_faction") or {}).get(my_side, 0),
            "attacks_per_kill": (s.get("attacks_per_kill_by_faction") or {}).get(my_side, None),
            "attacks_total": attacks_total,
            "commands_total": commands_total,
            "attacks_per_turn": attacks_per_turn,
            "invalid_rate": invalid_rate,
            "turns_to_first_kill": turns_to_first_kill,
        })
    return out


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

def fmt_row(cols, widths):
    return "  ".join(str(c).ljust(w) for c, w in zip(cols, widths))

def percentile(sorted_vals, p):
    """Linear-interpolated percentile. p in [0, 1]."""
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    k = (len(sorted_vals) - 1) * p
    f = int(k)
    c = min(f + 1, len(sorted_vals) - 1)
    return sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f)


def compute_timing_stats(values):
    """Full + P95 + trimmed stats for a list of response times."""
    if not values:
        return {
            "count": 0,
            "min": 0.0, "max": 0.0, "mean": 0.0, "stdev": 0.0,
            "p95": 0.0,
            "trimmed_count": 0,
            "trimmed_min": 0.0, "trimmed_max": 0.0,
            "trimmed_mean": 0.0, "trimmed_stdev": 0.0,
        }

    sorted_vals = sorted(values)
    n = len(sorted_vals)
    p95 = percentile(sorted_vals, 0.95)

    # Keep values <= p95; drops roughly the worst 5%
    trimmed = [v for v in sorted_vals if v <= p95]
    if not trimmed:
        trimmed = sorted_vals[:]

    p05 = percentile(sorted_vals, 0.05)
    middle = [v for v in sorted_vals if p05 <= v <= p95]
    if not middle:
        middle = sorted_vals[:]

    return {
        "count": n,
        "min": float(sorted_vals[0]),
        "max": float(sorted_vals[-1]),
        "mean": statistics.fmean(sorted_vals),
        "stdev": statistics.pstdev(sorted_vals) if n > 1 else 0.0,
        "p95": p95,
        "median": statistics.median(sorted_vals),
        "trimmed_count": len(trimmed),
        "trimmed_min": float(trimmed[0]),
        "trimmed_max": float(trimmed[-1]),
        "trimmed_mean": statistics.fmean(trimmed),
        "trimmed_stdev": statistics.pstdev(trimmed) if len(trimmed) > 1 else 0.0,
        "middle_90_count": len(middle),
        "middle_90_min": float(middle[0]),
        "middle_90_max": float(middle[-1]),
        "middle_90_mean": statistics.fmean(middle),
        "middle_90_stdev": (
            statistics.pstdev(middle) if len(middle) > 1 else 0.0
        ),
    }

def fmt_table(headers, rows, aligns=None):
    """Simple fixed-width table."""
    if not rows:
        print("  (no rows)")
        return

    # Column widths
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(str(cell)))

    aligns = aligns or ["<"] * len(headers)

    def fmt_cell(cell, width, align):
        s = str(cell)
        return s.rjust(width) if align == ">" else s.ljust(width)

    # Header
    header_line = "  ".join(
        fmt_cell(h, w, "<") for h, w in zip(headers, widths)
    )
    print("  " + header_line)
    print("  " + "  ".join("-" * w for w in widths))

    # Rows
    for row in rows:
        line = "  ".join(
            fmt_cell(c, w, a) for c, w, a in zip(row, widths, aligns)
        )
        print("  " + line)

def pct(num, denom):
    if not denom:
        return "—"
    return f"{100 * num / denom:.1f}%"

def wilson_interval(n, wins, z=1.96):
    """95% Wilson score interval for a proportion. Returns (lower, upper)."""
    if n <= 0:
        return (0.0, 1.0)
    p = wins / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))

def pearson_r(xs, ys):
    """Pearson correlation coefficient. Returns None if degenerate."""
    n = len(xs)
    if n < 3 or len(ys) != n:
        return None
    mx = statistics.fmean(xs)
    my = statistics.fmean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    denom = math.sqrt(
        sum((x - mx) ** 2 for x in xs) *
        sum((y - my) ** 2 for y in ys)
    )
    return (num / denom) if denom > 0 else None

def fmt_ci(wins, total):
    """Format a Wilson CI as 'lo-hi' in percentage points, e.g. '30.4-59.3'."""
    if not total:
        return "—"
    lo, hi = wilson_interval(total, wins)
    return f"{lo * 100:.1f}-{hi * 100:.1f}"

def _empty_quality_bucket():
    return {
        "n": 0, "w": 0, "l": 0, "d": 0,
        "combat": [], "dmg_eff": [], "kill_ratio": [],
        "survival": [], "ttfk": [],
        "attacks_per_turn": [], "invalid_rate": [],
        "response_ms": [],
        "attacks_per_target": [], "top_target_share": [], "distinct_targets": [],"attacks_per_kill": [],
    }


def _aggregate_quality(records, key_fn):
    buckets = defaultdict(_empty_quality_bucket)
    for r in records:
        key = key_fn(r)
        b = buckets[key]
        b["n"] += 1
        if r.get("is_draw"):      b["d"] += 1
        elif r.get("won"):        b["w"] += 1
        else:                     b["l"] += 1
        for src, dst in [
            ("combat_score",        "combat"),
            ("damage_efficiency",   "dmg_eff"),
            ("kill_ratio",          "kill_ratio"),
            ("survival_rate",       "survival"),
            ("turns_to_first_kill", "ttfk"),
            ("attacks_per_turn",    "attacks_per_turn"),
            ("invalid_rate",        "invalid_rate"),
            ("response_mean",       "response_ms"),
            ("attacks_per_target", "attacks_per_target"),
            ("top_target_share", "top_target_share"),
            ("distinct_targets", "distinct_targets"),
            ("attacks_per_kill", "attacks_per_kill"),
        ]:
            v = r.get(src)
            if v is not None:
                b[dst].append(v)
    return buckets


def _summarize_quality_bucket(b):
    def _m(key):
        return statistics.fmean(b[key]) if b[key] else None
    return {
        "n": b["n"], "w": b["w"], "l": b["l"], "d": b["d"],
        "win_pct": (100 * b["w"] / b["n"]) if b["n"] else 0.0,
        "combat":           _m("combat"),
        "dmg_eff":          _m("dmg_eff"),
        "kill_ratio":       _m("kill_ratio"),
        "survival":         _m("survival"),
        "ttfk":             _m("ttfk"),
        "attacks_per_turn": _m("attacks_per_turn"),
        "invalid_rate":     _m("invalid_rate"),
        "response_ms":      _m("response_ms"),
        "attacks_per_target": _m("attacks_per_target"),
        "top_target_share": _m("top_target_share"),
        "distinct_targets": _m("distinct_targets"),
        "attacks_per_kill": _m("attacks_per_kill"),
    }


def _quality_row(prefix_cols, s):
    """Format a summary dict into a table row."""
    return list(prefix_cols) + [
        s["n"],
        f"{s['w']}/{s['n']} ({s['win_pct']:.0f}%)",
        f"{s['combat']:.2f}"     if s["combat"]     is not None else "—",
        f"{s['dmg_eff']:.2f}"    if s["dmg_eff"]    is not None else "—",
        f"{s['kill_ratio']:.2f}" if s["kill_ratio"] is not None else "—",
        f"{s['survival']:.2f}"   if s["survival"]   is not None else "—",
        f"{s['ttfk']:.1f}"       if s["ttfk"]       is not None else "—",
    ]


def _print_filter_choices(flag, label, values):
    """Print the distinct valid values for a filter flag and exit (main)."""
    vals = sorted({v for v in values if v})
    print(f"Available {label} for {flag} ({len(vals)} found):")
    for v in vals:
        print(f"  {v}")
    if not vals:
        print("  (none found in this JSONL)")
    print()
    print(f"Re-run with {flag} <value>, e.g. {flag} {vals[0]!r}" if vals
          else f"No values available for {flag} in this JSONL.")


def _print_quality_legend():
    print("  combat    = damage dealt / total enemy HP    (1.0 = wiped enemy)")
    print("  dmgEff    = damage dealt / (dealt + taken)   (0.5 = even trade, 1.0 = flawless)")
    print("  killRt    = kills / (kills + deaths)         (0.5 = even, 1.0 = flawless)")
    print("  survive   = fraction of your starting ships still alive at end")
    print("  ttfk      = mean turn of first kill (in turn units)")
    print()

def _quality_index(s):
    """Composite quality score in [0, 1]. Higher is better."""
    win     = (s.get("win_pct") or 0) / 100.0
    combat  = s.get("combat")   or 0
    survive = s.get("survival") or 0
    dmg     = s.get("dmg_eff")  or 0
    kill    = s.get("kill_ratio") or 0

    dmg_norm  = max(0.0, (dmg  - 0.25) / 0.75)
    kill_norm = max(0.0, (kill - 0.25) / 0.75)

    return (
        0.35  * win
      + 0.20  * combat
      + 0.20  * survive
      + 0.125 * dmg_norm
      + 0.125 * kill_norm
    )


def _latency_band(mean_ms):
    if mean_ms is None:
        return "UNKNOWN"
    s = mean_ms / 1000.0
    if s < 2.0:   return "INSTANT"
    if s < 5.0:   return "FAST"
    if s < 15.0:  return "MODERATE"
    if s < 30.0:  return "SLOW"
    return "CRAWLING"


def _tier_from_ratio(ratio):
    if ratio >= 1.02: return "ABOVE HUMAN"
    if ratio >= 0.90: return "HUMAN-EQUIV"
    if ratio >= 0.75: return "COMPETITIVE"
    if ratio >= 0.50: return "WEAK"
    return "BROKEN"


def _apply_gates(s, base_tier):
    """Return (final_tier, [reasons]) after validity gates."""
    reasons = []
    inv = s.get("invalid_rate")     or 0
    cmb = s.get("combat")           or 0
    apt = s.get("attacks_per_turn") or 0
    if inv > 0.30:
        reasons.append(f"invalid {inv*100:.0f}%")
    if cmb < 0.65:
        reasons.append(f"combat {cmb:.2f}")
    if apt < 0.25:
        reasons.append(f"atk/turn {apt:.2f}")
    if reasons:
        return ("BROKEN", reasons)
    return (base_tier, [])


def _apply_latency_cap(tier, band):
    """Return (capped_tier, capped?) after applying the latency rule."""
    if band == "CRAWLING" and tier in ("ABOVE HUMAN", "HUMAN-EQUIV", "COMPETITIVE"):
        return ("WEAK", True)
    if band == "SLOW" and tier in ("ABOVE HUMAN", "HUMAN-EQUIV"):
        return ("COMPETITIVE", True)
    return (tier, False)

def classify_turn(ts, human_side,
                  snap_dur=20.0, snap_gap=2.0,
                  deliberate_dur=45.0, deliberate_gap=10.0,
                  deliberate_ratio=2.5):
    dur = ts.get("wallclock_duration_s") or 0.0
    hc = (ts.get("human_commits") or {}).get(human_side) or {}
    n_commits = hc.get("count", 0)
    n_inputs  = ts.get("input_count", 0)

    # Filler: engine-created turn, no duration, no activity at all.
    if dur < 0.5 and n_commits == 0 and n_inputs == 0:
        return "filler"
    # Real turn where player did nothing.
    if n_commits == 0:
        return "no_action"

    mean_g = hc.get("mean_gap_s") or 0.0
    max_g  = hc.get("max_gap_s")  or 0.0
    ratio  = (max_g / mean_g) if mean_g > 0 else 0.0

    if dur > deliberate_dur or max_g > deliberate_gap or ratio > deliberate_ratio:
        return "deliberate"
    if dur < snap_dur and max_g < snap_gap:
        return "snap"
    return "considered"

def _filter_filler_turns(ts_list, human_side):
    out = []
    for ts in ts_list:
        dur = ts.get("wallclock_duration_s") or 0.0
        hc = (ts.get("human_commits") or {}).get(human_side) or {}
        if dur < 0.5 and hc.get("count", 0) == 0 and ts.get("input_count", 0) == 0:
            continue
        out.append(ts)
    return out

# ---------------------------------------------------------------------------
# Views
# ---------------------------------------------------------------------------

def view_overview(battles, records):
    print("=" * 70)
    print("OVERVIEW")
    print("=" * 70)

    total = len(battles)
    llm_battles = len(records)
    draws = sum(1 for r in records if r["is_draw"])
    decisive = llm_battles - draws

    maps = sorted({b.get("summary", {}).get("map") for b in battles
                   if b.get("summary", {}).get("map")})
    models = sorted({r["model"] for r in records if r["model"]})
    prompts = sorted({r["prompt"] for r in records if r["prompt"]})
    shapes = sorted({b.get("summary", {}).get("scenario_shape") for b in battles
                     if b.get("summary", {}).get("scenario_shape")})

    print(f"  Total battles:        {total}")
    print(f"  Battles with LLM:     {llm_battles}")
    print(f"  Decisive (LLM):       {decisive}")
    print(f"  Draws (LLM):          {draws}")
    print(f"  Maps:                 {', '.join(maps) or '—'}")
    print(f"  Scenario shapes:      {', '.join(shapes) or '—'}")
    print(f"  Models:               {', '.join(models) or '—'}")
    print(f"  Prompts:              {', '.join(prompts) or '—'}")
    variant_pairs = {}
    for r in records:
        short = r.get("opponent_variant")
        if not short:
            continue
        long = r.get("opponent_variant_name") or ""
        # Prefer a non-empty long name if we've seen one
        if short not in variant_pairs or (not variant_pairs[short] and long):
            variant_pairs[short] = long

    if variant_pairs:
        pretty = ", ".join(
            f"{s}({l})" if l else s
            for s, l in sorted(variant_pairs.items())
        )
        print(f"  AU variants:          {pretty}")
    print()

def view_hard_turns(records, turn_filter=None, ignore_turns=None,
                    max_gap_ratio=2.5, min_duration_s=45):
    """
    Print ASCII snapshots of the board *before* each flagged turn.

    A turn is flagged if:
      - max_gap / mean_gap > max_gap_ratio   (a deliberate pause mid-turn), or
      - wallclock duration > min_duration_s  (a long turn overall).

    The snapshot is the last SCNR that fired before the turn's TURN event —
    i.e. the board state the player was looking at when the turn began.
    """
    ignore_turns = ignore_turns or set()
    print("=" * 110)
    print("HARD-TURN SETUPS (ASCII board, state at start of the turn)")
    print("=" * 110)
    print(f"  Flag: max_gap / mean_gap > {max_gap_ratio}   OR   duration > {min_duration_s}s")
    if turn_filter is not None:
        print(f"  Showing only turn {turn_filter}")
    if ignore_turns:
        print(f"  Ignoring turns: {sorted(ignore_turns)}")
    print()

    battles_scanned = 0
    total_flagged = 0

    for r in records:
        ts_list = r.get("turn_summaries") or []
        setup_by_turn = r.get("turn_setup_snapshots") or {}
        if not ts_list:
            continue
        human = r.get("human_side") or "?"
        battles_scanned += 1

        flagged = []
        for ts in ts_list:
            turn_n = ts.get("turn")
            if turn_n in ignore_turns:
                continue
            if turn_filter is not None and turn_n != turn_filter:
                continue
            hc = (ts.get("human_commits") or {}).get(human)
            if not hc:
                continue
            mean_g = hc.get("mean_gap_s") or 0.0
            max_g  = hc.get("max_gap_s")  or 0.0
            dur    = ts.get("wallclock_duration_s") or 0.0
            if dur == 0.0:          # end-of-game filler turn
                continue
            ratio = (max_g / mean_g) if mean_g > 0 else 0.0
            if ratio > max_gap_ratio or dur > min_duration_s:
                flagged.append({
                    "turn":           turn_n,
                    "duration_s":     dur,
                    "mean_gap_s":     mean_g,
                    "max_gap_s":      max_g,
                    "max_gap_ratio":  ratio,
                    "inputs":         ts.get("input_count", 0),
                    "commits":        hc["count"],
                })

        if not flagged:
            continue
        total_flagged += len(flagged)

        header = (
            f"[{r.get('player_id') or '?'} | {r.get('session_tag') or '?'} | "
            f"{r.get('map') or '?'} | {human}]  "
            f"opp={r.get('opponent_variant') or r.get('opponent_model') or '?'}"
        )
        print(header)
        print("-" * len(header))

        for f in flagged:
            setup = setup_by_turn.get(f["turn"])
            print(
                f"  Turn {f['turn']}  "
                f"dur={f['duration_s']:.1f}s  "
                f"max/mean={f['max_gap_ratio']:.1f}x  "
                f"inputs={f['inputs']}  commits={f['commits']}"
            )
            if not setup:
                print("    (no SCNR snapshot available)")
                print()
                continue
            for row in setup:
                print(f"    {row}")
            print()

        print()

    print(f"Scanned {battles_scanned} battles, flagged {total_flagged} turns.")
    print()


def view_hard_turns_quiet(records, ignore_turns=None, **_):
    """List flagged turns without printing boards (fast scan)."""
    print("=" * 110)
    print("HARD TURNS — SUMMARY ONLY")
    print("=" * 110)
    if ignore_turns:
        print(f"  Ignoring turns: {sorted(ignore_turns)}")
    for r in records:
        ts_list = r.get("turn_summaries") or []
        if not ts_list:
            continue
        human = r.get("human_side") or "?"
        flagged = []
        for ts in ts_list:
            turn_n = ts.get("turn")
            if turn_n in ignore_turns:
                continue
            hc = (ts.get("human_commits") or {}).get(human)
            if not hc:
                continue
            mean_g = hc.get("mean_gap_s") or 0.0
            max_g  = hc.get("max_gap_s")  or 0.0
            dur    = ts.get("wallclock_duration_s") or 0.0
            if dur == 0.0:
                continue
            ratio = (max_g / mean_g) if mean_g > 0 else 0.0
            if ratio > 2.5 or dur > 45:
                flagged.append((ts["turn"], dur, ratio))
        if not flagged:
            continue
        turns_str = ", ".join(
            f"t{t}({d:.0f}s,{r:.1f}x)" for t, d, r in flagged
        )
        print(f"  [{r.get('map') or '?'} | {human} | "
              f"opp={r.get('opponent_variant') or r.get('opponent_model') or '?'}]  "
              f"{turns_str}")
    print()

def view_human_turns(records,
                     snap_dur=20.0, snap_gap=2.0,
                     deliberate_dur=45.0, deliberate_gap=10.0,
                     deliberate_ratio=2.5):
    print("=" * 130)
    print("HUMAN TURN-LEVEL METRICS (per player / session)")
    print("=" * 130)

    # ---- Legend (dynamically reflects the thresholds in use) ----
    print()
    print("Turn classification:")
    print(f"  filler      duration == 0s (engine end-of-game turn; no human actions)")
    print(f"  no_action   duration > 0s but no human commits")
    print(f"  snap        duration < {snap_dur:.0f}s  AND  max commit gap < {snap_gap:.0f}s")
    print(f"              -> fast/obvious state, low deliberation")
    print(f"  considered  neither snap nor deliberate (normal deliberation)")
    print(f"  deliberate  duration > {deliberate_dur:.0f}s  OR  "
          f"max gap > {deliberate_gap:.0f}s  OR  max/mean gap ratio > {deliberate_ratio:.1f}x")
    print(f"              -> likely a hard decision moment")
    print("  delib%      = deliberate / (snap + considered + deliberate + no_action),")
    print("                i.e. fraction of *active* turns that were hard")
    print()

    # ---- Aggregate ----
    buckets = defaultdict(lambda: {
        "turns": 0,
        "snap": 0, "considered": 0, "deliberate": 0,
        "no_action": 0, "filler": 0,
        "commits": 0,
        "durations": [],     # excludes filler (0s)
        "inputs": [],        # excludes filler
        "commit_gaps": [],   # from per-turn human_commits.mean_gap_s
    })

    for r in records:
        pid  = r.get("player_id") or "(unknown)"
        sess = r.get("session_tag") or "—"
        human = r.get("human_side") or "?"
        b = buckets[(pid, sess)]

        for ts in (r.get("turn_summaries") or []):
            label = classify_turn(
                ts, human,
                snap_dur=snap_dur, snap_gap=snap_gap,
                deliberate_dur=deliberate_dur,
                deliberate_gap=deliberate_gap,
                deliberate_ratio=deliberate_ratio,
            )
            b["turns"] += 1
            b[label] += 1

            dur = ts.get("wallclock_duration_s")
            if dur is not None and dur > 0:
                b["durations"].append(dur)

            fac_inputs = (ts.get("input_by_faction") or {}).get(human, 0)
            b["inputs"].append(fac_inputs)

            hc = (ts.get("human_commits") or {}).get(human) or {}
            if hc:
                b["commits"] += hc.get("count", 0)
                if hc.get("mean_gap_s"):
                    b["commit_gaps"].append(hc["mean_gap_s"])

    # ---- Build rows ----
    rows = []
    totals = {"turns": 0, "snap": 0, "considered": 0, "deliberate": 0,
              "no_action": 0, "filler": 0, "commits": 0}
    grand_durations, grand_inputs, grand_gaps = [], [], []

    for (pid, sess), b in sorted(buckets.items()):
        active = b["snap"] + b["considered"] + b["deliberate"] + b["no_action"]
        delib_pct = (100 * b["deliberate"] / active) if active else 0.0

        rows.append([
            pid,
            sess,
            b["turns"],
            b["snap"],
            b["considered"],
            b["deliberate"],
            b["no_action"],
            b["filler"],
            f"{delib_pct:.0f}%",
            b["commits"],
            f"{statistics.fmean(b['durations']):.1f}"  if b["durations"]  else "—",
            f"{statistics.fmean(b['inputs']):.1f}"     if b["inputs"]     else "—",
            f"{statistics.fmean(b['commit_gaps']):.2f}" if b["commit_gaps"] else "—",
        ])

        for k in totals:
            totals[k] += b[k]
        grand_durations.extend(b["durations"])
        grand_inputs.extend(b["inputs"])
        grand_gaps.extend(b["commit_gaps"])

    fmt_table(
        ["player_id", "session", "turns",
         "snap", "cons", "delib", "no_act", "filler", "delib%",
         "commits", "mean dur (s)", "mean in/turn", "mean gap (s)"],
        rows,
        aligns=["<", "<", ">", ">", ">", ">", ">", ">", ">",
                ">", ">", ">", ">"],
    )

    # ---- Footer: overall totals across all players ----
    active = totals["snap"] + totals["considered"] + totals["deliberate"] + totals["no_action"]
    delib_pct = (100 * totals["deliberate"] / active) if active else 0.0
    print()
    print(
        f"  TOTAL  turns={totals['turns']}  "
        f"snap={totals['snap']}  cons={totals['considered']}  "
        f"delib={totals['deliberate']}  no_act={totals['no_action']}  "
        f"filler={totals['filler']}  delib%={delib_pct:.0f}%  "
        f"commits={totals['commits']}"
    )
    if grand_durations:
        print(f"  Overall mean turn = {statistics.fmean(grand_durations):.1f}s")
    print()

def view_human_quality(records, exclude_variants=("AG",), **kw):
    """Per-player Quality Index and distribution stats.

    Uses the same QI and the same variant set (HA+MD) as view_model_ranking,
    so each player's QI is directly comparable to the model tiers. Excluding
    AG means htest-cohort players show n=4 (only their MD battles count) —
    the point of this view is comparable QI across testers, not coverage.

    Prints:
      - per-player QI table (best first)
      - distribution stats (min/p25/median/mean/p75/max/IQR/range)
      - the two possible denominators (mean vs median) and the QI each tier needs
      - a per-cohort summary so you can see the old vs new testers at a glance
    """
    print("=" * 130)
    print("HUMAN QUALITY BY INDIVIDUAL PLAYER")
    print("=" * 130)
    _print_quality_legend()
    print("  QI = 0.35×win%  +  0.20×combat  +  0.20×survive")
    print("       +  0.125×max(0,(dmgEff-0.25)/0.75)  +  0.125×max(0,(killRt-0.25)/0.75)")
    if exclude_variants:
        print(f"  Variants included: all except {', '.join(exclude_variants)}")
        print("    (AG excluded so per-player QI is comparable to the HA+MD model ranking)")
    print()

    filtered = [r for r in records
                if (r.get("opponent_variant") or "?") not in exclude_variants]

    if not filtered:
        print("  (no records after variant filter — aborting)")
        return

    buckets = _aggregate_quality(
        filtered, lambda r: r.get("session_tag") or "(unknown)"
    )

    # Cohort (player_id) per session_tag — first occurrence wins
    cohort_of = {}
    for r in filtered:
        sess = r.get("session_tag") or "(unknown)"
        if sess not in cohort_of:
            cohort_of[sess] = r.get("player_id") or "?"

    rows_data = []
    for sess, b in buckets.items():
        s = _summarize_quality_bucket(b)
        if s["n"] == 0:
            continue
        rows_data.append({
            "session": sess,
            "cohort":  cohort_of.get(sess, "?"),
            "s":       s,
            "qi":      _quality_index(s),
        })

    rows_data.sort(key=lambda d: -d["qi"])

    rows = []
    for d in rows_data:
        s = d["s"]
        rows.append([
            d["session"],
            d["cohort"],
            s["n"],
            f"{s['win_pct']:.0f}%",
            f"{d['qi']:.3f}",
            f"{s['combat']:.2f}"     if s["combat"]     is not None else "—",
            f"{s['dmg_eff']:.2f}"    if s["dmg_eff"]    is not None else "—",
            f"{s['kill_ratio']:.2f}" if s["kill_ratio"] is not None else "—",
            f"{s['survival']:.2f}"   if s["survival"]   is not None else "—",
            f"{s['ttfk']:.1f}"       if s["ttfk"]       is not None else "—",
        ])

    fmt_table(
        ["session", "cohort", "n", "W%", "QI",
         "combat", "dmgEff", "killRt", "survive", "ttfk"],
        rows,
        aligns=["<", "<", ">", ">", ">", ">", ">", ">", ">", ">"],
    )
    print()

    # ---- Distribution statistics ----
    qis = sorted(d["qi"] for d in rows_data)
    n_players = len(qis)
    if n_players == 0:
        return

    mean_qi   = statistics.fmean(qis)
    median_qi = statistics.median(qis)
    p25 = qis[max(0, int(round(0.25 * (n_players - 1))))]
    p75 = qis[min(n_players - 1, int(round(0.75 * (n_players - 1))))]
    iqr = p75 - p25

    print("QI distribution across players:")
    print(f"  n players   = {n_players}")
    print(f"  min         = {qis[0]:.3f}   ({rows_data[-1]['session']})")
    print(f"  p25         = {p25:.3f}")
    print(f"  median      = {median_qi:.3f}")
    print(f"  mean        = {mean_qi:.3f}")
    print(f"  p75         = {p75:.3f}")
    print(f"  max         = {qis[-1]:.3f}   ({rows_data[0]['session']})")
    print(f"  IQR         = {iqr:.3f}   (p75 − p25)")
    print(f"  range       = {qis[-1] - qis[0]:.3f}")
    print()

    # ---- Impact on tier denominators ----
    print("Impact on tier denominators (QI/h thresholds):")
    print(f"  mean-based   (current ranking) :  {mean_qi:.3f}")
    print(f"  median-based (candidate)       :  {median_qi:.3f}")
    print()
    print("  QI a model needs to reach each tier, under each baseline:")
    print(f"    {'tier':<14} {'mean-baseline':>16} {'median-baseline':>18}")
    for tier, ratio in [
        ("ABOVE HUMAN", 1.02),
        ("HUMAN-EQUIV", 0.90),
        ("COMPETITIVE", 0.75),
        ("WEAK",        0.50),
    ]:
        print(f"    {tier:<14} {ratio * mean_qi:>16.3f} {ratio * median_qi:>18.3f}")
    print()

    # ---- Per-cohort summary ----
    print("Per-cohort QI summary:")
    cohort_buckets = defaultdict(list)
    for d in rows_data:
        cohort_buckets[d["cohort"]].append(d["qi"])

    cohort_rows = []
    for cohort, cq in sorted(cohort_buckets.items()):
        cq.sort()
        cohort_rows.append([
            cohort,
            len(cq),
            f"{statistics.fmean(cq):.3f}",
            f"{statistics.median(cq):.3f}",
            f"{cq[0]:.3f}",
            f"{cq[-1]:.3f}",
        ])
    fmt_table(
        ["cohort", "n", "mean QI", "median QI", "min QI", "max QI"],
        cohort_rows,
        aligns=["<", ">", ">", ">", ">", ">"],
    )
    print()

def view_human_per_battle(records):
    """One row per human battle, showing the per-turn breakdown."""
    print("=" * 110)
    print("PER-TURN BREAKDOWN (one line per turn, human-side only)")
    print("=" * 110)

    for r in records:
        ts_list = r.get("turn_summaries") or []
        if not ts_list:
            continue
        human = r.get("human_side") or "?"
        print(f"\n[{r.get('player_id') or '?'} | {r.get('session_tag') or '?'} | "
              f"{r.get('map') or '?'} | {human}]  "
              f"opp={r.get('opponent_variant') or r.get('opponent_model') or '?'}")
        rows = []
        for ts in ts_list:
            hc = (ts.get("human_commits") or {}).get(human, {})
            rows.append([
                ts["turn"],
                ts.get("input_count", 0),
                f"{ts['wallclock_duration_s']:.1f}"
                    if ts.get("wallclock_duration_s") is not None else "—",
                hc.get("count", 0),
                f"{hc['mean_gap_s']:.2f}" if hc else "—",
                f"{hc['max_gap_s']:.2f}"  if hc else "—",
                ts.get("first_input_battle_delta") if ts.get("first_input_battle_delta") is not None else "—",
            ])
        fmt_table(
            ["turn", "inputs", "duration (s)", "commits", "mean gap (s)", "max gap (s)", "1st input Δbt"],
            rows,
            aligns=[">", ">", ">", ">", ">", ">", ">"],
        )
    print()

def view_humans(records):
    print("=" * 90)
    print("HUMAN RESULTS BY PLAYER × SESSION")
    print("=" * 90)
    buckets = defaultdict(lambda: {"w": 0, "l": 0, "d": 0})
    for r in records:
        # NOTE: in the source data player_id carries the playtest SESSION
        # (e.g. htest3) and session_tag identifies the unique PLAYER.
        # Display them under their true meanings.
        player = r.get("session_tag") or "(unknown)"
        session = r.get("player_id") or "—"
        key = (player, session)
        if r["is_draw"]:
            buckets[key]["d"] += 1
        elif r["won"]:
            buckets[key]["w"] += 1
        else:
            buckets[key]["l"] += 1

    rows = []
    for (player, session), b in buckets.items():
        total = b["w"] + b["l"] + b["d"]
        rows.append([player, session, b["w"], b["l"], b["d"], total,
                     pct(b["w"], total), f"[{fmt_ci(b['w'], total)}]"])
    rows.sort(key=lambda r: (-r[2], r[0], r[1]))
    fmt_table(
        ["player (session_tag)", "session", "W", "L", "D", "Total", "Win%", "95% CI"],
        rows, aligns=["<", "<", ">", ">", ">", ">", ">", "<"],
    )
    print()


def view_humans_first_mover(records):
    """W/L split per human player by whether the Human faction moved first.

    Mirrors view_wins_by_model_first_mover for the human cohort. The player
    identity is the session_tag (unique per player); player_id holds the
    playtest session (e.g. htest3/htests2/htests4) following the extraText
    implementation quirk. Records parsed before first_mover_faction existed
    land in "(unknown)" rows.
    """
    print("=" * 90)
    print("HUMAN WINS BY PLAYER × FIRST-MOVER")
    print("=" * 90)
    buckets = defaultdict(lambda: {"w": 0, "l": 0, "d": 0})
    for r in records:
        player = r.get("session_tag") or "(unknown)"
        session = r.get("player_id") or "?"
        first = r.get("human_played_first")
        label = "(unknown)" if first is None else ("first" if first else "second")
        key = (player, session, label)
        if r["is_draw"]:
            buckets[key]["d"] += 1
        elif r["won"]:
            buckets[key]["w"] += 1
        else:
            buckets[key]["l"] += 1

    rows = []
    for (player, session, first), b in buckets.items():
        total = b["w"] + b["l"] + b["d"]
        rows.append([
            player, session, first,
            b["w"], b["l"], b["d"], total,
            pct(b["w"], total), f"[{fmt_ci(b['w'], total)}]",
        ])
    rows.sort(key=lambda r: (r[0], r[1], r[2]))
    fmt_table(
        ["player", "session", "moved", "W", "L", "D", "Total", "Win%", "95% CI"],
        rows,
        aligns=["<", "<", "<", ">", ">", ">", ">", ">", "<"],
    )
    print()


def view_human_vs_au(records):
    """Human win% by opponent type — the thesis baseline table."""
    print("=" * 92)
    print("HUMAN WIN% BY OPPONENT TYPE (AU variant / LLM model / scenario)")
    print("=" * 92)
    buckets = defaultdict(lambda: {"w": 0, "l": 0, "d": 0})
    for r in records:
        if r.get("level_type") == "tutorial":
            continue  # handle via 'levels' view instead
        key = (
            r["opponent_role"] or "?",
            r.get("opponent_variant") or "—",
            r.get("opponent_model") or "—",
        )
        if r["is_draw"]:
            buckets[key]["d"] += 1
        elif r["won"]:
            buckets[key]["w"] += 1
        else:
            buckets[key]["l"] += 1

    rows = []
    for (role, variant, model), b in buckets.items():
        total = b["w"] + b["l"] + b["d"]
        rows.append([role, variant, model,
                     b["w"], b["l"], b["d"], total,
                     pct(b["w"], total), f"[{fmt_ci(b['w'], total)}]"])
    rows.sort(key=lambda r: (r[0], r[1], r[2]))
    fmt_table(
        ["opponent", "variant", "model", "W", "L", "D", "Total", "Win%", "95% CI"],
        rows, aligns=["<", "<", "<", ">", ">", ">", ">", ">", "<"],
    )
    print()


def view_levels(records):
    """Per-level completion + duration (tutorials + matches pooled)."""
    print("=" * 96)
    print("PER-LEVEL COMPLETION & DURATION")
    print("=" * 96)
    buckets = defaultdict(lambda: {
        "n": 0, "wins": 0, "draws": 0, "times": [], "turns": [],
    })
    for r in records:
        lvl = r["map"] or "?"
        b = buckets[lvl]
        b["n"] += 1
        if r["is_draw"]:
            b["draws"] += 1
        elif r["won"]:
            b["wins"] += 1
        if r.get("real_duration_s") is not None:
            b["times"].append(r["real_duration_s"])
        if r.get("final_turn") is not None:
            b["turns"].append(r["final_turn"])

    rows = []
    for lvl, b in buckets.items():
        mean_s = statistics.fmean(b["times"]) if b["times"] else None
        mean_t = statistics.fmean(b["turns"]) if b["turns"] else None
        rows.append([
            lvl, b["n"], b["wins"],
            b["n"] - b["wins"] - b["draws"], b["draws"],
            pct(b["wins"], b["n"]),
            f"{mean_s:.1f}" if mean_s is not None else "—",
            f"{mean_t:.1f}" if mean_t is not None else "—",
        ])
    rows.sort(key=lambda r: r[0])
    fmt_table(
        ["level", "n", "W", "L", "D", "Win%", "mean s", "mean turn"],
        rows, aligns=["<", ">", ">", ">", ">", ">", ">", ">"],
    )
    print()

def view_wins_by_model(records):
    print("=" * 70)
    print("WINS BY MODEL (LLM side only)")
    print("=" * 70)

    buckets = defaultdict(lambda: {"w": 0, "l": 0, "d": 0})
    for r in records:
        m = r["model"] or "(unknown)"
        if r["is_draw"]:
            buckets[m]["d"] += 1
        elif r["won"]:
            buckets[m]["w"] += 1
        else:
            buckets[m]["l"] += 1

    rows = []
    for m, b in buckets.items():
        total = b["w"] + b["l"] + b["d"]
        rows.append([
            m,
            b["w"],
            b["l"],
            b["d"],
            total,
            pct(b["w"], total),
            f"[{fmt_ci(b['w'], total)}]",
        ])

    rows.sort(key=lambda r: (-r[1], r[0]))
    fmt_table(
        ["model", "W", "L", "D", "Total", "Win%", "95% CI"],
        rows,
        aligns=["<", ">", ">", ">", ">", ">", "<"],
    )
    print()


def view_wins_by_model_and_opponent(records):
    print("=" * 70)
    print("WINS BY MODEL × OPPONENT")
    print("=" * 70)

    buckets = defaultdict(lambda: {"w": 0, "l": 0, "d": 0})
    for r in records:
        key = (r["model"] or "(unknown)", r["opponent_role"] or "?")
        if r["is_draw"]:
            buckets[key]["d"] += 1
        elif r["won"]:
            buckets[key]["w"] += 1
        else:
            buckets[key]["l"] += 1

    rows = []
    for (m, opp), b in buckets.items():
        total = b["w"] + b["l"] + b["d"]
        rows.append([
            m,
            opp,
            b["w"],
            b["l"],
            b["d"],
            total,
            pct(b["w"], total),
            f"[{fmt_ci(b['w'], total)}]",
        ])

    rows.sort(key=lambda r: (r[0], r[1]))
    fmt_table(
        ["model", "opponent", "W", "L", "D", "Total", "Win%", "95% CI"],
        rows,
        aligns=["<", "<", ">", ">", ">", ">", ">", "<"],
    )
    print()


def view_wins_by_model_first_mover(records):
    """W/L split per model by whether the LLM faction moved first.

    First-mover is decisive in these combats (7-damage trades are near
    symmetric), so a model's overall win% can average two different games:
    playing with the initiative advantage and playing against it. This view
    separates them.

    Records from JSONLs compiled with game_parser < 1.1.0 have
    llm_played_first = None and are shown in a separate "(unknown)" row.
    """
    print("=" * 70)
    print("WINS BY MODEL × FIRST-MOVER (LLM side only)")
    print("=" * 70)

    # TODO(batches): when the faction-swap combats are run (LLM on Green),
    # keep them as a separate condition / separate JSONL rather than pooling
    # with the all-Red batch, so the faction effect stays measurable.
    # TODO(unity): once INFO emits an explicit factionTurnOrder, game_parser's
    # first_mover_faction comes from it directly; this view needs no change.
    buckets = defaultdict(lambda: {"w": 0, "l": 0, "d": 0})
    for r in records:
        m = r["model"] or "(unknown)"
        first = r.get("llm_played_first")
        label = "(unknown)" if first is None else ("first" if first else "second")
        key = (m, label)
        if r["is_draw"]:
            buckets[key]["d"] += 1
        elif r["won"]:
            buckets[key]["w"] += 1
        else:
            buckets[key]["l"] += 1

    rows = []
    for (m, first), b in buckets.items():
        total = b["w"] + b["l"] + b["d"]
        rows.append([
            m,
            first,
            b["w"],
            b["l"],
            b["d"],
            total,
            pct(b["w"], total),
            f"[{fmt_ci(b['w'], total)}]",
        ])

    # Sort: model alphabetical, then first-mover rows before second
    rows.sort(key=lambda r: (r[0], {"first": 0, "second": 1, "(unknown)": 2}[r[1]]))
    fmt_table(
        ["model", "moved", "W", "L", "D", "Total", "Win%", "95% CI"],
        rows,
        aligns=["<", "<", ">", ">", ">", ">", ">", "<"],
    )
    print()

def view_variants(records):
    print("=" * 88)
    print("WINS BY AU VARIANT × LLM MODEL")
    print("=" * 88)

    # Lookup: short -> long (from the first record that has both)
    long_by_short = {}
    for r in records:
        sh = r.get("opponent_variant")
        if sh and sh not in long_by_short:
            long_by_short[sh] = r.get("opponent_variant_name") or ""

    buckets = defaultdict(lambda: {"w": 0, "l": 0, "d": 0})
    for r in records:
        variant = r.get("opponent_variant") or "(none)"
        model = r["model"] or "?"
        key = (variant, model)
        if r["is_draw"]:
            buckets[key]["d"] += 1
        elif r["won"]:
            buckets[key]["w"] += 1
        else:
            buckets[key]["l"] += 1

    rows = []
    for (v, m), b in buckets.items():
        total = b["w"] + b["l"] + b["d"]
        rows.append([
            v,
            long_by_short.get(v, ""),
            m,
            b["w"],
            b["l"],
            b["d"],
            total,
            pct(b["w"], total),
            f"[{fmt_ci(b['w'], total)}]",
        ])

    rows.sort(key=lambda x: (x[0], x[2]))
    fmt_table(
        ["AU", "name", "model", "W", "L", "D", "Total", "Win%", "95% CI"],
        rows,
        aligns=["<", "<", "<", ">", ">", ">", ">", ">", "<"],
    )
    print()

def view_side_results(records):
    print("=" * 92)
    print("WIN/LOSS BY SIDE (AU VARIANT × LLM MODEL)")
    print("=" * 92)

    # buckets[(variant, model)] = {"Red": {"w":..,"l":..,"d":..},
    #                              "Green": {"w":..,"l":..,"d":..}}
    buckets = defaultdict(lambda: {
        "Red": {"w": 0, "l": 0, "d": 0},
        "Green": {"w": 0, "l": 0, "d": 0},
    })

    for r in records:
        variant = r.get("opponent_variant") or "(none)"
        model = r["model"] or "?"
        side = r.get("llm_side")
        if side not in ("Red", "Green"):
            continue

        b = buckets[(variant, model)][side]
        if r["is_draw"]:
            b["d"] += 1
        elif r["won"]:
            b["w"] += 1
        else:
            b["l"] += 1

    rows = []
    for (v, m), sides in sorted(buckets.items()):
        red = sides["Red"]
        green = sides["Green"]

        red_total = red["w"] + red["l"] + red["d"]
        green_total = green["w"] + green["l"] + green["d"]

        red_pct = pct(red["w"], red_total)
        green_pct = pct(green["w"], green_total)

        rows.append([
            v, m,
            red["w"], red["l"], red["d"], red_total, red_pct,
            green["w"], green["l"], green["d"], green_total, green_pct,
        ])

    fmt_table(
        ["AU", "model",
         "R-W", "R-L", "R-D", "R-n", "R%",
         "G-W", "G-L", "G-D", "G-n", "G%"],
        rows,
        aligns=["<", "<",
                ">", ">", ">", ">", ">",
                ">", ">", ">", ">", ">"],
    )
    print()
    print("R-* = LLM plays Red, AU plays Green.")
    print("G-* = LLM plays Green, AU plays Red.")
    print("A large R% vs G% gap in the same row suggests a side effect.")
    print()

def view_response_times(records):
    print("=" * 100)
    print("RESPONSE TIMES BY MODEL (ms) — with P95 and trimmed stats")
    print("=" * 100)

    pooled = defaultdict(list)
    for r in records:
        model = r["model"] or "(unknown)"
        pooled[model].extend(r.get("response_times", []))

    rows = []
    for model, values in sorted(pooled.items()):
        st = compute_timing_stats(values)
        rows.append([
            model,
            st["count"],
            f"{st['min']:.0f}",
            f"{st['mean']:.0f}",
            f"{st['p95']:.0f}",
            f"{st['max']:.0f}",
            f"{st['trimmed_mean']:.0f}",
            f"{st['trimmed_count']}",
            f"{st['median']:.0f}",
            f"{st['stdev']:.0f}",
            f"{st['middle_90_mean']:.0f}",
        ])

    fmt_table(
        ["model", "n", "min", "mean", "p95", "max", "trim mean", "trim n", "median", "stdev", "mid 90 m"],
        rows,
        aligns=["<", ">", ">", ">", ">", ">", ">", ">", ">", ">", ">"],
    )
    print()
    print("p95        = 95th percentile of all calls for that model (ms).")
    print("trim mean  = mean of the bottom 95% (outliers above p95 excluded).")
    print("trim n     = number of calls used for the trimmed stats.")
    print("median     = 50th percentile (P50); robust to outliers.")
    print("stdev      = population standard deviation of all calls; "
          "inflated by load-time spikes.")
    print("mid 90 m   = mean of the middle 90% of calls "
          "(between p05 and p95); removes both tails.")
    print()

def view_raw(records, full_name=False):
    print("=" * 110)
    print("RAW BATTLE RECORDS (LLM side)")
    print("=" * 110)

    rows = []
    for r in records:
        result = "D" if r["is_draw"] else ("W" if r["won"] else "L")

        src = r["source"] or ""
        if not full_name and len(src) > 42:
            src = src[:39] + "..."
        # (when full_name=True, leave src untouched)

        rows.append([
            src,
            r["model"] or "?",
            r.get("opponent_variant") or "—",
            (r["map"] or "?")[:22],
            result,
            r["win_reason"] or "—",
            r["final_turn"] if r["final_turn"] is not None else "—",
            r.get("wave_attacks", 0),
            r.get("invalid_total", 0),
            f"{r.get('damage_dealt', 0):.0f}",
            f"{r.get('damage_taken', 0):.0f}",
            f"{r['response_mean']:.0f}" if r.get("response_mean") else "—",
        ])

    # Sort by map, then model, then source
    rows.sort(key=lambda x: (x[3], x[1], x[0]))

    fmt_table(
        ["source", "model", "AU-var", "map", "R", "reason",
         "turns", "wave", "inval", "dmgD", "dmgT", "resp"],
        rows,
        aligns=["<", "<", "<", "<", "<", "<", ">", ">", ">", ">", ">", ">"],
    )
    print()

def view_deliberation_vs_outcome(records, **kw):
    print("=" * 130)
    print("DELIBERATION vs OUTCOME  (per player)")
    print("=" * 130)
    print("  Read across a row: does a player who deliberates more actually win more?")
    print("  combat = mean damage dealt / total enemy HP  (1.0 = fully wiped out enemy)")
    print("  dmgEff = mean damage dealt / (damage dealt + damage taken)  (0.5 = even trade)")
    print()

    buckets = defaultdict(lambda: {
        "cohort": None,
        "battles": 0, "wins": 0, "losses": 0, "draws": 0,
        "variants": defaultdict(int),
        "turns": 0, "dur_sum": 0.0, "commits": 0,
        "snap": 0, "considered": 0, "deliberate": 0,
        "no_action": 0, "filler": 0,
        "combat": [], "dmg_eff": [], "kill_ratio": [],
    })

    for r in records:
        player = r.get("session_tag") or r.get("player_id") or "?"
        b = buckets[player]
        b["cohort"] = r.get("player_id") or "?"
        b["battles"] += 1
        if r["is_draw"]: b["draws"] += 1
        elif r["won"]:   b["wins"]  += 1
        else:            b["losses"] += 1

        b["variants"][r.get("opponent_variant") or "?"] += 1

        if r.get("combat_score") is not None:
            b["combat"].append(r["combat_score"])
        if r.get("damage_efficiency") is not None:
            b["dmg_eff"].append(r["damage_efficiency"])
        if r.get("kill_ratio") is not None:
            b["kill_ratio"].append(r["kill_ratio"])

        for ts in (r.get("turn_summaries") or []):
            label = classify_turn(
                ts, r["human_side"],
                snap_dur=kw.get("snap_dur", 20.0),
                snap_gap=kw.get("snap_gap", 2.0),
                deliberate_dur=kw.get("deliberate_dur", 45.0),
                deliberate_gap=kw.get("deliberate_gap", 10.0),
                deliberate_ratio=kw.get("deliberate_ratio", 2.5),
            )
            b[label] += 1
            b["turns"] += 1
            dur = ts.get("wallclock_duration_s")
            if dur: b["dur_sum"] += dur
            hc = (ts.get("human_commits") or {}).get(r["human_side"]) or {}
            b["commits"] += hc.get("count", 0)

    rows = []
    for player, b in sorted(buckets.items()):
        opp_str = ",".join(f"{v}:{n}" for v, n in sorted(b["variants"].items()))
        active = (b["snap"] + b["considered"] + b["deliberate"] + b["no_action"])
        delib_pct = (100 * b["deliberate"] / active) if active else 0
        mean_dur = (b["dur_sum"] / b["turns"]) if b["turns"] else 0
        win_pct  = (100 * b["wins"] / b["battles"]) if b["battles"] else 0

        rows.append([
            player,
            b["cohort"],
            opp_str,
            f"{b['wins']}/{b['battles']} ({win_pct:.0f}%)",
            b["turns"],
            f"{mean_dur:.1f}",
            f"{delib_pct:.0f}%",
            b["commits"],
            f"{statistics.fmean(b['combat']):.2f}"   if b["combat"]    else "—",
            f"{statistics.fmean(b['dmg_eff']):.2f}"  if b["dmg_eff"]   else "—",
            f"{statistics.fmean(b['kill_ratio']):.2f}" if b["kill_ratio"] else "—",
        ])

    rows.sort(key=lambda r: -float(r[3].split("(")[-1].rstrip("%)") or 0))

    # ---- Pearson correlations across sessions ----
    metrics = []
    for player, b in buckets.items():
        active = (b["snap"] + b["considered"]
                  + b["deliberate"] + b["no_action"])
        delib_pct = (100 * b["deliberate"] / active) if active else 0.0
        win_pct   = (100 * b["wins"] / b["battles"]) if b["battles"] else 0.0
        metrics.append({
            "delib_pct":  delib_pct,
            "win_pct":    win_pct,
            "combat":     statistics.fmean(b["combat"])     if b["combat"]     else None,
            "dmg_eff":    statistics.fmean(b["dmg_eff"])    if b["dmg_eff"]    else None,
            "kill_ratio": statistics.fmean(b["kill_ratio"]) if b["kill_ratio"] else None,
        })

    def _corr(key):
        pairs = [(m["delib_pct"], m[key]) for m in metrics
                 if m[key] is not None]
        if len(pairs) < 3:
            return None
        xs = [p[0] for p in pairs]
        ys = [p[1] for p in pairs]
        return pearson_r(xs, ys), len(pairs)
    fmt_table(
        ["player", "cohort", "opponents", "W/total",
         "turns", "mean dur", "delib%", "commits",
         "combat", "dmgEff", "killRt"],
        rows,
        aligns=["<", "<", "<", "<", ">", ">", ">", ">", ">", ">", ">"],
    )
    print()

    print("Pearson r  (deliberation% vs outcome, across sessions):")
    print("  |r| > 0.70 → strong;  > 0.50 → moderate;  < 0.30 → no clear relationship")
    for key, label in [
        ("win_pct", "win%"),
        ("combat", "combat"),
        ("dmg_eff", "dmgEff"),
        ("kill_ratio", "killRt"),
    ]:
        result = _corr(key)
        if not result:
            print(f"  delib% vs {label:<8}  —  (too few sessions)")
            continue
        r, n = result
        strength = "strong" if abs(r) > 0.7 else ("moderate" if abs(r) > 0.5 else "weak/none")
        sign = "+" if r >= 0 else "−"
        print(f"  delib% vs {label:<8}  r = {sign}{abs(r):.3f}  (n={n}, {strength})")
    print()

def view_battle_lengths(records):
    print("=" * 70)
    print("BATTLE LENGTHS BY MODEL")
    print("=" * 70)

    buckets = defaultdict(list)
    for r in records:
        if r["final_turn"] is not None:
            buckets[r["model"] or "(unknown)"].append(r)

    rows = []
    for model, rs in buckets.items():
        turns = [r["final_turn"] for r in rs]
        ticks = [r["battle_duration"] for r in rs if r["battle_duration"]]
        rows.append([
            model,
            len(rs),
            f"{sum(turns)/len(turns):.1f}",
            min(turns),
            max(turns),
            f"{sum(ticks)/len(ticks):.0f}" if ticks else "—",
        ])

    rows.sort(key=lambda r: r[0])
    fmt_table(
        ["model", "n", "mean turns", "min", "max", "mean ticks"],
        rows,
        aligns=["<", ">", ">", ">", ">", ">"],
    )
    print()


def view_matchups(records):
    print("=" * 70)
    print("MATCHUP TYPES")
    print("=" * 70)

    buckets = defaultdict(lambda: {"total": 0, "llm_wins": 0, "draws": 0})
    for r in records:
        key = r["matchup_type"] or "?"
        buckets[key]["total"] += 1
        if r["is_draw"]:
            buckets[key]["draws"] += 1
        elif r["won"]:
            buckets[key]["llm_wins"] += 1

    rows = []
    for k, b in buckets.items():
        rows.append([
            k,
            b["total"],
            b["llm_wins"],
            b["total"] - b["llm_wins"] - b["draws"],
            b["draws"],
            pct(b["llm_wins"], b["total"]),
        ])

    rows.sort(key=lambda r: r[0])
    fmt_table(
        ["matchup", "Total", "LLM W", "LLM L", "Draws", "LLM Win%"],
        rows,
        aligns=["<", ">", ">", ">", ">", ">"],
    )
    print()

def view_level_opponent_matrix(records, **kw):
    print("=" * 110)
    print("LEVEL × OPPONENT MATRIX")
    print("=" * 110)

    # Collect
    buckets = defaultdict(lambda: {
        "w": 0, "l": 0, "d": 0, "combat": [], "dmg_eff": [],
    })
    for r in records:
        level = r.get("map") or "?"
        variant = r.get("opponent_variant") or "?"
        b = buckets[(level, variant)]
        if r["is_draw"]:      b["d"] += 1
        elif r["won"]:        b["w"] += 1
        else:                 b["l"] += 1
        if r.get("combat_score") is not None:
            b["combat"].append(r["combat_score"])
        if r.get("damage_efficiency") is not None:
            b["dmg_eff"].append(r["damage_efficiency"])

    levels   = sorted({k[0] for k in buckets})
    variants = sorted({k[1] for k in buckets})

    # --- W/L matrix ---
    print("\nWin rate by (level × opponent):")
    headers = ["level"] + [f"{v} (n)" for v in variants]
    rows = []
    for lvl in levels:
        row = [lvl]
        for v in variants:
            b = buckets.get((lvl, v))
            if not b:
                row.append("—")
            else:
                n = b["w"] + b["l"] + b["d"]
                p = (100 * b["w"] / n) if n else 0
                row.append(f"{b['w']}/{n} ({p:.0f}%)")
        rows.append(row)
    fmt_table(headers, rows, aligns=["<"] + [">"] * len(variants))
    print()

    # --- Combat score matrix ---
    print("Mean combat score (damage dealt / enemy HP; 1.0 = wiped enemy):")
    rows = []
    for lvl in levels:
        row = [lvl]
        for v in variants:
            b = buckets.get((lvl, v))
            if not b or not b["combat"]:
                row.append("—")
            else:
                row.append(f"{statistics.fmean(b['combat']):.2f}")
        rows.append(row)
    fmt_table(headers, rows, aligns=["<"] + [">"] * len(variants))
    print()

    # --- Damage efficiency matrix ---
    print("Mean damage efficiency (0.5 = even trade; 1.0 = flawless):")
    rows = []
    for lvl in levels:
        row = [lvl]
        for v in variants:
            b = buckets.get((lvl, v))
            if not b or not b["dmg_eff"]:
                row.append("—")
            else:
                row.append(f"{statistics.fmean(b['dmg_eff']):.2f}")
        rows.append(row)
    fmt_table(headers, rows, aligns=["<"] + [">"] * len(variants))
    print()

def view_cell_matrix(records, human_records=None, **kw):
    """Per-model battle counts in each (level × variant) cell.

    The 'square' check: at n=64 per model every cell should be 16.
    Cells below the target are the ones the next batch should fill.
    """
    print("=" * 120)
    print("CELL MATRIX  (battle counts by level × variant)")
    print("=" * 120)
    print("  Columns: B=BaseBattlegroundScene, S=SmallArenaScene")
    print("  Below-target cells (<16) are marked with *")
    print()

    target = kw.get("target_cell", 16)

    def _bucket(rs, key_fn):
        out = defaultdict(lambda: defaultdict(int))
        for r in rs:
            key = key_fn(r)
            level = r.get("map") or "?"
            variant = r.get("opponent_variant") or "?"
            out[key][(level, variant)] += 1
        return out

    llm = _bucket(records, lambda r: r.get("model") or "?")

    levels = ["BaseBattlegroundScene", "SmallArenaScene"]
    variants = ["HA", "MD"]

    def _row(label, cells):
        row = [label]
        total = 0
        for lvl in levels:
            for var in variants:
                n = cells.get((lvl, var), 0)
                cell = f"{n}*" if 0 < n < target else str(n)
                row.append(cell)
                total += n
        row.append(str(total))
        row.append(f"{total}/{len(levels)*len(variants)*target}")
        return row

    rows = [_row(m, cells) for m, cells in sorted(llm.items())]

    if human_records is not None:
        h_cells = _bucket(human_records, lambda r: "HUMAN (all players)")
        for m, cells in sorted(h_cells.items()):
            rows.append(_row(m, cells))

    fmt_table(
        ["model", "B-HA", "B-MD", "S-HA", "S-MD", "Total", "Progress"],
        rows,
        aligns=["<", ">", ">", ">", ">", ">", "<"],
    )
    print()
    print(f"  target per cell = {target}  (n={target*4} per model)")
    print()

def view_quality(records, group_by="variant"):
    """Aggregate quality metrics per variant / cohort / model."""
    print("=" * 110)
    print(f"QUALITY METRICS BY {group_by.upper()}  (win/loss-independent skill)")
    print("=" * 110)
    _print_quality_legend()

    def key_fn(r):
        if group_by == "variant":
            return r.get("opponent_variant") or "?"
        if group_by == "cohort":
            return r.get("player_id") or "?"
        if group_by == "model":
            return r.get("model") or "?"
        return "?"

    buckets = _aggregate_quality(records, key_fn)
    rows = [
        _quality_row([key], _summarize_quality_bucket(b))
        for key, b in sorted(buckets.items())
    ]
    fmt_table(
        [group_by, "n", "W%", "combat", "dmgEff", "killRt", "survive", "ttfk"],
        rows,
        aligns=["<", ">", ">", ">", ">", ">", ">", ">"],
    )
    print()

def view_quality_llm_by_model(records, **kw):
    """LLM quality per (variant, model) — which model does best against which AI."""
    print("=" * 120)
    print("LLM QUALITY BY (VARIANT × MODEL)")
    print("=" * 120)
    _print_quality_legend()

    def key_fn(r):
        return (r.get("opponent_variant") or "?",
                r.get("model") or "?")

    buckets = _aggregate_quality(records, key_fn)
    rows = []
    for (variant, model), b in sorted(buckets.items()):
        s = _summarize_quality_bucket(b)
        rows.append(_quality_row([variant, model], s))

    fmt_table(
        ["variant", "model", "n", "W%", "combat", "dmgEff",
         "killRt", "survive", "ttfk"],
        rows,
        aligns=["<", "<", ">", ">", ">", ">", ">", ">", ">"],
    )
    print()

    # Per-model aggregates (collapse variant) for a quick summary
    print("Per-model totals (all variants collapsed):")
    model_buckets = _aggregate_quality(
        records, lambda r: r.get("model") or "?"
    )
    rows = [
        _quality_row([m], _summarize_quality_bucket(b))
        for m, b in sorted(model_buckets.items())
    ]
    fmt_table(
        ["model", "n", "W%", "combat", "dmgEff", "killRt", "survive", "ttfk"],
        rows,
        aligns=["<", ">", ">", ">", ">", ">", ">", ">"],
    )
    print()

def view_exact_counts(records, human_recs):
    """Exact W-L-D counts per (player x map x variant). No percentages.

    Ground-truth verification table: use it to check that per-cell numbers
    quoted from other views/summaries come from the same battle set
    (expected: 20 per model x map x variant in the combatsC grid; 10 per
    map x variant for the pooled humans).
    """
    print("=" * 78)
    print("EXACT W-L-D COUNTS BY (PLAYER x MAP x VARIANT)")
    print("=" * 78)
    buckets = {}
    for r in records:
        key = (r.get("model") or "?", r.get("map") or "?",
               r.get("opponent_variant") or "?")
        b = buckets.setdefault(key, {"w": 0, "l": 0, "d": 0})
        if r.get("is_draw"):
            b["d"] += 1
        elif r.get("won"):
            b["w"] += 1
        else:
            b["l"] += 1
    for r in human_recs:
        key = ("human", r.get("map") or "?",
               r.get("opponent_variant") or "?")
        b = buckets.setdefault(key, {"w": 0, "l": 0, "d": 0})
        if r.get("is_draw"):
            b["d"] += 1
        elif r.get("won"):
            b["w"] += 1
        else:
            b["l"] += 1
    rows = []
    for (p, m, v), b in sorted(buckets.items(),
                               key=lambda kv: (kv[0][0] != "human",
                                               *kv[0])):
        rows.append([p, m, v, b["w"], b["l"], b["d"],
                     b["w"] + b["l"] + b["d"]])
    fmt_table(
        ["player", "map", "variant", "W", "L", "D", "n"],
        rows,
        aligns=["<", "<", "<", ">", ">", ">", ">"],
    )
    print()


def view_invalid_rates(records, human_recs):
    """Invalid-action rate per player: fraction of submitted commands the
    engine rejected (JSON parse failure or illegal action), from the same
    validity definition as the combat pipeline's inv% (invalid / (commands
    + invalid)).

    Prints:
      1. pooled per player (all their battles),
      2. per map,
      3. per map x variant (condition dependence),
      4. rejection-type split (parse failures vs rule rejections, by the
         engine's NVLD event types).
    For each row both the POOLED rate (total invalid / total submitted) and
    the MEAN-OF-BATTLES rate (average of per-battle rates, the number the
    tier gates and earlier summaries quote) are shown; they differ when
    battles have very different denominators.
    """
    print("=" * 100)
    print("INVALID ACTION RATE BY PLAYER  (rejected commands / submitted commands)")
    print("=" * 100)
    print("  submitted = engine-executed commands + rejected (NVLD) commands;")
    print("  pooled    = total invalid / total submitted (all battles);")
    print("  mean/bat  = mean of per-battle rates (the inv% the tier gates use);")
    print("  strict    = pooled excluding NoResponse turns (a NoResponse is a")
    print("              skipped turn: nothing was submitted, so it is neither")
    print("              a parse failure nor an illegal action; strict removes")
    print("              it from numerator and denominator).")
    print()

    def _agg(rs):
        inv = sum(r.get("invalid_total") or 0 for r in rs)
        cmd = sum(r.get("commands_total") or 0 for r in rs)
        noresp = sum((r.get("invalid_by_type") or {}).get("NoResponse", 0)
                     for r in rs)
        rates = [r["invalid_rate"] for r in rs if r.get("invalid_rate") is not None]
        inv_strict = inv - noresp
        return {
            "battles": len(rs),
            "invalid": inv,
            "commands": cmd,
            "submitted": cmd + inv,
            "pooled": (inv / (cmd + inv)) if (cmd + inv) else None,
            "mean_bat": (sum(rates) / len(rates)) if rates else None,
            "strict": (inv_strict / (inv_strict + cmd)) if (inv_strict + cmd) else None,
            "types": Counter(),
            "_rows": rs,
        }

    def _add_types(a):
        for r in a["_rows"]:
            for t, c in (r.get("invalid_by_type") or {}).items():
                a["types"][t] += c
        return a

    def _row(label, a):
        def _r(v):
            return f"{100 * v:.1f}%" if v is not None else "—"
        return [label, a["battles"], a["commands"], a["invalid"],
                _r(a["pooled"]), _r(a["mean_bat"]), _r(a["strict"])]

    # ---- pooled per player ----
    order = []
    per = {}
    for r in records:
        m = r.get("model") or "?"
        if m not in per:
            per[m] = {"rows": []}
            order.append(m)
        per[m]["rows"].append(r)
    if human_recs:
        per["human"] = {"rows": list(human_recs)}
        order.append("human")

    aggs = {}
    for m in order:
        aggs[m] = _add_types(_agg(per[m]["rows"]))

    print("Pooled per player (all battles):")
    fmt_table(
        ["player", "battles", "commands", "invalid", "pooled", "mean/bat",
         "strict"],
        [_row(m, aggs[m]) for m in order],
        aligns=["<", ">", ">", ">", ">", ">", ">"],
    )
    print()

    # ---- per map ----
    print("Per map:")
    rows = []
    for m in order:
        for mp in ("BaseBattlegroundScene", "SmallArenaScene"):
            rs = [r for r in per[m]["rows"] if r.get("map") == mp]
            if rs:
                rows.append(_row(f"{m} | {mp}", _agg(rs)))
    fmt_table(
        ["player | map", "battles", "commands", "invalid", "pooled",
         "mean/bat", "strict"],
        rows, aligns=["<", ">", ">", ">", ">", ">", ">"],
    )
    print()

    # ---- per map x variant ----
    print("Per map x variant:")
    rows = []
    for m in order:
        rs_all = per[m]["rows"]
        for mp in ("BaseBattlegroundScene", "SmallArenaScene"):
            for v in sorted({r.get("opponent_variant") or "?" for r in rs_all}):
                rs = [r for r in rs_all
                      if r.get("map") == mp
                      and (r.get("opponent_variant") or "?") == v]
                if rs:
                    rows.append(_row(f"{m} | {mp} | {v}", _agg(rs)))
    fmt_table(
        ["player | map | variant", "battles", "commands", "invalid",
         "pooled", "mean/bat", "strict"],
        rows, aligns=["<", ">", ">", ">", ">", ">", ">"],
    )
    print()

    # ---- rejection-type split ----
    print("Rejection-type split (engine NVLD event types; pooled per player):")
    all_types = sorted({t for a in aggs.values() for t in a["types"]})
    rows = []
    for m in order:
        rows.append([m] + [aggs[m]["types"].get(t, 0) for t in all_types])
    fmt_table(["player"] + all_types, rows,
              aligns=["<"] + [">"] * len(all_types))
    print()

    # ---- sanity checks ----
    if human_recs:
        h = aggs["human"]
        if h["invalid"] > 0:
            print(f"  NOTE: humans show {h['invalid']} invalid commands "
                  f"({h['types']}) — expected ~0 by construction; check "
                  f"whether the definition is picking up timeouts/skips.")
        else:
            print("  Humans: 0 invalid commands (expected by construction). ✓")
    print()


def view_quality_players(records, human_recs, human_only=False):
    """Quality metrics for every player in one table: LLM models + humans.

    One row per LLM model (in first-appearance order), then a pooled
    "human" row and one row per human session cohort (human/htest3, ...).
    Same aggregation code path (_aggregate_quality/_summarize_quality_bucket)
    as the other quality views, so metric definitions are identical by
    construction; the pooled human row over unfiltered records reproduces
    the human values of the by-variant view pooled over variants.

    A second block prints player × variant so per-variant human rows can be
    regression-checked against `--view quality` digit-for-digit.

    Warnings: if row n values are inconsistent across players (filter
    mistake), a warning line is printed rather than silently aggregating.
    """
    print("=" * 118)
    print("QUALITY METRICS BY PLAYER  (LLM models + humans, win/loss-independent skill)")
    print("=" * 118)
    _print_quality_legend()

    # --- collect player buckets ------------------------------------------
    model_order = []  # first-appearance order
    for r in records:
        m = r.get("model") or "?"
        if m not in model_order:
            model_order.append(m)
    # One _aggregate_quality pass per model keeps a single code path.
    model_buckets = {}
    for m in model_order:
        model_buckets[m] = _aggregate_quality(
            [r for r in records if (r.get("model") or "?") == m],
            lambda r, m=m: m,
        )[m]

    human_pool = None
    cohort_buckets = {}
    if human_recs:
        human_pool = _aggregate_quality(human_recs, lambda r: "human")["human"]
        for r in human_recs:
            c = r.get("player_id") or "?"
            if c not in cohort_buckets:
                cohort_buckets[c] = []
            cohort_buckets[c].append(r)
        cohort_buckets = {
            c: _aggregate_quality(rs, lambda r: c)[c]
            for c, rs in cohort_buckets.items()
        }

    def _fmt2(v):
        return f"{v:.2f}" if v is not None else "—"

    def _row(label, s):
        # Same metric formats as _quality_row (ttfk at .1f) so the
        # per-variant human rows match `--view quality` digit-for-digit;
        # atk/kill is an extra column (2 decimals).
        return [
            label, s["n"],
            f"{s['w']}/{s['n']} ({s['win_pct']:.0f}%)",
            f"[{fmt_ci(s['w'], s['n'])}]",
            _fmt2(s["combat"]), _fmt2(s["dmg_eff"]), _fmt2(s["kill_ratio"]),
            _fmt2(s["survival"]),
            f"{s['ttfk']:.1f}" if s["ttfk"] is not None else "—",
            _fmt2(s["attacks_per_kill"]),
        ]

    rows = []
    ns = []
    if not human_only:
        for m in model_order:
            s = _summarize_quality_bucket(model_buckets[m])
            rows.append(_row(m, s))
            ns.append(s["n"])
    if human_pool is not None:
        s = _summarize_quality_bucket(human_pool)
        rows.append(_row("human", s))
        ns.append(s["n"])
        for c in sorted(cohort_buckets):
            s = _summarize_quality_bucket(cohort_buckets[c])
            rows.append(_row(f"human/{c}", s))
            ns.append(s["n"])

    fmt_table(
        ["player", "n", "W%", "95% CI", "combat", "dmgEff", "killRt",
         "survive", "ttfk", "atk/kill"],
        rows,
        aligns=["<", ">", ">", "<", ">", ">", ">", ">", ">", ">"],
    )

    # --- n consistency warning --------------------------------------------
    if ns and len(set(ns)) > 1:
        print()
        print(f"  WARNING: inconsistent n across players "
              f"(min={min(ns)}, max={max(ns)}); "
              f"expected equal n per player (80 unfiltered, 40 per map or "
              f"gene filter, 20 per map+gene cell). Check filters before "
              f"quoting these rows.")

    # --- bonus block: player × variant -------------------------------------
    print()
    print("Per-variant within player (regression check: human rows here "
          "match `--view quality` on the same filtered set):")
    print()
    sub_rows = []
    for m in model_order:
        vb = _aggregate_quality(
            [r for r in records if (r.get("model") or "?") == m],
            lambda r: (m, r.get("opponent_variant") or "?"),
        )
        for (mm, v), b in sorted(vb.items()):
            sub_rows.append(_row(f"{mm} | {v}", _summarize_quality_bucket(b)))
    if human_recs:
        vb = _aggregate_quality(
            human_recs,
            lambda r: ("human", r.get("opponent_variant") or "?"),
        )
        for (h, v), b in sorted(vb.items()):
            sub_rows.append(_row(f"{h} | {v}", _summarize_quality_bucket(b)))
    fmt_table(
        ["player | variant", "n", "W%", "95% CI", "combat", "dmgEff",
         "killRt", "survive", "ttfk", "atk/kill"],
        sub_rows,
        aligns=["<", ">", ">", "<", ">", ">", ">", ">", ">", ">"],
    )
    print()


def view_quality_comparison(human_recs, llm_recs, **kw):
    """Side-by-side human vs LLM quality, per variant."""
    print("=" * 120)
    print("QUALITY COMPARISON:  HUMANS vs LLMs  (per opponent variant)")
    print("=" * 120)
    _print_quality_legend()
    print("  Δ = LLM − Human. Negative Δ means the LLM performed worse.")
    print()

    h_buckets = _aggregate_quality(
        human_recs, lambda r: r.get("opponent_variant") or "?"
    )
    l_buckets = _aggregate_quality(
        llm_recs, lambda r: r.get("opponent_variant") or "?"
    )

    variants = [v for v in sorted(set(h_buckets) | set(l_buckets))
                if h_buckets.get(v, {}).get("n", 0) > 0
                and l_buckets.get(v, {}).get("n", 0) > 0]

    def _fmt_delta(a, b, decimals, pct=False):
        if a is None or b is None:
            return "—"
        d = b - a
        if pct:
            sign = "+" if d >= 0 else "−"
            return f"{sign}{abs(d):.{decimals}f}pp"
        sign = "+" if d >= 0 else "−"
        return f"{sign}{abs(d):.{decimals}f}"

    rows = []
    for variant in variants:
        h = _summarize_quality_bucket(h_buckets.get(variant, _empty_quality_bucket()))
        l = _summarize_quality_bucket(l_buckets.get(variant, _empty_quality_bucket()))

        rows.append([
            variant, "n",
            str(h["n"]) if h["n"] else "—",
            str(l["n"]) if l["n"] else "—",
            f"+{l['n'] - h['n']}" if h["n"] and l["n"] else "—",
        ])
        rows.append([
            variant, "W%",
            f"{h['win_pct']:.0f}%" if h["n"] else "—",
            f"{l['win_pct']:.0f}%" if l["n"] else "—",
            _fmt_delta(h["win_pct"] if h["n"] else None,
                       l["win_pct"] if l["n"] else None, 1, pct=True),
        ])
        for metric in ["combat", "dmg_eff", "kill_ratio", "survival", "ttfk"]:
            rows.append([
                variant, metric,
                f"{h[metric]:.2f}" if h[metric] is not None else "—",
                f"{l[metric]:.2f}" if l[metric] is not None else "—",
                _fmt_delta(h[metric], l[metric], 2),
            ])
        rows.append(["", "", "", "", ""])  # spacer

    fmt_table(
        ["variant", "metric", "human", "LLM", "Δ"],
        rows,
        aligns=["<", "<", ">", ">", ">"],
    )
    print()

def view_sides(records):
    print("=" * 78)
    print("SIDE SPLIT BY (AU VARIANT × LLM MODEL)")
    print("=" * 78)

    buckets = defaultdict(lambda: {"Red": 0, "Green": 0})
    for r in records:
        variant = r.get("opponent_variant") or "(none)"
        model = r["model"] or "?"
        side = r.get("llm_side")
        key = (variant, model)
        if side in ("Red", "Green"):
            buckets[key][side] += 1

    rows = []
    for (v, m), b in sorted(buckets.items()):
        total = b["Red"] + b["Green"]
        rows.append([v, m, b["Red"], b["Green"], total])

    fmt_table(
        ["AU", "model", "Red-LLM", "Green-LLM", "Total"],
        rows,
        aligns=["<", "<", ">", ">", ">"],
    )
    print()
    print("Red-LLM   = LLM plays Red, AU plays Green.")
    print("Green-LLM = LLM plays Green, AU plays Red.")
    print()

def view_model_ranking(llm_recs, human_recs):
    print("=" * 140)
    print("MODEL RANKING vs HUMAN BASELINE")
    print("=" * 140)

    # Human reference (HA + MD only — AG has no LLM data)
    h_buckets = _aggregate_quality(
        human_recs, lambda r: r.get("opponent_variant") or "?"
    )
    h_rows = []
    for variant in ("HA", "MD"):
        if variant in h_buckets:
            h_rows.append(_summarize_quality_bucket(h_buckets[variant]))
    if not h_rows:
        print("  (no human baseline data — aborting)")
        return

    def _combine(rows):
        n = sum(r["n"] for r in rows)
        w = sum(r["w"] for r in rows)
        c = statistics.fmean([r["combat"]   for r in rows if r["combat"]   is not None]) if any(r["combat"]   is not None for r in rows) else None
        s = statistics.fmean([r["survival"] for r in rows if r["survival"] is not None]) if any(r["survival"] is not None for r in rows) else None
        d = statistics.fmean([r["dmg_eff"]  for r in rows if r["dmg_eff"]  is not None]) if any(r["dmg_eff"]  is not None for r in rows) else None
        k = statistics.fmean([r["kill_ratio"] for r in rows if r["kill_ratio"] is not None]) if any(r["kill_ratio"] is not None for r in rows) else None
        return {
            "n": n, "w": w,
            "win_pct": (100 * w / n) if n else 0.0,
            "combat": c, "survival": s, "dmg_eff": d, "kill_ratio": k,
        }

    h_comb = _combine(h_rows)
    h_qi   = _quality_index(h_comb)

    print(f"  Human baseline (HA+MD):  "
          f"{h_comb['w']}/{h_comb['n']} = {h_comb['win_pct']:.0f}%   "
          f"combat={h_comb['combat']:.2f}  survive={h_comb['survival']:.2f}  "
          f"dmgEff={h_comb['dmg_eff']:.2f}  killRt={h_comb['kill_ratio']:.2f}")
    print(f"  Human Quality Index:     {h_qi:.3f}")
    print()

    print("  Tiers (relative to human QI; see gates and latency cap below):")
    print("    ABOVE HUMAN  QI/h >= 1.02")
    print("    HUMAN-EQUIV  QI/h >= 0.90")
    print("    COMPETITIVE  QI/h >= 0.75")
    print("    WEAK         QI/h >= 0.50")
    print("    BROKEN       QI/h <  0.50  OR  gate triggered")
    print("    Gates:       invalid_rate > 30%, combat < 0.65, attacks/turn < 0.25")
    print("    Latency cap: SLOW -> ≤ COMPETITIVE;  CRAWLING -> ≤ WEAK")
    print()

    m_buckets = _aggregate_quality(
        llm_recs, lambda r: r.get("model") or "?"
    )

    rows = []
    for model, b in m_buckets.items():
        s = _summarize_quality_bucket(b)
        if s["n"] == 0:
            continue
        qi     = _quality_index(s)
        ratio  = qi / h_qi if h_qi > 0 else 0
        base   = _tier_from_ratio(ratio)
        gated, reasons = _apply_gates(s, base)
        band   = _latency_band(s.get("response_ms"))
        final, capped = _apply_latency_cap(gated, band)

        tier_str = final
        if capped:
            tier_str += f" (capped from {gated})"
        if reasons:
            tier_str = f"BROKEN [{'; '.join(reasons)}]"

        rows.append([
            model,
            s["n"],
            f"{s['win_pct']:.0f}%",
            f"{qi:.2f}",
            f"{ratio:.2f}",
            tier_str,
            band,
            f"{s['combat']:.2f}"     if s["combat"]           is not None else "—",
            f"{s['dmg_eff']:.2f}"    if s["dmg_eff"]          is not None else "—",
            f"{s['kill_ratio']:.2f}" if s["kill_ratio"]       is not None else "—",
            f"{s['survival']:.2f}"   if s["survival"]         is not None else "—",
            f"{s['attacks_per_turn']:.2f}" if s["attacks_per_turn"] is not None else "—",
            f"{s['invalid_rate']*100:.0f}%" if s["invalid_rate"] is not None else "—",
            f"{s['ttfk']:.1f}"       if s["ttfk"]             is not None else "—",
        ])

    rows.sort(key=lambda r: -float(r[3]))
    fmt_table(
        ["model", "n", "W%", "QI", "QI/h", "tier", "latency",
         "combat", "dmgEff", "killRt", "survive", "atk/t", "inv%", "ttfk"],
        rows,
        aligns=["<", ">", ">", ">", ">", "<", "<",
                ">", ">", ">", ">", ">", ">", ">"],
    )
    print()

def view_tier_summary(llm_recs, human_recs):
    """One line per model: tier + latency band. The figure for the abstract."""
    print("=" * 100)
    print("TIER SUMMARY  (one line per model)")
    print("=" * 100)

    h_buckets = _aggregate_quality(
        human_recs, lambda r: r.get("opponent_variant") or "?"
    )
    h_rows = [ _summarize_quality_bucket(h_buckets[v])
               for v in ("HA", "MD") if v in h_buckets ]
    if not h_rows:
        print("  (no human baseline)")
        return

    n = sum(r["n"] for r in h_rows)
    w = sum(r["w"] for r in h_rows)
    h_comb = {
        "win_pct":  (100 * w / n) if n else 0.0,
        "combat":   statistics.fmean([r["combat"]   for r in h_rows if r["combat"]   is not None]) if any(r["combat"]   is not None for r in h_rows) else None,
        "survival": statistics.fmean([r["survival"] for r in h_rows if r["survival"] is not None]) if any(r["survival"] is not None for r in h_rows) else None,
        "dmg_eff":  statistics.fmean([r["dmg_eff"]  for r in h_rows if r["dmg_eff"]  is not None]) if any(r["dmg_eff"]  is not None for r in h_rows) else None,
        "kill_ratio": statistics.fmean([r["kill_ratio"] for r in h_rows if r["kill_ratio"] is not None]) if any(r["kill_ratio"] is not None for r in h_rows) else None,
    }
    h_qi = _quality_index(h_comb)

    m_buckets = _aggregate_quality(
        llm_recs, lambda r: r.get("model") or "?"
    )
    tiers = defaultdict(list)
    for model, b in m_buckets.items():
        s = _summarize_quality_bucket(b)
        if s["n"] == 0:
            continue
        qi    = _quality_index(s)
        ratio = qi / h_qi if h_qi > 0 else 0
        base  = _tier_from_ratio(ratio)
        gated, _ = _apply_gates(s, base)
        band  = _latency_band(s.get("response_ms"))
        final, _ = _apply_latency_cap(gated, band)
        tiers[final].append(f"{model} ({s['win_pct']:.0f}%, {band})")

    order = ["ABOVE HUMAN", "HUMAN-EQUIV", "COMPETITIVE", "WEAK", "BROKEN"]
    for t in order:
        if t in tiers:
            print(f"  {t:<14}  {', '.join(tiers[t])}")
    print()

def view_decisions(records):
    """How the LLM did per decision type — placeholder for future use."""
    print("=" * 70)
    print("DECISION REASON BREAKDOWN")
    print("=" * 70)

    buckets = defaultdict(lambda: {"total": 0, "draws": 0, "timeout": 0,
                                    "survivors": 0, "elim": 0})
    for r in records:
        reason = r["win_reason"] or "(none)"
        b = buckets[reason]
        b["total"] += 1
        if reason == "max_turns_no_elimination":
            b["timeout"] += 1
        elif reason == "timeout_survivors":
            b["survivors"] += 1
        elif reason == "timeout_tie":
            b["draws"] += 1
        elif reason == "elimination":
            b["elim"] += 1

    rows = []
    for reason, b in buckets.items():
        rows.append([reason, b["total"]])
    rows.sort(key=lambda r: -r[1])

    fmt_table(["win_reason", "count"], rows, aligns=["<", ">"])
    print()

def view_human_player_matrix(records, **kw):
    """Per-player win/loss matrix by opponent variant."""
    print("=" * 110)
    print("HUMAN PERFORMANCE BY PLAYER × OPPONENT VARIANT")
    print("=" * 110)
    print("  Cell format:  wins / battles  (win%)")
    print("  — = no battles recorded in that cell (different cohorts tested different variant sets)")
    print()

    players = defaultdict(lambda: defaultdict(lambda: {"w": 0, "l": 0, "d": 0}))
    cohorts = {}
    totals  = defaultdict(lambda: {"w": 0, "l": 0, "d": 0})

    for r in records:
        player  = r.get("session_tag") or "(unknown)"
        cohort  = r.get("player_id")   or "?"
        variant = r.get("opponent_variant") or "?"
        cohorts[player] = cohort

        b = players[player][variant]
        if r.get("is_draw"):      b["d"] += 1
        elif r.get("won"):        b["w"] += 1
        else:                     b["l"] += 1

        t = totals[variant]
        if r.get("is_draw"):      t["d"] += 1
        elif r.get("won"):        t["w"] += 1
        else:                     t["l"] += 1

    variants = sorted({v for p in players.values() for v in p.keys()})

    rows = []
    for player in sorted(players.keys(), key=lambda p: (cohorts.get(p, ""), p)):
        row = [player, cohorts[player]]
        w_sum = l_sum = d_sum = 0
        for v in variants:
            b = players[player].get(v)
            if not b:
                row.append("—")
                continue
            n = b["w"] + b["l"] + b["d"]
            row.append(f"{b['w']}/{n} ({100*b['w']/n:.0f}%)")
            w_sum += b["w"]; l_sum += b["l"]; d_sum += b["d"]
        n_sum = w_sum + l_sum + d_sum
        row.append(f"{w_sum}/{n_sum} ({100*w_sum/n_sum:.0f}%)" if n_sum else "—")
        row.append(f"[{fmt_ci(w_sum, n_sum)}]" if n_sum else "—")
        rows.append(row)

    footer = ["TOTAL", ""]
    for v in variants:
        t = totals[v]
        n = t["w"] + t["l"] + t["d"]
        footer.append(f"{t['w']}/{n} ({100*t['w']/n:.0f}%)" if n else "—")
    w_all = sum(t["w"] for t in totals.values())
    n_all = sum(t["w"] + t["l"] + t["d"] for t in totals.values())
    footer.append(f"{w_all}/{n_all} ({100*w_all/n_all:.0f}%)" if n_all else "—")
    footer.append(f"[{fmt_ci(w_all, n_all)}]" if n_all else "—")
    rows.append(footer)

    fmt_table(
        ["player", "cohort"] + variants + ["Total", "95% CI"],
        rows,
        aligns=["<", "<"] + [">"] * len(variants) + [">", "<"],
    )
    print()

def view_focus(records, group_by="model", **kw):
    """Focus-fire and attack-efficiency metrics."""
    print("=" * 110)
    print(f"FOCUS-FIRE & EFFICIENCY METRICS BY {group_by.upper()}")
    print("=" * 110)
    print("  distinct  = number of different enemy targets attacked (union across ships)")
    print("  atk/tgt   = enemy attacks / distinct_targets   (higher = more focused)")
    print("  top share = fraction of attacks on the most-attacked enemy")
    print("              0.33 = even across 3;  1.0 = all attacks on one")
    print("  kills     = mean kills per battle")
    print("  atk/kill  = enemy attacks per kill   (3.0 = baseline, > 4.0 = wasted)")
    print("              — = never killed anything")
    print("  Excludes attacks on self, allies, waves, and neutral Targets.")
    print()

    def _key(r):
        if group_by == "model":
            return r.get("model") or r.get("player_id") or "?"
        if group_by == "variant":
            return r.get("opponent_variant") or "?"
        if group_by == "cohort":
            return r.get("player_id") or "?"
        return "?"

    buckets = defaultdict(lambda: {
        "n": 0,
        "attacks_per_target": [], "top_target_share": [],
        "distinct_targets": [], "enemy_attacks": [],
        "kills": [], "attacks_per_kill": [],
    })
    for r in records:
        b = buckets[_key(r)]
        b["n"] += 1
        for k in ("attacks_per_target", "top_target_share",
                  "distinct_targets", "enemy_attacks",
                  "kills", "attacks_per_kill"):
            v = r.get(k)
            if v is not None:
                b[k].append(v)

    rows = []
    for key, b in sorted(buckets.items()):
        rows.append([
            key,
            b["n"],
            f"{statistics.fmean(b['enemy_attacks']):.1f}"      if b["enemy_attacks"]      else "—",
            f"{statistics.fmean(b['distinct_targets']):.1f}"   if b["distinct_targets"]   else "—",
            f"{statistics.fmean(b['attacks_per_target']):.2f}" if b["attacks_per_target"] else "—",
            f"{statistics.fmean(b['top_target_share']):.2f}"   if b["top_target_share"]   else "—",
            f"{statistics.fmean(b['kills']):.2f}"              if b["kills"]              else "—",
            f"{statistics.fmean(b['attacks_per_kill']):.2f}"   if b["attacks_per_kill"]   else "—",
        ])
    fmt_table(
        [group_by, "n", "enemy atks", "distinct", "atk/tgt",
         "top share", "kills", "atk/kill"],
        rows,
        aligns=["<", ">", ">", ">", ">", ">", ">", ">"],
    )
    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

VIEWS = {"overview": view_overview, "wins": view_wins_by_model, "wins-vs": view_wins_by_model_and_opponent,
         "wins-first-mover": view_wins_by_model_first_mover,
         "times": view_response_times, "lengths": view_battle_lengths, "matchups": view_matchups,
         "decisions": view_decisions, "variants": view_variants, "sides": view_sides, "side-results": view_side_results,
         "raw": view_raw, "humans": view_humans, "humans-first-mover": view_humans_first_mover, "human-vs-au": view_human_vs_au, "levels": view_levels,
         "human-turns": view_human_turns, "human-battles": view_human_per_battle, "hard-turns": view_hard_turns,
         "hard-turns-summary": view_hard_turns_quiet, "view-model-ranking": view_model_ranking,
         "deliberation-vs-outcome": view_deliberation_vs_outcome, "level-opponent-matrix": view_level_opponent_matrix,
         "quality": view_quality, "quality-by-cohort": lambda r, **kw: view_quality(r, group_by="cohort"),
         "quality-players": view_quality_players, "exact-counts": view_exact_counts, "invalid-rates": view_invalid_rates,
         "quality-llm": view_quality, "quality-llm-by-model": view_quality_llm_by_model,
         "quality-comparison": lambda *a, **kw: None, "human-players": view_human_player_matrix}
VIEWS.update({
    "tier-summary":  None,   # handled specially (needs both rec lists)
    "model-ranking": None,   # handled specially
    "focus":         view_focus,
    "focus-variant": lambda r, **kw: view_focus(r, group_by="variant"),
    "focus-cohort":  lambda r, **kw: view_focus(r, group_by="cohort"),
    "human-quality": view_human_quality,
    "cell-matrix": None,   # special-dispatch: needs both lists
})

def _parse_turn_list(value):
    return [int(v.strip()) for v in value.split(",") if v.strip()]

def main():
    ap = argparse.ArgumentParser(description="Summarise a compiled battles JSONL.")
    ap.add_argument("jsonl", help="Path to compiled battles JSONL.")
    ap.add_argument("--view", choices=list(VIEWS.keys()),
                    help="Print a single view. Default: all.")
    ap.add_argument("--map",
                    help="Filter to a single map. Use --map list to print "
                         "the available maps in this JSONL and exit.")
    ap.add_argument("--model",
                    help="Filter to a single LLM model. Use --model list to "
                         "print the available models and exit.")
    ap.add_argument("--prompt",
                    help="Filter to a single prompt. Use --prompt list to "
                         "print the available prompts and exit.")
    ap.add_argument("--full-file-name", action="store_true",
                    help="For --view raw: print the full source filename "
                         "(no truncation). Useful for identifying corrupted logs.")
    ap.add_argument("--exclude-draws", action="store_true",
                    help="Drop draw records before aggregating.")
    ap.add_argument("--source", help="Filter by source filename (substring).")
    ap.add_argument("--gene",
                    help="Filter by AU variant short name(s), comma-separated "
                         "for multiple, e.g. --gene CA or --gene CA,MD. "
                         "Use --gene list to print the available variants and exit.")
    ap.add_argument("--player", nargs="+",
                    help="Filter by player_id (extraText). Multiple allowed, "
                         "e.g. --player htests2 htest3. Use --player list to "
                         "print the available players and exit.")
    ap.add_argument("--matchup",
                    help="Filter by matchup_type. Use --matchup list to print "
                         "the available matchup types and exit.")
    ap.add_argument("--session",
                    help="Filter by session_tag (from extraText). Use "
                         "--session list to print the available session tags "
                         "and exit.")
    ap.add_argument("--turn", type=int,
                    help="For --view hard-turns: show only this turn.")
    ap.add_argument("--ignore-turn", type=_parse_turn_list, action="append",
                    default=[], metavar="N[,N...]",
                    help="Skip these turn numbers (repeatable; commas allowed). "
                         "Applies to --view hard-turns and --view hard-turns-summary.")
    ap.add_argument("--snap-dur", type=float, default=20.0,
                    help="Snap turn: max duration in seconds (default 20).")
    ap.add_argument("--snap-gap", type=float, default=2.0,
                    help="Snap turn: max commit gap in seconds (default 2).")
    ap.add_argument("--delib-dur", type=float, default=45.0,
                    help="Deliberate turn: min duration in seconds (default 45).")
    ap.add_argument("--delib-gap", type=float, default=10.0,
                    help="Deliberate turn: min max-gap in seconds (default 10).")
    ap.add_argument("--delib-ratio", type=float, default=2.5,
                    help="Deliberate turn: min max/mean gap ratio (default 2.5).")
    ap.add_argument("--human-only", action="store_true",
                    help="Run views over human battles only: the view's "
                         "record set is the human records instead of the "
                         "LLM records. --model then filters the opponent "
                         "model, --gene the opponent AU variant, and "
                         "--player/--session/--map/--matchup filter as usual.")
    ap.add_argument("--target-cell", type=int, default=16,
                    help="For --view cell-matrix: target count per cell (default 16).")

    args = ap.parse_args()

    # Flatten [ [1,2], [3] ] -> {1, 2, 3}
    ignore_turns = {n for group in args.ignore_turn for n in group}

    battles = load_battles(args.jsonl)
    if not battles:
        print("No battles loaded.")
        return

    # ---- "list" sentinels: print the valid values for a filter and exit ----
    _LIST = {"list", "?", "help", "choices"}
    if args.map and args.map.lower() in _LIST:
        _print_filter_choices(
            "--map", "maps",
            (b.get("summary", {}).get("map") for b in battles))
        return

    # Filter battles first, then extract records from the survivors.
    if args.map:
        battles = [b for b in battles
                   if b.get("summary", {}).get("map") == args.map]

    records = llm_records(battles)

    human_recs = human_records(battles)

    # ---- more "list" sentinels (record-level filters) ----
    if args.model and args.model.lower() in _LIST:
        _print_filter_choices(
            "--model", "LLM models",
            [r.get("model") for r in records]
            + [r.get("opponent_model") for r in human_recs])
        return
    if args.prompt and args.prompt.lower() in _LIST:
        _print_filter_choices("--prompt", "prompts",
                              (r.get("prompt") for r in records))
        return
    if args.gene and args.gene.lower() in _LIST:
        _print_filter_choices(
            "--gene", "AU variant short names",
            [r.get("opponent_variant") for r in records]
            + [r.get("opponent_variant") for r in human_recs])
        return
    if args.player and args.player == ["list"]:
        _print_filter_choices("--player", "human players (player_id)",
                              (r.get("player_id") for r in human_recs))
        return
    if args.matchup and args.matchup.lower() in _LIST:
        _print_filter_choices(
            "--matchup", "matchup types",
            [r.get("matchup_type") for r in records]
            + [r.get("matchup_type") for r in human_recs])
        return
    if args.session and args.session.lower() in _LIST:
        _print_filter_choices("--session", "session tags",
                              (r.get("session_tag") for r in human_recs))
        return

    if args.player:
        wanted = set(args.player)
        human_recs = [r for r in human_recs
                      if r.get("player_id") in wanted]
    if args.matchup:
        human_recs = [r for r in human_recs if r.get("matchup_type") == args.matchup]

    if args.session:
        human_recs = [r for r in human_recs
                      if r.get("session_tag") == args.session]

    if args.model:
        records = [r for r in records if r["model"] == args.model]
    if args.prompt:
        records = [r for r in records if r["prompt"] == args.prompt]
    if args.exclude_draws:
        records = [r for r in records if not r["is_draw"]]
    if args.source:
        records = [r for r in records if args.source in (r["source"] or "")]
    if args.gene:
        wanted = {g.strip() for g in args.gene.split(",") if g.strip()}
        records = [
            r for r in records
            if r.get("opponent_variant")
            and wanted & set(r["opponent_variant"].split(";"))
        ]
        # --gene must also filter the human records, even when
        # --human-only was NOT passed: human views (humans,
        # humans-first-mover, ...) read human_recs directly, and for human
        # battles the opponent_variant is the AU variant.
        human_recs = [
            r for r in human_recs
            if r.get("opponent_variant")
            and wanted & set(r["opponent_variant"].split(";"))
        ]

    # Drop truncated/corrupt logs automatically
    records = [r for r in records if (r.get("final_turn") or 0) >= 1]
    records = [r for r in records if r.get("winner_side") is not None or r.get("is_draw")]
    human_recs = [r for r in human_recs if (r.get("final_turn") or 0) >= 1]
    human_recs = [r for r in human_recs if r.get("winner_side") is not None or r.get("is_draw")]

    if args.human_only:
        # Apply the record-oriented filters to the human records as well,
        # then substitute them for the LLM record set.
        if args.exclude_draws:
            human_recs = [r for r in human_recs if not r["is_draw"]]
        if args.source:
            human_recs = [r for r in human_recs
                          if args.source in (r.get("source") or "")]
        if args.gene:
            wanted = {g.strip() for g in args.gene.split(",") if g.strip()}
            human_recs = [
                r for r in human_recs
                if r.get("opponent_variant")
                and wanted & set(r["opponent_variant"].split(";"))
            ]
        if args.model:
            # For human battles the only model involved is the opponent's.
            human_recs = [r for r in human_recs
                          if r.get("opponent_model") == args.model]
        records = human_recs


    human_views = {
        "humans", "humans-first-mover", "human-vs-au", "levels",
        "human-turns", "human-battles", "hard-turns-summary",
        "deliberation-vs-outcome",
        "level-opponent-matrix",
        "quality",
        "quality-by-cohort",
        "human-players",
        "human-quality"
    }

    if args.view:
        if args.view == "quality-comparison":
            view_quality_comparison(human_recs, records)
        elif args.view == "cell-matrix":
            view_cell_matrix(records, human_recs,
                             target_cell=args.target_cell)
        elif args.view == "model-ranking":
            view_model_ranking(records, human_recs)
        elif args.view == "tier-summary":
            view_tier_summary(records, human_recs)
        elif args.view == "quality-players":
            # Needs both record sets: LLM models and humans in one table.
            view_quality_players(records, human_recs,
                                 human_only=args.human_only)
        elif args.view == "exact-counts":
            view_exact_counts(records, human_recs)
        elif args.view == "invalid-rates":
            view_invalid_rates(records, human_recs)
        elif args.view == "raw":
            view_raw(records, full_name=args.full_file_name)
        elif args.view == "hard-turns":
            view_hard_turns(
                human_recs,
                turn_filter=args.turn,
                ignore_turns=ignore_turns,
                max_gap_ratio=args.delib_ratio,
                min_duration_s=args.delib_dur,
            )
        elif args.view == "hard-turns-summary":
            view_hard_turns_quiet(human_recs, ignore_turns=ignore_turns)
        elif args.view == "human-turns":
            view_human_turns(
                human_recs,
                snap_dur=args.snap_dur, snap_gap=args.snap_gap,
                deliberate_dur=args.delib_dur,
                deliberate_gap=args.delib_gap,
                deliberate_ratio=args.delib_ratio,
            )
        elif args.view in human_views:
            VIEWS[args.view](human_recs)
        elif args.view == "overview":
            view_overview(battles, records)
        else:
            VIEWS[args.view](records)
    else:
        view_overview(battles, records)
        view_wins_by_model(records)
        view_wins_by_model_and_opponent(records)
        view_wins_by_model_first_mover(records)
        view_response_times(records)
        view_battle_lengths(records)
        view_matchups(records)
        view_decisions(records)
        view_quality_llm_by_model(records)
        if human_recs:
            view_humans(human_recs)
            view_humans_first_mover(human_recs)
            view_human_vs_au(human_recs)
            view_levels(human_recs)
            view_human_turns(human_recs)
            view_quality_comparison(human_recs, records)
            view_model_ranking(records, human_recs)
            view_tier_summary(records, human_recs)

if __name__ == "__main__":
    main()