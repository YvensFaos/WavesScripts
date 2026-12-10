#!/usr/bin/env python3
"""
Summarise a battle JSONL log.
Usage:
    python game_parser.py path/to/log.txt
"""

SCHEMA_VERSION = "1.1.0"  # 1.0.0 -> 1.1.0: summary gains first-mover fields

import json
import argparse
import statistics
import re
from collections import defaultdict, Counter
from datetime import datetime

def parse_iso_utc(s):
    """Parse '2026-10-12T13:11:17.3764860Z' -> aware datetime, or None."""
    if not s:
        return None
    try:
        # Python 3.11+ handles the trailing Z directly.
        return datetime.fromisoformat(s)
    except ValueError:
        # Python 3.10 and earlier want a manual Z -> +00:00 swap.
        try:
            return datetime.fromisoformat(s.replace("Z", "+00:00"))
        except ValueError:
            return None

# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_events(path):
    """Load JSONL events from a file."""
    events = []
    with open(path, "r", encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError as exc:
                print(f"[warn] skipping line {line_no}: {exc}")
    return events


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------

def kind_is_combatant(kind):
    """Anything that isn't scenery (Target/Wave) is a combatant."""
    return kind not in ("Target", "Wave", "Unknown", None)


def kind_from_name(name):
    if not name:
        return "Unknown"
    if name.startswith("Target"):
        return "Target"
    if name.startswith("Wave"):
        return "Wave"
    if name.startswith("LLM|"):
        return "LLM"
    if name.startswith("AU|"):
        return "AU"
    if "|" in name:
        return "Human"
    return "Unknown"

def variant_from_name(name):
    """Fallback: extract the 3rd |-segment of an actor name.

    Used for old logs that lack genesData.geneName / genesData.shortName.
    Returns None if the name doesn't have the expected shape.

    Example: 'AU|Lune Mc F.|MD|Red|1' -> 'MD'
    """
    if not name:
        return None
    parts = name.split("|")
    return parts[2] if len(parts) >= 3 else None

def classify_actor(actor_info):
    """Extract kind + subtype metadata from an INFO navalActorEntryJsons entry."""
    prefab = actor_info.get("shipPrefabType") or ""
    name = actor_info.get("name") or ""

    kind = None
    if name.startswith("Target"):
        kind = "Target"
    elif "Llm" in prefab or name.startswith("LLM|"):
        kind = "LLM"
    elif "AI" in prefab or name.startswith("AU|"):
        kind = "AU"
    elif prefab == "NavalShip" or ("|" in name and not name.startswith(("Target", "Wave"))):
        kind = "Human"
    if kind is None:
        kind = kind_from_name(name)

    return {
        "kind": kind,
        "variant_tag": variant_from_name(name),  # NEW
        "gene_name": (actor_info.get("genesData") or {}).get("geneName"),  # NEW
        "gene_short_name": (actor_info.get("genesData") or {}).get("shortName"),  # NEW
        "ship_prefab": prefab,
        "ship_data": actor_info.get("shipData"),
        "llm_type": actor_info.get("llmType"),
        "llm_model": actor_info.get("llmModel"),
        "llm_prompt": actor_info.get("basePrompt"),
        "llm_info": actor_info.get("llmInfo"),
        "machine_brain": actor_info.get("machineBrain"),
    }


def resolve_role(actors):
    """Return a single role label for a set of actors on the same side."""
    kinds = {a.get("kind") for a in actors if kind_is_combatant(a.get("kind"))}
    if not kinds:
        return "Unknown"
    if len(kinds) == 1:
        return kinds.pop()
    return "Mixed"


# ---------------------------------------------------------------------------
# Stats + actor helpers
# ---------------------------------------------------------------------------

def compute_stats(values):
    if not values:
        return {"count": 0, "sum": 0.0, "mean": 0.0, "min": 0.0, "max": 0.0, "stdev": 0.0}
    return {
        "count": len(values),
        "sum": sum(values),
        "mean": statistics.fmean(values),
        "min": min(values),
        "max": max(values),
        "stdev": statistics.pstdev(values) if len(values) > 1 else 0.0,
    }


def new_actor(name, faction=None, health=None, pos=None, meta=None):
    a = {
        "name": name,
        "faction": faction,
        "initial_health": health,
        "final_health": health,
        "position": pos,

        # Existing counters
        "moves": 0,               # MOVE events (tile steps actually taken)
        "tiles_walked": 0,        # NEW: sum of Manhattan distances across MOVE events
        "attacks": 0,             # ATTK events (successful attacks)
        "damage_dealt": 0.0,      # ATTK damage (potential)
        "damage_dealt_actual": 0.0,  # NEW: DAMG damage attributed to attacker
        "damage_taken": 0.0,
        "kills": 0,
        "deaths": 0,
        "commands": 0,
        "response_times": [],

        # NEW: attempted vs failed
        "moves_attempted": 0,
        "moves_failed": 0,
        "attacks_attempted": 0,
        "attacks_failed": 0,
        "attack_targets": set(),
        "attack_target_counts": Counter(),  # per-target attack count for concentration
        "enemy_attacks": 0,

        # NEW: per-actor input telemetry
        "input_counts": Counter(),

        # NEW: friendly fire / wave metrics
        "friendly_fire_attacks": 0,
        "self_damage_attacks": 0,
        "wave_attacks": 0,

        # NEW: kill links
        "killed_by": [],
        "killed": [],
    }
    if meta:
        a.update(meta)
    return a


def get_actor(summary, actor_id, faction=None):
    if actor_id not in summary["actors"]:
        summary["actors"][actor_id] = new_actor(
            actor_id, faction,
            meta={
                "kind": kind_from_name(actor_id),
                "variant_tag": variant_from_name(actor_id),
                "gene_name": None,
                "gene_short_name": None,
            },
        )
    return summary["actors"][actor_id]


# ---------------------------------------------------------------------------
# Main summariser
# ---------------------------------------------------------------------------

def summarise(events):
    summary = {
        # Battle metadata
        "map": None,
        "randomSeed": None,
        "maxTurns": None,
        "extraText": None,
        "player_id": None,  # NEW: player UID from extraText
        "session_id": None,  # NEW: startTime (session grouping key)
        "level_goal": None,  # NEW: from GOAL event
        "level_type": None,  # NEW: "tutorial" | "match" | "mirror"
        "winner": None,
        "winner_message": None,
        "first_timestamp": None,
        "final_timestamp": 0,
        "final_turn": 0,
        "battle_duration": 0,

        # Session / extraText
        "extra_text_raw": None,
        "session_tag": None,  # from "player[session]" in extraText

        # Scenario / turn snapshots
        "scenario_snapshots": [],  # [{turn, timeStamp, overview}]
        "turn_setup_snapshots": {},  # {turn_number: [ascii rows]} — state *before* the turn

        # Turn-level tracking
        "turns_log": [],  # [{turn, real_ts_iso, battle_ts}, ...]
        "turn_inputs": {},  # see comment below
        "turn_summaries": [],  # per-turn structured dicts (JSONL-ready)
        "turn_durations_s": {},  # {turn: wall-clock seconds}
        "human_metrics": {},  # {faction: aggregate stats}

        "start_time_iso": None,
        "final_time_iso": None,
        "real_duration_s": None,
        "turn_real_timestamps": [],  # list of (turn, iso_string)

        # Scenario
        "fleet_sizes": {},
        "scenario_shape": None,
        "waves": [],
        "wave_count": 0,
        "neutral_count": 0,
        "neutral_destroyed": 0,
        "neutral_alive": 0,
        "wave_actor_count": 0,
        "wave_actor_damage_taken": 0.0,

        # Matchup / winner
        "faction_roles": {},
        "matchup_type": None,
        "matchup_label": None,
        "is_draw": False,
        "win_reason": None,
        "winner_side": None,
        "winner_role": None,
        "winner_model": None,
        "loser_side": None,
        "loser_role": None,
        "llm_side": None,
        "llm_won": None,
        # NEW (schema 1.1.0): first-mover tracking.
        # Derived from the first actor event in the log (PTNF for LLM actors,
        # MOVE/ATTK for AU/Human actors). Drives the first-mover win/loss
        # split in summarise.py.
        "first_mover_faction": None,
        "first_mover_actor": None,
        "llm_played_first": None,
        "num_llm_actors": 0,
        "num_nonllm_actors": 0,

        # Event counters
        "event_counts": Counter(),
        "event_counts_by_faction": defaultdict(Counter),

        # Faction counters
        "moves_by_faction": Counter(),
        "tiles_walked_by_faction": Counter(),
        "attacks_by_faction": Counter(),
        "damage_dealt_by_faction": Counter(),           # legacy (ATTK)
        "damage_dealt_actual_by_faction": Counter(),    # NEW (DAMG)
        "damage_taken_by_faction": Counter(),
        "kills_by_faction": Counter(),
        "deaths_by_faction": Counter(),
        "commands_by_faction": Counter(),
        "invalid_by_faction": defaultdict(Counter),
        "attacks_per_kill_by_faction": {},  # NEW

        # NEW: friendly-fire / wave-by-faction
        "friendly_fire_by_faction": Counter(),
        "self_damage_by_faction": Counter(),
        "wave_attacks_by_faction": Counter(),
        "wave_friendly_fire_by_faction": Counter(),

        # Response times
        "response_times_by_faction": defaultdict(list),
        "response_stats_by_faction": {},
        "response_stats_overall": {},

        # Input telemetry (human + AU + LLM decision-makers)
        "input_counts_by_action": Counter(),
        "input_counts_by_device": Counter(),
        "input_counts_by_phase": Counter(),
        "input_counts_by_actor": Counter(),
        "human_commit_times": defaultdict(list),
        "human_off_turn_commits": [],
        "input_first_time": None,
        "input_last_time": None,
        "input_wallclock_span": 0.0,

        # Actors + kill edges
        "actors": {},
        "kills": [],
    }

    last_attacker_by_target = {}   # target_id -> (attacker_id, faction, turn)
    wave_kill_victims = set()      # victims whose death came via PPGT
    last_scnr_overview = None
    turn_to_setup_snapshot = {}

    for ev in events:
        et = ev.get("eventType")
        faction = ev.get("faction")
        actor_id = ev.get("actorId")

        summary["event_counts"][et] += 1
        if faction:
            summary["event_counts_by_faction"][faction][et] += 1

        if "turn" in ev:
            summary["final_turn"] = max(summary["final_turn"], ev["turn"])
        if "timeStamp" in ev:
            ts = ev["timeStamp"]
            if summary["first_timestamp"] is None:
                summary["first_timestamp"] = ts
            if ts > summary["final_timestamp"]:
                summary["final_timestamp"] = ts

        # NEW (schema 1.1.0): first-mover detection — the first faction with an
        # actor event (PTNF for LLM ships, MOVE/ATTK for AU/Human ships) is the
        # battle's first mover. INPT events are excluded so human input during
        # setup can't be misread as the first move.
        # TODO(unity): replace this log-derived inference with an explicit
        # turn-order field in the INFO event (e.g. "factionTurnOrder":
        # ["Red", "Green"] or "firstFaction": "Red") once Unity emits it; keep
        # this block as the fallback for older logs.
        if (summary["first_mover_faction"] is None
                and et in ("PTNF", "CMMD", "MOVE", "ATTK")
                and actor_id
                and faction):
            summary["first_mover_faction"] = faction
            summary["first_mover_actor"] = actor_id

        # ------------------------------------------------------------------
        if et == "INFO":
            summary["map"] = ev.get("map")
            summary["randomSeed"] = ev.get("randomSeed")
            summary["maxTurns"] = ev.get("maxTurns")
            summary["start_time_iso"] = ev.get("startTime")
            summary["extraText"] = ev.get("extraText")
            raw_extra = (ev.get("extraText") or "").strip()
            summary["extra_text_raw"] = raw_extra or None
            if raw_extra:
                # Format: player[sessionTag]  (or just player)
                m = re.match(r"^(?P<player>[^\[]+)\[(?P<session>[^\]]+)\]", raw_extra)
                if m:
                    summary["player_id"] = m.group("player").strip() or None
                    summary["session_tag"] = m.group("session").strip() or None
                else:
                    summary["player_id"] = raw_extra
                    summary["session_tag"] = None
            else:
                summary["player_id"] = None
                summary["session_tag"] = None
            summary["session_id"] = ev.get("startTime")

            summary["waves"] = [
                {
                    "name": w.get("name"),
                    "direction": w.get("direction"),
                    "damage": w.get("damage"),
                    "aoe": w.get("areaOfEffect"),
                }
                for w in ev.get("waveActorEntryJsons", [])
            ]
            summary["wave_count"] = len(summary["waves"])

            # Pre-register waves as actors so they show up even if untouched.
            for w in ev.get("waveActorEntryJsons", []):
                wname = w.get("name")
                if not wname:
                    continue
                summary["actors"][wname] = new_actor(
                    wname,
                    faction="Neutral",
                    health=None,
                    pos=None,
                    meta={
                        "kind": "Wave",
                        "wave_direction": w.get("direction"),
                        "wave_damage": w.get("damage"),
                        "wave_aoe": w.get("areaOfEffect"),
                    },
                )

            for actor in ev.get("navalActorEntryJsons", []):
                name = actor.get("name")
                if not name:
                    continue
                # TODO(unity + summarise.py): emit a "maxHealth" field per actor
                # in the INFO event, then store it on the actor here (e.g.
                # meta or "max_health"). This lets summarise.py replace its
                # hardcoded enemy_hp = 15 * enemy_ships with real per-ship max
                # HP (Targets are 5 HP; ships are 15 today, but nothing
                # enforces it).
                summary["actors"][name] = new_actor(
                    name,
                    faction=actor.get("faction"),
                    health=actor.get("currentHealth"),
                    pos=actor.get("position"),
                    meta=classify_actor(actor),
                )
        # ------------------------------------------------------------------
        elif et == "TURN":
            rt = ev.get("realTimestamp")
            if rt:
                summary["turn_real_timestamps"].append((ev.get("turn"), rt))
            summary["turns_log"].append({
                "turn": ev.get("turn"),
                "real_ts_iso": rt,
                "battle_ts": ev.get("timeStamp"),
            })
            # The state at this instant IS the setup for this turn.
            turn_n = ev.get("turn")
            if turn_n is not None and last_scnr_overview is not None:
                turn_to_setup_snapshot[turn_n] = last_scnr_overview
        # ------------------------------------------------------------------
        elif et == "SCNR":
            overview = ev.get("scenarioOverview")
            if overview:
                summary["scenario_snapshots"].append({
                    "turn": ev.get("turn"),
                    "timeStamp": ev.get("timeStamp"),
                    "overview": overview,
                })
                last_scnr_overview = overview
                # The very first SCNR is the initial board — the setup for turn 0.
                if 0 not in turn_to_setup_snapshot:
                    turn_to_setup_snapshot[0] = overview
        # ------------------------------------------------------------------
        elif et == "OVER":
            summary["winner"] = (ev.get("winningFaction") or "").strip()
            summary["winner_message"] = (ev.get("goalMessage") or "").strip()
            summary["final_time_iso"] = ev.get("finalTime")
        # ------------------------------------------------------------------
        elif et == "INPT":
            action = ev.get("actionName", "?")
            device = ev.get("actionDevice") or "?"
            phase = ev.get("actionPhase", "?")
            t = ev.get("actionStartTime")

            summary["input_counts_by_action"][action] += 1
            summary["input_counts_by_device"][device] += 1
            summary["input_counts_by_phase"][phase] += 1

            if actor_id:
                a = get_actor(summary, actor_id, faction)
                a["input_counts"][action] += 1
                summary["input_counts_by_actor"][actor_id] += 1

            # ---- Context faction ----
            context_faction = faction
            if not context_faction and actor_id:
                actor = summary["actors"].get(actor_id)
                if actor:
                    context_faction = actor.get("faction")
            if not context_faction:
                combatant_factions = {
                    a.get("faction") for a in summary["actors"].values()
                    if kind_is_combatant(a.get("kind")) and a.get("faction")
                }
                if len(combatant_factions) == 1:
                    context_faction = next(iter(combatant_factions))

            # ---- Human faction(s) ----
            human_factions = {
                a.get("faction") for a in summary["actors"].values()
                if a.get("kind") == "Human" and a.get("faction")
            }
            human_faction = None
            if context_faction in human_factions:
                human_faction = context_faction
            elif len(human_factions) == 1:
                human_faction = next(iter(human_factions))

            # ---- is_off_turn MUST come before the per-turn block ----
            is_off_turn = (
                    human_faction is not None
                    and context_faction is not None
                    and context_faction not in human_factions
            )

            # ---- Per-turn input tracking ----
            turn_num = ev.get("turn")
            battle_ts = ev.get("timeStamp")
            if turn_num is not None:
                if turn_num not in summary["turn_inputs"]:
                    summary["turn_inputs"][turn_num] = {
                        "count": 0,
                        "by_action": Counter(),
                        "by_faction": Counter(),
                        "first_battle_ts": None,
                        "last_battle_ts": None,
                        "action_times": [],
                        "human_commits_by_faction": defaultdict(list),
                    }
                ti = summary["turn_inputs"][turn_num]
                ti["count"] += 1
                ti["by_action"][action] += 1
                if faction:
                    ti["by_faction"][faction] += 1
                if battle_ts is not None:
                    if ti["first_battle_ts"] is None or battle_ts < ti["first_battle_ts"]:
                        ti["first_battle_ts"] = battle_ts
                    if ti["last_battle_ts"] is None or battle_ts > ti["last_battle_ts"]:
                        ti["last_battle_ts"] = battle_ts
                if t is not None:
                    ti["action_times"].append(t)

                if (action == "Interact" and phase == "Performed"
                        and t is not None
                        and human_faction is not None
                        and not is_off_turn):
                    ti["human_commits_by_faction"][human_faction].append(t)

            # ---- Commit events (off-turn vs on-turn) ----
            if action == "Interact" and phase == "Performed" and t is not None:
                if human_faction is not None:
                    if is_off_turn:
                        summary["human_off_turn_commits"].append({
                            "human_faction": human_faction,
                            "context_faction": context_faction,
                            "actor_id": actor_id,
                            "turn": ev.get("turn"),
                            "t": t,
                        })
                    else:
                        summary["human_commit_times"][human_faction].append(t)

            if t is not None:
                if summary["input_first_time"] is None or t < summary["input_first_time"]:
                    summary["input_first_time"] = t
                if summary["input_last_time"] is None or t > summary["input_last_time"]:
                    summary["input_last_time"] = t

            # --- Commit events ---
            if action == "Interact" and phase == "Performed" and t is not None:
                if human_faction is not None:
                    if is_off_turn:
                        summary["human_off_turn_commits"].append({
                            "human_faction": human_faction,
                            "context_faction": context_faction,
                            "actor_id": actor_id,
                            "turn": ev.get("turn"),
                            "t": t,
                        })
                    else:
                        summary["human_commit_times"][human_faction].append(t)

            if t is not None:
                if summary["input_first_time"] is None or t < summary["input_first_time"]:
                    summary["input_first_time"] = t
                if summary["input_last_time"] is None or t > summary["input_last_time"]:
                    summary["input_last_time"] = t
        # ------------------------------------------------------------------
        elif et == "GSTT":
            for actor in ev.get("navalActorEntryJsons", []):
                name = actor.get("name")
                if not name:
                    continue
                a = get_actor(summary, name, actor.get("faction"))
                a["faction"] = actor.get("faction", a["faction"])
                a["final_health"] = actor.get("currentHealth", a["final_health"])
                a["position"] = actor.get("position", a["position"])

        # ------------------------------------------------------------------
        elif et == "CMMD":
            if actor_id:
                a = get_actor(summary, actor_id, faction)
                a["commands"] += 1
                move = ev.get("movement") or {}
                atk = ev.get("attack") or {}
                if move.get("x", -1) != -1 or move.get("y", -1) != -1:
                    a["moves_attempted"] += 1
                if atk.get("x", -1) != -1 or atk.get("y", -1) != -1:
                    a["attacks_attempted"] += 1
            if faction:
                summary["commands_by_faction"][faction] += 1

        # ------------------------------------------------------------------
        elif et == "MOVE":
            if actor_id:
                a = get_actor(summary, actor_id, faction)
                a["moves"] += 1

                mf = ev.get("moveFrom") or {}
                mt = ev.get("moveTo") or {}
                if "x" in mf and "x" in mt:
                    dist = abs(mt["x"] - mf["x"]) + abs(mt["y"] - mf["y"])
                else:
                    dist = 1  # fallback: treat each MOVE event as one tile
                a["tiles_walked"] += dist

            if faction:
                summary["moves_by_faction"][faction] += 1
                summary["tiles_walked_by_faction"][faction] += dist if actor_id else 0

        # ------------------------------------------------------------------
        elif et == "ATTK":
            damage = ev.get("damage", 0) or 0
            target_id = ev.get("targetId")

            if actor_id:
                a = get_actor(summary, actor_id, faction)
                a["attacks"] += 1
                a["damage_dealt"] += damage

                if target_id:
                    target = summary["actors"].get(target_id)
                    a["attack_targets"].add(target_id)
                    is_self = (target_id == actor_id)
                    is_friendly = (target and faction and target.get("faction") == faction)
                    is_wave = target_id.startswith("Wave")
                    is_neutral = (target and target.get("faction") == "Neutral")
                    if not (is_self or is_friendly or is_wave or is_neutral):
                        a["enemy_attacks"] += 1
                        a["attack_targets"].add(target_id)
                        a["attack_target_counts"][target_id] += 1
                    # Friendly-fire check
                    if target_id == actor_id:
                        a["self_damage_attacks"] += 1
                        if faction:
                            summary["self_damage_by_faction"][faction] += 1
                    else:
                        if target and faction and target.get("faction") == faction:
                            a["friendly_fire_attacks"] += 1
                            if faction:
                                summary["friendly_fire_by_faction"][faction] += 1

                    # Wave attack check
                    if target_id.startswith("Wave"):
                        a["wave_attacks"] += 1
                        if faction:
                            summary["wave_attacks_by_faction"][faction] += 1

            if faction:
                summary["attacks_by_faction"][faction] += 1
                summary["damage_dealt_by_faction"][faction] += damage

            if target_id:
                last_attacker_by_target[target_id] = (
                    actor_id, faction, ev.get("turn")
                )

        # ------------------------------------------------------------------
        elif et == "PPGT":
            # Wave propagation: transfer attribution from the wave to whoever
            # attacked the wave, so wave-kills aren't miscredited.
            origin = ev.get("originId")
            target = ev.get("targetId")
            if origin and target:
                origin_attacker = last_attacker_by_target.get(origin)
                if origin_attacker:
                    last_attacker_by_target[target] = origin_attacker
                    wave_kill_victims.add(target)

                    # Wave-friendly-fire detection
                    att_id, att_fac, _ = origin_attacker
                    victim = summary["actors"].get(target)
                    if (victim and att_fac
                            and victim.get("faction") == att_fac):
                        summary["wave_friendly_fire_by_faction"][att_fac] += 1

        # ------------------------------------------------------------------
        elif et == "DAMG":
            damage = ev.get("damage", 0) or 0
            if actor_id:
                a = get_actor(summary, actor_id, faction)
                a["damage_taken"] += damage
                # Only count damage to combatant ships toward "dealt" totals.
                # Targets (1 HP each, 4 per scenario) and Wave propagation would
                # otherwise inflate the numerator by ~1–2× the real combat damage.
                target_is_combatant = kind_is_combatant(a.get("kind"))
                attacker = last_attacker_by_target.get(actor_id)
                if attacker and target_is_combatant:
                    att_id, att_fac, _ = attacker
                    if att_id:
                        aa = get_actor(summary, att_id, att_fac)
                        aa["damage_dealt_actual"] += damage
                    if att_fac:
                        summary["damage_dealt_actual_by_faction"][att_fac] += damage
            if faction:
                summary["damage_taken_by_faction"][faction] += damage
        # ------------------------------------------------------------------
        elif et == "DEAD":
            if actor_id:
                a = get_actor(summary, actor_id, faction)
                a["deaths"] += 1
                a["final_health"] = 0
                a["position"] = {"x": -1, "y": -1}
            if faction:
                summary["deaths_by_faction"][faction] += 1

            killer = last_attacker_by_target.get(actor_id)
            if killer:
                killer_id, killer_faction, killer_turn = killer
                method = ("wave_propagation"
                          if actor_id in wave_kill_victims
                          else "direct_attack")

                if killer_id:
                    ka = get_actor(summary, killer_id, killer_faction)
                    ka["kills"] += 1
                    ka["killed"].append({
                        "victim_id": actor_id,
                        "victim_faction": faction,
                        "turn": killer_turn,
                        "method": method,
                    })
                if killer_faction:
                    summary["kills_by_faction"][killer_faction] += 1

                victim = summary["actors"].get(actor_id)
                if victim:
                    victim["killed_by"].append({
                        "killer_id": killer_id,
                        "killer_faction": killer_faction,
                        "turn": killer_turn,
                        "method": method,
                    })

                summary["kills"].append({
                    "turn": killer_turn,
                    "killer_id": killer_id,
                    "killer_faction": killer_faction,
                    "victim_id": actor_id,
                    "victim_faction": faction,
                    "method": method,
                })

        # ------------------------------------------------------------------
        elif et == "RESN":
            rt = ev.get("responseTime")
            if rt is not None:
                if actor_id:
                    a = get_actor(summary, actor_id, faction)
                    a["response_times"].append(rt)
                if faction:
                    summary["response_times_by_faction"][faction].append(rt)

        # ------------------------------------------------------------------
        elif et == "NVLD":
            if actor_id:
                a = get_actor(summary, actor_id, faction)
                vtype = ev.get("type", "unknown")
                if vtype == "FailedToMove":
                    a["moves_failed"] += 1
                elif vtype == "OutOfReach":
                    a["attacks_failed"] += 1
            if faction:
                summary["invalid_by_faction"][faction][
                    ev.get("type", "unknown")
                ] += 1

    # ------------------------------------------------------------------
    # Post-processing
    # ------------------------------------------------------------------

    # Response time stats
    for fac, times in summary["response_times_by_faction"].items():
        summary["response_stats_by_faction"][fac] = compute_stats(times)
    all_times = [t for times in summary["response_times_by_faction"].values()
                 for t in times]
    summary["response_stats_overall"] = compute_stats(all_times)
    start_dt = parse_iso_utc(summary["start_time_iso"])
    end_dt = parse_iso_utc(summary["final_time_iso"])
    if start_dt and end_dt:
        summary["real_duration_s"] = (end_dt - start_dt).total_seconds()
    if (summary["input_first_time"] is not None
            and summary["input_last_time"] is not None):
        summary["input_wallclock_span"] = (
            summary["input_last_time"] - summary["input_first_time"]
        )

    # ----- Turn-level metrics -----
    turns_sorted = [t for t in summary["turns_log"] if t.get("real_ts_iso")]

    # Wall-clock durations between consecutive TURN events (last turn uses final_time_iso)
    turn_durations_s = {}
    for i, cur in enumerate(turns_sorted):
        if i + 1 < len(turns_sorted):
            next_iso = turns_sorted[i + 1]["real_ts_iso"]
        else:
            next_iso = summary.get("final_time_iso")
        cur_dt = parse_iso_utc(cur["real_ts_iso"])
        next_dt = parse_iso_utc(next_iso) if next_iso else None
        if cur_dt and next_dt:
            turn_durations_s[cur["turn"]] = (next_dt - cur_dt).total_seconds()
    summary["turn_durations_s"] = turn_durations_s

    # Per-turn structured summaries
    turn_summaries = []
    for cur in turns_sorted:
        turn_num = cur["turn"]
        turn_bt = cur.get("battle_ts")
        ti = summary["turn_inputs"].get(turn_num, {})

        first_delta = (
            ti["first_battle_ts"] - turn_bt
            if ti.get("first_battle_ts") is not None and turn_bt is not None
            else None
        )
        last_delta = (
            ti["last_battle_ts"] - turn_bt
            if ti.get("last_battle_ts") is not None and turn_bt is not None
            else None
        )

        action_times = ti.get("action_times") or []
        gaps = [action_times[i + 1] - action_times[i]
                for i in range(len(action_times) - 1)]

        human_commits = {}
        for fac, times in (ti.get("human_commits_by_faction") or {}).items():
            if not times:
                continue
            commit_gaps = [times[i + 1] - times[i] for i in range(len(times) - 1)]
            human_commits[fac] = {
                "count": len(times),
                "first_s": times[0],
                "last_s": times[-1],
                "span_s": (times[-1] - times[0]) if len(times) > 1 else 0.0,
                "mean_gap_s": statistics.fmean(commit_gaps) if commit_gaps else 0.0,
                "max_gap_s": max(commit_gaps) if commit_gaps else 0.0,
            }

        turn_summaries.append({
            "turn": turn_num,
            "wallclock_duration_s": turn_durations_s.get(turn_num),
            "input_count": ti.get("count", 0),
            "input_by_action": dict(ti.get("by_action") or {}),
            "input_by_faction": dict(ti.get("by_faction") or {}),
            "first_input_battle_delta": first_delta,
            "last_input_battle_delta": last_delta,
            "input_action_gaps_mean_s": statistics.fmean(gaps) if gaps else None,
            "input_action_gaps_max_s": max(gaps) if gaps else None,
            "human_commits": human_commits,
        })

    summary["turn_summaries"] = turn_summaries

    # Aggregate human metrics per faction
    human_metrics = {}
    for fac, times in summary.get("human_commit_times", {}).items():
        # Collect all turns this faction acted in
        fac_turn_inputs = []
        fac_turn_commits = []
        fac_turn_durations = []
        all_commit_gaps = []

        for ts in turn_summaries:
            fac_inputs = (ts["input_by_faction"] or {}).get(fac, 0)
            fac_turn_inputs.append(fac_inputs)

            if ts.get("wallclock_duration_s") is not None:
                fac_turn_durations.append(ts["wallclock_duration_s"])

            hc = ts["human_commits"].get(fac)
            if not hc:
                continue
            fac_turn_commits.append(hc["count"])

            raw = summary["turn_inputs"].get(ts["turn"], {}).get(
                "human_commits_by_faction", {}
            ).get(fac, [])
            if len(raw) > 1:
                all_commit_gaps.extend(
                    raw[i + 1] - raw[i] for i in range(len(raw) - 1)
                )

        human_metrics[fac] = {
            "total_turns_observed": len(turn_summaries),
            "turns_with_commits": len(fac_turn_commits),
            "total_commits": sum(fac_turn_commits),
            "total_inputs": sum(fac_turn_inputs),
            "mean_inputs_per_turn": statistics.fmean(fac_turn_inputs) if fac_turn_inputs else 0.0,
            "max_inputs_per_turn": max(fac_turn_inputs) if fac_turn_inputs else 0,
            "mean_commits_per_turn": statistics.fmean(fac_turn_commits) if fac_turn_commits else 0.0,
            "mean_turn_duration_s": statistics.fmean(fac_turn_durations) if fac_turn_durations else 0.0,
            "mean_commit_gap_s": statistics.fmean(all_commit_gaps) if all_commit_gaps else 0.0,
            "max_commit_gap_s": max(all_commit_gaps) if all_commit_gaps else 0.0,
            "commit_gap_count": len(all_commit_gaps),
        }

    summary["human_metrics"] = human_metrics

    # Battle duration
    if summary["first_timestamp"] is not None:
        summary["battle_duration"] = (
            summary["final_timestamp"] - summary["first_timestamp"]
        )

    human_commit_stats_by_faction = {
        fac: compute_stats(times)
        for fac, times in summary["human_commit_times"].items()
    }

    # Fleet sizes + scenario shape
    sizes = Counter()
    for a in summary["actors"].values():
        if a.get("faction") and kind_is_combatant(a.get("kind")):
            sizes[a["faction"]] += 1
        a["distinct_targets"] = len(a.get("attack_targets", set()))
        a["attacks_per_target"] = (
                a["enemy_attacks"] / max(1, a["distinct_targets"])
        ) if a["distinct_targets"] > 0 else 0.0
        counts = a.get("attack_target_counts") or Counter()
        total = sum(counts.values())
        a["top_target_share"] = (
                counts.most_common(1)[0][1] / total
        ) if total > 0 else 0.0
    summary["fleet_sizes"] = dict(sizes)
    if sizes:
        counts = sorted(sizes.values(), reverse=True)
        summary["scenario_shape"] = "v".join(str(v) for v in counts)

    # Neutral / wave counts
    neutral_names = [n for n in summary["actors"] if n.startswith("Target")]
    wave_names = [n for n in summary["actors"] if n.startswith("Wave")]

    summary["neutral_count"] = len(neutral_names)
    summary["neutral_destroyed"] = sum(
        1 for n in neutral_names if summary["actors"][n].get("deaths", 0) > 0
    )
    summary["neutral_alive"] = (
        summary["neutral_count"] - summary["neutral_destroyed"]
    )
    summary["wave_actor_count"] = len(wave_names)
    summary["wave_actor_damage_taken"] = sum(
        summary["actors"][n].get("damage_taken", 0) for n in wave_names
    )

    # LLM / non-LLM actor counts
    summary["num_llm_actors"] = sum(
        1 for a in summary["actors"].values() if a.get("kind") == "LLM"
    )
    summary["num_nonllm_actors"] = sum(
        1 for a in summary["actors"].values()
        if kind_is_combatant(a.get("kind")) and a.get("kind") != "LLM"
    )

    # Faction roles + matchup
    faction_roles = {}
    for fac in sizes:
        fac_actors = [a for a in summary["actors"].values()
                      if a.get("faction") == fac]
        faction_roles[fac] = resolve_role(fac_actors)
    summary["faction_roles"] = faction_roles

    decision_stats = {}
    for fac in sizes:
        role = faction_roles.get(fac)
        if role == "LLM":
            rs = summary["response_stats_by_faction"].get(fac)
            if rs and rs["count"]:
                decision_stats[fac] = {**rs, "source": "llm_response"}
        elif role == "Human":
            cs = human_commit_stats_by_faction.get(fac)
            if cs and cs["count"]:
                decision_stats[fac] = {**cs, "source": "human_commit_interval"}
        # AU: no reliable timing signal available from the logs
    summary["decision_stats_by_faction"] = decision_stats

    # Structured model/prompt per faction (mirrors matchup_label, but parseable).
    faction_models = {}
    faction_prompts = {}
    distinct_targets_by_faction = {}
    attacks_per_target_by_faction = {}
    top_target_share_by_faction = {}
    enemy_attacks_by_faction = {}

    for fac in sizes:
        fac_actors = [
            a for a in summary["actors"].values()
            if a.get("faction") == fac and kind_is_combatant(a.get("kind"))
        ]
        fac_target_counts = Counter()
        fac_total = 0
        for a in fac_actors:
            for tgt, cnt in (a.get("attack_target_counts") or {}).items():
                fac_target_counts[tgt] += cnt
                fac_total += cnt
        distinct = len(fac_target_counts)
        distinct_targets_by_faction[fac] = distinct
        enemy_attacks_by_faction[fac] = fac_total
        attacks_per_target_by_faction[fac] = (fac_total / max(1, distinct)) if distinct else 0.0
        top_target_share_by_faction[fac] = (
                fac_target_counts.most_common(1)[0][1] / fac_total
        ) if fac_total else 0.0
        models = sorted({
            a.get("llm_model") or a.get("machine_brain") or a.get("ship_data")
            for a in fac_actors
            if a.get("llm_model") or a.get("machine_brain") or a.get("ship_data")
        })
        prompts = sorted({
            a.get("llm_prompt") for a in fac_actors if a.get("llm_prompt")
        })
        faction_models[fac] = ";".join(models) if models else None
        faction_prompts[fac] = ";".join(prompts) if prompts else None
    summary["faction_models"] = faction_models
    summary["faction_prompts"] = faction_prompts
    summary["distinct_targets_by_faction"] = distinct_targets_by_faction
    summary["attacks_per_target_by_faction"] = attacks_per_target_by_faction
    summary["top_target_share_by_faction"] = top_target_share_by_faction
    summary["enemy_attacks_by_faction"] = enemy_attacks_by_faction

    # Per-faction attack efficiency: enemy attacks per kill.
    # None when the faction never killed anything (divide-by-zero guard).
    attacks_per_kill_by_faction = {}
    for fac in sizes:
        kills_fac = summary["kills_by_faction"].get(fac, 0)
        atks_fac  = enemy_attacks_by_faction.get(fac, 0)
        attacks_per_kill_by_faction[fac] = (
            atks_fac / kills_fac
        ) if kills_fac > 0 else None

    summary["attacks_per_kill_by_faction"] = attacks_per_kill_by_faction

    # Per-faction AU variant info. Prefers explicit genesData fields;
    # falls back to the actor name's 3rd segment for old logs.
    faction_variants = {}         # short form, e.g. "RU", "MD", "AG"
    faction_variant_names = {}    # long form, e.g. "RevengeOneUtility"
    for fac in sizes:
        fac_actors = [
            a for a in summary["actors"].values()
            if a.get("faction") == fac and kind_is_combatant(a.get("kind"))
        ]

        shorts = sorted({
            (a.get("gene_short_name") or a.get("variant_tag"))
            for a in fac_actors
            if (a.get("gene_short_name") or a.get("variant_tag"))
        })
        longs = sorted({
            a.get("gene_name") for a in fac_actors if a.get("gene_name")
        })

        faction_variants[fac] = ";".join(shorts) if shorts else None
        faction_variant_names[fac] = ";".join(longs) if longs else None

    summary["faction_variants"] = faction_variants
    summary["faction_variant_names"] = faction_variant_names

    roles_sorted = sorted(set(faction_roles.values()))
    if len(roles_sorted) >= 2:
        summary["matchup_type"] = "_vs_".join(roles_sorted)
        summary["level_type"] = "match"
    elif len(roles_sorted) == 1:
        only = roles_sorted[0]
        if only == "Human":
            # Tutorial / single-player scenario
            summary["matchup_type"] = "Human_vs_Scenario"
            summary["level_type"] = "tutorial"
        else:
            summary["matchup_type"] = only + "_mirror"
            summary["level_type"] = "mirror"
    else:
        summary["matchup_type"] = "Unknown"
        summary["level_type"] = "Unknown"

    labels = []
    for fac in sorted(faction_roles.keys()):
        role = faction_roles[fac]
        if role == "LLM":
            models = sorted({
                f"{a.get('llm_type')}/{a.get('llm_model')}"
                for a in summary["actors"].values()
                if a.get("faction") == fac and a.get("kind") == "LLM"
            })
            labels.append(f"LLM({','.join(models)})")
        elif role == "AU":
            brains = sorted({
                a.get("machine_brain")
                for a in summary["actors"].values()
                if a.get("faction") == fac and a.get("kind") == "AU"
            })
            labels.append(f"AI({','.join(b for b in brains if b)})")
        elif role == "Human":
            ships = sorted({
                a.get("ship_data")
                for a in summary["actors"].values()
                if a.get("faction") == fac and a.get("kind") == "Human"
            })
            labels.append(f"Human({','.join(s for s in ships if s)})")
        else:
            labels.append(role)
    summary["matchup_label"] = " vs ".join(labels)

    # Winner / loser resolution
    # Known winner-string formats:
    #   "Winning Faction is Red!"  -> faction follows " is "
    #   "Player Victory!"          -> engine default when max_turns is reached
    #                                 without elimination. If a Human faction
    #                                 exists, that side won; otherwise treat as
    #                                 a timeout draw.
    winner_faction = None
    is_timeout = False
    if summary["winner"]:
        w = summary["winner"].strip()
        if " is " in w:
            winner_faction = w.rsplit(" is ", 1)[1].rstrip("!").strip()
        elif w == "Player Victory!":
            for fac in faction_roles:
                if any(
                        a.get("kind") == "Human" and a.get("faction") == fac
                        for a in summary["actors"].values()
                ):
                    winner_faction = fac
                    break
            if winner_faction is None:
                is_timeout = True

    if winner_faction and winner_faction in faction_roles:
        summary["winner_side"] = winner_faction
        summary["winner_role"] = faction_roles.get(winner_faction)

        models = sorted({
            a.get("llm_model") or a.get("machine_brain") or a.get("ship_data")
            for a in summary["actors"].values()
            if a.get("faction") == winner_faction
            and kind_is_combatant(a.get("kind"))
        })
        summary["winner_model"] = ", ".join(m for m in models if m) or winner_faction

        for fac in faction_roles:
            if fac != winner_faction:
                summary["loser_side"] = fac
                summary["loser_role"] = faction_roles[fac]

                loser_models = sorted({
                    a.get("llm_model") or a.get("machine_brain") or a.get("ship_data")
                    for a in summary["actors"].values()
                    if a.get("faction") == fac
                    and kind_is_combatant(a.get("kind"))
                })
                summary["loser_model"] = (
                        ", ".join(m for m in loser_models if m) or fac
                )
                break

        summary["win_reason"] = "elimination"


    elif is_timeout:
        # No elimination; fall back to surviving ships.
        survivors = {}
        for fac in faction_roles:
            fac_actors = [
                a for a in summary["actors"].values()
                if a.get("faction") == fac
                   and kind_is_combatant(a.get("kind"))
            ]
            survivors[fac] = sum(
                1 for a in fac_actors if a.get("deaths", 0) == 0
            )

        ranked = sorted(survivors.items(), key=lambda kv: -kv[1])
        if ranked and len(ranked) >= 2 and ranked[0][1] > ranked[1][1]:
            top_fac, top_count = ranked[0]
            summary["winner_side"] = top_fac
            summary["winner_role"] = faction_roles.get(top_fac)
            summary["win_reason"] = "timeout_survivors"
            models = sorted({
                a.get("llm_model") or a.get("machine_brain") or a.get("ship_data")
                for a in summary["actors"].values()
                if a.get("faction") == top_fac and kind_is_combatant(a.get("kind"))
            })
            summary["winner_model"] = (
                    ", ".join(m for m in models if m) or top_fac
            )
            for fac in faction_roles:
                if fac != top_fac:
                    summary["loser_side"] = fac
                    summary["loser_role"] = faction_roles[fac]
                    models = sorted({
                        a.get("llm_model") or a.get("machine_brain") or a.get("ship_data")
                        for a in summary["actors"].values()
                        if a.get("faction") == fac and kind_is_combatant(a.get("kind"))
                    })
                    summary["loser_model"] = (
                            ", ".join(m for m in models if m) or fac
                    )
                    break

            # is_draw stays False
        else:
            summary["is_draw"] = True
            summary["win_reason"] = "timeout_tie"

    # LLM side / won
    for fac, role in faction_roles.items():
        if role == "LLM":
            summary["llm_side"] = fac
            break
    if summary["llm_side"] and summary["winner_side"]:
        summary["llm_won"] = (summary["llm_side"] == summary["winner_side"])
    # NEW (schema 1.1.0): True if the LLM faction acted first, False if the
    # opponent did, None if undeterminable (no actor events or no LLM faction).
    # TODO(summarise.py): consume this in llm_records() and add a
    # wins-by-model-first-mover view (bucket by (model, llm_played_first)).
    if summary["llm_side"] and summary["first_mover_faction"]:
        summary["llm_played_first"] = (
            summary["llm_side"] == summary["first_mover_faction"]
        )
    summary["turn_setup_snapshots"] = turn_to_setup_snapshot
    return summary


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def describe_combatants(summary):
    factions = sorted({
        a.get("faction")
        for a in summary["actors"].values()
        if kind_is_combatant(a.get("kind")) and a.get("faction")
    })
    if not factions:
        return "  (no combatants found)"

    lines = []
    for fac in factions:
        role = summary["faction_roles"].get(fac, "?")
        actors = [a for a in summary["actors"].values() if a.get("faction") == fac]
        parts = []

        llms = [a for a in actors if a.get("kind") == "LLM"]
        if llms:
            models = sorted({
                f"{a.get('llm_type')}/{a.get('llm_model')}"
                for a in llms if a.get("llm_type") or a.get("llm_model")
            })
            prompts = sorted({a.get("llm_prompt") for a in llms if a.get("llm_prompt")})
            parts.append(f"{len(llms)} LLM ({', '.join(models)}; prompts: {', '.join(prompts)})")

        aus = [a for a in actors if a.get("kind") == "AU"]
        if aus:
            brains = sorted({a.get("machine_brain") for a in aus if a.get("machine_brain")})
            parts.append(f"{len(aus)} AU ({', '.join(brains)})")

        humans = [a for a in actors if a.get("kind") == "Human"]
        if humans:
            ships = sorted({a.get("ship_data") or a.get("ship_prefab") or "?"
                            for a in humans})
            parts.append(f"{len(humans)} Human ({', '.join(ships)})")

        lines.append(f"  {fac} [{role}]: {' + '.join(parts) if parts else '?'}")
    return "\n".join(lines)


def describe_faction_composition(summary, faction):
    actors = [a for a in summary["actors"].values() if a.get("faction") == faction]
    if not actors:
        return f"  (no actor metadata found for faction '{faction}')"

    combatants = [a for a in actors if kind_is_combatant(a.get("kind"))]
    kinds = Counter(a.get("kind", "Unknown") for a in combatants)
    lines = [f"  Actors: {len(combatants)} -> {dict(kinds)}"]

    llms = [a for a in combatants if a.get("kind") == "LLM"]
    if llms:
        providers = sorted({a.get("llm_type") for a in llms if a.get("llm_type")})
        models = sorted({a.get("llm_model") for a in llms if a.get("llm_model")})
        prompts = sorted({a.get("llm_prompt") for a in llms if a.get("llm_prompt")})
        lines.append(f"    LLM providers: {providers}")
        lines.append(f"    LLM models:    {models}")
        lines.append(f"    LLM prompts:   {prompts}")

    aus = [a for a in combatants if a.get("kind") == "AU"]
    if aus:
        brains = sorted({a.get("machine_brain") for a in aus if a.get("machine_brain")})
        lines.append(f"    AI brains:     {brains}")

    humans = [a for a in combatants if a.get("kind") == "Human"]
    if humans:
        ships = sorted({a.get("ship_data") or "?" for a in humans})
        lines.append(f"    Human ships:   {ships}")

    return "\n".join(lines)


def print_summary(s):
    print("=== Battle Summary ===")
    print(f"Map: {s['map']}")
    print(f"Seed: {s['randomSeed']}")
    print(f"MaxTurns: {s['maxTurns']}")
    print(f"Extra: {s['extraText']}")
    print(f"Winner: {s['winner']}")
    print(f"Goal: {s['winner_message']}")
    print(f"Duration (ticks): {s['battle_duration']}")
    if s.get("real_duration_s") is not None:
        print(
            f"Real duration: {s['real_duration_s']:.2f}s "
            f"({s['start_time_iso']} -> {s['final_time_iso']})"
        )
    print(f"Matchup: {s['matchup_type']}  ->  {s['matchup_label']}")
    print(
        f"Winner side: {s['winner_side']} "
        f"({s['winner_role']}, model={s['winner_model']})  "
        f"Win reason: {s['win_reason']}  Draw: {s['is_draw']}"
    )
    if s["llm_side"]:
        print(
            f"LLM side: {s['llm_side']}  "
            f"LLM won: {s['llm_won']}  "
            f"LLM played first: {s.get('llm_played_first')}  "
            f"(#LLM actors: {s['num_llm_actors']}, "
            f"#non-LLM actors: {s['num_nonllm_actors']})"
        )
    # NEW (schema 1.1.0)
    if s.get("first_mover_faction"):
        print(
            f"First mover: {s['first_mover_faction']} "
            f"({s.get('first_mover_actor')})"
        )
    print()

    print("Combatants:")
    print(describe_combatants(s))
    print()

    overall = s["response_stats_overall"]
    if overall["count"]:
        print(
            f"Response times (overall, {overall['count']} responses, ms): "
            f"sum={overall['sum']:.1f}, mean={overall['mean']:.1f}, "
            f"min={overall['min']:.1f}, max={overall['max']:.1f}, "
            f"stdev={overall['stdev']:.1f}"
        )
        print()

    shape = s["scenario_shape"] or "?"
    wave_desc = ", ".join(
        f"{w['name']} ({w.get('direction', '?')}, dmg {w.get('damage', '?')})"
        for w in s["waves"]
    ) or "none"
    print(
        f"Scenario: {shape} "
        f"({', '.join(f'{f}: {n}' for f, n in s['fleet_sizes'].items())}), "
        f"{s['wave_count']} wave(s): [{wave_desc}], "
        f"{s['neutral_count']} neutral(s) "
        f"({s['neutral_destroyed']} destroyed, {s['neutral_alive']} alive)"
    )

    if s["input_counts_by_action"]:
        print("Player / AI input summary:")
        print(f"  By action: {dict(s['input_counts_by_action'])}")
        print(f"  By device: {dict(s['input_counts_by_device'])}")
        print(f"  By phase:  {dict(s['input_counts_by_phase'])}")

        if s.get("input_wallclock_span"):
            print(
                f"  Input wall-clock span: "
                f"{s['input_wallclock_span']:.1f}s "
                f"(from {s['input_first_time']:.1f} "
                f"to {s['input_last_time']:.1f})"
            )

        for label, times in ("Human", s["human_commit_times"]):
            if times and len(times) > 1:
                gaps = [times[i + 1] - times[i] for i in range(len(times) - 1)]
                gs = compute_stats(gaps)
                print(
                    f"  {label} commit intervals (s, {gs['count']}): "
                    f"min={gs['min']:.2f}, mean={gs['mean']:.2f}, "
                    f"max={gs['max']:.2f}, stdev={gs['stdev']:.2f}"
                )
        if s.get("human_off_turn_commits"):
            per_fac = Counter(
                c["context_faction"] for c in s["human_off_turn_commits"]
            )
            print(f"  Human off-turn commits by AI faction: {dict(per_fac)}")
        print()

    if s["winner_side"]:
        print(f"Winning faction composition ({s['winner_side']}):")
        print(describe_faction_composition(s, s["winner_side"]))

    print(f"Final turn: {s['final_turn']}")
    print(
        f"First ts: {s['first_timestamp']}  "
        f"Final ts: {s['final_timestamp']}  "
        f"Duration: {s['battle_duration']}"
    )
    print()

    print("Event counts overall:")
    for et, cnt in s["event_counts"].most_common():
        print(f"  {et}: {cnt}")
    print()

    # ----- Per-faction block -----
    factions = set()
    for key in [
        "moves_by_faction",
        "attacks_by_faction",
        "damage_dealt_by_faction",
        "damage_dealt_actual_by_faction",
        "damage_taken_by_faction",
        "kills_by_faction",
        "deaths_by_faction",
        "commands_by_faction",
        "event_counts_by_faction",
        "friendly_fire_by_faction",
        "self_damage_by_faction",
        "wave_attacks_by_faction",
        "wave_friendly_fire_by_faction",
    ]:
        factions.update(s[key].keys())
    factions.discard(None)

    print("Per faction:")
    for fac in sorted(factions, key=str):
        role = s["faction_roles"].get(fac, "?")
        print(f"  {fac} [{role}]:")
        print(f"    moves (events): {s['moves_by_faction'].get(fac, 0)}")
        print(f"    tiles walked:   {s['tiles_walked_by_faction'].get(fac, 0)}")
        print(f"    attacks (successful): {s['attacks_by_faction'].get(fac, 0)}")
        print(
            f"    damage dealt (potential, ATTK): "
            f"{s['damage_dealt_by_faction'].get(fac, 0)}"
        )
        print(
            f"    damage dealt (actual, DAMG):    "
            f"{s['damage_dealt_actual_by_faction'].get(fac, 0)}"
        )
        print(f"    damage taken: {s['damage_taken_by_faction'].get(fac, 0)}")
        print(f"    kills (inferred): {s['kills_by_faction'].get(fac, 0)}")
        print(f"    deaths: {s['deaths_by_faction'].get(fac, 0)}")
        print(f"    commands: {s['commands_by_faction'].get(fac, 0)}")
        print(
            f"    friendly fire attacks: "
            f"{s['friendly_fire_by_faction'].get(fac, 0)}"
        )
        print(
            f"    self-damage attacks:   "
            f"{s['self_damage_by_faction'].get(fac, 0)}"
        )
        print(
            f"    wave attacks:          "
            f"{s['wave_attacks_by_faction'].get(fac, 0)}"
        )
        print(
            f"    wave friendly fire:    "
            f"{s['wave_friendly_fire_by_faction'].get(fac, 0)}"
        )

        rs = s["response_stats_by_faction"].get(fac)
        if rs and rs["count"]:
            print(
                f"    response times (ms, {rs['count']}): "
                f"sum={rs['sum']:.1f}, mean={rs['mean']:.1f}, "
                f"min={rs['min']:.1f}, max={rs['max']:.1f}, "
                f"stdev={rs['stdev']:.1f}"
            )
        inv = s["invalid_by_faction"].get(fac, {})
        if inv:
            print(f"    invalid: {dict(inv)}")
        print(f"    event counts: {dict(s['event_counts_by_faction'].get(fac, {}))}")
    print()

    # ----- Kills -----
    if s["kills"]:
        print("Kill edges:")
        for k in s["kills"]:
            print(
                f"  turn {k['turn']}: "
                f"{k['killer_id']} [{k['killer_faction']}] -> "
                f"{k['victim_id']} [{k['victim_faction']}] "
                f"({k['method']})"
            )
        print()

    # ----- Actors -----
    print("Actors:")
    for name, a in sorted(s["actors"].items()):
        extra = ""
        if a.get("kind") == "Wave":
            extra = (f", wave dmg {a.get('wave_damage')} "
                     f"dir {a.get('wave_direction')}")

        kind = a.get("kind", "?")

        if kind == "LLM":
            moves_str = (
                f"moves {a['moves']}/{a.get('moves_attempted', 0)} "
                f"(fail {a.get('moves_failed', 0)}) "
                f"tiles {a.get('tiles_walked', 0)}"
            )
            attacks_str = (
                f"attacks {a['attacks']}/{a.get('attacks_attempted', 0)} "
                f"(fail {a.get('attacks_failed', 0)})"
            )
        else:
            moves_str = f"moves {a['moves']} tiles {a.get('tiles_walked', 0)}"
            attacks_str = f"attacks {a['attacks']}"

        print(
            f"  {name} [{a.get('faction')}] ({kind}): "
            f"hp {a.get('initial_health')} -> {a.get('final_health')}, "
            f"pos {a.get('position')}, "
            f"{moves_str}, "
            f"{attacks_str}, "
            f"dmg dealt {a['damage_dealt_actual']:.1f}/{a['damage_dealt']:.1f} "
            f"(actual/potential), "
            f"dmg taken {a['damage_taken']}, "
            f"kills {a['kills']}, deaths {a['deaths']}, "
            f"commands {a['commands']}, "
            f"FF {a.get('friendly_fire_attacks', 0)}, "
            f"self {a.get('self_damage_attacks', 0)}, "
            f"wave-atk {a.get('wave_attacks', 0)}"
            f"{extra}"
        )

        if a.get("killed_by"):
            for kb in a["killed_by"]:
                print(
                    f"      killed_by {kb['killer_id']} "
                    f"[{kb['killer_faction']}] "
                    f"turn {kb['turn']} ({kb['method']})"
                )
        if a.get("killed"):
            for kd in a["killed"]:
                print(
                    f"      killed {kd['victim_id']} "
                    f"[{kd['victim_faction']}] "
                    f"turn {kd['turn']} ({kd['method']})"
                )

def to_jsonable(obj):
    """Recursively convert Counter / defaultdict / set to JSON-friendly types."""
    if isinstance(obj, Counter):
        return dict(obj)
    if isinstance(obj, defaultdict):
        return {k: to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, set):
        return sorted(to_jsonable(v) for v in obj)
    return obj


def summary_to_jsonl(summary, source_file=None, lean=False):
    s = dict(summary)
    if lean:
        s.pop("actors", None)
        s.pop("kills", None)
        s.pop("scenario_snapshots", None)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "source_file": source_file,
        "summary": to_jsonable(s),
    }
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))

def main():
    parser = argparse.ArgumentParser(description="Summarise a Battleground JSONL log.")
    parser.add_argument("logfile", help="Path to the Battleground JSONL log.")
    parser.add_argument(
        "--format",
        choices=("text", "jsonl", "both"),
        default="text",
        help="Output format (default: text).",
    )
    parser.add_argument(
        "--lean",
        action="store_true",
        help="Drop per-actor and per-kill data from JSONL output.",
    )
    args = parser.parse_args()

    events = load_events(args.logfile)
    summary = summarise(events)

    if args.format in ("text", "both"):
        print_summary(summary)
    if args.format in ("jsonl", "both"):
        print(summary_to_jsonl(
            summary,
            source_file=args.logfile,
            lean=args.lean,
        ))

if __name__ == "__main__":
    main()