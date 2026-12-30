from __future__ import annotations

from collections import Counter, defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from app.config import PITCH, FifaPitchDimensions
from app.cv.zones import classify_pitch_zone

SB_X_SCALE = 105.0 / 120.0
SB_Y_SCALE = 68.0 / 80.0


def _shift_shape(
    base: Sequence[Tuple[str, float, float]],
    dx: float,
    squeeze_x: float = 1.0,
    squeeze_y: float = 1.0,
) -> List[Dict[str, object]]:
    cx = float(np.mean([p[1] for p in base[1:]]))
    cy = 34.0
    out: List[Dict[str, object]] = []
    for idx, (role, x, y) in enumerate(base):
        if idx == 0:
            nx = float(np.clip(x + dx * 0.45, 3.0, 32.0))
            ny = y
        else:
            nx = float(np.clip(cx + (x - cx) * squeeze_x + dx, 5.0, 101.0))
            ny = float(np.clip(cy + (y - cy) * squeeze_y, 3.5, 64.5))
        out.append({"role": role, "x_m": round(nx, 1), "y_m": round(ny, 1)})
    return out


def _make_phases(
    mid_block: Sequence[Tuple[str, float, float]],
    high_dx: float,
    build_dx: float,
    final_dx: float,
    high_sq_x: float = 0.86,
    final_sq_x: float = 0.78,
) -> Dict[str, List[Dict[str, object]]]:
    return {
        "build_up": _shift_shape(mid_block, build_dx, squeeze_x=1.08, squeeze_y=1.06),
        "mid_block": _shift_shape(mid_block, 0.0, squeeze_x=1.0, squeeze_y=1.0),
        "high_press": _shift_shape(mid_block, high_dx, squeeze_x=high_sq_x, squeeze_y=0.90),
        "final_third": _shift_shape(mid_block, final_dx, squeeze_x=final_sq_x, squeeze_y=0.94),
    }


DYNASTY_CATALOG: List[Dict[str, object]] = [
    {
        "id": "barca_2011",
        "name": "FC Barcelona 2010/11",
        "short_name": "2011 Barça",
        "era": "2010–11",
        "year": 2011,
        "manager": "Pep Guardiola",
        "archetype": "Juego de Posición · False 9 Triangle Overload",
        "formation": "4-3-3",
        "source": "StatsBomb Open Data (LaLiga 2010/11) benchmark",
        "accent_hex": "#38BDF8",
        "metrics": {
            "def_line_height_m": 48.2,
            "compactness_m2": 1180.0,
            "zone14_share_pct": 24.8,
            "half_space_share_pct": 31.4,
            "pass_tempo_per_min": 17.8,
            "ppda": 6.4,
            "possession_pct": 68.5,
            "directness_index": 0.34,
        },
        "zone_weights": {"Z8": 0.68, "Z11": 0.92, "Z13": 0.72, "Z14": 1.0, "Z15": 0.84, "Z17": 0.76},
        "phases": _make_phases(
            [
                ("GK", 14.0, 34.0),
                ("LB", 47.0, 10.5), ("LCB", 45.5, 25.0), ("RCB", 45.5, 43.0), ("RB", 52.0, 58.0),
                ("DM", 56.5, 34.0), ("LCM", 66.0, 23.0), ("RCM", 65.0, 44.5),
                ("LW", 78.0, 13.0), ("F9", 74.5, 35.5), ("RW", 79.0, 54.0),
            ],
            high_dx=10.0,
            build_dx=-16.0,
            final_dx=15.0,
        ),
        "signature_traits": [
            "Single pivot (Busquets) splitting between CBs to bait first press",
            "False 9 (Messi) dropping into Zone 14 to create a 4v3 midfield diamond",
            "6-second counter-press immediately upon ball loss (PPDA 6.4)",
        ],
    },
    {
        "id": "real_2017",
        "name": "Real Madrid 2016/17",
        "short_name": "2017 Real Madrid",
        "era": "2016–17",
        "year": 2017,
        "manager": "Zinedine Zidane",
        "archetype": "Asymmetric Diamond · Crossing & Transition Control",
        "formation": "4-3-1-2",
        "source": "UCL & LaLiga 2016/17 event-tracking benchmark",
        "accent_hex": "#E5E7EB",
        "metrics": {
            "def_line_height_m": 43.5,
            "compactness_m2": 1390.0,
            "zone14_share_pct": 21.2,
            "half_space_share_pct": 27.8,
            "pass_tempo_per_min": 14.2,
            "ppda": 9.8,
            "possession_pct": 57.4,
            "directness_index": 0.56,
        },
        "zone_weights": {"Z7": 0.65, "Z10": 0.78, "Z11": 0.85, "Z14": 0.88, "Z16": 0.82, "Z18": 0.84},
        "phases": _make_phases(
            [
                ("GK", 10.5, 34.0),
                ("LB", 50.0, 9.5), ("LCB", 41.0, 26.0), ("RCB", 41.0, 42.0), ("RB", 49.0, 58.5),
                ("DM", 51.0, 34.0), ("LCM", 58.0, 21.5), ("RCM", 61.0, 45.5),
                ("AM", 70.0, 31.0), ("LS", 80.5, 24.5), ("RS", 81.5, 42.0),
            ],
            high_dx=8.0,
            build_dx=-14.0,
            final_dx=14.0,
        ),
        "signature_traits": [
            "Full-backs (Marcelo & Carvajal) providing full touchline width",
            "Free-roaming #10 (Isco) linking left half-space overloads with Kroos",
            "Controlled mid-block conserving energy for explosive vertical switches",
        ],
    },
    {
        "id": "liverpool_2020",
        "name": "Liverpool 2019/20",
        "short_name": "2020 Liverpool",
        "era": "2019–20",
        "year": 2020,
        "manager": "Jürgen Klopp",
        "archetype": "Gegenpress · Full-Back Playmaking & Half-Space Strikes",
        "formation": "4-3-3",
        "source": "Premier League 2019/20 tactical benchmark",
        "accent_hex": "#EF4444",
        "metrics": {
            "def_line_height_m": 51.4,
            "compactness_m2": 1260.0,
            "zone14_share_pct": 16.9,
            "half_space_share_pct": 33.2,
            "pass_tempo_per_min": 15.4,
            "ppda": 6.9,
            "possession_pct": 61.2,
            "directness_index": 0.62,
        },
        "zone_weights": {"Z10": 0.82, "Z12": 0.88, "Z13": 0.94, "Z15": 0.96, "Z16": 0.84, "Z18": 0.86},
        "phases": _make_phases(
            [
                ("GK", 16.5, 34.0),
                ("LB", 58.0, 9.0), ("LCB", 49.5, 26.0), ("RCB", 49.5, 42.0), ("RB", 59.5, 59.0),
                ("DM", 57.5, 34.0), ("LCM", 64.5, 22.0), ("RCM", 64.5, 46.0),
                ("LW", 78.5, 19.5), ("CF", 74.0, 34.0), ("RW", 79.5, 48.5),
            ],
            high_dx=11.0,
            build_dx=-15.0,
            final_dx=14.5,
        ),
        "signature_traits": [
            "Ultra-high defensive line (51.4m) squeezing vertical space to ~28m",
            "Inverted wingers (Mané & Salah) attacking inside half-space channels",
            "Diagonal full-back-to-full-back switches bypassing crowded Zone 14",
        ],
    },
    {
        "id": "argentina_2022",
        "name": "Argentina 2022 World Cup",
        "short_name": "2022 Argentina",
        "era": "2022 WC",
        "year": 2022,
        "manager": "Lionel Scaloni",
        "archetype": "Asymmetric Pocket Overload · Dynamic 4-3-3 / 4-4-2",
        "formation": "4-3-3",
        "source": "StatsBomb Open Data (FIFA World Cup 2022) benchmark",
        "accent_hex": "#60A5FA",
        "metrics": {
            "def_line_height_m": 44.8,
            "compactness_m2": 1310.0,
            "zone14_share_pct": 23.6,
            "half_space_share_pct": 29.5,
            "pass_tempo_per_min": 14.9,
            "ppda": 8.7,
            "possession_pct": 58.1,
            "directness_index": 0.48,
        },
        "zone_weights": {"Z8": 0.72, "Z11": 0.86, "Z14": 0.96, "Z15": 0.92, "Z13": 0.75, "Z17": 0.80},
        "phases": _make_phases(
            [
                ("GK", 11.5, 34.0),
                ("LB", 47.0, 11.0), ("LCB", 42.5, 26.0), ("RCB", 42.5, 42.0), ("RB", 51.0, 57.5),
                ("DM", 53.0, 34.0), ("LCM", 63.5, 22.0), ("RCM", 60.0, 46.5),
                ("LW", 75.0, 14.5), ("CF", 80.0, 31.0), ("RW", 72.5, 46.5),
            ],
            high_dx=9.0,
            build_dx=-14.0,
            final_dx=14.0,
        ),
        "signature_traits": [
            "Right half-space gravity around Messi paired with vertical runs by Álvarez",
            "Midfield trio rotating to cover right-channel defensive transitions",
            "Compact mid-block baiting opponents before rapid vertical combinations",
        ],
    },
    {
        "id": "mancity_2023",
        "name": "Man City 2022/23 Treble",
        "short_name": "2023 Man City",
        "era": "2022–23",
        "year": 2023,
        "manager": "Pep Guardiola",
        "archetype": "3-2-4-1 Box Midfield · Rest-Defense Dominance",
        "formation": "3-2-4-1",
        "source": "Premier League & UCL 2022/23 tactical benchmark",
        "accent_hex": "#22D3EE",
        "metrics": {
            "def_line_height_m": 52.6,
            "compactness_m2": 1095.0,
            "zone14_share_pct": 22.1,
            "half_space_share_pct": 36.8,
            "pass_tempo_per_min": 18.6,
            "ppda": 7.2,
            "possession_pct": 65.8,
            "directness_index": 0.41,
        },
        "zone_weights": {"Z11": 0.90, "Z13": 0.94, "Z14": 0.92, "Z15": 0.96, "Z17": 0.90, "Z12": 0.85},
        "phases": _make_phases(
            [
                ("GK", 18.0, 34.0),
                ("LCB", 50.5, 19.0), ("CCB", 49.5, 34.0), ("RCB", 50.5, 49.0),
                ("LDM", 59.5, 27.5), ("RDM", 59.5, 40.5),
                ("LW", 75.0, 8.5), ("LAM", 72.5, 24.5), ("RAM", 72.5, 43.5), ("RW", 75.0, 59.5),
                ("ST", 84.0, 34.0),
            ],
            high_dx=9.5,
            build_dx=-16.0,
            final_dx=12.5,
            high_sq_x=0.82,
            final_sq_x=0.74,
        ),
        "signature_traits": [
            "Center-back stepping into double pivot (Stones + Rodri) forming a 3-2 rest defense",
            "Tightest modern compactness hull (1,095 m²) suffocating counter-attacks",
            "Dual #8s occupying both left & right half-spaces simultaneously (36.8% share)",
        ],
    },
    {
        "id": "spain_2024",
        "name": "Spain Euro 2024",
        "short_name": "2024 Spain",
        "era": "Euro 2024",
        "year": 2024,
        "manager": "Luis de la Fuente",
        "archetype": "Hybrid Positional Play · 1v1 Wingers + High Press",
        "formation": "4-3-3",
        "source": "StatsBomb Open Data (UEFA Euro 2024) benchmark",
        "accent_hex": "#F97316",
        "metrics": {
            "def_line_height_m": 50.8,
            "compactness_m2": 1140.0,
            "zone14_share_pct": 20.4,
            "half_space_share_pct": 35.1,
            "pass_tempo_per_min": 16.8,
            "ppda": 6.1,
            "possession_pct": 62.4,
            "directness_index": 0.54,
        },
        "zone_weights": {"Z11": 0.86, "Z13": 0.92, "Z14": 0.86, "Z15": 0.95, "Z16": 0.88, "Z18": 0.90},
        "phases": _make_phases(
            [
                ("GK", 16.0, 34.0),
                ("LB", 53.0, 10.0), ("LCB", 48.5, 25.5), ("RCB", 48.5, 42.5), ("RB", 52.0, 58.0),
                ("DM", 57.5, 34.0), ("LCM", 68.5, 23.0), ("RCM", 67.5, 44.0),
                ("LW", 80.0, 10.5), ("ST", 82.0, 34.0), ("RW", 80.0, 57.5),
            ],
            high_dx=10.5,
            build_dx=-15.5,
            final_dx=13.5,
        ),
        "signature_traits": [
            "Direct 1v1 touchline wingers (Williams & Yamal) stretching backlines horizontally",
            "Relentless front-foot pressing (PPDA 6.1) anchored by Rodri's screening",
            "Faster verticality (+59% directness vs 2011 Barça) without losing rest-defense control",
        ],
    },
]

ERA_EVOLUTION_TRENDS: List[Dict[str, object]] = [
    {"year": 2010, "era": "2010–11", "def_line_height_m": 41.2, "compactness_m2": 1580, "half_space_pct": 21.5, "ppda": 11.4, "pass_tempo": 13.8},
    {"year": 2013, "era": "2013–14", "def_line_height_m": 43.4, "compactness_m2": 1490, "half_space_pct": 24.2, "ppda": 10.1, "pass_tempo": 14.5},
    {"year": 2016, "era": "2016–17", "def_line_height_m": 45.1, "compactness_m2": 1395, "half_space_pct": 27.6, "ppda": 9.2, "pass_tempo": 15.1},
    {"year": 2019, "era": "2019–20", "def_line_height_m": 48.6, "compactness_m2": 1275, "half_space_pct": 31.8, "ppda": 7.6, "pass_tempo": 16.0},
    {"year": 2022, "era": "2022–23", "def_line_height_m": 50.4, "compactness_m2": 1185, "half_space_pct": 34.4, "ppda": 6.9, "pass_tempo": 16.9},
    {"year": 2024, "era": "2024–26", "def_line_height_m": 51.6, "compactness_m2": 1135, "half_space_pct": 35.8, "ppda": 6.4, "pass_tempo": 17.3},
]

PLAYER_DNA_CATALOG: List[Dict[str, object]] = [
    {
        "id": "busquets_2012",
        "name": "Sergio Busquets",
        "as_of_date": "2012-06-30",
        "team_context": "FC Barcelona / Spain",
        "role": "Single Pivot (Regista)",
        "preferred_foot": "Right",
        "primary_zones": ["Z8", "Z11", "Z5"],
        "gravity_m": 2.4,
        "press_resistance": 96,
        "zone_occupancy": {"Z5": 0.62, "Z8": 1.0, "Z11": 0.88, "Z14": 0.44, "Z7": 0.48, "Z9": 0.52},
        "action_policy": {
            "line_break_pass": 0.34,
            "wall_pass": 0.42,
            "progressive_carry": 0.08,
            "wide_switch": 0.14,
            "shot": 0.02,
        },
        "signature_summary": "Baits pressing triggers with body feints, manipulates cover shadows, and releases interiors into Zone 14 on 1–2 touches.",
        "what_if_hook": "Stabilizes rest defense & cuts midfield turnovers when inserted into any possession-heavy 4-3-3.",
    },
    {
        "id": "messi_2022",
        "name": "Lionel Messi",
        "as_of_date": "2022-12-18",
        "team_context": "Argentina (2022 WC)",
        "role": "Right Half-Space Creator",
        "preferred_foot": "Left",
        "primary_zones": ["Z14", "Z15", "Z11"],
        "gravity_m": 4.1,
        "press_resistance": 98,
        "zone_occupancy": {"Z11": 0.70, "Z12": 0.74, "Z14": 1.0, "Z15": 0.94, "Z17": 0.62, "Z18": 0.55},
        "action_policy": {
            "line_break_pass": 0.38,
            "wall_pass": 0.21,
            "progressive_carry": 0.22,
            "wide_switch": 0.06,
            "shot": 0.13,
        },
        "signature_summary": "Highest defender gravity in modern football (+4.1m pull), collapsing double-teams in Z14/Z15 to free opposite half-space runners.",
        "what_if_hook": "Forces defending blocks 3–4m deeper, spiking teammates' open-lane xT even when off the ball.",
    },
    {
        "id": "dybala_2026",
        "name": "Paulo Dybala",
        "as_of_date": "2026-06-01",
        "team_context": "AS Roma / Argentina",
        "role": "Inverted Pocket Playmaker",
        "preferred_foot": "Left",
        "primary_zones": ["Z14", "Z15", "Z12"],
        "gravity_m": 3.1,
        "press_resistance": 89,
        "zone_occupancy": {"Z11": 0.58, "Z12": 0.78, "Z14": 0.96, "Z15": 1.0, "Z17": 0.54, "Z18": 0.46},
        "action_policy": {
            "line_break_pass": 0.29,
            "wall_pass": 0.35,
            "progressive_carry": 0.16,
            "wide_switch": 0.07,
            "shot": 0.13,
        },
        "signature_summary": "Drifts from Right Half-Space into Zone 14 on his left foot; thrives on 1-touch wall passes and curled half-space combinations.",
        "what_if_hook": "Counterfactual WC 2026 vs Spain: adds an extra left-footed Z14/Z15 pocket receiver against Spain's aggressive high press, trading touchline width for central triangle overload.",
    },
    {
        "id": "rodri_2024",
        "name": "Rodri",
        "as_of_date": "2024-07-14",
        "team_context": "Man City / Spain (Euro 2024)",
        "role": "Box-Midfield Anchor",
        "preferred_foot": "Right",
        "primary_zones": ["Z8", "Z11", "Z14"],
        "gravity_m": 2.3,
        "press_resistance": 94,
        "zone_occupancy": {"Z5": 0.52, "Z8": 0.96, "Z11": 1.0, "Z14": 0.74, "Z10": 0.55, "Z12": 0.58},
        "action_policy": {
            "line_break_pass": 0.31,
            "wall_pass": 0.28,
            "progressive_carry": 0.14,
            "wide_switch": 0.21,
            "shot": 0.06,
        },
        "signature_summary": "Dictates circulation tempo across both halves, breaks low blocks with diagonal switches (21%), and arrives late at the edge of Z14.",
        "what_if_hook": "Raises team territorial control and suppresses opponent counter-attack xT in transition.",
    },
    {
        "id": "pedri_2024",
        "name": "Pedri",
        "as_of_date": "2024-07-14",
        "team_context": "FC Barcelona / Spain",
        "role": "Interior Tempo Controller",
        "preferred_foot": "Right",
        "primary_zones": ["Z10", "Z11", "Z13", "Z14"],
        "gravity_m": 2.7,
        "press_resistance": 93,
        "zone_occupancy": {"Z7": 0.52, "Z10": 0.88, "Z11": 0.94, "Z13": 0.96, "Z14": 0.86, "Z8": 0.65},
        "action_policy": {
            "line_break_pass": 0.33,
            "wall_pass": 0.37,
            "progressive_carry": 0.18,
            "wide_switch": 0.08,
            "shot": 0.04,
        },
        "signature_summary": "Constant 3rd-man triangle connector in the Left Half-Space (Z10/Z13), turning tight pressure into progressive central lanes.",
        "what_if_hook": "Elevates team pass tempo and 3rd-man passing triangles in congested middle thirds.",
    },
    {
        "id": "yamal_2024",
        "name": "Lamine Yamal",
        "as_of_date": "2024-07-14",
        "team_context": "FC Barcelona / Spain (Euro 2024)",
        "role": "Touchline-to-Half-Space Winger",
        "preferred_foot": "Left",
        "primary_zones": ["Z15", "Z18", "Z12"],
        "gravity_m": 3.4,
        "press_resistance": 88,
        "zone_occupancy": {"Z12": 0.72, "Z15": 1.0, "Z18": 0.94, "Z14": 0.60, "Z17": 0.52, "Z9": 0.44},
        "action_policy": {
            "line_break_pass": 0.27,
            "wall_pass": 0.18,
            "progressive_carry": 0.34,
            "wide_switch": 0.07,
            "shot": 0.14,
        },
        "signature_summary": "Pins opposition full-backs on the right touchline before cutting onto his left foot to deliver in-swinging balls into Z14/Z17.",
        "what_if_hook": "Stretches compact 1,100 m² blocks horizontally, opening central passing corridors for interiors.",
    },
    {
        "id": "mbappe_2026",
        "name": "Kylian Mbappé",
        "as_of_date": "2026-06-01",
        "team_context": "Real Madrid / France",
        "role": "Left Half-Space Line Breaker",
        "preferred_foot": "Right",
        "primary_zones": ["Z13", "Z16", "Z17"],
        "gravity_m": 3.8,
        "press_resistance": 87,
        "zone_occupancy": {"Z10": 0.54, "Z13": 1.0, "Z16": 0.92, "Z17": 0.88, "Z14": 0.62, "Z7": 0.35},
        "action_policy": {
            "line_break_pass": 0.16,
            "wall_pass": 0.17,
            "progressive_carry": 0.38,
            "wide_switch": 0.04,
            "shot": 0.25,
        },
        "signature_summary": "Explosive transition threat attacking space behind high defensive lines (>48m), forcing center-backs 4–5m deeper on every turnover.",
        "what_if_hook": "Punishes ultra-high lines (50m+) with direct runs behind the right channel, opening Zone 14 underneath.",
    },
    {
        "id": "alvarez_2026",
        "name": "Julián Álvarez",
        "as_of_date": "2026-06-01",
        "team_context": "Atlético Madrid / Argentina",
        "role": "Pressing Striker & Channel Runner",
        "preferred_foot": "Right",
        "primary_zones": ["Z17", "Z14", "Z15"],
        "gravity_m": 2.6,
        "press_resistance": 85,
        "zone_occupancy": {"Z14": 0.82, "Z15": 0.78, "Z17": 1.0, "Z13": 0.72, "Z11": 0.52, "Z18": 0.58},
        "action_policy": {
            "line_break_pass": 0.20,
            "wall_pass": 0.30,
            "progressive_carry": 0.22,
            "wide_switch": 0.05,
            "shot": 0.23,
        },
        "signature_summary": "Relentless first-line presser who pins both center-backs and opens vertical channels through diagonal off-ball runs.",
        "what_if_hook": "Elevates front-foot pressing triggers and creates domino pockets behind the striker line.",
    },
    {
        "id": "kdb_2023",
        "name": "Kevin De Bruyne",
        "as_of_date": "2023-06-10",
        "team_context": "Man City (Treble)",
        "role": "Right Half-Space Creator",
        "preferred_foot": "Right",
        "primary_zones": ["Z15", "Z14", "Z12"],
        "gravity_m": 3.3,
        "press_resistance": 88,
        "zone_occupancy": {"Z12": 0.86, "Z15": 1.0, "Z14": 0.88, "Z18": 0.70, "Z11": 0.64, "Z17": 0.48},
        "action_policy": {
            "line_break_pass": 0.41,
            "wall_pass": 0.16,
            "progressive_carry": 0.18,
            "wide_switch": 0.12,
            "shot": 0.13,
        },
        "signature_summary": "Unmatched right half-space delivery and vertical line-breaking vision (41% line-break policy), bypassing packed low blocks early.",
        "what_if_hook": "Spikes final-third xT rapidly via early whipped crosses and vertical through-balls into Z17.",
    },
    {
        "id": "kante_2018",
        "name": "N'Golo Kanté",
        "as_of_date": "2018-07-15",
        "team_context": "Chelsea / France (2018 WC)",
        "role": "Ball-Winning Box-to-Box",
        "preferred_foot": "Right",
        "primary_zones": ["Z8", "Z9", "Z11"],
        "gravity_m": 2.0,
        "press_resistance": 90,
        "zone_occupancy": {"Z5": 0.66, "Z8": 1.0, "Z9": 0.88, "Z11": 0.84, "Z12": 0.70, "Z6": 0.62},
        "action_policy": {
            "line_break_pass": 0.24,
            "wall_pass": 0.36,
            "progressive_carry": 0.28,
            "wide_switch": 0.09,
            "shot": 0.03,
        },
        "signature_summary": "Covers two midfield zones simultaneously, breaks opponent transitions cleanly, and carries out of tight press traps.",
        "what_if_hook": "Slashes opponent transition danger and cuts turnover losses against elite Gegenpressing sides.",
    },
    {
        "id": "vvd_2020",
        "name": "Virgil van Dijk",
        "as_of_date": "2020-06-30",
        "team_context": "Liverpool (2019/20)",
        "role": "High-Line Sweeper CB",
        "preferred_foot": "Right",
        "primary_zones": ["Z4", "Z5", "Z7"],
        "gravity_m": 2.1,
        "press_resistance": 92,
        "zone_occupancy": {"Z1": 0.50, "Z4": 0.94, "Z5": 1.0, "Z7": 0.78, "Z8": 0.64, "Z2": 0.68},
        "action_policy": {
            "line_break_pass": 0.30,
            "wall_pass": 0.24,
            "progressive_carry": 0.14,
            "wide_switch": 0.30,
            "shot": 0.02,
        },
        "signature_summary": "Enables a 51m+ high line via recovery speed and launches 55m diagonal switches (30% switch policy) directly to weak-side wingers.",
        "what_if_hook": "Unlocks aggressive high-line compression while bypassing central press traps via weak-side diagonals.",
    },
    {
        "id": "trent_2020",
        "name": "Trent Alexander-Arnold",
        "as_of_date": "2020-06-30",
        "team_context": "Liverpool (2019/20)",
        "role": "Playmaking Inverted Full-Back",
        "preferred_foot": "Right",
        "primary_zones": ["Z9", "Z12", "Z15"],
        "gravity_m": 2.5,
        "press_resistance": 84,
        "zone_occupancy": {"Z6": 0.68, "Z9": 0.94, "Z12": 1.0, "Z15": 0.90, "Z11": 0.52, "Z18": 0.60},
        "action_policy": {
            "line_break_pass": 0.36,
            "wall_pass": 0.18,
            "progressive_carry": 0.12,
            "wide_switch": 0.29,
            "shot": 0.05,
        },
        "signature_summary": "Acts as a deep-lying right-channel quarterback, spraying diagonals (29%) and early half-space entries from Z12/Z15.",
        "what_if_hook": "Adds a second elite playmaker from full-back, boosting half-space entries while exposing space in transition.",
    },
]


def get_evolution_catalog() -> Dict[str, object]:
    return {
        "dynasties": DYNASTY_CATALOG,
        "era_trends": ERA_EVOLUTION_TRENDS,
        "player_dna": PLAYER_DNA_CATALOG,
    }


def _metric_vector(metrics: Dict[str, float]) -> np.ndarray:
    return np.array(
        [
            (float(metrics.get("def_line_height_m", 46.0)) - 35.0) / 22.0,
            1.0 - (float(metrics.get("compactness_m2", 1300.0)) - 900.0) / 900.0,
            float(metrics.get("zone14_share_pct", 20.0)) / 30.0,
            float(metrics.get("half_space_share_pct", 30.0)) / 42.0,
            float(metrics.get("pass_tempo_per_min", 15.0)) / 22.0,
            1.0 - (float(metrics.get("ppda", 9.0)) - 4.0) / 12.0,
        ],
        dtype=np.float64,
    )


def compare_dynasties(dynasty_a: Dict[str, object], dynasty_b: Dict[str, object]) -> Dict[str, object]:
    ma = dynasty_a["metrics"]
    mb = dynasty_b["metrics"]
    assert isinstance(ma, dict) and isinstance(mb, dict)

    va = np.clip(_metric_vector(ma), 0.0, 1.5)
    vb = np.clip(_metric_vector(mb), 0.0, 1.5)
    dist = float(np.linalg.norm(va - vb))
    similarity = round(float(np.clip(100.0 * np.exp(-0.55 * dist), 15.0, 99.5)), 1)

    d_line = round(float(mb["def_line_height_m"]) - float(ma["def_line_height_m"]), 1)
    d_comp = round(float(mb["compactness_m2"]) - float(ma["compactness_m2"]), 1)
    d_z14 = round(float(mb["zone14_share_pct"]) - float(ma["zone14_share_pct"]), 1)
    d_hs = round(float(mb["half_space_share_pct"]) - float(ma["half_space_share_pct"]), 1)
    d_ppda = round(float(mb["ppda"]) - float(ma["ppda"]), 1)
    d_tempo = round(float(mb["pass_tempo_per_min"]) - float(ma["pass_tempo_per_min"]), 1)

    name_a = str(dynasty_a.get("short_name", dynasty_a.get("name", "Team A")))
    name_b = str(dynasty_b.get("short_name", dynasty_b.get("name", "Team B")))
    takeaways: List[str] = []
    if abs(d_line) >= 1.5:
        higher = name_b if d_line > 0 else name_a
        takeaways.append(f"{higher} defends {abs(d_line):.1f}m higher up the pitch.")
    if abs(d_comp) >= 60:
        tighter = name_b if d_comp < 0 else name_a
        takeaways.append(f"{tighter} holds a {abs(d_comp):.0f} m² tighter outfield compactness hull.")
    if abs(d_hs) >= 2.0:
        more_hs = name_b if d_hs > 0 else name_a
        takeaways.append(f"{more_hs} channels +{abs(d_hs):.1f}% more progression through Half-Spaces.")
    if abs(d_ppda) >= 0.8:
        presser = name_b if d_ppda < 0 else name_a
        takeaways.append(f"{presser} presses more aggressively (PPDA delta {abs(d_ppda):.1f}).")
    if not takeaways:
        takeaways.append(f"{name_a} and {name_b} share a closely aligned spatial and pressing blueprint.")

    return {
        "dynasty_a_id": dynasty_a["id"],
        "dynasty_b_id": dynasty_b["id"],
        "similarity_pct": similarity,
        "deltas": {
            "def_line_height_m": d_line,
            "compactness_m2": d_comp,
            "zone14_share_pct": d_z14,
            "half_space_share_pct": d_hs,
            "ppda": d_ppda,
            "pass_tempo_per_min": d_tempo,
        },
        "takeaways": takeaways,
    }


def normalize_statsbomb_events(
    events: Sequence[Dict[str, object]],
    team_name: str,
    dynasty_id: str = "statsbomb_import",
    manager: str = "StatsBomb Open Data",
    pitch: FifaPitchDimensions = PITCH,
) -> Dict[str, object]:
    team_passes = 0
    total_minutes = 1.0
    z14_cnt = 0
    hs_cnt = 0
    tot_loc_events = 0
    def_xs: List[float] = []
    zone_counter: Counter[str] = Counter()
    opp_passes_in_def_60 = 0
    team_def_actions = 0
    forward_pass_ratio: List[float] = []

    for ev in events:
        minute = float(ev.get("minute", 0) or 0)
        if minute > total_minutes:
            total_minutes = minute
        ev_team = str((ev.get("team") or {}).get("name", "")) if isinstance(ev.get("team"), dict) else ""
        ev_type = str((ev.get("type") or {}).get("name", "")) if isinstance(ev.get("type"), dict) else ""
        loc = ev.get("location")
        if not isinstance(loc, list) or len(loc) < 2:
            continue
        x_m = float(np.clip(float(loc[0]) * SB_X_SCALE, 0.0, pitch.length_m))
        y_m = float(np.clip(float(loc[1]) * SB_Y_SCALE, 0.0, pitch.width_m))

        if ev_team == team_name:
            z = classify_pitch_zone(x_m, y_m, attacks_right=True, pitch=pitch)
            zone_counter[z.code] += 1
            tot_loc_events += 1
            if z.zone_id == 14:
                z14_cnt += 1
            if "Half-Space" in z.lane:
                hs_cnt += 1
            if ev_type == "Pass":
                team_passes += 1
                pass_obj = ev.get("pass")
                if isinstance(pass_obj, dict) and isinstance(pass_obj.get("end_location"), list) and len(pass_obj["end_location"]) >= 2:
                    ex_m = float(pass_obj["end_location"][0]) * SB_X_SCALE
                    ey_m = float(pass_obj["end_location"][1]) * SB_Y_SCALE
                    dist = max(0.5, float(np.hypot(ex_m - x_m, ey_m - y_m)))
                    forward_pass_ratio.append(max(0.0, (ex_m - x_m) / dist))
            if ev_type in ("Pressure", "Duel", "Interception", "Ball Recovery", "Tackle"):
                if x_m >= 42.0:
                    team_def_actions += 1
                def_xs.append(x_m)
        else:
            if ev_type == "Pass" and x_m <= 63.0:
                opp_passes_in_def_60 += 1

    z_max = max(zone_counter.values()) if zone_counter else 1
    zone_weights = {code: round(cnt / float(z_max), 2) for code, cnt in zone_counter.most_common(6)}
    ppda = round(float(np.clip(opp_passes_in_def_60 / max(1, team_def_actions), 4.0, 22.0)), 1)
    def_line = round(float(np.clip(np.percentile(def_xs, 35) if def_xs else 46.0, 32.0, 58.0)), 1)
    z14_pct = round(100.0 * z14_cnt / max(1, tot_loc_events), 1)
    hs_pct = round(100.0 * hs_cnt / max(1, tot_loc_events), 1)
    tempo = round(team_passes / max(1.0, total_minutes), 1)
    directness = round(float(np.mean(forward_pass_ratio)) if forward_pass_ratio else 0.45, 2)

    return {
        "id": dynasty_id,
        "name": team_name,
        "short_name": team_name,
        "era": "StatsBomb Import",
        "year": 2024,
        "manager": manager,
        "archetype": "Normalized StatsBomb Event Fingerprint",
        "formation": "4-3-3",
        "source": "StatsBomb Open Data (120×80 yd → 105×68 m)",
        "accent_hex": "#22C55E",
        "metrics": {
            "def_line_height_m": def_line,
            "compactness_m2": 1240.0,
            "zone14_share_pct": z14_pct,
            "half_space_share_pct": hs_pct,
            "pass_tempo_per_min": tempo,
            "ppda": ppda,
            "possession_pct": 55.0,
            "directness_index": directness,
        },
        "zone_weights": zone_weights,
        "phases": DYNASTY_CATALOG[0]["phases"],
        "signature_traits": [
            f"Normalized from {tot_loc_events} StatsBomb open-data events ({team_passes} passes)",
            f"Zone 14 share {z14_pct:.1f}% · Half-Space share {hs_pct:.1f}% · PPDA {ppda:.1f}",
        ],
    }


def extract_clip_fingerprint(
    telemetry: Dict[str, object],
    team_key: str = "team_a",
) -> Dict[str, object]:
    teams = telemetry.get("teams", {})
    assert isinstance(teams, dict)
    t_info = teams.get(team_key, {})
    assert isinstance(t_info, dict)
    t_code = "A" if team_key == "team_a" else "B"
    meta = telemetry.get("metadata", {})
    assert isinstance(meta, dict)
    dur_min = max(0.2, float(meta.get("duration_sec", 30.0)) / 60.0)
    p_len = float(meta.get("pitch_length_m", 105.0))
    p_wid = float(meta.get("pitch_width_m", 68.0))

    frames = telemetry.get("frames", [])
    assert isinstance(frames, list)
    zones_s = telemetry.get("zones_summary", {}) if isinstance(telemetry.get("zones_summary"), dict) else {}
    att_right_a = bool(zones_s.get("team_a_attacks_right", True))
    att_right = att_right_a if t_code == "A" else not att_right_a

    z_cnt: Counter[str] = Counter()
    z14 = 0
    hs = 0
    tot_p = 0
    player_avg_xy: Dict[int, List[Tuple[float, float]]] = defaultdict(list)

    for fr in frames:
        for p in fr.get("players", []):
            p_team = str(p.get("team", "")).upper()
            if p_team not in (t_code, f"TEAM_{t_code}"):
                continue
            xm, ym = float(p["x_m"]), float(p["y_m"])
            player_avg_xy[int(p["track_id"])].append((xm, ym))
            z = classify_pitch_zone(xm, ym, attacks_right=att_right, pitch=PITCH)
            z_cnt[z.code] += 1
            tot_p += 1
            if z.zone_id == 14:
                z14 += 1
            if "Half-Space" in z.lane:
                hs += 1

    pn = telemetry.get("pass_network", {}) if isinstance(telemetry.get("pass_network"), dict) else {}
    t_pn = pn.get(team_key, {}) if isinstance(pn.get(team_key), dict) else {}
    passes = int(t_pn.get("total_passes", 0))

    def_line = float(t_info.get("avg_def_line_height_m") or 46.0)
    comp = float(t_info.get("avg_compactness_m2") or 1350.0)
    poss = float(t_info.get("possession_pct") or 50.0)

    top_players = sorted(player_avg_xy.items(), key=lambda kv: -len(kv[1]))[:11]
    base_pts = [
        (f"#{tid}", round(float(np.mean([c[0] for c in coords])) * (105.0 / p_len), 1), round(float(np.mean([c[1] for c in coords])) * (68.0 / p_wid), 1))
        for tid, coords in top_players
    ]
    if len(base_pts) < 4:
        phases = DYNASTY_CATALOG[0]["phases"]
    else:
        phases = _make_phases(base_pts, high_dx=6.0, build_dx=-8.0, final_dx=8.0)

    z_max = max(z_cnt.values()) if z_cnt else 1
    return {
        "id": f"live_{team_key}",
        "name": f"Current Clip ({'Team A' if t_code == 'A' else 'Team B'})",
        "short_name": f"Live Clip {'A' if t_code == 'A' else 'B'}",
        "era": "Live CV Clip",
        "year": 2026,
        "manager": "PitchRadar CV Pipeline",
        "archetype": f"Live Extracted Telemetry ({t_info.get('formation_hint') or 'Adaptive Shape'})",
        "formation": str(t_info.get("formation_hint") or "Adaptive"),
        "source": "Live PitchRadar Pro CV telemetry",
        "accent_hex": "#38BDF8" if t_code == "A" else "#F97316",
        "metrics": {
            "def_line_height_m": round(def_line, 1),
            "compactness_m2": round(comp, 1),
            "zone14_share_pct": round(100.0 * z14 / max(1, tot_p), 1),
            "half_space_share_pct": round(100.0 * hs / max(1, tot_p), 1),
            "pass_tempo_per_min": round(passes / dur_min, 1),
            "ppda": 8.2,
            "possession_pct": round(poss, 1),
            "directness_index": 0.48,
        },
        "zone_weights": {code: round(cnt / float(z_max), 2) for code, cnt in z_cnt.most_common(6)},
        "phases": phases,
        "signature_traits": [
            f"Extracted live from {len(frames)} tracked broadcast frames",
            f"Avg Compactness {comp:.0f} m² · Possession {poss:.1f}%",
        ],
    }
