from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from app.config import PITCH, FifaPitchDimensions
from app.cv.analytics import FrameAnalytics, PlayerFrameState

COL_EDGES_NORM: Tuple[float, ...] = (0.0, 0.16, 0.33, 0.50, 0.67, 0.84, 1.0)
ROW_EDGES_NORM: Tuple[float, ...] = (0.0, 0.3333, 0.6667, 1.0)


@dataclass(frozen=True)
class ZoneInfo:
    zone_id: int
    code: str
    col: int
    row: int
    lane: str
    third: str
    label: str


@dataclass
class CoverShadow:
    defender_id: int
    defender_xy: Tuple[float, float]
    polygon_m: List[Tuple[float, float]]
    shadowed_player_ids: List[int] = field(default_factory=list)


@dataclass
class FreeManOption:
    track_id: int
    jersey_number: Optional[int]
    team: str
    x_m: float
    y_m: float
    zone_code: str
    lane: str
    nearest_opponent_m: float
    score: float


@dataclass
class PassingTriangle:
    track_ids: Tuple[int, int, int]
    points_m: List[Tuple[float, float]]
    team: str


@dataclass
class BusquetsFrameRead:
    attacking_team: Optional[str]
    ball_xy: Optional[Tuple[float, float]]
    carrier_id: Optional[int]
    cover_shadows: List[CoverShadow] = field(default_factory=list)
    free_men: List[FreeManOption] = field(default_factory=list)
    triangles: List[PassingTriangle] = field(default_factory=list)
    headline: str = ""


def classify_pitch_zone(
    x_m: float,
    y_m: float,
    attacks_right: bool = True,
    pitch: FifaPitchDimensions = PITCH,
) -> ZoneInfo:
    nx = float(np.clip(x_m / max(pitch.length_m, 1.0), 0.0, 0.9999))
    ny = float(np.clip(y_m / max(pitch.width_m, 1.0), 0.0, 0.9999))
    if not attacks_right:
        nx = 1.0 - nx
        ny = 1.0 - ny

    col = 5
    for idx in range(6):
        if COL_EDGES_NORM[idx] <= nx < COL_EDGES_NORM[idx + 1]:
            col = idx
            break

    row = 2
    for idx in range(3):
        if ROW_EDGES_NORM[idx] <= ny < ROW_EDGES_NORM[idx + 1]:
            row = idx
            break

    zone_id = col * 3 + row + 1
    code = f"Z{zone_id}"

    if ny < 0.18:
        lane = "Left Wing"
    elif ny < 0.36:
        lane = "Left Half-Space"
    elif ny <= 0.64:
        lane = "Central"
    elif ny <= 0.82:
        lane = "Right Half-Space"
    else:
        lane = "Right Wing"

    if col <= 1:
        third = "Defensive"
    elif col <= 3:
        third = "Middle"
    else:
        third = "Attacking"

    if zone_id == 14:
        label = "Zone 14 · Pocket"
    elif zone_id == 17:
        label = "Z17 · Central Box"
    elif col == 5:
        label = f"{code} · Box Channel"
    elif col == 0:
        label = f"{code} · Own Box"
    else:
        label = f"{code} · {lane}"

    return ZoneInfo(
        zone_id=zone_id,
        code=code,
        col=col,
        row=row,
        lane=lane,
        third=third,
        label=label,
    )


def _point_to_segment_dist(
    px: float,
    py: float,
    ax: float,
    ay: float,
    bx: float,
    by: float,
) -> Tuple[float, float]:
    abx, aby = bx - ax, by - ay
    ab2 = abx * abx + aby * aby
    if ab2 < 1e-9:
        return float(np.hypot(px - ax, py - ay)), 0.0
    t = ((px - ax) * abx + (py - ay) * aby) / ab2
    tc = float(np.clip(t, 0.0, 1.0))
    return float(np.hypot(px - (ax + tc * abx), py - (ay + tc * aby))), float(t)


def compute_cover_shadow_polygon(
    ball_xy: Tuple[float, float],
    defender_xy: Tuple[float, float],
    shadow_depth_m: float = 13.0,
    body_reach_m: float = 1.35,
    pitch: FifaPitchDimensions = PITCH,
) -> Optional[Tuple[List[Tuple[float, float]], float, float, float]]:
    bx, by = ball_xy
    dx = defender_xy[0] - bx
    dy = defender_xy[1] - by
    dist = float(np.hypot(dx, dy))
    if dist < 1.2 or dist > 18.0:
        return None

    base_angle = float(np.arctan2(dy, dx))
    half_angle = float(np.clip(np.arctan2(body_reach_m, max(dist, 1.5)), np.deg2rad(8.0), np.deg2rad(26.0)))

    near_l = (
        float(np.clip(bx + dist * np.cos(base_angle - half_angle), 0.0, pitch.length_m)),
        float(np.clip(by + dist * np.sin(base_angle - half_angle), 0.0, pitch.width_m)),
    )
    near_r = (
        float(np.clip(bx + dist * np.cos(base_angle + half_angle), 0.0, pitch.length_m)),
        float(np.clip(by + dist * np.sin(base_angle + half_angle), 0.0, pitch.width_m)),
    )
    far_dist = dist + shadow_depth_m
    far_r = (
        float(np.clip(bx + far_dist * np.cos(base_angle + half_angle), 0.0, pitch.length_m)),
        float(np.clip(by + far_dist * np.sin(base_angle + half_angle), 0.0, pitch.width_m)),
    )
    far_l = (
        float(np.clip(bx + far_dist * np.cos(base_angle - half_angle), 0.0, pitch.length_m)),
        float(np.clip(by + far_dist * np.sin(base_angle - half_angle), 0.0, pitch.width_m)),
    )
    return [near_l, near_r, far_r, far_l], base_angle, half_angle, dist


def _angle_diff(a: float, b: float) -> float:
    return float(abs((a - b + np.pi) % (2.0 * np.pi) - np.pi))


def analyze_busquets_frame(
    frame: FrameAnalytics,
    team_a_attacks_right: bool = True,
    pitch: FifaPitchDimensions = PITCH,
) -> BusquetsFrameRead:
    if not frame.ball.valid or frame.ball.x_m is None or frame.ball.y_m is None or not frame.players:
        return BusquetsFrameRead(attacking_team=frame.in_possession_team, ball_xy=None, carrier_id=None)

    ball_xy = (float(frame.ball.x_m), float(frame.ball.y_m))
    carrier = next((p for p in frame.players if p.track_id == frame.ball_carrier_id), None)
    att_team = carrier.team if carrier is not None else frame.in_possession_team
    if att_team not in ("A", "B"):
        nearest = min(frame.players, key=lambda p: float(np.hypot(p.x_m - ball_xy[0], p.y_m - ball_xy[1])))
        att_team = nearest.team if nearest.team in ("A", "B") else "A"
    def_team = "B" if att_team == "A" else "A"
    att_right = team_a_attacks_right if att_team == "A" else not team_a_attacks_right

    attackers = [p for p in frame.players if p.team == att_team]
    defenders = [p for p in frame.players if p.team == def_team]

    defenders_by_ball = sorted(
        defenders,
        key=lambda d: float(np.hypot(d.x_m - ball_xy[0], d.y_m - ball_xy[1])),
    )

    cover_shadows: List[CoverShadow] = []
    shadowed_ids: set[int] = set()
    for d in defenders_by_ball[:4]:
        poly_info = compute_cover_shadow_polygon(ball_xy, (d.x_m, d.y_m), pitch=pitch)
        if poly_info is None:
            continue
        poly, base_ang, half_ang, d_dist = poly_info
        blocked_here: List[int] = []
        for att in attackers:
            if carrier is not None and att.track_id == carrier.track_id:
                continue
            a_dx = att.x_m - ball_xy[0]
            a_dy = att.y_m - ball_xy[1]
            a_dist = float(np.hypot(a_dx, a_dy))
            if d_dist < a_dist <= d_dist + 16.0:
                a_ang = float(np.arctan2(a_dy, a_dx))
                if _angle_diff(a_ang, base_ang) <= half_ang * 1.15:
                    blocked_here.append(att.track_id)
                    shadowed_ids.add(att.track_id)
        cover_shadows.append(
            CoverShadow(
                defender_id=d.track_id,
                defender_xy=(d.x_m, d.y_m),
                polygon_m=poly,
                shadowed_player_ids=blocked_here,
            )
        )

    free_men: List[FreeManOption] = []
    origin_xy = (carrier.x_m, carrier.y_m) if carrier is not None else ball_xy
    for att in attackers:
        if att.role == "goalkeeper":
            continue
        if carrier is not None and att.track_id == carrier.track_id:
            continue
        if att.track_id in shadowed_ids:
            continue
        d_origin = float(np.hypot(att.x_m - origin_xy[0], att.y_m - origin_xy[1]))
        if not (5.0 <= d_origin <= 38.0):
            continue
        nearest_opp = min(
            (float(np.hypot(att.x_m - d.x_m, att.y_m - d.y_m)) for d in defenders),
            default=12.0,
        )
        if nearest_opp < 4.0:
            continue

        lane_blocked = False
        for d in defenders:
            d_perp, t_proj = _point_to_segment_dist(
                d.x_m, d.y_m, origin_xy[0], origin_xy[1], att.x_m, att.y_m
            )
            if 0.08 <= t_proj <= 0.94 and d_perp < 1.8:
                lane_blocked = True
                break
        if lane_blocked:
            continue

        z_info = classify_pitch_zone(att.x_m, att.y_m, attacks_right=att_right, pitch=pitch)
        progress = (att.x_m - origin_xy[0]) if att_right else (origin_xy[0] - att.x_m)
        zone_bonus = 3.2 if z_info.zone_id == 14 else (2.0 if "Half-Space" in z_info.lane else 0.8)
        third_bonus = 1.5 if z_info.third == "Attacking" else (0.6 if z_info.third == "Middle" else 0.0)
        score = nearest_opp * 0.65 + max(0.0, progress) * 0.14 + zone_bonus + third_bonus
        free_men.append(
            FreeManOption(
                track_id=att.track_id,
                jersey_number=att.jersey_number,
                team=att_team,
                x_m=att.x_m,
                y_m=att.y_m,
                zone_code=z_info.code,
                lane=z_info.lane,
                nearest_opponent_m=round(nearest_opp, 1),
                score=round(score, 2),
            )
        )
    free_men.sort(key=lambda fm: fm.score, reverse=True)

    triangles: List[PassingTriangle] = []
    if carrier is not None:
        support = [
            p
            for p in attackers
            if p.track_id != carrier.track_id
            and 5.0 <= float(np.hypot(p.x_m - carrier.x_m, p.y_m - carrier.y_m)) <= 26.0
            and p.track_id not in shadowed_ids
        ]
        support.sort(key=lambda p: float(np.hypot(p.x_m - carrier.x_m, p.y_m - carrier.y_m)))
        support = support[:6]
        best_tri: Optional[Tuple[float, PassingTriangle]] = None
        for i in range(len(support)):
            for j in range(i + 1, len(support)):
                p1, p2 = support[i], support[j]
                e12 = float(np.hypot(p2.x_m - p1.x_m, p2.y_m - p1.y_m))
                if not (5.0 <= e12 <= 28.0):
                    continue
                v1 = np.array([p1.x_m - carrier.x_m, p1.y_m - carrier.y_m], dtype=np.float64)
                v2 = np.array([p2.x_m - carrier.x_m, p2.y_m - carrier.y_m], dtype=np.float64)
                n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
                if n1 < 1e-6 or n2 < 1e-6:
                    continue
                cos_ang = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
                ang_deg = float(np.rad2deg(np.arccos(cos_ang)))
                if not (24.0 <= ang_deg <= 135.0):
                    continue
                area = 0.5 * abs(float(v1[0] * v2[1] - v1[1] * v2[0]))
                if area < 15.0:
                    continue
                tri_score = area - 0.8 * abs(ang_deg - 65.0)
                if best_tri is None or tri_score > best_tri[0]:
                    best_tri = (
                        tri_score,
                        PassingTriangle(
                            track_ids=(carrier.track_id, p1.track_id, p2.track_id),
                            points_m=[(carrier.x_m, carrier.y_m), (p1.x_m, p1.y_m), (p2.x_m, p2.y_m)],
                            team=att_team,
                        ),
                    )
        if best_tri is not None:
            triangles.append(best_tri[1])

    parts: List[str] = []
    if free_men:
        top = free_men[0]
        lbl = f"#{top.jersey_number or top.track_id}"
        parts.append(f"FREE MAN {lbl} IN {top.zone_code} ({top.lane}, {top.nearest_opponent_m:.1f}m SPACE)")
    if shadowed_ids:
        parts.append(f"{len(shadowed_ids)} OPTION{'S' if len(shadowed_ids) != 1 else ''} IN COVER SHADOW")
    if triangles:
        t_ids = triangles[0].track_ids
        parts.append(f"TRIANGLE #{t_ids[0]}-#{t_ids[1]}-#{t_ids[2]}")
    headline = " · ".join(parts) if parts else "COMPACT SHAPE · SCANNING FOR POCKET OPENING"

    return BusquetsFrameRead(
        attacking_team=att_team,
        ball_xy=ball_xy,
        carrier_id=carrier.track_id if carrier is not None else None,
        cover_shadows=cover_shadows,
        free_men=free_men[:2],
        triangles=triangles,
        headline=headline,
    )


def compute_zone_analytics(
    frames: Sequence[FrameAnalytics],
    fps: float,
    team_a_attacks_right: bool = True,
    pitch: FifaPitchDimensions = PITCH,
    debounce_sec: float = 0.35,
) -> Dict[str, object]:
    min_hold = max(2, int(round(debounce_sec * max(1.0, fps))))
    confirmed_zone: Dict[int, ZoneInfo] = {}
    pending_zone: Dict[int, Tuple[int, int]] = {}
    player_zone_counts: Dict[int, Counter[str]] = defaultdict(Counter)
    player_zone_path: Dict[int, List[str]] = defaultdict(list)
    player_meta: Dict[int, Tuple[str, Optional[int]]] = {}
    transitions: List[Dict[str, object]] = []

    team_entries: Dict[str, Dict[str, int]] = {
        "A": {"zone14_entries": 0, "half_space_runs": 0, "final_third_entries": 0, "box_entries": 0},
        "B": {"zone14_entries": 0, "half_space_runs": 0, "final_third_entries": 0, "box_entries": 0},
    }

    for fa in frames:
        for p in fa.players:
            if p.team not in ("A", "B"):
                continue
            att_right = team_a_attacks_right if p.team == "A" else not team_a_attacks_right
            z = classify_pitch_zone(p.x_m, p.y_m, attacks_right=att_right, pitch=pitch)
            player_meta[p.track_id] = (p.team, p.jersey_number)
            player_zone_counts[p.track_id][z.code] += 1

            prev = confirmed_zone.get(p.track_id)
            if prev is None:
                confirmed_zone[p.track_id] = z
                player_zone_path[p.track_id].append(z.code)
                continue

            if z.zone_id == prev.zone_id:
                pending_zone.pop(p.track_id, None)
                continue

            pend = pending_zone.get(p.track_id)
            if pend is not None and pend[0] == z.zone_id:
                streak = pend[1] + 1
            else:
                streak = 1
            pending_zone[p.track_id] = (z.zone_id, streak)

            if streak >= min_hold:
                confirmed_zone[p.track_id] = z
                pending_zone.pop(p.track_id, None)
                if not player_zone_path[p.track_id] or player_zone_path[p.track_id][-1] != z.code:
                    player_zone_path[p.track_id].append(z.code)

                tag = "zone_shift"
                if z.zone_id == 14:
                    tag = "zone14_entry"
                    team_entries[p.team]["zone14_entries"] += 1
                elif z.col == 5 and prev.col < 5:
                    tag = "box_entry"
                    team_entries[p.team]["box_entries"] += 1
                elif z.third == "Attacking" and prev.third != "Attacking":
                    tag = "final_third_entry"
                    team_entries[p.team]["final_third_entries"] += 1
                elif "Half-Space" in z.lane and "Half-Space" not in prev.lane:
                    tag = "half_space_run"
                    team_entries[p.team]["half_space_runs"] += 1

                transitions.append(
                    {
                        "frame": fa.frame_idx,
                        "timestamp_sec": round(fa.timestamp_sec, 2),
                        "track_id": p.track_id,
                        "jersey_number": p.jersey_number,
                        "team": p.team,
                        "from_zone": prev.code,
                        "to_zone": z.code,
                        "to_lane": z.lane,
                        "tag": tag,
                    }
                )

    player_profiles: Dict[str, Dict[str, object]] = {}
    for tid, counts in player_zone_counts.items():
        total = max(1, sum(counts.values()))
        top_zones = [
            {"zone": code, "pct": round(100.0 * cnt / total, 1)}
            for code, cnt in counts.most_common(4)
        ]
        team_code, jersey = player_meta[tid]
        player_profiles[str(tid)] = {
            "track_id": tid,
            "jersey_number": jersey,
            "team": team_code,
            "primary_zone": top_zones[0]["zone"] if top_zones else "Z8",
            "zone_path": player_zone_path[tid][-8:],
            "top_zones": top_zones,
        }

    return {
        "team_a_attacks_right": team_a_attacks_right,
        "team_a": team_entries["A"],
        "team_b": team_entries["B"],
        "transitions": transitions[-120:],
        "players": player_profiles,
    }
