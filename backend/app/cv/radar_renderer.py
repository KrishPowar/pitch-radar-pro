"""Anti-aliased 2D FIFA Tactical Radar renderer with optional muted-gray hollow official
diamonds, distinct GK tokens, partial-view hull guard, and split-screen compositor."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from app.config import PITCH, THEME, FifaPitchDimensions
from app.cv.analytics import FrameAnalytics, normalize_team_code
from app.cv.team_classifier import TeamPalette
from app.cv.zones import COL_EDGES_NORM, ROW_EDGES_NORM, analyze_busquets_frame

OFFICIAL_GRAY_BGR: Tuple[int, int, int] = (165, 170, 178)


@dataclass
class RadarLayerOptions:
    voronoi: bool = True
    passing_lanes: bool = True
    team_hulls: bool = True
    ball_trail: bool = True
    velocity_arrows: bool = True
    officials: bool = False
    offside_line: bool = False
    tactical_zones: bool = False
    busquets_lens: bool = False
    team_a_attacks_right: bool = True


def split_radar_ball_trail(
    vertices: Sequence[Tuple[int, float, float]],
    max_frame_gap: int = 5,
    max_pitch_jump_m: float = 10.0,
) -> List[List[Tuple[float, float]]]:
    if not vertices:
        return []
    segments: List[List[Tuple[float, float]]] = [[(vertices[0][1], vertices[0][2])]]
    for i in range(1, len(vertices)):
        f0, x0, y0 = vertices[i - 1]
        f1, x1, y1 = vertices[i]
        frame_gap = f1 - f0
        dist_m = float(np.hypot(x1 - x0, y1 - y0))
        if frame_gap <= 0 or frame_gap > max_frame_gap or dist_m > max_pitch_jump_m:
            segments.append([(x1, y1)])
        else:
            segments[-1].append((x1, y1))
    return segments


class TacticalRadarRenderer:
    """Renders an anti-aliased FIFA 105m x 68m tactical radar panel + live broadcast HUD."""

    def __init__(
        self,
        palette: TeamPalette,
        output_width: int = 1280,
        radar_panel_height: int = 440,
        trail_length: int = 20,
        pitch: FifaPitchDimensions = PITCH,
    ) -> None:
        self.palette = palette
        self.pitch = pitch
        self.output_width = int(output_width) - (int(output_width) % 2)
        self.panel_height = int(radar_panel_height) - (int(radar_panel_height) % 2)

        self.hud_width = max(250, int(round(self.output_width * 0.25)))
        self.pitch_area_w = self.output_width - self.hud_width

        pad_x, pad_y = 28, 22
        avail_w = max(200, self.pitch_area_w - 2 * pad_x)
        avail_h = max(140, self.panel_height - 2 * pad_y)
        scale = min(avail_w / self.pitch.length_m, avail_h / self.pitch.width_m)

        self.pitch_px_w = int(round(self.pitch.length_m * scale))
        self.pitch_px_h = int(round(self.pitch.width_m * scale))
        self.pitch_x0 = self.hud_width + (self.pitch_area_w - self.pitch_px_w) // 2
        self.pitch_y0 = (self.panel_height - self.pitch_px_h) // 2
        self.scale = scale

        self._ball_trail_m: Deque[Tuple[int, float, float]] = deque(maxlen=trail_length)
        self._base_canvas = self._build_static_pitch_canvas()

    def _m_to_px(self, x_m: float, y_m: float) -> Tuple[int, int]:
        px = int(round(self.pitch_x0 + np.clip(x_m, -2.5, self.pitch.length_m + 2.5) * self.scale))
        py = int(round(self.pitch_y0 + np.clip(y_m, -2.5, self.pitch.width_m + 2.5) * self.scale))
        return px, py

    def _build_static_pitch_canvas(self) -> np.ndarray:
        canvas = np.full((self.panel_height, self.output_width, 3), THEME.hud_bg_bgr, dtype=np.uint8)
        cv2.rectangle(
            canvas,
            (self.pitch_x0 - 10, self.pitch_y0 - 10),
            (self.pitch_x0 + self.pitch_px_w + 10, self.pitch_y0 + self.pitch_px_h + 10),
            THEME.pitch_outer_bgr,
            -1,
        )

        n_stripes = 12
        stripe_w = self.pitch_px_w / float(n_stripes)
        for i in range(n_stripes):
            sx0 = int(round(self.pitch_x0 + i * stripe_w))
            sx1 = int(round(self.pitch_x0 + (i + 1) * stripe_w))
            col = THEME.turf_dark_bgr if i % 2 == 0 else THEME.turf_light_bgr
            cv2.rectangle(
                canvas,
                (sx0, self.pitch_y0),
                (min(sx1, self.pitch_x0 + self.pitch_px_w), self.pitch_y0 + self.pitch_px_h),
                col,
                -1,
            )

        self._draw_pitch_lines(canvas)
        return canvas

    def _draw_pitch_lines(self, canvas: np.ndarray) -> None:
        col = THEME.line_white_bgr
        t = 1
        L = self.pitch.length_m
        W = self.pitch.width_m
        half_l = L * 0.5
        half_w = W * 0.5

        tl = self._m_to_px(0.0, 0.0)
        br = self._m_to_px(L, W)
        cv2.rectangle(canvas, tl, br, col, t, cv2.LINE_AA)

        cv2.line(canvas, self._m_to_px(half_l, 0.0), self._m_to_px(half_l, W), col, t, cv2.LINE_AA)
        center_px = self._m_to_px(half_l, half_w)
        r_center = max(4, int(round(self.pitch.center_circle_radius_m * self.scale)))
        cv2.circle(canvas, center_px, r_center, col, t, cv2.LINE_AA)
        cv2.circle(canvas, center_px, 2, col, -1, cv2.LINE_AA)

        pen_l = self.pitch.penalty_area_length_m
        pen_y0 = (W - self.pitch.penalty_area_width_m) / 2.0
        pen_y1 = W - pen_y0
        cv2.rectangle(canvas, self._m_to_px(0.0, pen_y0), self._m_to_px(pen_l, pen_y1), col, t, cv2.LINE_AA)
        cv2.rectangle(canvas, self._m_to_px(L - pen_l, pen_y0), self._m_to_px(L, pen_y1), col, t, cv2.LINE_AA)

        ga_l = self.pitch.goal_area_length_m
        ga_y0 = (W - self.pitch.goal_area_width_m) / 2.0
        ga_y1 = W - ga_y0
        cv2.rectangle(canvas, self._m_to_px(0.0, ga_y0), self._m_to_px(ga_l, ga_y1), col, t, cv2.LINE_AA)
        cv2.rectangle(canvas, self._m_to_px(L - ga_l, ga_y0), self._m_to_px(L, ga_y1), col, t, cv2.LINE_AA)

        g_y0 = (W - self.pitch.goal_width_m) / 2.0
        g_y1 = W - g_y0
        cv2.rectangle(
            canvas,
            (self.pitch_x0 - 6, self._m_to_px(0.0, g_y0)[1]),
            (self.pitch_x0, self._m_to_px(0.0, g_y1)[1]),
            col,
            1,
            cv2.LINE_AA,
        )
        cv2.rectangle(
            canvas,
            (self.pitch_x0 + self.pitch_px_w, self._m_to_px(L, g_y0)[1]),
            (self.pitch_x0 + self.pitch_px_w + 6, self._m_to_px(L, g_y1)[1]),
            col,
            1,
            cv2.LINE_AA,
        )

        spot = self.pitch.penalty_spot_distance_m
        left_spot = self._m_to_px(spot, half_w)
        right_spot = self._m_to_px(L - spot, half_w)
        cv2.circle(canvas, left_spot, 2, col, -1, cv2.LINE_AA)
        cv2.circle(canvas, right_spot, 2, col, -1, cv2.LINE_AA)
        cv2.ellipse(canvas, left_spot, (r_center, r_center), 0.0, -53.0, 53.0, col, t, cv2.LINE_AA)
        cv2.ellipse(canvas, right_spot, (r_center, r_center), 0.0, 127.0, 233.0, col, t, cv2.LINE_AA)

        r_corner = max(3, int(round(1.5 * self.pitch.corner_arc_radius_m * self.scale)))
        cv2.ellipse(canvas, self._m_to_px(0.0, 0.0), (r_corner, r_corner), 0, 0, 90, col, t, cv2.LINE_AA)
        cv2.ellipse(canvas, self._m_to_px(L, 0.0), (r_corner, r_corner), 0, 90, 180, col, t, cv2.LINE_AA)
        cv2.ellipse(canvas, self._m_to_px(L, W), (r_corner, r_corner), 0, 180, 270, col, t, cv2.LINE_AA)
        cv2.ellipse(canvas, self._m_to_px(0.0, W), (r_corner, r_corner), 0, 270, 360, col, t, cv2.LINE_AA)

    def _player_color(self, team: Optional[str], role: str) -> Tuple[int, int, int]:
        if role == "goalkeeper":
            return THEME.goalkeeper_bgr
        tcode = normalize_team_code(team)
        if tcode == "A":
            return self.palette.team_a_bgr
        if tcode == "B":
            return self.palette.team_b_bgr
        return OFFICIAL_GRAY_BGR

    def render(
        self,
        analytics: FrameAnalytics,
        team_a_poss_pct: Optional[float] = None,
        team_b_poss_pct: Optional[float] = None,
        options: Optional[RadarLayerOptions] = None,
    ) -> np.ndarray:
        opts = options or RadarLayerOptions()
        canvas = self._base_canvas.copy()

        poss_a = analytics.cumulative_poss_a_pct if team_a_poss_pct is None else team_a_poss_pct
        poss_b = analytics.cumulative_poss_b_pct if team_b_poss_pct is None else team_b_poss_pct

        # 1. Translucent Voronoi Pitch Control overlay
        if opts.voronoi and analytics.voronoi.ownership_grid.size > 0:
            self._draw_voronoi(canvas, analytics)
            self._draw_pitch_lines(canvas)

        if opts.tactical_zones:
            self._draw_tactical_zones(canvas, team_a_attacks_right=opts.team_a_attacks_right)

        if opts.busquets_lens:
            self._draw_busquets_lens(canvas, analytics, team_a_attacks_right=opts.team_a_attacks_right)

        # 2. Outfield Team Compactness Hulls (>= 5 outfield players only)
        if opts.team_hulls:
            self._draw_team_hull(canvas, analytics.team_a_hull_m, self.palette.team_a_bgr)
            self._draw_team_hull(canvas, analytics.team_b_hull_m, self.palette.team_b_bgr)

        # 3. Dynamic Passing Lanes
        if opts.passing_lanes and analytics.passing_lanes:
            self._draw_passing_lanes(canvas, analytics)

        if opts.offside_line and analytics.def_line_x_m is not None:
            p_top = self._m_to_px(analytics.def_line_x_m, 0.0)
            p_bot = self._m_to_px(analytics.def_line_x_m, self.pitch.width_m)
            self._draw_dashed_line(canvas, p_top, p_bot, (195, 225, 245), thickness=1, dash_len=5)

        # 4. Active Players & Goalkeepers
        for player in analytics.players:
            px, py = self._m_to_px(player.x_m, player.y_m)
            color = self._player_color(player.team, player.role)
            is_carrier = analytics.ball_carrier_id == player.track_id

            if opts.velocity_arrows and player.speed_kmh >= 3.5:
                v_norm = float(np.hypot(player.vx_mps, player.vy_mps))
                if v_norm > 0.3:
                    vec_len = float(np.clip(player.speed_kmh * 0.72, 8.0, 20.0))
                    ex = int(round(px + (player.vx_mps / v_norm) * vec_len))
                    ey = int(round(py + (player.vy_mps / v_norm) * vec_len))
                    cv2.arrowedLine(canvas, (px, py), (ex, ey), color, 1, cv2.LINE_AA, tipLength=0.35)

            radius = 8
            if is_carrier:
                cv2.circle(canvas, (px, py), radius + 4, THEME.ball_accent_bgr, 2, cv2.LINE_AA)

            cv2.circle(canvas, (px + 1, py + 1), radius, (10, 12, 14), -1, cv2.LINE_AA)
            cv2.circle(canvas, (px, py), radius, color, -1, cv2.LINE_AA)
            cv2.circle(canvas, (px, py), radius, (245, 248, 250), 1, cv2.LINE_AA)
            if player.role == "goalkeeper":
                cv2.circle(canvas, (px, py), radius + 3, (235, 238, 245), 1, cv2.LINE_AA)

            id_val = str(player.jersey_number) if player.jersey_number is not None else str(player.track_id)
            id_txt = "GK" if player.role == "goalkeeper" else id_val
            font = cv2.FONT_HERSHEY_SIMPLEX
            scale = 0.27 if len(id_txt) <= 2 else 0.22
            (tw, th), _ = cv2.getTextSize(id_txt, font, scale, 1)
            lum = 0.114 * color[0] + 0.587 * color[1] + 0.299 * color[2]
            txt_col = (15, 18, 22) if lum > 155 else (250, 250, 252)
            cv2.putText(canvas, id_txt, (px - tw // 2, py + th // 2), font, scale, txt_col, 1, cv2.LINE_AA)

        # 5. Optional Officials Layer (muted-gray hollow diamond — strictly excluded from team math)
        if opts.officials and analytics.officials:
            for off in analytics.officials:
                ox, oy = self._m_to_px(off.x_m, off.y_m)
                r = 7
                diamond = np.array(
                    [[ox, oy - r], [ox + r, oy], [ox, oy + r], [ox - r, oy]],
                    dtype=np.int32,
                )
                cv2.polylines(canvas, [diamond], True, OFFICIAL_GRAY_BGR, 2, cv2.LINE_AA)
                lbl = "AR" if off.role == "assistant_referee" else "R"
                cv2.putText(canvas, lbl, (ox - 4, oy - r - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.28, OFFICIAL_GRAY_BGR, 1, cv2.LINE_AA)

        if analytics.ball.valid and analytics.ball.x_m is not None and analytics.ball.y_m is not None:
            self._ball_trail_m.append((analytics.frame_idx, analytics.ball.x_m, analytics.ball.y_m))
            if opts.ball_trail and len(self._ball_trail_m) >= 2:
                segments = split_radar_ball_trail(list(self._ball_trail_m))
                total_pts = max(1, len(self._ball_trail_m))
                seen = 0
                for seg in segments:
                    for i in range(1, len(seg)):
                        alpha = (seen + i) / float(total_pts)
                        p0 = self._m_to_px(seg[i - 1][0], seg[i - 1][1])
                        p1 = self._m_to_px(seg[i][0], seg[i][1])
                        col = (
                            int(THEME.ball_accent_bgr[0] * alpha + 60 * (1 - alpha)),
                            int(THEME.ball_accent_bgr[1] * alpha + 150 * (1 - alpha)),
                            int(THEME.ball_accent_bgr[2] * alpha + 220 * (1 - alpha)),
                        )
                        cv2.line(canvas, p0, p1, col, max(1, int(round(2.5 * alpha))), cv2.LINE_AA)
                    seen += len(seg)

            bx, by = self._m_to_px(analytics.ball.x_m, analytics.ball.y_m)
            cv2.circle(canvas, (bx, by), 6, THEME.ball_accent_bgr, 1, cv2.LINE_AA)
            cv2.circle(canvas, (bx, by), 4, THEME.ball_bgr, -1, cv2.LINE_AA)

        # 7. Live Broadcast HUD Sidebar
        self._draw_hud_sidebar(canvas, analytics, poss_a, poss_b)
        return canvas

    def _draw_tactical_zones(self, canvas: np.ndarray, team_a_attacks_right: bool = True) -> None:
        L = self.pitch.length_m
        W = self.pitch.width_m
        grid_col = (155, 165, 175)
        for frac in COL_EDGES_NORM[1:-1]:
            x_m = frac * L if team_a_attacks_right else (1.0 - frac) * L
            self._draw_dashed_line(canvas, self._m_to_px(x_m, 0.0), self._m_to_px(x_m, W), grid_col, 1, 5)
        for frac in ROW_EDGES_NORM[1:-1]:
            y_m = frac * W
            self._draw_dashed_line(canvas, self._m_to_px(0.0, y_m), self._m_to_px(L, y_m), grid_col, 1, 5)

        overlay = canvas.copy()
        for col in range(6):
            for row in range(3):
                zid = col * 3 + row + 1
                cx_norm = 0.5 * (COL_EDGES_NORM[col] + COL_EDGES_NORM[col + 1])
                cy_norm = 0.5 * (ROW_EDGES_NORM[row] + ROW_EDGES_NORM[row + 1])
                cx_m = cx_norm * L if team_a_attacks_right else (1.0 - cx_norm) * L
                cy_m = cy_norm * W if team_a_attacks_right else (1.0 - cy_norm) * W
                if zid == 14:
                    x0_n, x1_n = COL_EDGES_NORM[col], COL_EDGES_NORM[col + 1]
                    y0_n, y1_n = ROW_EDGES_NORM[row], ROW_EDGES_NORM[row + 1]
                    p0 = self._m_to_px(x0_n * L if team_a_attacks_right else (1.0 - x1_n) * L, y0_n * W)
                    p1 = self._m_to_px(x1_n * L if team_a_attacks_right else (1.0 - x0_n) * L, y1_n * W)
                    cv2.rectangle(overlay, p0, p1, (90, 175, 115), -1)
                px, py = self._m_to_px(cx_m, cy_m)
                cv2.putText(
                    canvas,
                    f"Z{zid}",
                    (px - 10, py + 4),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.30,
                    (175, 225, 190) if zid == 14 else (140, 150, 155),
                    1,
                    cv2.LINE_AA,
                )
        cv2.addWeighted(overlay, 0.14, canvas, 0.86, 0.0, dst=canvas)

    def _draw_busquets_lens(
        self,
        canvas: np.ndarray,
        analytics: FrameAnalytics,
        team_a_attacks_right: bool = True,
    ) -> None:
        read = analyze_busquets_frame(analytics, team_a_attacks_right=team_a_attacks_right, pitch=self.pitch)
        if not read.cover_shadows and not read.triangles and not read.free_men:
            return
        overlay = canvas.copy()
        for cs in read.cover_shadows:
            poly = np.array([self._m_to_px(x, y) for x, y in cs.polygon_m], dtype=np.int32)
            cv2.fillPoly(overlay, [poly], (18, 22, 32), lineType=cv2.LINE_AA)
            cv2.polylines(canvas, [poly], True, (85, 105, 140), 1, cv2.LINE_AA)
        for tri in read.triangles:
            poly = np.array([self._m_to_px(x, y) for x, y in tri.points_m], dtype=np.int32)
            col = self.palette.team_a_bgr if tri.team == "A" else self.palette.team_b_bgr
            cv2.fillPoly(overlay, [poly], col, lineType=cv2.LINE_AA)
            cv2.polylines(canvas, [poly], True, col, 1, cv2.LINE_AA)
        cv2.addWeighted(overlay, 0.24, canvas, 0.76, 0.0, dst=canvas)

        if read.ball_xy is not None:
            bx, by = self._m_to_px(read.ball_xy[0], read.ball_xy[1])
            for fm in read.free_men[:1]:
                fx, fy = self._m_to_px(fm.x_m, fm.y_m)
                self._draw_dashed_line(canvas, (bx, by), (fx, fy), (95, 220, 125), thickness=2, dash_len=6)
                cv2.circle(canvas, (fx, fy), 13, (95, 220, 125), 2, cv2.LINE_AA)

    def _draw_voronoi(self, canvas: np.ndarray, analytics: FrameAnalytics) -> None:
        grid = analytics.voronoi.ownership_grid
        gh, gw = grid.shape[:2]
        color_grid = np.zeros((gh, gw, 3), dtype=np.uint8)
        color_grid[grid == 1] = self.palette.team_a_bgr
        color_grid[grid == 2] = self.palette.team_b_bgr

        resized = cv2.resize(color_grid, (self.pitch_px_w, self.pitch_px_h), interpolation=cv2.INTER_NEAREST)
        roi = canvas[
            self.pitch_y0 : self.pitch_y0 + self.pitch_px_h,
            self.pitch_x0 : self.pitch_x0 + self.pitch_px_w,
        ]
        mask_active = cv2.resize(
            (grid > 0).astype(np.uint8), (self.pitch_px_w, self.pitch_px_h), interpolation=cv2.INTER_NEAREST
        ).astype(bool)
        if np.any(mask_active):
            blended = cv2.addWeighted(roi, 0.72, resized, 0.28, 0.0)
            roi[mask_active] = blended[mask_active]

        for p0_m, p1_m in analytics.voronoi.ridges_m:
            p0 = self._m_to_px(p0_m[0], p0_m[1])
            p1 = self._m_to_px(p1_m[0], p1_m[1])
            cv2.line(canvas, p0, p1, (220, 232, 225), 1, cv2.LINE_AA)

    def _draw_team_hull(
        self,
        canvas: np.ndarray,
        hull_pts_m: Optional[list],
        color: Tuple[int, int, int],
    ) -> None:
        if not hull_pts_m or len(hull_pts_m) < 3:
            return
        poly = np.array([self._m_to_px(x, y) for x, y in hull_pts_m], dtype=np.int32)
        overlay = canvas.copy()
        cv2.fillPoly(overlay, [poly], color, lineType=cv2.LINE_AA)
        cv2.addWeighted(overlay, 0.16, canvas, 0.84, 0.0, dst=canvas)
        cv2.polylines(canvas, [poly], True, color, 2, cv2.LINE_AA)

    def _draw_passing_lanes(self, canvas: np.ndarray, analytics: FrameAnalytics) -> None:
        for lane in analytics.passing_lanes:
            p0 = self._m_to_px(lane.start_m[0], lane.start_m[1])
            p1 = self._m_to_px(lane.end_m[0], lane.end_m[1])
            if lane.status == "open":
                cv2.arrowedLine(
                    canvas, p0, p1, THEME.passing_lane_open_bgr, thickness=2, line_type=cv2.LINE_AA, tipLength=0.08
                )
            else:
                self._draw_dashed_line(canvas, p0, p1, THEME.passing_lane_tight_bgr, thickness=1, dash_len=7)

    @staticmethod
    def _draw_dashed_line(
        img: np.ndarray,
        p0: Tuple[int, int],
        p1: Tuple[int, int],
        color: Tuple[int, int, int],
        thickness: int = 1,
        dash_len: int = 7,
    ) -> None:
        dist = float(np.hypot(p1[0] - p0[0], p1[1] - p0[1]))
        if dist < 2.0:
            return
        steps = max(1, int(dist // dash_len))
        for i in range(0, steps, 2):
            t0 = i / float(steps)
            t1 = min(1.0, (i + 1) / float(steps))
            a = (int(round(p0[0] + t0 * (p1[0] - p0[0]))), int(round(p0[1] + t0 * (p1[1] - p0[1]))))
            b = (int(round(p0[0] + t1 * (p1[0] - p0[0]))), int(round(p0[1] + t1 * (p1[1] - p0[1]))))
            cv2.line(img, a, b, color, thickness, cv2.LINE_AA)

    def _draw_hud_sidebar(
        self,
        canvas: np.ndarray,
        analytics: FrameAnalytics,
        team_a_poss_pct: float,
        team_b_poss_pct: float,
    ) -> None:
        pad = 14
        w = self.hud_width - 2 * pad
        x0 = pad

        cv2.rectangle(canvas, (0, 0), (self.hud_width - 2, self.panel_height), THEME.hud_panel_bgr, -1)
        cv2.line(canvas, (self.hud_width - 2, 0), (self.hud_width - 2, self.panel_height), THEME.hud_border_bgr, 2)

        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(canvas, "PITCHRADAR PRO", (x0, 28), font, 0.56, (125, 225, 145), 2, cv2.LINE_AA)
        mins = int(analytics.timestamp_sec // 60)
        secs = analytics.timestamp_sec % 60.0
        cv2.putText(canvas, f"LIVE TELEMETRY  {mins:02d}:{secs:04.1f}", (x0, 48), font, 0.38, THEME.hud_muted_bgr, 1, cv2.LINE_AA)
        cv2.line(canvas, (x0, 58), (x0 + w, 58), THEME.hud_border_bgr, 1)

        y = 80
        cv2.circle(canvas, (x0 + 7, y - 4), 6, self.palette.team_a_bgr, -1, cv2.LINE_AA)
        cv2.putText(canvas, "TEAM A", (x0 + 20, y), font, 0.44, THEME.hud_text_bgr, 1, cv2.LINE_AA)
        cv2.circle(canvas, (x0 + w // 2 + 12, y - 4), 6, self.palette.team_b_bgr, -1, cv2.LINE_AA)
        cv2.putText(canvas, "TEAM B", (x0 + w // 2 + 25, y), font, 0.44, THEME.hud_text_bgr, 1, cv2.LINE_AA)

        y = 112
        va = analytics.voronoi.team_a_pct
        vb = analytics.voronoi.team_b_pct
        cv2.putText(canvas, "VORONOI PITCH CONTROL", (x0, y), font, 0.38, THEME.hud_muted_bgr, 1, cv2.LINE_AA)
        cv2.putText(canvas, f"{va:.1f}%", (x0, y + 20), font, 0.48, self.palette.team_a_bgr, 1, cv2.LINE_AA)
        vb_txt = f"{vb:.1f}%"
        (tw, _), _ = cv2.getTextSize(vb_txt, font, 0.48, 1)
        cv2.putText(canvas, vb_txt, (x0 + w - tw, y + 20), font, 0.48, self.palette.team_b_bgr, 1, cv2.LINE_AA)
        self._draw_split_bar(canvas, x0, y + 28, w, 10, va / 100.0)

        y = 176
        cv2.putText(canvas, "CUMULATIVE POSSESSION", (x0, y), font, 0.38, THEME.hud_muted_bgr, 1, cv2.LINE_AA)
        cv2.putText(canvas, f"{team_a_poss_pct:.1f}%", (x0, y + 20), font, 0.48, self.palette.team_a_bgr, 1, cv2.LINE_AA)
        pb_txt = f"{team_b_poss_pct:.1f}%"
        (tw, _), _ = cv2.getTextSize(pb_txt, font, 0.48, 1)
        cv2.putText(canvas, pb_txt, (x0 + w - tw, y + 20), font, 0.48, self.palette.team_b_bgr, 1, cv2.LINE_AA)
        self._draw_split_bar(canvas, x0, y + 28, w, 10, team_a_poss_pct / 100.0)

        # Compactness Hull Area (graceful "Partial view" guard when < 5 outfield players visible)
        y = 242
        cv2.putText(canvas, "TEAM COMPACTNESS (HULL)", (x0, y), font, 0.38, THEME.hud_muted_bgr, 1, cv2.LINE_AA)
        a_hull_txt = f"A: {analytics.team_a_hull_area_m2:4.0f} m2" if analytics.team_a_hull_area_m2 is not None else "A: Partial"
        b_hull_txt = f"B: {analytics.team_b_hull_area_m2:4.0f} m2" if analytics.team_b_hull_area_m2 is not None else "B: Partial"
        cv2.putText(canvas, a_hull_txt, (x0, y + 22), font, 0.42, THEME.hud_text_bgr, 1, cv2.LINE_AA)
        cv2.putText(canvas, b_hull_txt, (x0 + w // 2 + 4, y + 22), font, 0.42, THEME.hud_text_bgr, 1, cv2.LINE_AA)

        y = 296
        top_speed = max((p.speed_kmh for p in analytics.players), default=0.0)
        open_lanes = sum(1 for ln in analytics.passing_lanes if ln.status == "open")
        cv2.putText(canvas, "ACTIVE PEAK SPEED", (x0, y), font, 0.38, THEME.hud_muted_bgr, 1, cv2.LINE_AA)
        cv2.putText(canvas, f"{top_speed:4.1f} km/h", (x0, y + 22), font, 0.52, (95, 225, 255), 1, cv2.LINE_AA)

        y = 348
        cv2.putText(canvas, "OPEN PASSING LANES", (x0, y), font, 0.38, THEME.hud_muted_bgr, 1, cv2.LINE_AA)
        cv2.putText(canvas, f"{open_lanes} DETECTED", (x0, y + 22), font, 0.48, THEME.passing_lane_open_bgr, 1, cv2.LINE_AA)

        y = self.panel_height - 20
        ball_txt = (
            f"BALL: {analytics.ball.speed_kmh:4.1f} km/h"
            if analytics.ball.valid
            else "BALL: TRACKING..."
        )
        cv2.putText(canvas, ball_txt, (x0, y), font, 0.38, THEME.hud_muted_bgr, 1, cv2.LINE_AA)

    def _draw_split_bar(
        self,
        canvas: np.ndarray,
        x: int,
        y: int,
        width: int,
        height: int,
        ratio_a: float,
    ) -> None:
        ratio_a = float(np.clip(ratio_a, 0.0, 1.0))
        split_x = x + int(round(width * ratio_a))
        cv2.rectangle(canvas, (x, y), (split_x, y + height), self.palette.team_a_bgr, -1)
        cv2.rectangle(canvas, (split_x, y), (x + width, y + height), self.palette.team_b_bgr, -1)
        cv2.rectangle(canvas, (x, y), (x + width, y + height), THEME.hud_border_bgr, 1)


def compose_split_screen(
    broadcast_frame_bgr: np.ndarray,
    radar_frame_bgr: np.ndarray,
) -> np.ndarray:
    """Vertically stack Broadcast (Top) and 2D Tactical Radar (Bottom) with guaranteed even dimensions."""
    target_w = radar_frame_bgr.shape[1]
    bh, bw = broadcast_frame_bgr.shape[:2]

    if bw != target_w:
        scale = target_w / float(bw)
        new_bh = max(2, int(round(bh * scale)))
        new_bh -= new_bh % 2
        top = cv2.resize(broadcast_frame_bgr, (target_w, new_bh), interpolation=cv2.INTER_AREA)
    else:
        top = broadcast_frame_bgr
        if top.shape[0] % 2 != 0:
            top = top[:-1, :]

    divider = np.full((4, target_w, 3), (38, 62, 42), dtype=np.uint8)
    combined = np.vstack([top, divider, radar_frame_bgr])

    ch, cw = combined.shape[:2]
    if ch % 2 != 0:
        combined = combined[:-1, :]
    if cw % 2 != 0:
        combined = combined[:, :-1]
    return combined
