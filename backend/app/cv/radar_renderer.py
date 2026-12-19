"""Anti-aliased 2D FIFA Tactical Radar renderer (Voronoi pitch control, team hulls,
passing lanes, live telemetry HUD) + synchronized vertical split-screen compositor."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Optional, Tuple

import cv2
import numpy as np

from app.config import PITCH, THEME
from app.cv.analytics import FrameAnalytics
from app.cv.team_classifier import TeamPalette


@dataclass
class RadarLayerOptions:
    voronoi: bool = True
    passing_lanes: bool = True
    team_hulls: bool = True
    ball_trail: bool = True
    velocity_arrows: bool = True


class TacticalRadarRenderer:
    """Renders an anti-aliased FIFA 105m x 68m tactical radar panel + live broadcast HUD."""

    def __init__(
        self,
        palette: TeamPalette,
        output_width: int = 1280,
        radar_panel_height: int = 440,
        trail_length: int = 20,
    ) -> None:
        self.palette = palette
        # Force even dimensions for libx264 yuv420p compatibility
        self.output_width = int(output_width) - (int(output_width) % 2)
        self.panel_height = int(radar_panel_height) - (int(radar_panel_height) % 2)

        # Layout: Left side = live HUD telemetry sidebar, Right/Center = 2D FIFA Pitch
        self.hud_width = max(250, int(round(self.output_width * 0.25)))
        self.pitch_area_w = self.output_width - self.hud_width

        # Compute aspect-preserving FIFA pitch rectangle (105:68)
        pad_x, pad_y = 28, 22
        avail_w = max(200, self.pitch_area_w - 2 * pad_x)
        avail_h = max(140, self.panel_height - 2 * pad_y)
        scale = min(avail_w / PITCH.length_m, avail_h / PITCH.width_m)

        self.pitch_px_w = int(round(PITCH.length_m * scale))
        self.pitch_px_h = int(round(PITCH.width_m * scale))
        self.pitch_x0 = self.hud_width + (self.pitch_area_w - self.pitch_px_w) // 2
        self.pitch_y0 = (self.panel_height - self.pitch_px_h) // 2
        self.scale = scale

        self._ball_trail_m: Deque[Tuple[float, float]] = deque(maxlen=trail_length)
        self._base_canvas = self._build_static_pitch_canvas()

    def _m_to_px(self, x_m: float, y_m: float) -> Tuple[int, int]:
        px = int(round(self.pitch_x0 + np.clip(x_m, -1.5, PITCH.length_m + 1.5) * self.scale))
        py = int(round(self.pitch_y0 + np.clip(y_m, -1.5, PITCH.width_m + 1.5) * self.scale))
        return px, py

    def _build_static_pitch_canvas(self) -> np.ndarray:
        """Pre-render crisp mowed-turf FIFA pitch base canvas once."""
        canvas = np.full((self.panel_height, self.output_width, 3), THEME.hud_bg_bgr, dtype=np.uint8)

        # Pitch outer surround
        cv2.rectangle(
            canvas,
            (self.pitch_x0 - 10, self.pitch_y0 - 10),
            (self.pitch_x0 + self.pitch_px_w + 10, self.pitch_y0 + self.pitch_px_h + 10),
            THEME.pitch_outer_bgr,
            -1,
        )

        # Alternating mowed turf stripes (12 stripes across 105m)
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
        """Draw FIFA regulation white markings with anti-aliasing."""
        col = THEME.line_white_bgr
        t = 1

        # Outer touchlines & goal lines
        tl = self._m_to_px(0.0, 0.0)
        br = self._m_to_px(PITCH.length_m, PITCH.width_m)
        cv2.rectangle(canvas, tl, br, col, t, cv2.LINE_AA)

        # Halfway line + center circle + center spot
        cv2.line(canvas, self._m_to_px(52.5, 0.0), self._m_to_px(52.5, 68.0), col, t, cv2.LINE_AA)
        center_px = self._m_to_px(52.5, 34.0)
        r_center = max(4, int(round(PITCH.center_circle_radius_m * self.scale)))
        cv2.circle(canvas, center_px, r_center, col, t, cv2.LINE_AA)
        cv2.circle(canvas, center_px, 2, col, -1, cv2.LINE_AA)

        # Penalty areas (16.5m x 40.32m)
        pen_y0 = (PITCH.width_m - PITCH.penalty_area_width_m) / 2.0
        pen_y1 = PITCH.width_m - pen_y0
        cv2.rectangle(canvas, self._m_to_px(0.0, pen_y0), self._m_to_px(16.5, pen_y1), col, t, cv2.LINE_AA)
        cv2.rectangle(
            canvas,
            self._m_to_px(PITCH.length_m - 16.5, pen_y0),
            self._m_to_px(PITCH.length_m, pen_y1),
            col,
            t,
            cv2.LINE_AA,
        )

        # 6-yard goal areas (5.5m x 18.32m)
        ga_y0 = (PITCH.width_m - PITCH.goal_area_width_m) / 2.0
        ga_y1 = PITCH.width_m - ga_y0
        cv2.rectangle(canvas, self._m_to_px(0.0, ga_y0), self._m_to_px(5.5, ga_y1), col, t, cv2.LINE_AA)
        cv2.rectangle(
            canvas,
            self._m_to_px(PITCH.length_m - 5.5, ga_y0),
            self._m_to_px(PITCH.length_m, ga_y1),
            col,
            t,
            cv2.LINE_AA,
        )

        # Goals (external net boxes)
        g_y0 = (PITCH.width_m - PITCH.goal_width_m) / 2.0
        g_y1 = PITCH.width_m - g_y0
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
            (self.pitch_x0 + self.pitch_px_w, self._m_to_px(PITCH.length_m, g_y0)[1]),
            (self.pitch_x0 + self.pitch_px_w + 6, self._m_to_px(PITCH.length_m, g_y1)[1]),
            col,
            1,
            cv2.LINE_AA,
        )

        # Penalty spots + penalty arcs
        left_spot = self._m_to_px(11.0, 34.0)
        right_spot = self._m_to_px(PITCH.length_m - 11.0, 34.0)
        cv2.circle(canvas, left_spot, 2, col, -1, cv2.LINE_AA)
        cv2.circle(canvas, right_spot, 2, col, -1, cv2.LINE_AA)
        cv2.ellipse(canvas, left_spot, (r_center, r_center), 0.0, -53.0, 53.0, col, t, cv2.LINE_AA)
        cv2.ellipse(canvas, right_spot, (r_center, r_center), 0.0, 127.0, 233.0, col, t, cv2.LINE_AA)

        # Corner arcs
        r_corner = max(3, int(round(1.5 * self.scale)))
        cv2.ellipse(canvas, self._m_to_px(0.0, 0.0), (r_corner, r_corner), 0, 0, 90, col, t, cv2.LINE_AA)
        cv2.ellipse(canvas, self._m_to_px(105.0, 0.0), (r_corner, r_corner), 0, 90, 180, col, t, cv2.LINE_AA)
        cv2.ellipse(canvas, self._m_to_px(105.0, 68.0), (r_corner, r_corner), 0, 180, 270, col, t, cv2.LINE_AA)
        cv2.ellipse(canvas, self._m_to_px(0.0, 68.0), (r_corner, r_corner), 0, 270, 360, col, t, cv2.LINE_AA)

    def render(
        self,
        analytics: FrameAnalytics,
        team_a_poss_pct: float = 50.0,
        team_b_poss_pct: float = 50.0,
        options: Optional[RadarLayerOptions] = None,
    ) -> np.ndarray:
        """Render the complete 2D tactical radar + live telemetry HUD for one frame."""
        opts = options or RadarLayerOptions()
        canvas = self._base_canvas.copy()

        # 1. Translucent Voronoi Pitch Control overlay
        if opts.voronoi and analytics.voronoi.ownership_grid.size > 0:
            self._draw_voronoi(canvas, analytics)
            # Re-stamp pitch lines cleanly on top of Voronoi tint
            self._draw_pitch_lines(canvas)

        # 2. Team Compactness Convex Hulls
        if opts.team_hulls:
            self._draw_team_hull(canvas, analytics.team_a_hull_m, self.palette.team_a_bgr)
            self._draw_team_hull(canvas, analytics.team_b_hull_m, self.palette.team_b_bgr)

        # 3. Dynamic Passing Lanes
        if opts.passing_lanes and analytics.passing_lanes:
            self._draw_passing_lanes(canvas, analytics)

        # 4. Player Tokens & Velocity Vectors
        for player in analytics.players:
            px, py = self._m_to_px(player.x_m, player.y_m)
            color = self._team_color(player.team)
            is_carrier = analytics.ball_carrier_id == player.track_id

            if opts.velocity_arrows and player.speed_kmh >= 3.0:
                v_norm = float(np.hypot(player.vx_mps, player.vy_mps))
                if v_norm > 0.3:
                    vec_len = float(np.clip(player.speed_kmh * 0.75, 8.0, 22.0))
                    ex = int(round(px + (player.vx_mps / v_norm) * vec_len))
                    ey = int(round(py + (player.vy_mps / v_norm) * vec_len))
                    cv2.arrowedLine(canvas, (px, py), (ex, ey), color, 1, cv2.LINE_AA, tipLength=0.35)

            radius = 8 if player.team in ("team_a", "team_b") else 6
            if is_carrier:
                cv2.circle(canvas, (px, py), radius + 4, THEME.ball_accent_bgr, 2, cv2.LINE_AA)

            # Drop shadow + filled token + white rim
            cv2.circle(canvas, (px + 1, py + 1), radius, (10, 12, 14), -1, cv2.LINE_AA)
            cv2.circle(canvas, (px, py), radius, color, -1, cv2.LINE_AA)
            cv2.circle(canvas, (px, py), radius, (245, 248, 250), 1, cv2.LINE_AA)

            # Centered Track ID
            id_txt = str(player.track_id)
            font = cv2.FONT_HERSHEY_SIMPLEX
            scale = 0.28 if len(id_txt) <= 2 else 0.23
            (tw, th), _ = cv2.getTextSize(id_txt, font, scale, 1)
            lum = 0.114 * color[0] + 0.587 * color[1] + 0.299 * color[2]
            txt_col = (15, 18, 22) if lum > 155 else (250, 250, 252)
            cv2.putText(canvas, id_txt, (px - tw // 2, py + th // 2), font, scale, txt_col, 1, cv2.LINE_AA)

        # 5. Ball Trail & Ball Token
        if analytics.ball.valid and analytics.ball.x_m is not None and analytics.ball.y_m is not None:
            self._ball_trail_m.append((analytics.ball.x_m, analytics.ball.y_m))
            if opts.ball_trail and len(self._ball_trail_m) >= 2:
                pts = list(self._ball_trail_m)
                for i in range(1, len(pts)):
                    alpha = i / float(len(pts))
                    p0 = self._m_to_px(pts[i - 1][0], pts[i - 1][1])
                    p1 = self._m_to_px(pts[i][0], pts[i][1])
                    col = (
                        int(THEME.ball_accent_bgr[0] * alpha + 60 * (1 - alpha)),
                        int(THEME.ball_accent_bgr[1] * alpha + 150 * (1 - alpha)),
                        int(THEME.ball_accent_bgr[2] * alpha + 220 * (1 - alpha)),
                    )
                    cv2.line(canvas, p0, p1, col, max(1, int(round(2.5 * alpha))), cv2.LINE_AA)

            bx, by = self._m_to_px(analytics.ball.x_m, analytics.ball.y_m)
            cv2.circle(canvas, (bx, by), 6, THEME.ball_accent_bgr, 1, cv2.LINE_AA)
            cv2.circle(canvas, (bx, by), 4, THEME.ball_bgr, -1, cv2.LINE_AA)

        # 6. Live Broadcast HUD Sidebar
        self._draw_hud_sidebar(canvas, analytics, team_a_poss_pct, team_b_poss_pct)
        return canvas

    def _team_color(self, team: str) -> Tuple[int, int, int]:
        if team == "team_a":
            return self.palette.team_a_bgr
        if team == "team_b":
            return self.palette.team_b_bgr
        if team == "goalkeeper":
            return THEME.goalkeeper_bgr
        return THEME.referee_bgr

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

        # Crisp subtle Voronoi cell boundaries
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
                    canvas,
                    p0,
                    p1,
                    THEME.passing_lane_open_bgr,
                    thickness=2,
                    line_type=cv2.LINE_AA,
                    tipLength=0.08,
                )
            else:
                # Dashed line for tight/pressured passing lane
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
        """Render sleek dark broadcast telemetry sidebar on left of radar panel."""
        pad = 14
        w = self.hud_width - 2 * pad
        x0 = pad

        # Panel background + right accent divider
        cv2.rectangle(canvas, (0, 0), (self.hud_width - 2, self.panel_height), THEME.hud_panel_bgr, -1)
        cv2.line(canvas, (self.hud_width - 2, 0), (self.hud_width - 2, self.panel_height), THEME.hud_border_bgr, 2)

        font = cv2.FONT_HERSHEY_SIMPLEX

        # Brand Header + Clock
        cv2.putText(canvas, "PITCHRADAR PRO", (x0, 28), font, 0.56, (125, 225, 145), 2, cv2.LINE_AA)
        mins = int(analytics.timestamp_sec // 60)
        secs = analytics.timestamp_sec % 60.0
        clock = f"{mins:02d}:{secs:04.1f}"
        cv2.putText(canvas, f"LIVE TELEMETRY  {clock}", (x0, 48), font, 0.38, THEME.hud_muted_bgr, 1, cv2.LINE_AA)
        cv2.line(canvas, (x0, 58), (x0 + w, 58), THEME.hud_border_bgr, 1)

        # Team Legend Swatches
        y = 80
        cv2.circle(canvas, (x0 + 7, y - 4), 6, self.palette.team_a_bgr, -1, cv2.LINE_AA)
        cv2.putText(canvas, "TEAM A", (x0 + 20, y), font, 0.44, THEME.hud_text_bgr, 1, cv2.LINE_AA)
        cv2.circle(canvas, (x0 + w // 2 + 12, y - 4), 6, self.palette.team_b_bgr, -1, cv2.LINE_AA)
        cv2.putText(canvas, "TEAM B", (x0 + w // 2 + 25, y), font, 0.44, THEME.hud_text_bgr, 1, cv2.LINE_AA)

        # Voronoi Pitch Control Bar
        y = 112
        va = analytics.voronoi.team_a_pct
        vb = analytics.voronoi.team_b_pct
        cv2.putText(canvas, "VORONOI PITCH CONTROL", (x0, y), font, 0.38, THEME.hud_muted_bgr, 1, cv2.LINE_AA)
        cv2.putText(canvas, f"{va:.1f}%", (x0, y + 20), font, 0.48, self.palette.team_a_bgr, 1, cv2.LINE_AA)
        vb_txt = f"{vb:.1f}%"
        (tw, _), _ = cv2.getTextSize(vb_txt, font, 0.48, 1)
        cv2.putText(canvas, vb_txt, (x0 + w - tw, y + 20), font, 0.48, self.palette.team_b_bgr, 1, cv2.LINE_AA)
        self._draw_split_bar(canvas, x0, y + 28, w, 10, va / 100.0)

        # Possession Bar
        y = 176
        cv2.putText(canvas, "POSSESSION", (x0, y), font, 0.38, THEME.hud_muted_bgr, 1, cv2.LINE_AA)
        cv2.putText(canvas, f"{team_a_poss_pct:.1f}%", (x0, y + 20), font, 0.48, self.palette.team_a_bgr, 1, cv2.LINE_AA)
        pb_txt = f"{team_b_poss_pct:.1f}%"
        (tw, _), _ = cv2.getTextSize(pb_txt, font, 0.48, 1)
        cv2.putText(canvas, pb_txt, (x0 + w - tw, y + 20), font, 0.48, self.palette.team_b_bgr, 1, cv2.LINE_AA)
        self._draw_split_bar(canvas, x0, y + 28, w, 10, team_a_poss_pct / 100.0)

        # Compactness Hull Area
        y = 242
        cv2.putText(canvas, "TEAM COMPACTNESS (HULL)", (x0, y), font, 0.38, THEME.hud_muted_bgr, 1, cv2.LINE_AA)
        cv2.putText(
            canvas,
            f"A: {analytics.team_a_hull_area_m2:5.0f} m2",
            (x0, y + 22),
            font,
            0.44,
            THEME.hud_text_bgr,
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"B: {analytics.team_b_hull_area_m2:5.0f} m2",
            (x0 + w // 2 + 4, y + 22),
            font,
            0.44,
            THEME.hud_text_bgr,
            1,
            cv2.LINE_AA,
        )

        # Live Peak Speed & Passing Lanes
        y = 296
        top_speed = max((p.speed_kmh for p in analytics.players), default=0.0)
        open_lanes = sum(1 for ln in analytics.passing_lanes if ln.status == "open")
        cv2.putText(canvas, "ACTIVE PEAK SPEED", (x0, y), font, 0.38, THEME.hud_muted_bgr, 1, cv2.LINE_AA)
        cv2.putText(canvas, f"{top_speed:4.1f} km/h", (x0, y + 22), font, 0.52, (95, 225, 255), 1, cv2.LINE_AA)

        y = 348
        cv2.putText(canvas, "OPEN PASSING LANES", (x0, y), font, 0.38, THEME.hud_muted_bgr, 1, cv2.LINE_AA)
        cv2.putText(canvas, f"{open_lanes} DETECTED", (x0, y + 22), font, 0.48, THEME.passing_lane_open_bgr, 1, cv2.LINE_AA)

        # Ball Speed Footer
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

    # Ensure strictly even H and W for libx264 yuv420p
    ch, cw = combined.shape[:2]
    if ch % 2 != 0:
        combined = combined[:-1, :]
    if cw % 2 != 0:
        combined = combined[:, :-1]
    return combined
