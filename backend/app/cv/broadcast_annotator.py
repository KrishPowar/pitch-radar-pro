"""Broadcast TV-style video overlay renderer with compact collision-offset speed pills,
distinct GK rings, and optional muted-gray hollow official markers."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from app.config import THEME
from app.cv.analytics import FrameAnalytics, normalize_team_code
from app.cv.team_classifier import TeamPalette

OFFICIAL_GRAY_BGR: Tuple[int, int, int] = (165, 170, 178)


@dataclass
class BroadcastLayerOptions:
    broadcast_ellipses: bool = True
    speed_tags: bool = True
    velocity_arrows: bool = True
    ball_trail: bool = True
    officials: bool = False
    offside_line: bool = False


def _rects_overlap(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int], pad: int = 2) -> bool:
    return not (
        a[2] + pad <= b[0]
        or b[2] + pad <= a[0]
        or a[3] + pad <= b[1]
        or b[3] + pad <= a[1]
    )


def split_broadcast_ball_trail(
    vertices: Sequence[Tuple[int, float, float, Optional[float], Optional[float]]],
    frame_width: int,
    max_frame_gap: int = 5,
    max_pitch_jump_m: float = 10.0,
    max_px_frac: float = 0.25,
) -> List[List[Tuple[float, float]]]:
    if not vertices:
        return []
    max_px_jump = max(1.0, float(frame_width) * float(max_px_frac))
    segments: List[List[Tuple[float, float]]] = [[(vertices[0][1], vertices[0][2])]]
    for i in range(1, len(vertices)):
        f0, u0, v0, xm0, ym0 = vertices[i - 1]
        f1, u1, v1, xm1, ym1 = vertices[i]
        frame_gap = f1 - f0
        px_jump = float(np.hypot(u1 - u0, v1 - v0))
        pitch_jump = (
            float(np.hypot(xm1 - xm0, ym1 - ym0))
            if (xm0 is not None and ym0 is not None and xm1 is not None and ym1 is not None)
            else 0.0
        )
        if (
            frame_gap <= 0
            or frame_gap > max_frame_gap
            or px_jump > max_px_jump
            or pitch_jump > max_pitch_jump_m
        ):
            segments.append([(u1, v1)])
        else:
            segments[-1].append((u1, v1))
    return segments


class BroadcastAnnotator:
    def __init__(self, palette: TeamPalette, trail_length: int = 18) -> None:
        self.palette = palette
        self._ball_trail: Deque[Tuple[int, float, float, Optional[float], Optional[float]]] = deque(maxlen=trail_length)

    def _player_color(self, team: Optional[str], role: str) -> Tuple[int, int, int]:
        if role == "goalkeeper":
            return THEME.goalkeeper_bgr
        tcode = normalize_team_code(team)
        if tcode == "A":
            return self.palette.team_a_bgr
        if tcode == "B":
            return self.palette.team_b_bgr
        return OFFICIAL_GRAY_BGR

    def annotate(
        self,
        frame_bgr: np.ndarray,
        analytics: FrameAnalytics,
        options: Optional[BroadcastLayerOptions] = None,
    ) -> np.ndarray:
        opts = options or BroadcastLayerOptions()
        canvas = frame_bgr.copy()
        overlay = canvas.copy()

        # 1. Translucent ground ellipse fills & velocity arrows for active match players
        for player in analytics.players:
            color = self._player_color(player.team, player.role)
            is_carrier = analytics.ball_carrier_id == player.track_id
            x1, y1, x2, y2 = player.bbox
            bw = max(14.0, float(x2 - x1))
            foot_x = int(round(0.5 * (x1 + x2)))
            foot_y = int(round(y2))

            axis_x = int(np.clip(0.55 * bw, 13, 44))
            axis_y = int(np.clip(0.19 * bw, 5, 16))

            if opts.broadcast_ellipses:
                cv2.ellipse(
                    overlay,
                    (foot_x, foot_y),
                    (axis_x, axis_y),
                    0.0,
                    0.0,
                    360.0,
                    color,
                    thickness=-1,
                    lineType=cv2.LINE_AA,
                )

            if opts.velocity_arrows and player.speed_kmh >= 4.0:
                v_norm = float(np.hypot(player.vx_mps, player.vy_mps))
                if v_norm > 0.4:
                    arrow_len = float(np.clip(player.speed_kmh * 1.25, 12.0, 42.0))
                    dx = int(round((player.vx_mps / v_norm) * arrow_len))
                    dy = int(round((player.vy_mps / v_norm) * arrow_len * 0.45))
                    cv2.arrowedLine(
                        overlay,
                        (foot_x, foot_y),
                        (foot_x + dx, foot_y + dy),
                        color,
                        thickness=2,
                        tipLength=0.30,
                        line_type=cv2.LINE_AA,
                    )

            if is_carrier and opts.broadcast_ellipses:
                cv2.ellipse(
                    overlay,
                    (foot_x, foot_y),
                    (axis_x + 5, axis_y + 3),
                    0.0,
                    0.0,
                    360.0,
                    THEME.ball_accent_bgr,
                    thickness=2,
                    lineType=cv2.LINE_AA,
                )

        cv2.addWeighted(overlay, 0.26, canvas, 0.74, 0.0, dst=canvas)

        if opts.offside_line and analytics.offside_line_img is not None:
            p0, p1 = analytics.offside_line_img
            line_col = (195, 225, 245)
            cv2.line(canvas, p0, p1, line_col, thickness=1, lineType=cv2.LINE_AA)
            if analytics.def_line_x_m is not None:
                mid_x = (p0[0] + p1[0]) // 2
                mid_y = max(18, min(canvas.shape[0] - 10, (p0[1] + p1[1]) // 2))
                cv2.putText(
                    canvas,
                    f"DEF LINE {analytics.def_line_x_m:.1f}m",
                    (max(6, mid_x - 36), mid_y - 6),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.32,
                    line_col,
                    1,
                    cv2.LINE_AA,
                )

        # 2. Crisp broadcast rings, GK double-rings, ID badges & collision-offset speed pills
        placed_pills: List[Tuple[int, int, int, int]] = []
        # Sort top-to-bottom so upper players claim higher pill slots first
        ordered_players = sorted(analytics.players, key=lambda p: float(p.bbox[1]))

        for player in ordered_players:
            color = self._player_color(player.team, player.role)
            x1, y1, x2, y2 = player.bbox
            bw = max(14.0, float(x2 - x1))
            foot_x = int(round(0.5 * (x1 + x2)))
            foot_y = int(round(y2))
            axis_x = int(np.clip(0.55 * bw, 13, 44))
            axis_y = int(np.clip(0.19 * bw, 5, 16))

            if opts.broadcast_ellipses:
                cv2.ellipse(
                    canvas,
                    (foot_x, foot_y),
                    (axis_x, axis_y),
                    0.0,
                    -40.0,
                    220.0,
                    color,
                    thickness=2,
                    lineType=cv2.LINE_AA,
                )
                if player.role == "goalkeeper":
                    # Distinct outer GK ring
                    cv2.ellipse(
                        canvas,
                        (foot_x, foot_y),
                        (axis_x + 5, axis_y + 3),
                        0.0,
                        0.0,
                        360.0,
                        (240, 240, 245),
                        thickness=1,
                        lineType=cv2.LINE_AA,
                    )
                id_str = str(player.jersey_number) if player.jersey_number is not None else str(player.track_id)
                badge_txt = f"GK {id_str}" if player.role == "goalkeeper" else id_str
                self._draw_id_badge(canvas, foot_x, foot_y + axis_y + 4, badge_txt, color)

            if opts.speed_tags and player.speed_kmh >= 3.0:
                rect = self._draw_speed_pill(
                    canvas,
                    center_x=foot_x,
                    top_y=max(16, int(round(y1)) - 6),
                    speed_kmh=player.speed_kmh,
                    placed_pills=placed_pills,
                )
                if rect is not None:
                    placed_pills.append(rect)

        # 3. Optional Officials (Referees / Assistant Referees) — neutral muted-gray hollow diamond/ring
        if opts.officials and analytics.officials:
            for off in analytics.officials:
                x1, y1, x2, y2 = off.bbox
                bw = max(14.0, float(x2 - x1))
                foot_x = int(round(0.5 * (x1 + x2)))
                foot_y = int(round(y2))
                rx = int(np.clip(0.45 * bw, 10, 26))
                ry = int(np.clip(0.16 * bw, 4, 10))
                diamond = np.array(
                    [
                        [foot_x, foot_y - ry],
                        [foot_x + rx, foot_y],
                        [foot_x, foot_y + ry],
                        [foot_x - rx, foot_y],
                    ],
                    dtype=np.int32,
                )
                cv2.polylines(canvas, [diamond], True, OFFICIAL_GRAY_BGR, 1, cv2.LINE_AA)
                lbl = "AR" if off.role == "assistant_referee" else "REF"
                self._draw_id_badge(canvas, foot_x, foot_y + ry + 6, lbl, (55, 58, 64))

        if analytics.ball.valid and analytics.ball.image_xy is not None:
            bx, by = analytics.ball.image_xy
            self._ball_trail.append(
                (analytics.frame_idx, float(bx), float(by), analytics.ball.x_m, analytics.ball.y_m)
            )
            if opts.ball_trail and len(self._ball_trail) >= 2:
                segments = split_broadcast_ball_trail(
                    list(self._ball_trail),
                    frame_width=canvas.shape[1],
                )
                total_pts = max(1, len(self._ball_trail))
                seen = 0
                for seg in segments:
                    for i in range(1, len(seg)):
                        alpha = (seen + i) / float(total_pts)
                        p0 = (int(round(seg[i - 1][0])), int(round(seg[i - 1][1])))
                        p1 = (int(round(seg[i][0])), int(round(seg[i][1])))
                        thickness = max(1, int(round(1 + 2.5 * alpha)))
                        col = (
                            int(THEME.ball_accent_bgr[0] * alpha + 40 * (1 - alpha)),
                            int(THEME.ball_accent_bgr[1] * alpha + 180 * (1 - alpha)),
                            int(THEME.ball_accent_bgr[2] * alpha + 255 * (1 - alpha)),
                        )
                        cv2.line(canvas, p0, p1, col, thickness=thickness, lineType=cv2.LINE_AA)
                    seen += len(seg)

            self._draw_ball_triangle(canvas, int(round(bx)), int(round(by)))

        return canvas

    @staticmethod
    def _draw_id_badge(
        img: np.ndarray,
        cx: int,
        cy: int,
        text: str,
        bg_color: Tuple[int, int, int],
    ) -> None:
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.34
        (tw, th), _ = cv2.getTextSize(text, font, scale, 1)
        pad_x, pad_y = 4, 2
        x1 = max(0, cx - tw // 2 - pad_x)
        y1 = max(0, cy - th // 2 - pad_y)
        x2 = min(img.shape[1] - 1, cx + tw // 2 + pad_x)
        y2 = min(img.shape[0] - 1, cy + th // 2 + pad_y)
        if x2 <= x1 or y2 <= y1:
            return
        cv2.rectangle(img, (x1, y1), (x2, y2), bg_color, -1, lineType=cv2.LINE_AA)
        cv2.rectangle(img, (x1, y1), (x2, y2), (235, 238, 242), 1, lineType=cv2.LINE_AA)
        lum = 0.114 * bg_color[0] + 0.587 * bg_color[1] + 0.299 * bg_color[2]
        text_col = (15, 18, 22) if lum > 155 else (246, 248, 250)
        cv2.putText(img, text, (x1 + pad_x, y2 - pad_y), font, scale, text_col, 1, cv2.LINE_AA)

    @staticmethod
    def _draw_speed_pill(
        img: np.ndarray,
        center_x: int,
        top_y: int,
        speed_kmh: float,
        placed_pills: List[Tuple[int, int, int, int]],
    ) -> Optional[Tuple[int, int, int, int]]:
        """Compact, semi-translucent speed pill with collision-avoidance nudging."""
        label = f"{speed_kmh:.1f}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.31
        (tw, th), _ = cv2.getTextSize(label, font, scale, 1)
        pad_x, pad_y = 4, 2
        pill_w = tw + 2 * pad_x
        pill_h = th + 2 * pad_y
        img_h, img_w = img.shape[:2]

        # Try nominal slot, then nudge up/sideways to avoid crowded-box label stacking
        offsets = ((0, 0), (0, -14), (0, -28), (-22, -10), (22, -10), (0, 14))
        chosen: Optional[Tuple[int, int, int, int]] = None
        for dx, dy in offsets:
            x1 = int(np.clip(center_x + dx - pill_w // 2, 2, img_w - pill_w - 2))
            y1 = int(np.clip(top_y + dy - pill_h, 2, img_h - pill_h - 2))
            cand = (x1, y1, x1 + pill_w, y1 + pill_h)
            if not any(_rects_overlap(cand, prev, pad=2) for prev in placed_pills):
                chosen = cand
                break

        if chosen is None:
            return None

        x1, y1, x2, y2 = chosen
        is_sprint = speed_kmh >= THEME.sprint_threshold_kmh
        roi = img[y1:y2, x1:x2]
        bg = np.full_like(roi, (18, 20, 24) if not is_sprint else (20, 44, 78))
        cv2.addWeighted(bg, 0.58, roi, 0.42, 0.0, dst=roi)

        border_col = (70, 195, 245) if is_sprint else (88, 94, 104)
        text_col = (105, 225, 255) if is_sprint else (232, 236, 242)
        cv2.rectangle(img, (x1, y1), (x2, y2), border_col, 1, lineType=cv2.LINE_AA)
        cv2.putText(img, label, (x1 + pad_x, y2 - pad_y), font, scale, text_col, 1, cv2.LINE_AA)
        return chosen

    @staticmethod
    def _draw_ball_triangle(img: np.ndarray, bx: int, by: int) -> None:
        tip_y = max(14, by - 12)
        pts = np.array(
            [[bx, tip_y], [bx - 7, tip_y - 11], [bx + 7, tip_y - 11]],
            dtype=np.int32,
        )
        cv2.fillPoly(img, [pts], THEME.ball_accent_bgr, lineType=cv2.LINE_AA)
        cv2.polylines(img, [pts], True, (255, 255, 255), 1, lineType=cv2.LINE_AA)
        cv2.circle(img, (bx, by), 5, THEME.ball_accent_bgr, 1, lineType=cv2.LINE_AA)
