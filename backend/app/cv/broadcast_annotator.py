"""Broadcast TV-style video overlay renderer (ground ellipses, team rings, velocity arrows,
speed pills, ball triangle & fading trail)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, Optional, Tuple

import cv2
import numpy as np

from app.config import THEME
from app.cv.analytics import FrameAnalytics, PlayerFrameState
from app.cv.team_classifier import TeamPalette


@dataclass
class BroadcastLayerOptions:
    broadcast_ellipses: bool = True
    speed_tags: bool = True
    velocity_arrows: bool = True
    ball_trail: bool = True


class BroadcastAnnotator:
    """Renders broadcast-grade tactical graphics onto the top camera footage."""

    def __init__(self, palette: TeamPalette, trail_length: int = 18) -> None:
        self.palette = palette
        self._ball_trail: Deque[Tuple[float, float]] = deque(maxlen=trail_length)

    def _team_color(self, team: str) -> Tuple[int, int, int]:
        if team == "team_a":
            return self.palette.team_a_bgr
        if team == "team_b":
            return self.palette.team_b_bgr
        if team == "goalkeeper":
            return THEME.goalkeeper_bgr
        return THEME.referee_bgr

    def annotate(
        self,
        frame_bgr: np.ndarray,
        analytics: FrameAnalytics,
        options: Optional[BroadcastLayerOptions] = None,
    ) -> np.ndarray:
        opts = options or BroadcastLayerOptions()
        canvas = frame_bgr.copy()
        overlay = canvas.copy()

        # 1. Draw soft translucent ground ellipse fills & velocity arrows on overlay
        for player in analytics.players:
            color = self._team_color(player.team)
            is_carrier = analytics.ball_carrier_id == player.track_id
            x1, y1, x2, y2 = player.bbox
            bw = max(14.0, float(x2 - x1))
            foot_x = int(round(0.5 * (x1 + x2)))
            foot_y = int(round(y2))

            axis_x = int(np.clip(0.58 * bw, 14, 48))
            axis_y = int(np.clip(0.20 * bw, 5, 17))

            if opts.broadcast_ellipses:
                # Translucent inner ground shadow/glow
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

            if opts.velocity_arrows and player.speed_kmh >= 3.5:
                # Subtle ground velocity arrow scaled by player speed
                v_norm = float(np.hypot(player.vx_mps, player.vy_mps))
                if v_norm > 0.4:
                    arrow_len = float(np.clip(player.speed_kmh * 1.35, 14.0, 46.0))
                    dx = int(round((player.vx_mps / v_norm) * arrow_len))
                    dy = int(round((player.vy_mps / v_norm) * arrow_len * 0.45))  # perspective squash
                    start_pt = (foot_x, foot_y)
                    end_pt = (foot_x + dx, foot_y + dy)
                    cv2.arrowedLine(
                        overlay,
                        start_pt,
                        end_pt,
                        color,
                        thickness=2,
                        tipLength=0.30,
                        line_type=cv2.LINE_AA,
                    )

            if is_carrier and opts.broadcast_ellipses:
                cv2.ellipse(
                    overlay,
                    (foot_x, foot_y),
                    (axis_x + 6, axis_y + 3),
                    0.0,
                    0.0,
                    360.0,
                    THEME.ball_accent_bgr,
                    thickness=2,
                    lineType=cv2.LINE_AA,
                )

        # Alpha-blend ground fills onto main canvas
        cv2.addWeighted(overlay, 0.30, canvas, 0.70, 0.0, dst=canvas)

        # 2. Draw crisp anti-aliased broadcast rings, ID badges & speed pills on top
        for player in analytics.players:
            color = self._team_color(player.team)
            x1, y1, x2, y2 = player.bbox
            bw = max(14.0, float(x2 - x1))
            foot_x = int(round(0.5 * (x1 + x2)))
            foot_y = int(round(y2))
            axis_x = int(np.clip(0.58 * bw, 14, 48))
            axis_y = int(np.clip(0.20 * bw, 5, 17))

            if opts.broadcast_ellipses:
                # Sleek broadcast broken ring around player feet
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
                # Crisp Track ID pill anchored at front of ring
                self._draw_id_badge(canvas, foot_x, foot_y + axis_y + 4, str(player.track_id), color)

            if opts.speed_tags and player.team in ("team_a", "team_b") and player.speed_kmh >= 2.0:
                self._draw_speed_pill(
                    canvas,
                    center_x=foot_x,
                    top_y=max(18, int(round(y1)) - 10),
                    speed_kmh=player.speed_kmh,
                )

        # 3. Ball trail & glowing broadcast inverted triangle
        if analytics.ball.image_xy is not None:
            bx, by = analytics.ball.image_xy
            self._ball_trail.append((bx, by))
            if opts.ball_trail and len(self._ball_trail) >= 2:
                pts = list(self._ball_trail)
                n_pts = len(pts)
                for i in range(1, n_pts):
                    alpha = i / float(n_pts)
                    p0 = (int(round(pts[i - 1][0])), int(round(pts[i - 1][1])))
                    p1 = (int(round(pts[i][0])), int(round(pts[i][1])))
                    thickness = max(1, int(round(1 + 3.0 * alpha)))
                    col = (
                        int(THEME.ball_accent_bgr[0] * alpha + 40 * (1 - alpha)),
                        int(THEME.ball_accent_bgr[1] * alpha + 180 * (1 - alpha)),
                        int(THEME.ball_accent_bgr[2] * alpha + 255 * (1 - alpha)),
                    )
                    cv2.line(canvas, p0, p1, col, thickness=thickness, lineType=cv2.LINE_AA)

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
        scale = 0.38
        (tw, th), _ = cv2.getTextSize(text, font, scale, 1)
        pad_x, pad_y = 5, 3
        x1 = max(0, cx - tw // 2 - pad_x)
        y1 = max(0, cy - th // 2 - pad_y)
        x2 = min(img.shape[1] - 1, cx + tw // 2 + pad_x)
        y2 = min(img.shape[0] - 1, cy + th // 2 + pad_y)
        if x2 <= x1 or y2 <= y1:
            return
        cv2.rectangle(img, (x1, y1), (x2, y2), bg_color, -1, lineType=cv2.LINE_AA)
        cv2.rectangle(img, (x1, y1), (x2, y2), (245, 245, 245), 1, lineType=cv2.LINE_AA)
        # Pick crisp black or white text based on luminance
        lum = 0.114 * bg_color[0] + 0.587 * bg_color[1] + 0.299 * bg_color[2]
        text_col = (15, 18, 22) if lum > 155 else (250, 250, 252)
        cv2.putText(
            img,
            text,
            (x1 + pad_x, y2 - pad_y),
            font,
            scale,
            text_col,
            1,
            cv2.LINE_AA,
        )

    @staticmethod
    def _draw_speed_pill(img: np.ndarray, center_x: int, top_y: int, speed_kmh: float) -> None:
        label = f"{speed_kmh:.1f} km/h"
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.36
        (tw, th), _ = cv2.getTextSize(label, font, scale, 1)
        pad_x, pad_y = 5, 3
        x1 = max(2, center_x - tw // 2 - pad_x)
        y1 = max(2, top_y - th - 2 * pad_y)
        x2 = min(img.shape[1] - 2, x1 + tw + 2 * pad_x)
        y2 = min(img.shape[0] - 2, y1 + th + 2 * pad_y)
        if x2 <= x1 or y2 <= y1:
            return

        is_sprint = speed_kmh >= THEME.sprint_threshold_kmh
        roi = img[y1:y2, x1:x2]
        bg = np.full_like(roi, (22, 18, 14) if not is_sprint else (20, 48, 92))
        cv2.addWeighted(bg, 0.72, roi, 0.28, 0.0, dst=roi)

        border_col = (60, 200, 255) if is_sprint else (95, 105, 115)
        text_col = (90, 225, 255) if is_sprint else (238, 242, 248)
        cv2.rectangle(img, (x1, y1), (x2, y2), border_col, 1, lineType=cv2.LINE_AA)
        cv2.putText(img, label, (x1 + pad_x, y2 - pad_y), font, scale, text_col, 1, cv2.LINE_AA)

    @staticmethod
    def _draw_ball_triangle(img: np.ndarray, bx: int, by: int) -> None:
        """Draw a sharp glowing inverted triangle above the ball."""
        tip_y = max(14, by - 12)
        pts = np.array(
            [[bx, tip_y], [bx - 8, tip_y - 12], [bx + 8, tip_y - 12]],
            dtype=np.int32,
        )
        cv2.fillPoly(img, [pts], THEME.ball_accent_bgr, lineType=cv2.LINE_AA)
        cv2.polylines(img, [pts], True, (255, 255, 255), 1, lineType=cv2.LINE_AA)
        cv2.circle(img, (bx, by), 5, THEME.ball_accent_bgr, 1, lineType=cv2.LINE_AA)
