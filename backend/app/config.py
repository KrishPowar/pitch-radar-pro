"""Configuration, FIFA pitch constants, and broadcast rendering themes."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


# ---------------------------------------------------------------------------
# FIFA Regulation Pitch Constants (meters)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class FifaPitchDimensions:
    length_m: float = 105.0
    width_m: float = 68.0
    penalty_area_length_m: float = 16.5
    penalty_area_width_m: float = 40.32
    goal_area_length_m: float = 5.5
    goal_area_width_m: float = 18.32
    goal_width_m: float = 7.32
    center_circle_radius_m: float = 9.15
    penalty_spot_distance_m: float = 11.0
    corner_arc_radius_m: float = 1.0
    pitch_margin_m: float = 3.0
    preset: str = "11v11"


PITCH_PRESETS: Dict[str, Tuple[float, float]] = {
    "11v11": (105.0, 68.0),
    "7v7": (60.0, 40.0),
    "5v5": (40.0, 20.0),
}

PITCH_MIN_LENGTH_M = 20.0
PITCH_MAX_LENGTH_M = 120.0
PITCH_MIN_WIDTH_M = 15.0
PITCH_MAX_WIDTH_M = 90.0


def build_pitch_dimensions(
    preset: str = "11v11",
    length_m: float | None = None,
    width_m: float | None = None,
) -> FifaPitchDimensions:
    clean = (preset or "11v11").strip().lower()
    if clean in PITCH_PRESETS:
        eff_l, eff_w = PITCH_PRESETS[clean]
    elif clean == "custom":
        if length_m is None or width_m is None:
            raise ValueError("Custom pitch preset requires both length_m and width_m.")
        eff_l, eff_w = float(length_m), float(width_m)
    else:
        raise ValueError(f"Unsupported pitch preset '{preset}'. Use 11v11, 7v7, 5v5, or custom.")

    if not (PITCH_MIN_LENGTH_M <= eff_l <= PITCH_MAX_LENGTH_M):
        raise ValueError(
            f"Pitch length_m ({eff_l}) must be between {PITCH_MIN_LENGTH_M} and {PITCH_MAX_LENGTH_M} m."
        )
    if not (PITCH_MIN_WIDTH_M <= eff_w <= PITCH_MAX_WIDTH_M):
        raise ValueError(
            f"Pitch width_m ({eff_w}) must be between {PITCH_MIN_WIDTH_M} and {PITCH_MAX_WIDTH_M} m."
        )

    sx = eff_l / 105.0
    sy = eff_w / 68.0
    s_min = min(sx, sy)
    return FifaPitchDimensions(
        length_m=round(eff_l, 2),
        width_m=round(eff_w, 2),
        penalty_area_length_m=round(16.5 * sx, 2),
        penalty_area_width_m=round(40.32 * sy, 2),
        goal_area_length_m=round(5.5 * sx, 2),
        goal_area_width_m=round(18.32 * sy, 2),
        goal_width_m=round(7.32 * sy, 2),
        center_circle_radius_m=round(9.15 * s_min, 2),
        penalty_spot_distance_m=round(11.0 * sx, 2),
        corner_arc_radius_m=round(max(0.5, 1.0 * s_min), 2),
        pitch_margin_m=round(max(1.5, 3.0 * s_min), 2),
        preset=clean,
    )


def build_pitch_landmarks(pitch: FifaPitchDimensions) -> Dict[str, Tuple[float, float]]:
    L = pitch.length_m
    W = pitch.width_m
    half_l = round(L * 0.5, 2)
    half_w = round(W * 0.5, 2)
    pen_l = pitch.penalty_area_length_m
    pen_y0 = round((W - pitch.penalty_area_width_m) * 0.5, 2)
    pen_y1 = round(W - pen_y0, 2)
    ga_l = pitch.goal_area_length_m
    ga_y0 = round((W - pitch.goal_area_width_m) * 0.5, 2)
    ga_y1 = round(W - ga_y0, 2)
    spot = pitch.penalty_spot_distance_m
    return {
        "top_left_corner": (0.0, 0.0),
        "top_right_corner": (L, 0.0),
        "bottom_right_corner": (L, W),
        "bottom_left_corner": (0.0, W),
        "halfway_top": (half_l, 0.0),
        "center_spot": (half_l, half_w),
        "halfway_bottom": (half_l, W),
        "left_pen_top": (round(pen_l, 2), pen_y0),
        "left_pen_bottom": (round(pen_l, 2), pen_y1),
        "right_pen_top": (round(L - pen_l, 2), pen_y0),
        "right_pen_bottom": (round(L - pen_l, 2), pen_y1),
        "left_pen_spot": (round(spot, 2), half_w),
        "right_pen_spot": (round(L - spot, 2), half_w),
        "left_goal_top": (round(ga_l, 2), ga_y0),
        "left_goal_bottom": (round(ga_l, 2), ga_y1),
        "right_goal_top": (round(L - ga_l, 2), ga_y0),
        "right_goal_bottom": (round(L - ga_l, 2), ga_y1),
    }


PIPELINE_VERSION = "2.0"

PITCH = FifaPitchDimensions()

FIFA_LANDMARKS_M: Dict[str, Tuple[float, float]] = build_pitch_landmarks(PITCH)


# ---------------------------------------------------------------------------
# Broadcast Rendering Theme (BGR for OpenCV)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RenderTheme:
    # Pitch turf & lines (BGR)
    turf_dark_bgr: Tuple[int, int, int] = (46, 86, 38)
    turf_light_bgr: Tuple[int, int, int] = (54, 98, 45)
    pitch_outer_bgr: Tuple[int, int, int] = (24, 30, 22)
    line_white_bgr: Tuple[int, int, int] = (238, 245, 238)

    # Default team palette fallbacks (BGR) when jerseys are ambiguous
    default_team_a_bgr: Tuple[int, int, int] = (235, 145, 35)   # Electric Sky/Cyan-Blue
    default_team_b_bgr: Tuple[int, int, int] = (65, 95, 245)    # Vibrant Coral/Red
    referee_bgr: Tuple[int, int, int] = (60, 225, 245)          # Broadcast Yellow
    goalkeeper_bgr: Tuple[int, int, int] = (220, 120, 240)      # Magenta
    ball_bgr: Tuple[int, int, int] = (255, 255, 255)
    ball_accent_bgr: Tuple[int, int, int] = (45, 225, 255)

    # HUD styling (BGR)
    hud_bg_bgr: Tuple[int, int, int] = (22, 16, 12)
    hud_panel_bgr: Tuple[int, int, int] = (34, 26, 20)
    hud_border_bgr: Tuple[int, int, int] = (68, 56, 46)
    hud_text_bgr: Tuple[int, int, int] = (242, 244, 248)
    hud_muted_bgr: Tuple[int, int, int] = (165, 170, 180)
    passing_lane_open_bgr: Tuple[int, int, int] = (130, 235, 110)
    passing_lane_tight_bgr: Tuple[int, int, int] = (70, 195, 255)

    # Analytics constants
    max_player_speed_kmh: float = 36.5
    max_raw_step_speed_mps: float = 11.5
    max_raw_accel_mps2: float = 8.0
    sprint_threshold_kmh: float = 25.2
    high_intensity_threshold_kmh: float = 20.0
    min_sprint_duration_sec: float = 0.40
    min_hull_outfield_players: int = 5
    max_ball_speed_mps: float = 38.0
    possession_radius_m: float = 3.5
    rolling_possession_window_sec: float = 5.0
    heatmap_grid_w: int = 42
    heatmap_grid_h: int = 27
    voronoi_grid_w: int = 210
    voronoi_grid_h: int = 136


THEME = RenderTheme()


# ---------------------------------------------------------------------------
# Application Settings (loaded from .env)
# ---------------------------------------------------------------------------
class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    player_model_path: str = Field(default="")
    detector_mode: str = Field(default="coco")
    detector_model_path: str = Field(default="")
    pitch_keypoint_model_path: str = Field(default="")
    default_yolo_model: str = Field(default="yolo11m.pt")
    fallback_yolo_model: str = Field(default="yolov8m.pt")

    reid_mode: str = Field(default="histogram")
    enable_jersey_ocr: bool = Field(default=False)

    device: str = Field(default="auto")
    use_half_precision: bool = Field(default=True)

    player_conf_threshold: float = Field(default=0.25)
    ball_conf_threshold: float = Field(default=0.18)
    iou_threshold: float = Field(default=0.50)
    ball_imgsz: int = Field(default=0)

    data_dir: str = Field(default="data")
    max_upload_mb: int = Field(default=50)
    max_clip_duration_sec: float = Field(default=60.0)

    allowed_origins: str = Field(
        default="https://krishpowar.github.io,http://localhost:5173,http://127.0.0.1:5173"
    )
    rate_limit_uploads_per_hour: int = Field(default=5)
    rate_limit_process_per_hour: int = Field(default=10)
    job_ttl_minutes: int = Field(default=60)

    @property
    def backend_root(self) -> Path:
        return Path(__file__).resolve().parent.parent

    @property
    def resolved_data_dir(self) -> Path:
        path = Path(self.data_dir)
        if not path.is_absolute():
            path = self.backend_root / path
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def cors_origin_list(self) -> List[str]:
        origins = [o.strip() for o in self.allowed_origins.split(",") if o.strip() and o.strip() != "*"]
        return origins or ["http://localhost:5173"]


settings = Settings()
