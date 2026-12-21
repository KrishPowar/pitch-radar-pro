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


PITCH = FifaPitchDimensions()


# Named FIFA landmarks (in meters, origin = top-left corner of pitch)
FIFA_LANDMARKS_M: Dict[str, Tuple[float, float]] = {
    "top_left_corner": (0.0, 0.0),
    "top_right_corner": (105.0, 0.0),
    "bottom_right_corner": (105.0, 68.0),
    "bottom_left_corner": (0.0, 68.0),
    "halfway_top": (52.5, 0.0),
    "center_spot": (52.5, 34.0),
    "halfway_bottom": (52.5, 68.0),
    "left_pen_top": (16.5, 13.84),
    "left_pen_bottom": (16.5, 54.16),
    "right_pen_top": (88.5, 13.84),
    "right_pen_bottom": (88.5, 54.16),
    "left_pen_spot": (11.0, 34.0),
    "right_pen_spot": (94.0, 34.0),
    "left_goal_top": (5.5, 24.84),
    "left_goal_bottom": (5.5, 43.16),
    "right_goal_top": (99.5, 24.84),
    "right_goal_bottom": (99.5, 43.16),
}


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
    max_player_speed_kmh: float = 38.0
    sprint_threshold_kmh: float = 25.2
    high_intensity_threshold_kmh: float = 19.8
    max_ball_speed_mps: float = 38.0
    possession_radius_m: float = 3.5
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
    pitch_keypoint_model_path: str = Field(default="")
    default_yolo_model: str = Field(default="yolo11m.pt")
    fallback_yolo_model: str = Field(default="yolov8m.pt")

    device: str = Field(default="auto")
    use_half_precision: bool = Field(default=True)

    player_conf_threshold: float = Field(default=0.25)
    ball_conf_threshold: float = Field(default=0.18)
    iou_threshold: float = Field(default=0.50)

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
