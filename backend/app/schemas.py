"""Strict Pydantic v2 schemas for uploads, calibration, job lifecycle, health, and telemetry JSON."""

from __future__ import annotations

from datetime import datetime
from typing import Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field, model_validator

from app.config import PITCH

JobStateLiteral = Literal["uploaded", "queued", "processing", "completed", "failed"]
PipelineStageLiteral = Literal[
    "idle",
    "queued",
    "detection",
    "team_classification",
    "homography",
    "analytics",
    "rendering",
    "encoding",
    "done",
    "failed",
]


class VideoMetadata(BaseModel):
    filename: str
    width: int = Field(..., gt=0)
    height: int = Field(..., gt=0)
    fps: float = Field(..., gt=0.0)
    frame_count: int = Field(..., gt=0)
    duration_sec: float = Field(..., ge=0.0)


class CalibrationConfig(BaseModel):
    mode: Literal["auto", "manual"] = "auto"
    image_points: List[Tuple[float, float]] = Field(default_factory=list)
    pitch_points: List[Tuple[float, float]] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_manual_points(self) -> "CalibrationConfig":
        if self.mode == "manual":
            if len(self.image_points) < 4 or len(self.pitch_points) < 4:
                raise ValueError("Manual calibration requires at least 4 image_points and 4 pitch_points.")
            if len(self.image_points) != len(self.pitch_points):
                raise ValueError("image_points and pitch_points must have equal length.")
            for x_m, y_m in self.pitch_points:
                if not (-5.0 <= x_m <= PITCH.length_m + 5.0 and -5.0 <= y_m <= PITCH.width_m + 5.0):
                    raise ValueError(
                        f"Pitch point ({x_m}, {y_m}) out of FIFA bounds "
                        f"[0..{PITCH.length_m}] x [0..{PITCH.width_m}]."
                    )
        return self


class RenderLayerConfig(BaseModel):
    voronoi: bool = True
    passing_lanes: bool = True
    team_hulls: bool = True
    speed_tags: bool = True
    broadcast_ellipses: bool = True
    ball_trail: bool = True
    velocity_arrows: bool = True


class ProcessJobRequest(BaseModel):
    calibration: CalibrationConfig = Field(default_factory=CalibrationConfig)
    layers: RenderLayerConfig = Field(default_factory=RenderLayerConfig)


class UploadResponse(BaseModel):
    job_id: str
    status: JobStateLiteral
    video_meta: VideoMetadata
    preview_frame_url: str
    suggested_calibration: CalibrationConfig


class JobStatusResponse(BaseModel):
    job_id: str
    status: JobStateLiteral
    stage: PipelineStageLiteral
    progress_pct: float = Field(0.0, ge=0.0, le=100.0)
    current_frame: int = 0
    total_frames: int = 0
    fps_processing: float = 0.0
    eta_seconds: Optional[float] = None
    video_meta: VideoMetadata
    preview_frame_url: str
    output_video_url: Optional[str] = None
    telemetry_url: Optional[str] = None
    error_message: Optional[str] = None
    created_at: datetime
    updated_at: datetime


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    device: str
    cuda_available: bool
    gpu_name: Optional[str] = None
    half_precision: bool
    player_model: str
    keypoint_model: Optional[str] = None
    ffmpeg_ready: bool


# ---------------------------------------------------------------------------
# Telemetry Export JSON Schema
# ---------------------------------------------------------------------------
class TelemetryMetadata(BaseModel):
    width: int
    height: int
    fps: float
    frame_count: int
    duration_sec: float
    pitch_length_m: float
    pitch_width_m: float
    device: str
    model_mode: str
    model_source: str
    calibration_mode: str
    calibration_image_points: List[List[float]]
    calibration_pitch_points: List[List[float]]
    layers: RenderLayerConfig


class TeamTelemetry(BaseModel):
    label: str
    color_rgb: List[int]
    color_hex: str
    avg_voronoi_control_pct: float
    possession_pct: float
    avg_compactness_m2: float
    total_distance_m: float


class TeamsTelemetry(BaseModel):
    team_a: TeamTelemetry
    team_b: TeamTelemetry


class PossessionTimelinePoint(BaseModel):
    timestamp_sec: float
    team_a_possession_pct: float
    team_b_possession_pct: float
    team_a_voronoi_pct: float
    team_b_voronoi_pct: float
    in_possession_team: Optional[str] = None


class SprintLeaderboardEntry(BaseModel):
    track_id: int
    team: str
    max_speed_kmh: float
    avg_speed_kmh: float
    total_distance_m: float
    high_intensity_distance_m: float
    sprint_count: int


class HeatmapCollection(BaseModel):
    grid_w: int
    grid_h: int
    team_a: List[List[float]]
    team_b: List[List[float]]
    ball: List[List[float]]


class PassingLanesSummary(BaseModel):
    team_a_open_lanes: int
    team_b_open_lanes: int
    team_a_tight_lanes: int
    team_b_tight_lanes: int


class FrameBallTelemetry(BaseModel):
    valid: bool
    interpolated: bool
    x_m: Optional[float] = None
    y_m: Optional[float] = None
    speed_kmh: float = 0.0


class FrameVoronoiTelemetry(BaseModel):
    team_a_pct: float
    team_b_pct: float


class FramePlayerTelemetry(BaseModel):
    track_id: int
    team: str
    x_m: float
    y_m: float
    speed_kmh: float


class FrameTelemetry(BaseModel):
    frame_idx: int
    timestamp_sec: float
    ball: FrameBallTelemetry
    voronoi: FrameVoronoiTelemetry
    team_a_hull_area_m2: float
    team_b_hull_area_m2: float
    in_possession_team: Optional[str] = None
    ball_carrier_id: Optional[int] = None
    open_passing_lanes: int = 0
    players: List[FramePlayerTelemetry] = Field(default_factory=list)


class TelemetryExport(BaseModel):
    metadata: TelemetryMetadata
    teams: TeamsTelemetry
    possession_timeline: List[PossessionTimelinePoint]
    sprint_leaderboard: List[SprintLeaderboardEntry]
    heatmaps: HeatmapCollection
    passing_lanes_summary: PassingLanesSummary
    frames: List[FrameTelemetry]


class PitchLandmarksResponse(BaseModel):
    length_m: float
    width_m: float
    landmarks: Dict[str, Tuple[float, float]]
