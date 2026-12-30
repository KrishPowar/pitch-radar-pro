"""Strict Pydantic v2 schemas for uploads, calibration, job lifecycle, first-class roles,
officials telemetry, and future match event hooks (offside_check, foul_proximity)."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field, model_validator

from app.config import PITCH, PITCH_MAX_LENGTH_M, PITCH_MAX_WIDTH_M, PITCH_MIN_LENGTH_M, PITCH_MIN_WIDTH_M, PITCH_PRESETS

PitchPresetLiteral = Literal["11v11", "7v7", "5v5", "custom"]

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
RoleLiteral = Literal["player", "goalkeeper", "referee", "assistant_referee", "staff"]
TeamCodeLiteral = Optional[Literal["A", "B"]]


class VideoMetadata(BaseModel):
    filename: str
    width: int = Field(..., gt=0)
    height: int = Field(..., gt=0)
    fps: float = Field(..., gt=0.0)
    frame_count: int = Field(..., gt=0)
    duration_sec: float = Field(..., ge=0.0)


class PitchDimensionsConfig(BaseModel):
    preset: PitchPresetLiteral = "11v11"
    length_m: float = 105.0
    width_m: float = 68.0

    def resolved_bounds(self) -> Tuple[float, float]:
        if self.preset in PITCH_PRESETS:
            return PITCH_PRESETS[self.preset]
        return float(self.length_m), float(self.width_m)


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
                if not (-5.0 <= x_m <= PITCH_MAX_LENGTH_M + 5.0 and -5.0 <= y_m <= PITCH_MAX_WIDTH_M + 5.0):
                    raise ValueError(
                        f"Pitch point ({x_m}, {y_m}) out of valid pitch bounds."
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
    officials: bool = False
    offside_line: bool = False
    tactical_zones: bool = False
    busquets_lens: bool = False


class ProcessJobRequest(BaseModel):
    calibration: CalibrationConfig = Field(default_factory=CalibrationConfig)
    layers: RenderLayerConfig = Field(default_factory=RenderLayerConfig)
    pitch_dimensions: PitchDimensionsConfig = Field(default_factory=PitchDimensionsConfig)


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
    pipeline_version: str = "2.0"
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
class OfficialsSummary(BaseModel):
    referees: int = 0
    assistant_referees: int = 0
    total_officials: int = 0
    staff_filtered: int = 0
    official_track_ids: List[int] = Field(default_factory=list)


class OfficialFrameTelemetry(BaseModel):
    """Per-frame official position record ready for future offside & foul proximity analytics."""

    track_id: int
    role: Literal["referee", "assistant_referee"]
    frame: int
    timestamp_sec: float
    x_m: float
    y_m: float
    speed_kmh: float = 0.0


class TacticalEvent(BaseModel):
    event_type: Literal[
        "offside_flag",
        "press_trigger",
        "stoppage_proximity",
        "pass_event",
        "progressive_carry",
        "offside_check",
        "foul_proximity",
        "other",
    ] = "other"
    frame: int
    timestamp_sec: float
    details: Dict[str, Any] = Field(default_factory=dict)


class TacticalMoment(BaseModel):
    moment_type: Literal[
        "peak_sprint",
        "tightest_press",
        "deepest_high_line",
        "compactness_extreme",
        "top_bypass_pass",
        "stoppage_proximity",
        "progressive_carry",
    ]
    frame: int
    timestamp_sec: float
    team: Optional[str] = None
    label: str
    metric_text: str


class PassNetworkNode(BaseModel):
    track_id: int
    jersey_number: Optional[int] = None
    mean_x_m: float
    mean_y_m: float
    involvement_count: int


class PassNetworkEdge(BaseModel):
    from_track_id: int
    to_track_id: int
    pass_count: int
    avg_defenders_bypassed: float
    total_defenders_bypassed: int


class TeamPassNetwork(BaseModel):
    nodes: List[PassNetworkNode] = Field(default_factory=list)
    edges: List[PassNetworkEdge] = Field(default_factory=list)
    total_passes: int = 0
    total_defenders_bypassed: int = 0


class PassNetworkCollection(BaseModel):
    team_a: TeamPassNetwork = Field(default_factory=TeamPassNetwork)
    team_b: TeamPassNetwork = Field(default_factory=TeamPassNetwork)


class TelemetryMetadata(BaseModel):
    pipeline_version: str = "2.0"
    width: int
    height: int
    fps: float
    frame_count: int
    duration_sec: float
    pitch_length_m: float
    pitch_width_m: float
    pitch_dimensions: Optional[PitchDimensionsConfig] = None
    device: str
    model_mode: str
    model_source: str
    calibration_mode: str
    calibration_confidence: float = 1.0
    mean_reproj_error_px: float = 0.0
    calibration_warning: Optional[str] = None
    outlier_velocity_samples_rejected: int = 0
    stitched_tracklets_count: int = 0
    reid_mode: str = "histogram"
    reid_merges: int = 0
    jersey_ocr_enabled: bool = False
    scene_cuts_detected: int = 0
    non_tactical_frames_skipped: int = 0
    active_player_tracks_count: int = 0
    officials_summary: OfficialsSummary = Field(default_factory=OfficialsSummary)
    calibration_image_points: List[List[float]]
    calibration_pitch_points: List[List[float]]
    layers: RenderLayerConfig


class TeamTelemetry(BaseModel):
    label: str
    color_rgb: List[int]
    color_hex: str
    avg_voronoi_control_pct: float
    avg_xt_control_pct: float = 50.0
    possession_pct: float
    avg_compactness_m2: Optional[float] = None
    total_distance_m: float
    formation_hint: Optional[str] = None
    avg_def_line_height_m: Optional[float] = None
    progressive_carries: int = 0


class TeamsTelemetry(BaseModel):
    team_a: TeamTelemetry
    team_b: TeamTelemetry


class PossessionTimelinePoint(BaseModel):
    timestamp_sec: float
    team_a_possession_pct: float
    team_b_possession_pct: float
    team_a_voronoi_pct: float
    team_b_voronoi_pct: float
    team_a_xt_pct: Optional[float] = None
    team_b_xt_pct: Optional[float] = None
    in_possession_team: Optional[str] = None


class SprintLeaderboardEntry(BaseModel):
    track_id: int
    jersey_number: Optional[int] = None
    role: RoleLiteral = "player"
    team: str  # "A" | "B" (compatible with legacy "team_a" | "team_b")
    max_speed_kmh: float
    avg_speed_kmh: float
    total_distance_m: float
    high_intensity_distance_m: float
    sprint_count: int
    visible_seconds: float = 0.0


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
    jersey_number: Optional[int] = None
    role: RoleLiteral = "player"
    team: TeamCodeLiteral = None
    x_m: float
    y_m: float
    speed_kmh: float


class FrameTelemetry(BaseModel):
    frame_idx: int
    timestamp_sec: float
    ball: FrameBallTelemetry
    voronoi: FrameVoronoiTelemetry
    xt_control_pct: Optional[FrameVoronoiTelemetry] = None
    def_line_x_m: Optional[float] = None
    def_line_team: Optional[str] = None
    team_a_hull_area_m2: Optional[float] = None
    team_b_hull_area_m2: Optional[float] = None
    in_possession_team: Optional[str] = None
    ball_carrier_id: Optional[int] = None
    open_passing_lanes: int = 0
    players: List[FramePlayerTelemetry] = Field(default_factory=list)


class TelemetryExport(BaseModel):
    metadata: TelemetryMetadata
    teams: TeamsTelemetry
    officials: List[OfficialFrameTelemetry] = Field(default_factory=list)
    events: List[TacticalEvent] = Field(default_factory=list)
    moments: List[TacticalMoment] = Field(default_factory=list)
    pass_network: Optional[PassNetworkCollection] = None
    zones_summary: Optional[Dict[str, Any]] = None
    game_review: Optional[Dict[str, Any]] = None
    possession_timeline: List[PossessionTimelinePoint]
    sprint_leaderboard: List[SprintLeaderboardEntry]
    heatmaps: HeatmapCollection
    passing_lanes_summary: PassingLanesSummary
    frames: List[FrameTelemetry]


class PitchLandmarksResponse(BaseModel):
    preset: PitchPresetLiteral = "11v11"
    length_m: float
    width_m: float
    landmarks: Dict[str, Tuple[float, float]]


class WhatIfSwapRequest(BaseModel):
    slot_role: str = Field(..., min_length=1, max_length=16)
    player_dna_id: str = Field(..., min_length=1, max_length=64)


class WhatIfSimulateRequest(BaseModel):
    base_team_id: str = "argentina_2022"
    opponent_id: str = "spain_2024"
    swaps: List[WhatIfSwapRequest] = Field(default_factory=list, max_length=3)
    line_shift_m: float = Field(default=0.0, ge=-6.0, le=6.0)
    press_intensity: float = Field(default=1.0, ge=0.7, le=1.3)
    n_rollouts: int = Field(default=500, ge=50, le=2000)


class HarmanEvaluateRequest(BaseModel):
    team_a_id: str = Field(default="barca_2011", min_length=1, max_length=64)
    team_b_id: str = Field(default="real_2017", min_length=1, max_length=64)
    competition_id: str = Field(default="laliga", min_length=1, max_length=64)
    intensity_delta: float = Field(default=0.0, ge=-1.0, le=1.0)
    block_shift_m: float = Field(default=0.0, ge=-6.0, le=6.0)
    directness_delta: float = Field(default=0.0, ge=-1.0, le=1.0)
    include_counterfactual: bool = Field(default=False)
    job_id: Optional[str] = Field(default=None, max_length=64)
