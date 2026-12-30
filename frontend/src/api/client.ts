/**
 * Typed API & Interactive Match Showcase client for PitchRadar.
 * Supports both live FastAPI backend execution and zero-error static GitHub Pages mode.
 */

export type JobState = "uploaded" | "queued" | "processing" | "completed" | "failed";

export type PipelineStage =
  | "idle"
  | "queued"
  | "detection"
  | "team_classification"
  | "homography"
  | "analytics"
  | "rendering"
  | "encoding"
  | "done"
  | "failed";

export interface VideoMetadata {
  filename: string;
  width: number;
  height: number;
  fps: number;
  frame_count: number;
  duration_sec: number;
}

export interface CalibrationConfig {
  mode: "auto" | "manual";
  image_points: [number, number][];
  pitch_points: [number, number][];
}

export type EntityRole =
  | "player"
  | "goalkeeper"
  | "referee"
  | "assistant_referee"
  | "staff";

export interface RenderLayerConfig {
  voronoi: boolean;
  passing_lanes: boolean;
  team_hulls: boolean;
  speed_tags: boolean;
  broadcast_ellipses: boolean;
  ball_trail: boolean;
  velocity_arrows: boolean;
  officials: boolean;
  offside_line: boolean;
  tactical_zones?: boolean;
  busquets_lens?: boolean;
}

export type PitchPreset = "11v11" | "7v7" | "5v5" | "custom";

export interface PitchDimensionsConfig {
  preset: PitchPreset;
  length_m: number;
  width_m: number;
}

export interface ProcessJobRequest {
  calibration: CalibrationConfig;
  layers: RenderLayerConfig;
  pitch_dimensions?: PitchDimensionsConfig;
}

export interface UploadResponse {
  job_id: string;
  status: JobState;
  video_meta: VideoMetadata;
  preview_frame_url: string;
  suggested_calibration: CalibrationConfig;
}

export interface JobStatusResponse {
  job_id: string;
  status: JobState;
  stage: PipelineStage;
  progress_pct: number;
  current_frame: number;
  total_frames: number;
  fps_processing: number;
  eta_seconds: number | null;
  video_meta: VideoMetadata;
  preview_frame_url: string;
  output_video_url: string | null;
  telemetry_url: string | null;
  error_message: string | null;
  created_at: string;
  updated_at: string;
}

export interface HealthResponse {
  status: "ok";
  pipeline_version?: string;
  device: string;
  cuda_available: boolean;
  gpu_name: string | null;
  half_precision: boolean;
  player_model: string;
  keypoint_model: string | null;
  ffmpeg_ready: boolean;
}

export interface PitchLandmarksResponse {
  preset?: PitchPreset;
  length_m: number;
  width_m: number;
  landmarks: Record<string, [number, number]>;
}

export interface TeamTelemetry {
  label: string;
  color_rgb: [number, number, number];
  color_hex: string;
  avg_voronoi_control_pct: number;
  avg_xt_control_pct?: number;
  possession_pct: number;
  avg_compactness_m2: number | null;
  total_distance_m: number;
  formation_hint?: string | null;
  avg_def_line_height_m?: number | null;
  progressive_carries?: number;
}

export interface OfficialsSummary {
  referees: number;
  assistant_referees: number;
  total_officials: number;
  staff_filtered: number;
  official_track_ids: number[];
}

export interface OfficialFrameTelemetry {
  track_id: number;
  role: "referee" | "assistant_referee";
  frame: number;
  timestamp_sec: number;
  x_m: number;
  y_m: number;
  speed_kmh: number;
}

export interface TacticalEvent {
  event_type:
    | "offside_flag"
    | "press_trigger"
    | "stoppage_proximity"
    | "pass_event"
    | "progressive_carry"
    | "offside_check"
    | "foul_proximity"
    | "other";
  frame: number;
  timestamp_sec: number;
  details: Record<string, unknown>;
}

export interface TacticalMoment {
  moment_type:
    | "peak_sprint"
    | "tightest_press"
    | "deepest_high_line"
    | "compactness_extreme"
    | "top_bypass_pass"
    | "stoppage_proximity"
    | "progressive_carry";
  frame: number;
  timestamp_sec: number;
  team: string | null;
  label: string;
  metric_text: string;
}

export interface PassNetworkNode {
  track_id: number;
  jersey_number?: number | null;
  mean_x_m: number;
  mean_y_m: number;
  involvement_count: number;
}

export interface PassNetworkEdge {
  from_track_id: number;
  to_track_id: number;
  pass_count: number;
  avg_defenders_bypassed: number;
  total_defenders_bypassed: number;
}

export interface TeamPassNetwork {
  nodes: PassNetworkNode[];
  edges: PassNetworkEdge[];
  total_passes: number;
  total_defenders_bypassed: number;
}

export interface PassNetworkCollection {
  team_a: TeamPassNetwork;
  team_b: TeamPassNetwork;
}

export interface ZoneTransition {
  frame: number;
  timestamp_sec: number;
  track_id: number;
  jersey_number: number | null;
  team: "A" | "B";
  from_zone: string;
  to_zone: string;
  to_lane: string;
  tag: "zone14_entry" | "box_entry" | "final_third_entry" | "half_space_run" | "zone_shift";
}

export interface PlayerZoneProfile {
  track_id: number;
  jersey_number: number | null;
  team: "A" | "B";
  primary_zone: string;
  zone_path: string[];
  top_zones: { zone: string; pct: number }[];
}

export interface TeamZoneEntries {
  zone14_entries: number;
  half_space_runs: number;
  final_third_entries: number;
  box_entries: number;
}

export interface ZonesSummary {
  team_a_attacks_right: boolean;
  team_a: TeamZoneEntries;
  team_b: TeamZoneEntries;
  transitions: ZoneTransition[];
  players: Record<string, PlayerZoneProfile>;
}

export type PlayGrade = "brilliant" | "best" | "good" | "inaccuracy" | "mistake" | "blunder";

export interface BestLineOption {
  from_xy: [number, number];
  to_xy: [number, number];
  to_track_id: number;
  to_zone: string;
  to_lane: string;
  expected_delta_eval: number;
}

export interface GradedPlay {
  id: string;
  frame: number;
  timestamp_sec: number;
  team: "A" | "B";
  actor_track_id: number;
  target_track_id: number;
  action_type: "pass" | "carry" | "turnover";
  action_label: string;
  grade: PlayGrade;
  symbol: string;
  delta_eval: number;
  eval_after: number;
  xt_gain: number;
  defenders_bypassed: number;
  from_xy: [number, number];
  to_xy: [number, number];
  from_zone: string;
  to_zone: string;
  reason: string;
  best_line: BestLineOption | null;
}

export interface DominoChain {
  id: string;
  start_sec: number;
  end_sec: number;
  team: "A" | "B";
  runner_track_id: number;
  play_id: string;
  delta_eval: number;
  steps: string[];
}

export interface PlayerImpactEntry {
  track_id: number;
  jersey_number: number | null;
  team: "A" | "B";
  impact_score: number;
  accuracy_pct: number;
  graded_actions: number;
  brilliant_or_best: number;
  offball_dominoes: number;
}

export interface EvalTimelinePoint {
  frame: number;
  timestamp_sec: number;
  eval_score: number;
  tempo_index: number;
  momentum_delta: number;
  in_possession_team: string | null;
}

export interface TeamReviewSummary {
  accuracy_pct: number;
  total_graded: number;
  counts: Record<PlayGrade, number>;
  avg_delta_eval: number;
}

export interface GameReviewReport {
  eval_timeline: EvalTimelinePoint[];
  graded_plays: GradedPlay[];
  domino_chains: DominoChain[];
  player_impact: PlayerImpactEntry[];
  team_a: TeamReviewSummary;
  team_b: TeamReviewSummary;
}

export interface DynastyPhasePlayer {
  role: string;
  x_m: number;
  y_m: number;
}

export interface DynastyMetrics {
  def_line_height_m: number;
  compactness_m2: number;
  zone14_share_pct: number;
  half_space_share_pct: number;
  pass_tempo_per_min: number;
  ppda: number;
  possession_pct: number;
  directness_index: number;
}

export interface DynastyProfile {
  id: string;
  name: string;
  short_name: string;
  era: string;
  year: number;
  manager: string;
  archetype: string;
  formation: string;
  source: string;
  accent_hex: string;
  metrics: DynastyMetrics;
  zone_weights: Record<string, number>;
  phases: Record<"build_up" | "mid_block" | "high_press" | "final_third", DynastyPhasePlayer[]>;
  signature_traits: string[];
}

export interface EraTrendPoint {
  year: number;
  era: string;
  def_line_height_m: number;
  compactness_m2: number;
  half_space_pct: number;
  ppda: number;
  pass_tempo: number;
}

export interface PlayerDnaProfile {
  id: string;
  name: string;
  as_of_date: string;
  team_context: string;
  role: string;
  preferred_foot: string;
  primary_zones: string[];
  gravity_m: number;
  press_resistance: number;
  zone_occupancy: Record<string, number>;
  action_policy: {
    line_break_pass: number;
    wall_pass: number;
    progressive_carry: number;
    wide_switch: number;
    shot: number;
  };
  signature_summary: string;
  what_if_hook: string;
}

export interface WhatIfSwapInput {
  slot_role: string;
  player_dna_id: string;
}

export interface WhatIfPreset {
  id: string;
  title: string;
  subtitle: string;
  base_team_id: string;
  opponent_id: string;
  swaps: WhatIfSwapInput[];
  line_shift_m: number;
  press_intensity: number;
}

export interface WhatIfRolloutMetrics {
  xt_per_10_poss: number;
  zone14_entry_pct: number;
  half_space_pct: number;
  line_breaks_per_10: number;
  shots_per_10: number;
  press_retention_pct: number;
}

export interface WhatIfReplay {
  team_players: { role: string; x_m: number; y_m: number; swapped?: boolean }[];
  opponent_players: { role: string; x_m: number; y_m: number }[];
  swapped_markers: {
    slot_role: string;
    player_name: string;
    as_of_date: string;
    orig_xy: [number, number];
    new_xy: [number, number];
    gravity_m: number;
    primary_zone: string;
  }[];
  dragged_defenders: {
    role: string;
    from_xy: [number, number];
    to_xy: [number, number];
    pull_m: number;
  }[];
  baseline_ball_path: [number, number][];
  counterfactual_ball_path: [number, number][];
}

export interface WhatIfSimulationResult {
  base_team: { id: string; name: string; short_name: string };
  opponent: { id: string; name: string; short_name: string };
  n_rollouts: number;
  swaps: { slot_role: string; player_dna_id: string; player_name: string; as_of_date: string }[];
  baseline: WhatIfRolloutMetrics;
  counterfactual: WhatIfRolloutMetrics;
  deltas: {
    xt_per_10_poss: number;
    zone14_entry_pct: number;
    half_space_pct: number;
    line_breaks_per_10: number;
    press_retention_pct: number;
    eval_delta: number;
    win_prob_delta_pct: number;
  };
  tactical_report: string[];
  replay: WhatIfReplay;
}

export interface EvolutionCatalog {
  dynasties: DynastyProfile[];
  era_trends: EraTrendPoint[];
  player_dna: PlayerDnaProfile[];
  what_if_presets?: WhatIfPreset[];
}

export interface PossessionTimelinePoint {
  timestamp_sec: number;
  team_a_possession_pct: number;
  team_b_possession_pct: number;
  team_a_voronoi_pct: number;
  team_b_voronoi_pct: number;
  team_a_xt_pct?: number;
  team_b_xt_pct?: number;
  in_possession_team: string | null;
}

export interface SprintLeaderboardEntry {
  track_id: number;
  jersey_number?: number | null;
  role?: EntityRole;
  team: string;
  max_speed_kmh: number;
  avg_speed_kmh: number;
  total_distance_m: number;
  high_intensity_distance_m: number;
  sprint_count: number;
  visible_seconds?: number;
}

export interface HeatmapCollection {
  grid_w: number;
  grid_h: number;
  team_a: number[][];
  team_b: number[][];
  ball: number[][];
}

export interface PassingLanesSummary {
  team_a_open_lanes: number;
  team_b_open_lanes: number;
  team_a_tight_lanes: number;
  team_b_tight_lanes: number;
}

export interface FramePlayerTelemetry {
  track_id: number;
  jersey_number?: number | null;
  role?: EntityRole;
  team: string | null;
  x_m: number;
  y_m: number;
  speed_kmh: number;
}

export interface FrameTelemetry {
  frame_idx: number;
  timestamp_sec: number;
  ball: {
    valid: boolean;
    interpolated: boolean;
    x_m: number | null;
    y_m: number | null;
    speed_kmh: number;
  };
  voronoi: {
    team_a_pct: number;
    team_b_pct: number;
  };
  xt_control_pct?: {
    team_a_pct: number;
    team_b_pct: number;
  };
  def_line_x_m?: number | null;
  def_line_team?: string | null;
  team_a_hull_area_m2: number | null;
  team_b_hull_area_m2: number | null;
  in_possession_team: string | null;
  ball_carrier_id: number | null;
  open_passing_lanes: number;
  players: FramePlayerTelemetry[];
}

export interface TelemetryExport {
  metadata: {
    pipeline_version?: string;
    width: number;
    height: number;
    fps: number;
    frame_count: number;
    duration_sec: number;
    pitch_length_m: number;
    pitch_width_m: number;
    pitch_dimensions?: PitchDimensionsConfig;
    device: string;
    model_mode: string;
    model_source: string;
    calibration_mode: string;
    calibration_confidence?: number;
    mean_reproj_error_px?: number;
    calibration_warning?: string | null;
    outlier_velocity_samples_rejected?: number;
    stitched_tracklets_count?: number;
    reid_mode?: string;
    reid_merges?: number;
    jersey_ocr_enabled?: boolean;
    scene_cuts_detected?: number;
    non_tactical_frames_skipped?: number;
    active_player_tracks_count?: number;
    officials_summary?: OfficialsSummary;
    calibration_image_points: number[][];
    calibration_pitch_points: number[][];
    layers: RenderLayerConfig;
  };
  teams: {
    team_a: TeamTelemetry;
    team_b: TeamTelemetry;
  };
  officials?: OfficialFrameTelemetry[];
  events?: TacticalEvent[];
  moments?: TacticalMoment[];
  pass_network?: PassNetworkCollection;
  zones_summary?: ZonesSummary;
  game_review?: GameReviewReport;
  possession_timeline: PossessionTimelinePoint[];
  sprint_leaderboard: SprintLeaderboardEntry[];
  heatmaps: HeatmapCollection;
  passing_lanes_summary: PassingLanesSummary;
  frames: FrameTelemetry[];
}

export interface HarmanCompetitionProfile {
  id: string;
  name: string;
  short_name: string;
  description: string;
  corridor_width: number;
}

export interface HarmanPreset {
  id: string;
  label: string;
  team_a_id: string;
  team_b_id: string;
  competition_id: string;
  source_mode: "clip" | "matchup";
  note: string;
}

export interface HarmanBandPoint {
  band_id: string;
  label: string;
  sublabel: string;
  target_transitionality: number;
  target_tempo: number;
  target_traffic: number;
  target_composite: number;
  sigma_transitionality: number;
  sigma_tempo: number;
  sigma_traffic: number;
  sigma_composite: number;
  corridor_width: number;
  corridor_low: number;
  corridor_high: number;
  corridor_2s_low: number;
  corridor_2s_high: number;
  tr_low: number;
  tr_high: number;
  tr_2s_low: number;
  tr_2s_high: number;
  tm_low: number;
  tm_high: number;
  tm_2s_low: number;
  tm_2s_high: number;
  tf_low: number;
  tf_high: number;
  tf_2s_low: number;
  tf_2s_high: number;
  observed_transitionality: number;
  observed_tempo: number;
  observed_traffic: number;
  observed_composite: number;
  delta_transitionality: number;
  delta_tempo: number;
  delta_traffic: number;
  delta_composite: number;
  z_transitionality: number;
  z_tempo: number;
  z_traffic: number;
  z_composite: number;
  percentile_composite: number;
  percentile_transitionality: number;
  percentile_tempo: number;
  percentile_traffic: number;
  p_value_composite: number;
  sigma_regime: string;
  status: string;
  prescription: string;
  sample_count: number;
  tuned_composite: number | null;
  tuned_transitionality: number | null;
  tuned_tempo: number | null;
  tuned_traffic: number | null;
}

export interface HarmanChannelScore {
  score: number;
  rmse: number;
  slope_error: number;
  mean_bias: number;
  mean_z: number;
  rms_z: number;
  max_abs_z: number;
  percentile: number;
  p_value: number;
  chi_squared: number;
  reduced_chi_squared: number;
  in_corridor_bands: number;
  in_2sigma_bands: number;
  tail_anomalies: number;
}

export interface HarmanBellPoint {
  z: number;
  density: number;
  core_1s: number;
  band_2s: number;
}

export interface HarmanTimelinePoint {
  timestamp_sec: number;
  phase_band: string;
  transitionality: number;
  tempo: number;
  traffic: number;
  composite: number;
  target_composite: number;
  corridor_low: number;
  corridor_high: number;
  corridor_2s_low: number;
  corridor_2s_high: number;
  z_score: number;
}

export interface HarmanEvaluationResult {
  source_mode: "live_telemetry" | "matchup_model";
  team_a: { id: string; name: string; short_name: string };
  team_b: { id: string; name: string; short_name: string };
  competition: { id: string; name: string; short_name: string; description: string };
  team_axes: {
    team_a: { transitionality: number; tempo: number; traffic: number };
    team_b: { transitionality: number; tempo: number; traffic: number };
  };
  harmonic_score: number;
  harmonic_tier: string;
  counterfactual_score: number | null;
  counterfactual_delta: number | null;
  counterfactual_mean_z: number | null;
  signature: { title: string; summary: string };
  channels: {
    composite: HarmanChannelScore;
    transitionality: HarmanChannelScore;
    tempo: HarmanChannelScore;
    traffic: HarmanChannelScore;
  };
  bell_curve: HarmanBellPoint[];
  bands: HarmanBandPoint[];
  timeline: HarmanTimelinePoint[];
}

const RAW_API_BASE =
  (import.meta.env.VITE_API_BASE_URL as string | undefined) ??
  (import.meta.env.VITE_API_BASE as string | undefined) ??
  "";

export const API_BASE = RAW_API_BASE.replace(/\/$/, "");
export const BASE_URL = import.meta.env.BASE_URL || "/";

/**
 * Only probe a live backend if VITE_API_BASE_URL is configured or running Vite dev server locally.
 * On static hosts (GitHub Pages / `vite preview`) with no configured API URL, skip probing to
 * prevent failed network console errors.
 */
export function shouldProbeLiveBackend(): boolean {
  if (API_BASE.length > 0) return true;
  if (import.meta.env.DEV) return true;
  return false;
}

export function apiUrl(path: string): string {
  if (path.startsWith("http://") || path.startsWith("https://")) return path;
  return `${API_BASE}${path}`;
}

export function getDemoVideoUrl(): string {
  return `${BASE_URL}demo/match_radar.mp4`;
}

export interface BenchmarkReport {
  pipeline_version: string;
  clip_label: string;
  hardware: string;
  device: string;
  model_source: string;
  reid_mode: string;
  jersey_ocr_enabled: boolean;
  frame_count: number;
  duration_sec: number;
  total_wall_sec: number;
  throughput_fps: number;
  total_ms_per_frame: number;
  stages_ms_per_frame: Record<string, number>;
  peak_rss_mb?: number;
  peak_python_heap_mb?: number;
  peak_ram_mb?: number;
  peak_vram_mb: number | null;
  quality_metrics: {
    active_player_ids: number;
    ghost_tracks_filtered: number;
    reid_merges: number;
    stitched_tracklets: number;
    ball_coverage_pct: number;
    rejected_velocity_outliers: number;
    outlier_rejection_pct?: number;
    mean_homography_residual_px: number;
    calibration_confidence: number;
  };
}

export function getDemoBenchmarkUrl(): string {
  return `${BASE_URL}demo/benchmark.json`;
}

export async function fetchDemoBenchmark(): Promise<BenchmarkReport | null> {
  try {
    const res = await fetch(getDemoBenchmarkUrl());
    if (!res.ok) return null;
    return (await res.json()) as BenchmarkReport;
  } catch {
    return null;
  }
}

export function getDemoTelemetryUrl(): string {
  return `${BASE_URL}demo/telemetry.json`;
}

export async function fetchEvolutionCatalog(backendOnline = false): Promise<EvolutionCatalog> {
  if (backendOnline && shouldProbeLiveBackend()) {
    try {
      const [catRes, preRes] = await Promise.all([
        fetch(apiUrl("/api/evolution/catalog")),
        fetch(apiUrl("/api/what-if/presets")).catch(() => null),
      ]);
      if (catRes.ok) {
        const cat = (await catRes.json()) as EvolutionCatalog;
        if (preRes && preRes.ok) {
          const pre = (await preRes.json()) as { presets?: WhatIfPreset[] };
          if (pre.presets) cat.what_if_presets = pre.presets;
        }
        return cat;
      }
    } catch {
      // Fall back cleanly to static bundled catalog
    }
  }
  const res = await fetch(`${BASE_URL}demo/evolution_catalog.json`);
  return parseJsonOrThrow<EvolutionCatalog>(res);
}

export async function runWhatIfSimulationApi(payload: {
  base_team_id: string;
  opponent_id: string;
  swaps: WhatIfSwapInput[];
  line_shift_m: number;
  press_intensity: number;
  n_rollouts?: number;
}): Promise<WhatIfSimulationResult> {
  const res = await fetch(apiUrl("/api/what-if/simulate"), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return parseJsonOrThrow<WhatIfSimulationResult>(res);
}

export async function evaluateHarmanApi(payload: {
  team_a_id: string;
  team_b_id: string;
  competition_id: string;
  intensity_delta: number;
  block_shift_m: number;
  directness_delta: number;
  include_counterfactual: boolean;
  job_id?: string | null;
}): Promise<HarmanEvaluationResult> {
  const res = await fetch(apiUrl("/api/harman/evaluate"), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return parseJsonOrThrow<HarmanEvaluationResult>(res);
}

async function parseJsonOrThrow<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const errBody = (await res.json()) as { detail?: string };
      if (errBody?.detail) detail = errBody.detail;
    } catch {
      // ignore non-json error bodies
    }
    throw new Error(detail);
  }
  return (await res.json()) as T;
}

export async function fetchHealth(timeoutMs = 1500): Promise<HealthResponse> {
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch(apiUrl("/api/health"), { signal: controller.signal });
    return await parseJsonOrThrow<HealthResponse>(res);
  } finally {
    window.clearTimeout(timer);
  }
}

export async function fetchDemoTelemetry(): Promise<TelemetryExport> {
  const res = await fetch(getDemoTelemetryUrl());
  return parseJsonOrThrow<TelemetryExport>(res);
}

export async function fetchLandmarks(
  preset: PitchPreset = "11v11",
  lengthM?: number,
  widthM?: number
): Promise<PitchLandmarksResponse> {
  const params = new URLSearchParams({ preset });
  if (preset === "custom" && lengthM !== undefined && widthM !== undefined) {
    params.set("length_m", String(lengthM));
    params.set("width_m", String(widthM));
  }
  const res = await fetch(apiUrl(`/api/landmarks?${params.toString()}`));
  return parseJsonOrThrow<PitchLandmarksResponse>(res);
}

export function uploadVideo(
  file: File,
  onProgress?: (pct: number) => void
): Promise<UploadResponse> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", apiUrl("/api/upload"));

    xhr.upload.onprogress = (ev) => {
      if (ev.lengthComputable && onProgress) {
        onProgress(Math.round((ev.loaded / ev.total) * 100));
      }
    };

    xhr.onload = () => {
      try {
        const parsed = JSON.parse(xhr.responseText);
        if (xhr.status >= 200 && xhr.status < 300) {
          resolve(parsed as UploadResponse);
        } else {
          reject(new Error(parsed?.detail ?? `Upload failed (HTTP ${xhr.status})`));
        }
      } catch {
        reject(new Error(`Upload failed (HTTP ${xhr.status})`));
      }
    };

    xhr.onerror = () => reject(new Error("Network error while uploading video."));

    const formData = new FormData();
    formData.append("file", file);
    xhr.send(formData);
  });
}

export async function startProcessing(
  jobId: string,
  payload: ProcessJobRequest
): Promise<JobStatusResponse> {
  const res = await fetch(apiUrl(`/api/process/${jobId}`), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return parseJsonOrThrow<JobStatusResponse>(res);
}

export async function fetchJobStatus(jobId: string): Promise<JobStatusResponse> {
  const res = await fetch(apiUrl(`/api/status/${jobId}`));
  return parseJsonOrThrow<JobStatusResponse>(res);
}

export async function fetchJobs(): Promise<JobStatusResponse[]> {
  const res = await fetch(apiUrl("/api/jobs"));
  return parseJsonOrThrow<JobStatusResponse[]>(res);
}

export async function fetchTelemetry(jobId: string): Promise<TelemetryExport> {
  const res = await fetch(apiUrl(`/api/jobs/${jobId}/telemetry`));
  return parseJsonOrThrow<TelemetryExport>(res);
}

export async function deleteJob(jobId: string): Promise<void> {
  const res = await fetch(apiUrl(`/api/jobs/${jobId}`), { method: "DELETE" });
  if (!res.ok) {
    throw new Error(`Failed to delete job (HTTP ${res.status})`);
  }
}

export function getPreviewUrl(jobId: string): string {
  return apiUrl(`/api/jobs/${jobId}/preview`);
}

export function getVideoUrl(jobId: string, download = false): string {
  return apiUrl(`/api/jobs/${jobId}/video${download ? "?download=1" : ""}`);
}

export function getTelemetryDownloadUrl(jobId: string): string {
  return apiUrl(`/api/jobs/${jobId}/telemetry?download=1`);
}
