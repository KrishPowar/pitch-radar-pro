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

export interface RenderLayerConfig {
  voronoi: boolean;
  passing_lanes: boolean;
  team_hulls: boolean;
  speed_tags: boolean;
  broadcast_ellipses: boolean;
  ball_trail: boolean;
  velocity_arrows: boolean;
}

export interface ProcessJobRequest {
  calibration: CalibrationConfig;
  layers: RenderLayerConfig;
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
  device: string;
  cuda_available: boolean;
  gpu_name: string | null;
  half_precision: boolean;
  player_model: string;
  keypoint_model: string | null;
  ffmpeg_ready: boolean;
}

export interface PitchLandmarksResponse {
  length_m: number;
  width_m: number;
  landmarks: Record<string, [number, number]>;
}

export interface TeamTelemetry {
  label: string;
  color_rgb: [number, number, number];
  color_hex: string;
  avg_voronoi_control_pct: number;
  possession_pct: number;
  avg_compactness_m2: number;
  total_distance_m: number;
}

export interface PossessionTimelinePoint {
  timestamp_sec: number;
  team_a_possession_pct: number;
  team_b_possession_pct: number;
  team_a_voronoi_pct: number;
  team_b_voronoi_pct: number;
  in_possession_team: string | null;
}

export interface SprintLeaderboardEntry {
  track_id: number;
  team: string;
  max_speed_kmh: number;
  avg_speed_kmh: number;
  total_distance_m: number;
  high_intensity_distance_m: number;
  sprint_count: number;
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
  team: string;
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
  team_a_hull_area_m2: number;
  team_b_hull_area_m2: number;
  in_possession_team: string | null;
  ball_carrier_id: number | null;
  open_passing_lanes: number;
  players: FramePlayerTelemetry[];
}

export interface TelemetryExport {
  metadata: {
    width: number;
    height: number;
    fps: number;
    frame_count: number;
    duration_sec: number;
    pitch_length_m: number;
    pitch_width_m: number;
    device: string;
    model_mode: string;
    model_source: string;
    calibration_mode: string;
    calibration_image_points: number[][];
    calibration_pitch_points: number[][];
    layers: RenderLayerConfig;
  };
  teams: {
    team_a: TeamTelemetry;
    team_b: TeamTelemetry;
  };
  possession_timeline: PossessionTimelinePoint[];
  sprint_leaderboard: SprintLeaderboardEntry[];
  heatmaps: HeatmapCollection;
  passing_lanes_summary: PassingLanesSummary;
  frames: FrameTelemetry[];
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

export function getDemoTelemetryUrl(): string {
  return `${BASE_URL}demo/telemetry.json`;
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

export async function fetchLandmarks(): Promise<PitchLandmarksResponse> {
  const res = await fetch(apiUrl("/api/landmarks"));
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
