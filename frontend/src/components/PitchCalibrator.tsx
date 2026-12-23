import React, { useEffect, useRef, useState } from "react";
import { RotateCcw, Undo2 } from "lucide-react";
import {
  CalibrationConfig,
  PitchDimensionsConfig,
  PitchLandmarksResponse,
  PitchPreset,
  VideoMetadata,
  fetchLandmarks,
  getPreviewUrl,
} from "../api/client";

interface PitchCalibratorProps {
  jobId: string;
  videoMeta: VideoMetadata;
  suggestedCalibration: CalibrationConfig;
  calibration: CalibrationConfig;
  onChange: (next: CalibrationConfig) => void;
  pitchDimensions: PitchDimensionsConfig;
  onPitchDimensionsChange: (next: PitchDimensionsConfig) => void;
}

const PRESET_DIMS: Record<Exclude<PitchPreset, "custom">, [number, number]> = {
  "11v11": [105, 68],
  "7v7": [60, 40],
  "5v5": [40, 20],
};

function buildFallbackLandmarks(L: number, W: number): Record<string, [number, number]> {
  const sx = L / 105;
  const sy = W / 68;
  const penL = Number((16.5 * sx).toFixed(2));
  const penY0 = Number(((W - 40.32 * sy) / 2).toFixed(2));
  const penY1 = Number((W - penY0).toFixed(2));
  return {
    top_left_corner: [0, 0],
    top_right_corner: [L, 0],
    bottom_right_corner: [L, W],
    bottom_left_corner: [0, W],
    halfway_top: [Number((L / 2).toFixed(2)), 0],
    center_spot: [Number((L / 2).toFixed(2)), Number((W / 2).toFixed(2))],
    halfway_bottom: [Number((L / 2).toFixed(2)), W],
    left_pen_top: [penL, penY0],
    left_pen_bottom: [penL, penY1],
    right_pen_top: [Number((L - penL).toFixed(2)), penY0],
    right_pen_bottom: [Number((L - penL).toFixed(2)), penY1],
  };
}

const PIN_COLORS = ["#38BDF8", "#F97316", "#22C55E", "#EAB308"];

function formatLandmarkName(key: string): string {
  return key
    .split("_")
    .map((w) => w.charAt(0).toUpperCase() + w.slice(1))
    .join(" ");
}

export const PitchCalibrator: React.FC<PitchCalibratorProps> = ({
  jobId,
  videoMeta,
  suggestedCalibration,
  calibration,
  onChange,
  pitchDimensions,
  onPitchDimensionsChange,
}) => {
  const imgRef = useRef<HTMLImageElement | null>(null);
  const [landmarksData, setLandmarksData] = useState<PitchLandmarksResponse | null>(null);
  const [hoveredLandmark, setHoveredLandmark] = useState<string | null>(null);

  const pitchLen = Math.max(20, Math.min(120, Number(pitchDimensions.length_m) || 105));
  const pitchWid = Math.max(15, Math.min(90, Number(pitchDimensions.width_m) || 68));

  useEffect(() => {
    let active = true;
    fetchLandmarks(pitchDimensions.preset, pitchLen, pitchWid)
      .then((res) => {
        if (active) setLandmarksData(res);
      })
      .catch(() => {
        if (active) {
          setLandmarksData({
            preset: pitchDimensions.preset,
            length_m: pitchLen,
            width_m: pitchWid,
            landmarks: buildFallbackLandmarks(pitchLen, pitchWid),
          });
        }
      });
    return () => {
      active = false;
    };
  }, [pitchDimensions.preset, pitchLen, pitchWid]);
  const imgCount = calibration.image_points.length;
  const pitchCount = calibration.pitch_points.length;
  const isManual = calibration.mode === "manual";
  const awaitingPitchClick = isManual && imgCount > pitchCount;
  const pairedCount = Math.min(imgCount, pitchCount);
  const activePinNumber = Math.min(4, pairedCount + 1);

  const handleFrameClick = (e: React.MouseEvent<HTMLDivElement>) => {
    if (!isManual) {
      onChange({ mode: "manual", image_points: [], pitch_points: [] });
      return;
    }
    if (imgCount >= 4 || awaitingPitchClick) return;
    const imgEl = imgRef.current;
    if (!imgEl) return;
    const rect = imgEl.getBoundingClientRect();
    const relX = (e.clientX - rect.left) / rect.width;
    const relY = (e.clientY - rect.top) / rect.height;
    if (relX < 0 || relX > 1 || relY < 0 || relY > 1) return;

    const natW = imgEl.naturalWidth || videoMeta.width;
    const natH = imgEl.naturalHeight || videoMeta.height;
    const px: [number, number] = [
      Number((relX * natW).toFixed(1)),
      Number((relY * natH).toFixed(1)),
    ];

    onChange({
      ...calibration,
      mode: "manual",
      image_points: [...calibration.image_points, px],
    });
  };

  const addPitchPoint = (pt: [number, number]) => {
    if (!isManual || !awaitingPitchClick || pitchCount >= 4) return;
    onChange({
      ...calibration,
      mode: "manual",
      pitch_points: [...calibration.pitch_points, pt],
    });
  };

  const svgPad = Math.max(4, pitchLen * 0.055);
  const handleSvgFreeClick = (e: React.MouseEvent<SVGSVGElement>) => {
    if (!isManual || !awaitingPitchClick || pitchCount >= 4) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const vbX = ((e.clientX - rect.left) / rect.width) * (pitchLen + svgPad * 2) - svgPad;
    const vbY = ((e.clientY - rect.top) / rect.height) * (pitchWid + svgPad * 2) - svgPad;
    addPitchPoint([
      Number(Math.max(0, Math.min(pitchLen, vbX)).toFixed(2)),
      Number(Math.max(0, Math.min(pitchWid, vbY)).toFixed(2)),
    ]);
  };

  const handlePresetClick = (preset: PitchPreset) => {
    if (preset === "custom") {
      onPitchDimensionsChange({ preset: "custom", length_m: pitchLen, width_m: pitchWid });
    } else {
      const [L, W] = PRESET_DIMS[preset];
      onPitchDimensionsChange({ preset, length_m: L, width_m: W });
    }
    if (isManual) {
      onChange({ mode: "manual", image_points: [], pitch_points: [] });
    }
  };

  const handleUndo = () => {
    if (imgCount > pitchCount) {
      onChange({ ...calibration, image_points: calibration.image_points.slice(0, -1) });
    } else if (pitchCount > 0) {
      onChange({
        ...calibration,
        image_points: calibration.image_points.slice(0, -1),
        pitch_points: calibration.pitch_points.slice(0, -1),
      });
    }
  };

  return (
    <div className="rounded-lg border border-[#23262B] bg-[#141619] p-5">
      <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-sm font-semibold text-[#F3F4F6]">
            Homography Calibration (Frame 1 ↔ 2D FIFA Pitch)
          </h2>
          <p className="mt-0.5 text-xs text-[#9CA3AF]">
            Map 4 matching pitch landmarks for metric calibration, or run Auto-Estimate.
          </p>
        </div>

        <div className="inline-flex rounded-md border border-[#23262B] bg-[#0D0E10] p-0.5 text-xs">
          <button
            type="button"
            onClick={() =>
              onChange({
                mode: "auto",
                image_points: suggestedCalibration.image_points,
                pitch_points: suggestedCalibration.pitch_points,
              })
            }
            className={`rounded px-3 py-1 font-medium transition ${
              !isManual ? "bg-[#23262B] text-[#F3F4F6]" : "text-[#6B7280] hover:text-[#9CA3AF]"
            }`}
          >
            Skip / Auto-Estimate
          </button>
          <button
            type="button"
            onClick={() =>
              onChange({
                mode: "manual",
                image_points: isManual ? calibration.image_points : [],
                pitch_points: isManual ? calibration.pitch_points : [],
              })
            }
            className={`rounded px-3 py-1 font-medium transition ${
              isManual ? "bg-[#23262B] text-[#F3F4F6]" : "text-[#6B7280] hover:text-[#9CA3AF]"
            }`}
          >
            Manual 4-Point ({pairedCount}/4)
          </button>
        </div>
      </div>

      {/* Pitch Preset Selector */}
      <div className="mb-4 flex flex-wrap items-center justify-between gap-3 rounded-md border border-[#23262B] bg-[#0D0E10] px-3.5 py-2.5 text-xs">
        <div className="flex flex-wrap items-center gap-2">
          <span className="font-mono text-[10px] uppercase tracking-wider text-[#6B7280]">
            Pitch Format
          </span>
          {(["11v11", "7v7", "5v5", "custom"] as const).map((preset) => (
            <button
              key={preset}
              type="button"
              onClick={() => handlePresetClick(preset)}
              className={`rounded px-2.5 py-1 font-mono text-[11px] transition ${
                pitchDimensions.preset === preset
                  ? "bg-[#23262B] font-medium text-[#F3F4F6]"
                  : "text-[#6B7280] hover:text-[#9CA3AF]"
              }`}
            >
              {preset === "11v11"
                ? "11v11 (105×68m)"
                : preset === "7v7"
                ? "7v7 (60×40m)"
                : preset === "5v5"
                ? "5v5 (40×20m)"
                : "Custom"}
            </button>
          ))}
        </div>

        {pitchDimensions.preset === "custom" && (
          <div className="flex items-center gap-2 font-mono text-[11px] text-[#9CA3AF]">
            <label className="flex items-center gap-1">
              <span>L</span>
              <input
                type="number"
                min={20}
                max={120}
                step={1}
                value={pitchDimensions.length_m}
                onChange={(e) =>
                  onPitchDimensionsChange({
                    ...pitchDimensions,
                    length_m: Number(e.target.value),
                  })
                }
                className="w-16 rounded border border-[#23262B] bg-[#141619] px-1.5 py-0.5 text-[#F3F4F6]"
              />
              <span>m</span>
            </label>
            <label className="flex items-center gap-1">
              <span>W</span>
              <input
                type="number"
                min={15}
                max={90}
                step={1}
                value={pitchDimensions.width_m}
                onChange={(e) =>
                  onPitchDimensionsChange({
                    ...pitchDimensions,
                    width_m: Number(e.target.value),
                  })
                }
                className="w-16 rounded border border-[#23262B] bg-[#141619] px-1.5 py-0.5 text-[#F3F4F6]"
              />
              <span>m</span>
            </label>
          </div>
        )}
      </div>

      {/* Guidance Bar */}
      <div className="mb-4 flex flex-wrap items-center justify-between gap-2 rounded-md border border-[#23262B] bg-[#0D0E10] px-3.5 py-2 text-xs text-[#9CA3AF]">
        {!isManual ? (
          <span>
            Auto-Estimate active: Frame 1 turf trapezoid + Lucas-Kanade optical flow pan/zoom tracking.
          </span>
        ) : pairedCount === 4 ? (
          <span className="text-[#22C55E]">4/4 landmark pairs locked for DLT homography.</span>
        ) : awaitingPitchClick ? (
          <span className="text-[#F97316]">
            Select matching landmark #{pitchCount + 1} on the 2D FIFA pitch (right).
          </span>
        ) : (
          <span className="text-[#38BDF8]">
            Click landmark #{activePinNumber} on broadcast Frame 1 (left).
          </span>
        )}

        {isManual && (
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() =>
                onChange({
                  mode: "manual",
                  image_points: suggestedCalibration.image_points.slice(0, 4),
                  pitch_points: suggestedCalibration.pitch_points.slice(0, 4),
                })
              }
              className="rounded border border-[#23262B] px-2 py-0.5 text-[11px] text-[#9CA3AF] hover:text-[#F3F4F6]"
            >
              Pre-fill Auto
            </button>
            <button
              type="button"
              onClick={handleUndo}
              disabled={imgCount === 0}
              className="inline-flex items-center gap-1 rounded border border-[#23262B] px-2 py-0.5 text-[11px] text-[#9CA3AF] hover:text-[#F3F4F6] disabled:opacity-40"
            >
              <Undo2 className="h-3 w-3" />
              Undo
            </button>
            <button
              type="button"
              onClick={() => onChange({ mode: "manual", image_points: [], pitch_points: [] })}
              disabled={imgCount === 0 && pitchCount === 0}
              className="inline-flex items-center gap-1 rounded border border-[#23262B] px-2 py-0.5 text-[11px] text-[#9CA3AF] hover:text-[#F3F4F6] disabled:opacity-40"
            >
              <RotateCcw className="h-3 w-3" />
              Reset
            </button>
          </div>
        )}
      </div>

      {/* Dual Pane */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <div className="space-y-1.5">
          <div className="flex justify-between font-mono text-[11px] text-[#6B7280]">
            <span>1. Frame 1 Broadcast</span>
            <span>
              {videoMeta.width}×{videoMeta.height} px
            </span>
          </div>
          <div
            onClick={handleFrameClick}
            className={`relative overflow-hidden rounded-md border bg-black ${
              isManual && !awaitingPitchClick && imgCount < 4
                ? "cursor-crosshair border-[#38BDF8]"
                : "border-[#23262B]"
            }`}
          >
            <img
              ref={imgRef}
              src={getPreviewUrl(jobId)}
              alt="Broadcast Frame 1"
              draggable={false}
              className="block h-auto w-full select-none"
            />
            <svg
              viewBox={`0 0 ${videoMeta.width} ${videoMeta.height}`}
              className="pointer-events-none absolute inset-0 h-full w-full"
            >
              {calibration.image_points.length === 4 && (
                <polygon
                  points={calibration.image_points.map((p) => `${p[0]},${p[1]}`).join(" ")}
                  fill="rgba(56,189,248,0.10)"
                  stroke="#38BDF8"
                  strokeWidth={Math.max(2, videoMeta.width / 420)}
                  strokeDasharray={isManual ? undefined : "10 6"}
                />
              )}
              {calibration.image_points.map(([x, y], idx) => (
                <g key={idx}>
                  <circle
                    cx={x}
                    cy={y}
                    r={Math.max(11, videoMeta.width / 72)}
                    fill={PIN_COLORS[idx % PIN_COLORS.length]}
                    stroke="#0D0E10"
                    strokeWidth={Math.max(2, videoMeta.width / 420)}
                  />
                  <text
                    x={x}
                    y={y}
                    textAnchor="middle"
                    dominantBaseline="central"
                    fill="#0D0E10"
                    fontSize={Math.max(12, videoMeta.width / 70)}
                    fontWeight="700"
                    fontFamily="monospace"
                  >
                    {idx + 1}
                  </text>
                </g>
              ))}
            </svg>
          </div>
        </div>

        <div className="space-y-1.5">
          <div className="flex justify-between font-mono text-[11px] text-[#6B7280]">
            <span>
              2. FIFA Pitch ({pitchLen}m × {pitchWid}m)
            </span>
            <span className="text-[#9CA3AF]">
              {hoveredLandmark ? formatLandmarkName(hoveredLandmark) : "Select landmark node"}
            </span>
          </div>
          <div
            className={`relative overflow-hidden rounded-md border bg-[#101713] p-2 ${
              awaitingPitchClick ? "cursor-crosshair border-[#F97316]" : "border-[#23262B]"
            }`}
          >
            <svg
              viewBox={`${-svgPad} ${-svgPad} ${pitchLen + svgPad * 2} ${pitchWid + svgPad * 2}`}
              onClick={handleSvgFreeClick}
              className="block h-auto w-full select-none"
            >
              {Array.from({ length: 10 }).map((_, i) => (
                <rect
                  key={i}
                  x={(i * pitchLen) / 10}
                  y={0}
                  width={pitchLen / 10}
                  height={pitchWid}
                  fill={i % 2 === 0 ? "#111A14" : "#141F18"}
                />
              ))}
              {(() => {
                const sx = pitchLen / 105;
                const sy = pitchWid / 68;
                const sMin = Math.min(sx, sy);
                const penL = 16.5 * sx;
                const penW = 40.32 * sy;
                const penY = (pitchWid - penW) / 2;
                const gaL = 5.5 * sx;
                const gaW = 18.32 * sy;
                const gaY = (pitchWid - gaW) / 2;
                const cR = 9.15 * sMin;
                return (
                  <g stroke="rgba(229,231,235,0.45)" strokeWidth={Math.max(0.24, pitchLen * 0.004)} fill="none">
                    <rect x={0} y={0} width={pitchLen} height={pitchWid} />
                    <line x1={pitchLen / 2} y1={0} x2={pitchLen / 2} y2={pitchWid} />
                    <circle cx={pitchLen / 2} cy={pitchWid / 2} r={cR} />
                    <circle cx={pitchLen / 2} cy={pitchWid / 2} r={Math.max(0.3, pitchLen * 0.004)} fill="rgba(229,231,235,0.6)" />
                    <rect x={0} y={penY} width={penL} height={penW} />
                    <rect x={pitchLen - penL} y={penY} width={penL} height={penW} />
                    <rect x={0} y={gaY} width={gaL} height={gaW} />
                    <rect x={pitchLen - gaL} y={gaY} width={gaL} height={gaW} />
                  </g>
                );
              })()}

              {calibration.pitch_points.length === 4 && (
                <polygon
                  points={calibration.pitch_points.map((p) => `${p[0]},${p[1]}`).join(" ")}
                  fill="rgba(56,189,248,0.14)"
                  stroke="#38BDF8"
                  strokeWidth={0.55}
                  strokeDasharray={isManual ? undefined : "2 1.2"}
                />
              )}

              {landmarksData &&
                Object.entries(landmarksData.landmarks).map(([key, [lx, ly]]) => (
                  <g
                    key={key}
                    onMouseEnter={() => setHoveredLandmark(key)}
                    onMouseLeave={() => setHoveredLandmark(null)}
                    onClick={(ev) => {
                      ev.stopPropagation();
                      addPitchPoint([lx, ly]);
                    }}
                    className={awaitingPitchClick ? "cursor-pointer" : "cursor-default"}
                  >
                    <circle
                      cx={lx}
                      cy={ly}
                      r={awaitingPitchClick ? 2.3 : 1.4}
                      fill={
                        hoveredLandmark === key
                          ? "rgba(249,115,22,0.5)"
                          : awaitingPitchClick
                          ? "rgba(56,189,248,0.28)"
                          : "rgba(255,255,255,0.12)"
                      }
                      stroke={hoveredLandmark === key ? "#F97316" : "#38BDF8"}
                      strokeWidth={0.38}
                    />
                  </g>
                ))}

              {calibration.pitch_points.map(([px, py], idx) => (
                <g key={idx} className="pointer-events-none">
                  <circle
                    cx={px}
                    cy={py}
                    r={2.7}
                    fill={PIN_COLORS[idx % PIN_COLORS.length]}
                    stroke="#0D0E10"
                    strokeWidth={0.45}
                  />
                  <text
                    x={px}
                    y={py}
                    textAnchor="middle"
                    dominantBaseline="central"
                    fill="#0D0E10"
                    fontSize={2.8}
                    fontWeight="700"
                    fontFamily="monospace"
                  >
                    {idx + 1}
                  </text>
                </g>
              ))}
            </svg>
          </div>
        </div>
      </div>
    </div>
  );
};
