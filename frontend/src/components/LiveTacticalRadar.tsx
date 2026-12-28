import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  FramePlayerTelemetry,
  FrameTelemetry,
  GradedPlay,
  OfficialFrameTelemetry,
  TelemetryExport,
  ZoneTransition,
} from "../api/client";
import { GRADE_STYLE } from "./TacticalGameReview";
import {
  COL_EDGES_NORM,
  ROW_EDGES_NORM,
  analyzeBusquetsFrameClient,
  buildClientZonesSummary,
  classifyPitchZone,
  inferTeamAAttacksRight,
} from "../utils/busquetsZones";

interface LiveTacticalRadarProps {
  telemetry: TelemetryExport;
  currentTime: number;
  onSeek?: (timestampSec: number) => void;
  liveEvalScore?: number;
  activeGradedPlay?: GradedPlay | null;
}

const TEAM_A_COLOR = "#38BDF8";
const TEAM_B_COLOR = "#F97316";
const EMERALD_COLOR = "#22C55E";

function isTeamA(team: string | null | undefined): boolean {
  if (!team) return false;
  const t = team.toLowerCase();
  return t === "a" || t === "team_a";
}

function convexHull2D(points: [number, number][]): [number, number][] | null {
  if (points.length < 5) return null;
  const sorted = [...points].sort((a, b) => (a[0] === b[0] ? a[1] - b[1] : a[0] - b[0]));
  const cross = (o: [number, number], a: [number, number], b: [number, number]) =>
    (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);

  const lower: [number, number][] = [];
  for (const p of sorted) {
    while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) {
      lower.pop();
    }
    lower.push(p);
  }
  const upper: [number, number][] = [];
  for (let i = sorted.length - 1; i >= 0; i--) {
    const p = sorted[i];
    while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], p) <= 0) {
      upper.pop();
    }
    upper.push(p);
  }
  upper.pop();
  lower.pop();
  const hull = lower.concat(upper);
  return hull.length >= 3 ? hull : null;
}

function formatTagLabel(tag: ZoneTransition["tag"]): string {
  if (tag === "zone14_entry") return "Zone 14";
  if (tag === "box_entry") return "Box Entry";
  if (tag === "final_third_entry") return "Final 3rd";
  if (tag === "half_space_run") return "Half-Space";
  return "Shift";
}

export const LiveTacticalRadar: React.FC<LiveTacticalRadarProps> = ({
  telemetry,
  currentTime,
  onSeek,
  liveEvalScore,
  activeGradedPlay,
}) => {
  const voronoiCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const [showVoronoi, setShowVoronoi] = useState(true);
  const [showHulls, setShowHulls] = useState(true);
  const [showOffside, setShowOffside] = useState(true);
  const [showTrails, setShowTrails] = useState(true);
  const [showZones, setShowZones] = useState(true);
  const [showBusquets, setShowBusquets] = useState(true);
  const [showOfficials, setShowOfficials] = useState(false);
  const [selectedTrackId, setSelectedTrackId] = useState<number | null>(null);
  const [zoneTeamFilter, setZoneTeamFilter] = useState<"all" | "A" | "B">("all");

  const pitchLen = telemetry.metadata.pitch_length_m || 105;
  const pitchWid = telemetry.metadata.pitch_width_m || 68;
  const fps = telemetry.metadata.fps || 25;

  const teamAAttacksRight = useMemo(() => inferTeamAAttacksRight(telemetry), [telemetry]);
  const zonesSummary = useMemo(
    () => buildClientZonesSummary(telemetry, teamAAttacksRight),
    [telemetry, teamAAttacksRight]
  );

  const frameIdx = useMemo(() => {
    const frames = telemetry.frames;
    if (!frames.length) return 0;
    let lo = 0;
    let hi = frames.length - 1;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (frames[mid].timestamp_sec < currentTime) lo = mid + 1;
      else hi = mid;
    }
    if (
      lo > 0 &&
      Math.abs(frames[lo - 1].timestamp_sec - currentTime) < Math.abs(frames[lo].timestamp_sec - currentTime)
    ) {
      return lo - 1;
    }
    return lo;
  }, [telemetry.frames, currentTime]);

  const activeFrame: FrameTelemetry | null = telemetry.frames[frameIdx] ?? null;

  const busquetsRead = useMemo(() => {
    if (!showBusquets || !activeFrame) return null;
    return analyzeBusquetsFrameClient(activeFrame, teamAAttacksRight, pitchLen, pitchWid);
  }, [showBusquets, activeFrame, teamAAttacksRight, pitchLen, pitchWid]);

  const gridAttacksRight = useMemo(() => {
    if (busquetsRead?.attackingTeam === "B") return !teamAAttacksRight;
    if (busquetsRead?.attackingTeam === "A") return teamAAttacksRight;
    if (activeFrame?.in_possession_team) {
      return isTeamA(activeFrame.in_possession_team) ? teamAAttacksRight : !teamAAttacksRight;
    }
    return teamAAttacksRight;
  }, [busquetsRead, activeFrame, teamAAttacksRight]);

  const officialsOnFrame: OfficialFrameTelemetry[] = useMemo(() => {
    if (!showOfficials || !telemetry.officials?.length || !activeFrame) return [];
    return telemetry.officials.filter((o) => o.frame === activeFrame.frame_idx);
  }, [showOfficials, telemetry.officials, activeFrame]);

  const trailsByTrack = useMemo(() => {
    const map = new Map<number, [number, number][]>();
    if (!showTrails || !telemetry.frames.length) return map;
    const windowFrames = Math.max(8, Math.round(fps * 2.0));
    const start = Math.max(0, frameIdx - windowFrames);
    for (let i = start; i <= frameIdx; i++) {
      const fr = telemetry.frames[i];
      if (!fr) continue;
      for (const p of fr.players) {
        if (selectedTrackId !== null && p.track_id !== selectedTrackId) continue;
        const arr = map.get(p.track_id) ?? [];
        arr.push([p.x_m, p.y_m]);
        map.set(p.track_id, arr);
      }
    }
    return map;
  }, [showTrails, telemetry.frames, frameIdx, fps, selectedTrackId]);

  const liveDefLineX = useMemo(() => {
    if (!activeFrame) return null;
    if (activeFrame.def_line_x_m != null) return activeFrame.def_line_x_m;
    const inPossA = isTeamA(activeFrame.in_possession_team);
    const defenders = activeFrame.players.filter((p) => (inPossA ? !isTeamA(p.team) : isTeamA(p.team)));
    if (defenders.length < 2) return null;
    const xs = defenders.map((p) => p.x_m).sort((a, b) => (inPossA ? b - a : a - b));
    return Number(xs[1].toFixed(1));
  }, [activeFrame]);

  const { hullA, hullB } = useMemo(() => {
    if (!showHulls || !activeFrame) return { hullA: null, hullB: null };
    const ptsA: [number, number][] = [];
    const ptsB: [number, number][] = [];
    for (const p of activeFrame.players) {
      if (p.role === "goalkeeper") continue;
      if (isTeamA(p.team)) ptsA.push([p.x_m, p.y_m]);
      else ptsB.push([p.x_m, p.y_m]);
    }
    return { hullA: convexHull2D(ptsA), hullB: convexHull2D(ptsB) };
  }, [showHulls, activeFrame]);

  useEffect(() => {
    const canvas = voronoiCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const gw = 72;
    const gh = 48;
    canvas.width = gw;
    canvas.height = gh;
    ctx.clearRect(0, 0, gw, gh);

    if (!showVoronoi || !activeFrame || !activeFrame.players.length) return;

    const alphaA = showBusquets ? 28 : 44;
    const alphaB = showBusquets ? 25 : 40;
    const img = ctx.createImageData(gw, gh);
    const data = img.data;
    const players = activeFrame.players;
    for (let gy = 0; gy < gh; gy++) {
      const ym = ((gy + 0.5) / gh) * pitchWid;
      for (let gx = 0; gx < gw; gx++) {
        const xm = ((gx + 0.5) / gw) * pitchLen;
        let bestDist = Infinity;
        let ownerA = true;
        for (let k = 0; k < players.length; k++) {
          const p = players[k];
          const dx = xm - p.x_m;
          const dy = ym - p.y_m;
          const d2 = dx * dx + dy * dy;
          if (d2 < bestDist) {
            bestDist = d2;
            ownerA = isTeamA(p.team);
          }
        }
        const idx = (gy * gw + gx) * 4;
        if (ownerA) {
          data[idx] = 56;
          data[idx + 1] = 189;
          data[idx + 2] = 248;
          data[idx + 3] = alphaA;
        } else {
          data[idx] = 249;
          data[idx + 1] = 115;
          data[idx + 2] = 22;
          data[idx + 3] = alphaB;
        }
      }
    }
    ctx.putImageData(img, 0, 0);
  }, [showVoronoi, showBusquets, activeFrame, pitchLen, pitchWid]);

  const selectedPlayer: FramePlayerTelemetry | null = useMemo(() => {
    if (selectedTrackId === null || !activeFrame) return null;
    return activeFrame.players.find((p) => p.track_id === selectedTrackId) ?? null;
  }, [selectedTrackId, activeFrame]);

  const selectedPlayerZone = useMemo(() => {
    if (!selectedPlayer) return null;
    const attRight = isTeamA(selectedPlayer.team) ? teamAAttacksRight : !teamAAttacksRight;
    return classifyPitchZone(selectedPlayer.x_m, selectedPlayer.y_m, attRight, pitchLen, pitchWid);
  }, [selectedPlayer, teamAAttacksRight, pitchLen, pitchWid]);

  const activeHighlightZoneId = useMemo(() => {
    if (selectedPlayer) {
      return classifyPitchZone(selectedPlayer.x_m, selectedPlayer.y_m, gridAttacksRight, pitchLen, pitchWid).zoneId;
    }
    if (activeFrame?.ball.valid && activeFrame.ball.x_m !== null && activeFrame.ball.y_m !== null) {
      return classifyPitchZone(activeFrame.ball.x_m, activeFrame.ball.y_m, gridAttacksRight, pitchLen, pitchWid).zoneId;
    }
    return null;
  }, [selectedPlayer, activeFrame, gridAttacksRight, pitchLen, pitchWid]);

  const visibleTransitions = useMemo(() => {
    const all = zonesSummary.transitions ?? [];
    const filtered = all.filter((tr) => {
      if (selectedTrackId !== null && tr.track_id !== selectedTrackId) return false;
      if (zoneTeamFilter !== "all" && tr.team !== zoneTeamFilter) return false;
      return true;
    });
    const highValue = filtered.filter((t) => t.tag !== "zone_shift");
    const source = highValue.length >= 6 ? highValue : filtered;
    return source.slice(0, 24);
  }, [zonesSummary.transitions, selectedTrackId, zoneTeamFilter]);

  if (!activeFrame) return null;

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

  const selectedProfile =
    selectedTrackId !== null ? zonesSummary.players?.[String(selectedTrackId)] ?? null : null;

  return (
    <section className="rounded-lg border border-[#23262B] bg-[#141619] p-5">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-sm font-semibold text-[#F3F4F6]">
            Interactive Live 2D Tactical Radar
          </h2>
          <p className="mt-0.5 font-mono text-[11px] tabular-nums text-[#6B7280]">
            Synced to playhead ({activeFrame.timestamp_sec.toFixed(2)}s) · 18-Zone Grid &amp; Busquets Positional Lens
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-1.5 font-mono text-[11px]">
          {(
            [
              { label: "Voronoi", active: showVoronoi, set: setShowVoronoi, accent: false },
              { label: "Hulls", active: showHulls, set: setShowHulls, accent: false },
              { label: "Offside Line", active: showOffside, set: setShowOffside, accent: false },
              { label: "Trails", active: showTrails, set: setShowTrails, accent: false },
              { label: "Zones", active: showZones, set: setShowZones, accent: false },
              { label: "Busquets Lens", active: showBusquets, set: setShowBusquets, accent: true },
              ...(telemetry.officials?.length
                ? [{ label: "Officials", active: showOfficials, set: setShowOfficials, accent: false }]
                : []),
            ] as const
          ).map((btn) => (
            <button
              key={btn.label}
              type="button"
              onClick={() => btn.set(!btn.active)}
              className={`rounded border px-2 py-0.5 transition ${
                btn.active
                  ? btn.accent
                    ? "border-[#22C55E]/60 bg-[#22C55E]/15 text-[#F3F4F6]"
                    : "border-[#353A42] bg-[#23262B] text-[#F3F4F6]"
                  : "border-[#23262B] bg-[#0D0E10] text-[#6B7280] hover:text-[#9CA3AF]"
              }`}
            >
              {btn.label}
            </button>
          ))}
        </div>
      </div>

      <div className="flex items-stretch gap-2.5">
        {liveEvalScore !== undefined && (
          <div
            className="relative flex w-8 shrink-0 flex-col justify-between overflow-hidden rounded-md border border-[#23262B] bg-[#0D0E10]"
            title={`Live Tactical Eval: ${liveEvalScore >= 0 ? "+" : ""}${liveEvalScore.toFixed(2)} (+Team A / -Team B)`}
          >
            {(() => {
              const clamped = Math.max(-4.5, Math.min(4.5, liveEvalScore));
              const teamAPct = Math.max(6, Math.min(94, 50 + (clamped / 4.5) * 44));
              return (
                <>
                  <div
                    className="w-full transition-all duration-150"
                    style={{ height: `${100 - teamAPct}%`, backgroundColor: "rgba(249,115,22,0.55)" }}
                  />
                  <div
                    className="w-full transition-all duration-150"
                    style={{ height: `${teamAPct}%`, backgroundColor: "rgba(56,189,248,0.62)" }}
                  />
                  <div className="pointer-events-none absolute inset-x-0 top-1/2 h-px bg-[#F3F4F6]/40" />
                  <span className="pointer-events-none absolute inset-x-0 top-1.5 text-center font-mono text-[9px] font-bold tabular-nums text-[#F3F4F6]">
                    {liveEvalScore < 0 ? Math.abs(liveEvalScore).toFixed(1) : "B"}
                  </span>
                  <span className="pointer-events-none absolute inset-x-0 bottom-1.5 text-center font-mono text-[9px] font-bold tabular-nums text-[#0D0E10]">
                    {liveEvalScore >= 0 ? `+${liveEvalScore.toFixed(1)}` : "A"}
                  </span>
                </>
              );
            })()}
          </div>
        )}

      <div className="relative flex-1 overflow-hidden rounded-md border border-[#23262B] bg-[#101713]">
        <div className="relative w-full" style={{ aspectRatio: `${pitchLen} / ${pitchWid}` }}>
          <svg viewBox={`0 0 ${pitchLen} ${pitchWid}`} className="absolute inset-0 h-full w-full">
            {Array.from({ length: 12 }).map((_, i) => (
              <rect
                key={i}
                x={i * (pitchLen / 12)}
                y={0}
                width={pitchLen / 12 + 0.05}
                height={pitchWid}
                fill={i % 2 === 0 ? "#111A14" : "#141F18"}
              />
            ))}
          </svg>

          <canvas
            ref={voronoiCanvasRef}
            className="pointer-events-none absolute inset-0 h-full w-full"
            style={{ imageRendering: "auto" }}
          />

          <svg viewBox={`0 0 ${pitchLen} ${pitchWid}`} className="absolute inset-0 h-full w-full">
            {showZones && (
              <g>
                {Array.from({ length: 6 }).map((_, col) =>
                  Array.from({ length: 3 }).map((__, row) => {
                    const zid = col * 3 + row + 1;
                    const x0n = gridAttacksRight ? COL_EDGES_NORM[col] : 1 - COL_EDGES_NORM[col + 1];
                    const x1n = gridAttacksRight ? COL_EDGES_NORM[col + 1] : 1 - COL_EDGES_NORM[col];
                    const y0n = gridAttacksRight ? ROW_EDGES_NORM[row] : 1 - ROW_EDGES_NORM[row + 1];
                    const y1n = gridAttacksRight ? ROW_EDGES_NORM[row + 1] : 1 - ROW_EDGES_NORM[row];
                    const rx = x0n * pitchLen;
                    const ry = y0n * pitchWid;
                    const rw = (x1n - x0n) * pitchLen;
                    const rh = (y1n - y0n) * pitchWid;
                    const isZone14 = zid === 14;
                    const isActive = activeHighlightZoneId === zid;
                    return (
                      <g key={`z-${zid}`}>
                        {(isZone14 || isActive) && (
                          <rect
                            x={rx}
                            y={ry}
                            width={rw}
                            height={rh}
                            fill={
                              isActive
                                ? "rgba(56,189,248,0.11)"
                                : "rgba(34,197,94,0.08)"
                            }
                          />
                        )}
                        <text
                          x={rx + rw / 2}
                          y={ry + rh / 2}
                          textAnchor="middle"
                          dominantBaseline="central"
                          fill={isZone14 ? "rgba(34,197,94,0.55)" : "rgba(229,231,235,0.22)"}
                          fontSize={isZone14 ? 2.1 : 1.7}
                          fontWeight={isZone14 ? "700" : "500"}
                          fontFamily="JetBrains Mono, monospace"
                        >
                          {isZone14 ? "Z14" : `Z${zid}`}
                        </text>
                      </g>
                    );
                  })
                )}
                {COL_EDGES_NORM.slice(1, -1).map((frac, idx) => {
                  const x = (gridAttacksRight ? frac : 1 - frac) * pitchLen;
                  return (
                    <line
                      key={`zc-${idx}`}
                      x1={x}
                      y1={0.4}
                      x2={x}
                      y2={pitchWid - 0.4}
                      stroke="rgba(229,231,235,0.16)"
                      strokeWidth={0.22}
                      strokeDasharray="1.2 1.4"
                    />
                  );
                })}
                {ROW_EDGES_NORM.slice(1, -1).map((frac, idx) => {
                  const y = frac * pitchWid;
                  return (
                    <line
                      key={`zr-${idx}`}
                      x1={0.4}
                      y1={y}
                      x2={pitchLen - 0.4}
                      y2={y}
                      stroke="rgba(229,231,235,0.16)"
                      strokeWidth={0.22}
                      strokeDasharray="1.2 1.4"
                    />
                  );
                })}
              </g>
            )}

            <g stroke="rgba(229,231,235,0.40)" strokeWidth={Math.max(0.24, pitchLen * 0.0034)} fill="none">
              <rect x={0.4} y={0.4} width={pitchLen - 0.8} height={pitchWid - 0.8} />
              <line x1={pitchLen / 2} y1={0.4} x2={pitchLen / 2} y2={pitchWid - 0.4} />
              <circle cx={pitchLen / 2} cy={pitchWid / 2} r={cR} />
              <rect x={0.4} y={penY} width={penL} height={penW} />
              <rect x={pitchLen - penL - 0.4} y={penY} width={penL} height={penW} />
              <rect x={0.4} y={gaY} width={gaL} height={gaW} />
              <rect x={pitchLen - gaL - 0.4} y={gaY} width={gaL} height={gaW} />
            </g>

            {showBusquets && busquetsRead && (
              <g>
                {busquetsRead.coverShadows.map((cs) => (
                  <polygon
                    key={`cs-${cs.defenderId}`}
                    points={cs.polygonM.map(([x, y]) => `${x},${y}`).join(" ")}
                    fill="rgba(13,14,16,0.52)"
                    stroke="rgba(148,163,184,0.42)"
                    strokeWidth={0.22}
                  />
                ))}

                {busquetsRead.triangles.map((tri, idx) => {
                  const col = tri.team === "A" ? TEAM_A_COLOR : TEAM_B_COLOR;
                  return (
                    <polygon
                      key={`tri-${idx}`}
                      points={tri.pointsM.map(([x, y]) => `${x},${y}`).join(" ")}
                      fill={tri.team === "A" ? "rgba(56,189,248,0.11)" : "rgba(249,115,22,0.11)"}
                      stroke={col}
                      strokeOpacity={0.75}
                      strokeWidth={0.32}
                    />
                  );
                })}

                {busquetsRead.originXY &&
                  busquetsRead.freeMen.slice(0, 1).map((fm) => (
                    <g key={`fm-${fm.trackId}`}>
                      <line
                        x1={busquetsRead.originXY![0]}
                        y1={busquetsRead.originXY![1]}
                        x2={fm.xM}
                        y2={fm.yM}
                        stroke={EMERALD_COLOR}
                        strokeOpacity={0.85}
                        strokeWidth={0.42}
                        strokeDasharray="1.4 1.0"
                      />
                      <circle
                        cx={fm.xM}
                        cy={fm.yM}
                        r={3.1}
                        fill="rgba(34,197,94,0.14)"
                        stroke={EMERALD_COLOR}
                        strokeWidth={0.4}
                      />
                      <text
                        x={fm.xM}
                        y={Math.max(2.6, fm.yM - 3.8)}
                        textAnchor="middle"
                        fill={EMERALD_COLOR}
                        fontSize={1.75}
                        fontWeight="700"
                        fontFamily="JetBrains Mono, monospace"
                      >
                        FREE · {fm.zoneCode}
                      </text>
                    </g>
                  ))}
              </g>
            )}

            {showHulls && hullA && (
              <polygon
                points={hullA.map(([x, y]) => `${x},${y}`).join(" ")}
                fill="rgba(56,189,248,0.08)"
                stroke={TEAM_A_COLOR}
                strokeOpacity={0.5}
                strokeWidth={0.32}
              />
            )}
            {showHulls && hullB && (
              <polygon
                points={hullB.map(([x, y]) => `${x},${y}`).join(" ")}
                fill="rgba(249,115,22,0.08)"
                stroke={TEAM_B_COLOR}
                strokeOpacity={0.5}
                strokeWidth={0.32}
              />
            )}

            {showOffside && liveDefLineX !== null && (
              <g>
                <line
                  x1={liveDefLineX}
                  y1={0}
                  x2={liveDefLineX}
                  y2={pitchWid}
                  stroke="#E5E7EB"
                  strokeOpacity={0.62}
                  strokeWidth={0.3}
                  strokeDasharray="1.4 1.2"
                />
                <text
                  x={Math.min(pitchLen - 10, liveDefLineX + 1)}
                  y={3.2}
                  fill="#D1D5DB"
                  fontSize={2.0}
                  fontFamily="JetBrains Mono, monospace"
                >
                  DEF {liveDefLineX.toFixed(1)}m
                </text>
              </g>
            )}

            {showTrails &&
              Array.from(trailsByTrack.entries()).map(([tid, pts]) => {
                if (pts.length < 2) return null;
                const pl = activeFrame.players.find((p) => p.track_id === tid);
                const col = pl && isTeamA(pl.team) ? TEAM_A_COLOR : TEAM_B_COLOR;
                const isSel = selectedTrackId === tid;
                return (
                  <polyline
                    key={`tr-${tid}`}
                    points={pts.map(([x, y]) => `${x},${y}`).join(" ")}
                    fill="none"
                    stroke={col}
                    strokeOpacity={isSel ? 0.92 : 0.34}
                    strokeWidth={isSel ? 0.55 : 0.28}
                  />
                );
              })}

            {officialsOnFrame.map((off) => (
              <polygon
                key={`off-${off.track_id}`}
                points={`${off.x_m},${off.y_m - 1.4} ${off.x_m + 1.4},${off.y_m} ${off.x_m},${off.y_m + 1.4} ${off.x_m - 1.4},${off.y_m}`}
                fill="none"
                stroke="#9CA3AF"
                strokeWidth={0.38}
              />
            ))}

            {activeFrame.players.map((p) => {
              const col = p.role === "goalkeeper" ? "#E879F9" : isTeamA(p.team) ? TEAM_A_COLOR : TEAM_B_COLOR;
              const isSelected = selectedTrackId === p.track_id;
              const isCarrier = activeFrame.ball_carrier_id === p.track_id;
              const isShadowed = Boolean(showBusquets && busquetsRead?.shadowedIds.has(p.track_id));
              const lbl = String(p.jersey_number ?? p.track_id);
              return (
                <g
                  key={`pl-${p.track_id}`}
                  onClick={() => setSelectedTrackId((prev) => (prev === p.track_id ? null : p.track_id))}
                  className="cursor-pointer"
                >
                  {isShadowed && (
                    <circle
                      cx={p.x_m}
                      cy={p.y_m}
                      r={2.3}
                      fill="none"
                      stroke="#94A3B8"
                      strokeDasharray="0.8 0.7"
                      strokeWidth={0.32}
                    />
                  )}
                  {(isSelected || isCarrier) && (
                    <circle
                      cx={p.x_m}
                      cy={p.y_m}
                      r={2.5}
                      fill="none"
                      stroke={isSelected ? "#F3F4F6" : "#EAB308"}
                      strokeWidth={0.35}
                    />
                  )}
                  <circle
                    cx={p.x_m}
                    cy={p.y_m}
                    r={1.65}
                    fill={col}
                    fillOpacity={isShadowed ? 0.55 : 1}
                    stroke="#0D0E10"
                    strokeWidth={0.32}
                  />
                  <text
                    x={p.x_m}
                    y={p.y_m}
                    textAnchor="middle"
                    dominantBaseline="central"
                    fill="#0D0E10"
                    fontSize={1.45}
                    fontWeight="700"
                    fontFamily="JetBrains Mono, monospace"
                  >
                    {lbl.slice(-2)}
                  </text>
                </g>
              );
            })}

            {activeGradedPlay && (() => {
              const gStyle = GRADE_STYLE[activeGradedPlay.grade];
              const actColor = activeGradedPlay.team === "A" ? TEAM_A_COLOR : TEAM_B_COLOR;
              const [fx, fy] = activeGradedPlay.from_xy;
              const [tx, ty] = activeGradedPlay.to_xy;
              return (
                <g>
                  <line
                    x1={fx}
                    y1={fy}
                    x2={tx}
                    y2={ty}
                    stroke={actColor}
                    strokeWidth={0.75}
                    strokeOpacity={0.95}
                  />
                  <circle
                    cx={tx}
                    cy={ty}
                    r={2.5}
                    fill="#0D0E10"
                    stroke={gStyle.color}
                    strokeWidth={0.55}
                  />
                  <text
                    x={tx}
                    y={ty}
                    textAnchor="middle"
                    dominantBaseline="central"
                    fill={gStyle.color}
                    fontSize={1.7}
                    fontWeight="800"
                    fontFamily="JetBrains Mono, monospace"
                  >
                    {gStyle.symbol}
                  </text>
                  {activeGradedPlay.best_line && (
                    <>
                      <line
                        x1={activeGradedPlay.best_line.from_xy[0]}
                        y1={activeGradedPlay.best_line.from_xy[1]}
                        x2={activeGradedPlay.best_line.to_xy[0]}
                        y2={activeGradedPlay.best_line.to_xy[1]}
                        stroke={EMERALD_COLOR}
                        strokeWidth={0.65}
                        strokeDasharray="1.8 1.1"
                      />
                      <circle
                        cx={activeGradedPlay.best_line.to_xy[0]}
                        cy={activeGradedPlay.best_line.to_xy[1]}
                        r={2.6}
                        fill="rgba(34,197,94,0.16)"
                        stroke={EMERALD_COLOR}
                        strokeWidth={0.45}
                      />
                      <text
                        x={activeGradedPlay.best_line.to_xy[0]}
                        y={Math.max(2.6, activeGradedPlay.best_line.to_xy[1] - 3.4)}
                        textAnchor="middle"
                        fill={EMERALD_COLOR}
                        fontSize={1.7}
                        fontWeight="700"
                        fontFamily="JetBrains Mono, monospace"
                      >
                        BEST · {activeGradedPlay.best_line.to_zone} (+
                        {activeGradedPlay.best_line.expected_delta_eval.toFixed(2)})
                      </text>
                    </>
                  )}
                </g>
              );
            })()}

            {activeFrame.ball.valid && activeFrame.ball.x_m !== null && activeFrame.ball.y_m !== null && (
              <circle
                cx={activeFrame.ball.x_m}
                cy={activeFrame.ball.y_m}
                r={0.95}
                fill="#F3F4F6"
                stroke="#0D0E10"
                strokeWidth={0.3}
              />
            )}
          </svg>
        </div>
      </div>
      </div>

      {showBusquets && busquetsRead && (
        <div className="mt-3 flex flex-wrap items-center justify-between gap-2 rounded-md border border-[#23262B] bg-[#0D0E10] px-3 py-2 font-mono text-[11px] tabular-nums">
          <div className="flex items-center gap-2 text-[#F3F4F6]">
            <span className="h-2 w-2 shrink-0 rounded-full bg-[#22C55E]" />
            <span className="text-[#6B7280]">BUSQUETS READ</span>
            <span className="text-[#E5E7EB]">{busquetsRead.headline}</span>
          </div>
          <div className="flex items-center gap-3 text-[10px] text-[#6B7280]">
            <span className="flex items-center gap-1">
              <span className="inline-block h-2 w-2 rounded-sm border border-[#94A3B8]/60 bg-[#0D0E10]" />
              Cover Shadow
            </span>
            <span className="flex items-center gap-1">
              <span className="inline-block h-2 w-2 rounded-full border border-[#22C55E]" />
              Free Man
            </span>
            <span className="flex items-center gap-1">
              <span className="inline-block h-2 w-2 rounded-sm border border-[#38BDF8]/70 bg-[#38BDF8]/20" />
              Triangle
            </span>
          </div>
        </div>
      )}

      <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2 font-mono text-[11px] tabular-nums text-[#9CA3AF]">
        {selectedPlayer ? (
          <div className="flex flex-wrap items-center gap-3">
            <span className="text-[#F3F4F6]">
              Focused #{selectedPlayer.jersey_number ?? selectedPlayer.track_id} (
              {selectedPlayer.role === "goalkeeper"
                ? "GK"
                : isTeamA(selectedPlayer.team)
                ? "Team A"
                : "Team B"}
              )
            </span>
            {selectedPlayerZone && (
              <span className="rounded border border-[#23262B] bg-[#0D0E10] px-1.5 py-0.5 text-[#22C55E]">
                {selectedPlayerZone.label}
              </span>
            )}
            <span>{selectedPlayer.speed_kmh.toFixed(1)} km/h</span>
            {selectedProfile && selectedProfile.zone_path.length > 1 && (
              <span className="text-[#D1D5DB]">
                Path: {selectedProfile.zone_path.join(" → ")}
              </span>
            )}
            <button
              type="button"
              onClick={() => setSelectedTrackId(null)}
              className="text-[#6B7280] underline hover:text-[#F3F4F6]"
            >
              Clear focus
            </button>
          </div>
        ) : (
          <span>Click any player token to inspect their live zone, path &amp; movement transitions</span>
        )}
        <span className="text-[#6B7280]">
          Frame Voronoi A {activeFrame.voronoi.team_a_pct.toFixed(1)}% · B{" "}
          {activeFrame.voronoi.team_b_pct.toFixed(1)}%
        </span>
      </div>

      {(showZones || showBusquets) && (
        <div className="mt-3 border-t border-[#23262B] pt-3">
          <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-3 font-mono text-[11px] tabular-nums">
              <span className="font-semibold text-[#F3F4F6]">Player Zone Movements</span>
              <span className="text-[#38BDF8]">
                A: Z14 {zonesSummary.team_a.zone14_entries} · HS {zonesSummary.team_a.half_space_runs} · Box{" "}
                {zonesSummary.team_a.box_entries}
              </span>
              <span className="text-[#F97316]">
                B: Z14 {zonesSummary.team_b.zone14_entries} · HS {zonesSummary.team_b.half_space_runs} · Box{" "}
                {zonesSummary.team_b.box_entries}
              </span>
            </div>

            <div className="inline-flex rounded border border-[#23262B] bg-[#0D0E10] p-0.5 font-mono text-[10px]">
              {(["all", "A", "B"] as const).map((t) => (
                <button
                  key={t}
                  type="button"
                  onClick={() => setZoneTeamFilter(t)}
                  className={`rounded px-2 py-0.5 transition ${
                    zoneTeamFilter === t
                      ? "bg-[#23262B] text-[#F3F4F6]"
                      : "text-[#6B7280] hover:text-[#9CA3AF]"
                  }`}
                >
                  {t === "all" ? "All" : `Team ${t}`}
                </button>
              ))}
            </div>
          </div>

          {visibleTransitions.length > 0 ? (
            <div className="flex flex-wrap gap-1.5 font-mono text-[11px] tabular-nums">
              {visibleTransitions.slice(0, 12).map((tr, idx) => {
                const isA = tr.team === "A";
                const isHighlighted = tr.tag === "zone14_entry" || tr.tag === "box_entry";
                return (
                  <button
                    key={`${tr.frame}-${tr.track_id}-${idx}`}
                    type="button"
                    onClick={() => {
                      setSelectedTrackId(tr.track_id);
                      if (onSeek) onSeek(Math.max(0, tr.timestamp_sec - 0.8));
                    }}
                    className={`flex items-center gap-1.5 rounded border px-2 py-1 text-left transition hover:border-[#353A42] hover:bg-[#1C1F24] ${
                      isHighlighted
                        ? "border-[#22C55E]/40 bg-[#0D0E10] text-[#F3F4F6]"
                        : "border-[#23262B] bg-[#0D0E10] text-[#D1D5DB]"
                    }`}
                  >
                    <span className="text-[#6B7280]">{tr.timestamp_sec.toFixed(1)}s</span>
                    <span className={isA ? "text-[#38BDF8]" : "text-[#F97316]"}>
                      #{tr.jersey_number ?? tr.track_id}
                    </span>
                    <span>
                      {tr.from_zone} → {tr.to_zone}
                    </span>
                    <span
                      className={`text-[10px] ${
                        isHighlighted ? "text-[#22C55E]" : "text-[#6B7280]"
                      }`}
                    >
                      {formatTagLabel(tr.tag)}
                    </span>
                  </button>
                );
              })}
            </div>
          ) : (
            <div className="font-mono text-[11px] text-[#6B7280]">
              No debounced zone transitions recorded for the current filter.
            </div>
          )}
        </div>
      )}
    </section>
  );
};
