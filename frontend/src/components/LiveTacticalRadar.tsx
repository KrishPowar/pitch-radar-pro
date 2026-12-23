import React, { useEffect, useMemo, useRef, useState } from "react";
import { FramePlayerTelemetry, FrameTelemetry, OfficialFrameTelemetry, TelemetryExport } from "../api/client";

interface LiveTacticalRadarProps {
  telemetry: TelemetryExport;
  currentTime: number;
}

const TEAM_A_COLOR = "#38BDF8";
const TEAM_B_COLOR = "#F97316";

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

export const LiveTacticalRadar: React.FC<LiveTacticalRadarProps> = ({ telemetry, currentTime }) => {
  const voronoiCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const [showVoronoi, setShowVoronoi] = useState(true);
  const [showHulls, setShowHulls] = useState(true);
  const [showOffside, setShowOffside] = useState(true);
  const [showTrails, setShowTrails] = useState(true);
  const [showOfficials, setShowOfficials] = useState(false);
  const [selectedTrackId, setSelectedTrackId] = useState<number | null>(null);

  const pitchLen = telemetry.metadata.pitch_length_m || 105;
  const pitchWid = telemetry.metadata.pitch_width_m || 68;
  const fps = telemetry.metadata.fps || 25;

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
          data[idx + 3] = 44;
        } else {
          data[idx] = 249;
          data[idx + 1] = 115;
          data[idx + 2] = 22;
          data[idx + 3] = 40;
        }
      }
    }
    ctx.putImageData(img, 0, 0);
  }, [showVoronoi, activeFrame, pitchLen, pitchWid]);

  const selectedPlayer: FramePlayerTelemetry | null = useMemo(() => {
    if (selectedTrackId === null || !activeFrame) return null;
    return activeFrame.players.find((p) => p.track_id === selectedTrackId) ?? null;
  }, [selectedTrackId, activeFrame]);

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

  return (
    <section className="rounded-lg border border-[#23262B] bg-[#141619] p-5">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-sm font-semibold text-[#F3F4F6]">
            Interactive Live 2D Tactical Radar
          </h2>
          <p className="mt-0.5 font-mono text-[11px] tabular-nums text-[#6B7280]">
            Synced to playhead ({activeFrame.timestamp_sec.toFixed(2)}s) · Toggle overlays client-side without re-encoding
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-1.5 font-mono text-[11px]">
          {(
            [
              { label: "Voronoi", active: showVoronoi, set: setShowVoronoi },
              { label: "Hulls", active: showHulls, set: setShowHulls },
              { label: "Offside Line", active: showOffside, set: setShowOffside },
              { label: "Trails", active: showTrails, set: setShowTrails },
              ...(telemetry.officials?.length
                ? [{ label: "Officials", active: showOfficials, set: setShowOfficials }]
                : []),
            ] as const
          ).map((btn) => (
            <button
              key={btn.label}
              type="button"
              onClick={() => btn.set(!btn.active)}
              className={`rounded border px-2 py-0.5 transition ${
                btn.active
                  ? "border-[#353A42] bg-[#23262B] text-[#F3F4F6]"
                  : "border-[#23262B] bg-[#0D0E10] text-[#6B7280] hover:text-[#9CA3AF]"
              }`}
            >
              {btn.label}
            </button>
          ))}
        </div>
      </div>

      <div className="relative overflow-hidden rounded-md border border-[#23262B] bg-[#101713]">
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
            <g stroke="rgba(229,231,235,0.40)" strokeWidth={Math.max(0.24, pitchLen * 0.0034)} fill="none">
              <rect x={0.4} y={0.4} width={pitchLen - 0.8} height={pitchWid - 0.8} />
              <line x1={pitchLen / 2} y1={0.4} x2={pitchLen / 2} y2={pitchWid - 0.4} />
              <circle cx={pitchLen / 2} cy={pitchWid / 2} r={cR} />
              <rect x={0.4} y={penY} width={penL} height={penW} />
              <rect x={pitchLen - penL - 0.4} y={penY} width={penL} height={penW} />
              <rect x={0.4} y={gaY} width={gaL} height={gaW} />
              <rect x={pitchLen - gaL - 0.4} y={gaY} width={gaL} height={gaW} />
            </g>

            {showHulls && hullA && (
              <polygon
                points={hullA.map(([x, y]) => `${x},${y}`).join(" ")}
                fill="rgba(56,189,248,0.10)"
                stroke={TEAM_A_COLOR}
                strokeOpacity={0.55}
                strokeWidth={0.35}
              />
            )}
            {showHulls && hullB && (
              <polygon
                points={hullB.map(([x, y]) => `${x},${y}`).join(" ")}
                fill="rgba(249,115,22,0.10)"
                stroke={TEAM_B_COLOR}
                strokeOpacity={0.55}
                strokeWidth={0.35}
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
                  strokeOpacity={0.65}
                  strokeWidth={0.32}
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
                    strokeOpacity={isSel ? 0.9 : 0.35}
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
              const lbl = String(p.jersey_number ?? p.track_id);
              return (
                <g
                  key={`pl-${p.track_id}`}
                  onClick={() => setSelectedTrackId((prev) => (prev === p.track_id ? null : p.track_id))}
                  className="cursor-pointer"
                >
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

      <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2 font-mono text-[11px] tabular-nums text-[#9CA3AF]">
        {selectedPlayer ? (
          <div className="flex items-center gap-3">
            <span className="text-[#F3F4F6]">
              Focused #{selectedPlayer.jersey_number ?? selectedPlayer.track_id} (
              {selectedPlayer.role === "goalkeeper"
                ? "GK"
                : isTeamA(selectedPlayer.team)
                ? "Team A"
                : "Team B"}
              )
            </span>
            <span>{selectedPlayer.speed_kmh.toFixed(1)} km/h</span>
            <span>
              ({selectedPlayer.x_m.toFixed(1)}m, {selectedPlayer.y_m.toFixed(1)}m)
            </span>
            <button
              type="button"
              onClick={() => setSelectedTrackId(null)}
              className="text-[#6B7280] underline hover:text-[#F3F4F6]"
            >
              Clear focus
            </button>
          </div>
        ) : (
          <span>Click any player token on the radar to isolate their trail &amp; live telemetry</span>
        )}
        <span className="text-[#6B7280]">
          Frame Voronoi A {activeFrame.voronoi.team_a_pct.toFixed(1)}% · B{" "}
          {activeFrame.voronoi.team_b_pct.toFixed(1)}%
        </span>
      </div>
    </section>
  );
};
