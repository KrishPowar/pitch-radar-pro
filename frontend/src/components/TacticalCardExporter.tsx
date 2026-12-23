import React, { useCallback, useEffect, useRef, useState } from "react";
import { Circle, Download, MoveUpRight, RotateCcw, Spline, Trash2, Type, X } from "lucide-react";
import { FrameTelemetry, TelemetryExport } from "../api/client";

type ToolType = "arrow" | "curve" | "ring" | "note";
type KpiPreset = "control" | "possession" | "compactness";

interface AnnotationItem {
  kind: ToolType;
  x0: number;
  y0: number;
  x1: number;
  y1: number;
  color: string;
  text?: string;
}

interface TacticalCardExporterProps {
  open: boolean;
  onClose: () => void;
  videoElement: HTMLVideoElement | null;
  telemetry: TelemetryExport;
  currentTime: number;
  matchTitle: string;
}

const CARD_W = 1920;
const CARD_H = 1080;
const HEADER_H = 74;
const FOOTER_H = 112;
const STAGE_Y = HEADER_H;
const STAGE_H = CARD_H - HEADER_H - FOOTER_H;

function sanitizeNote(input: string): string {
  return input
    .replace(/[\u0000-\u001F\u007F<>]/g, "")
    .trim()
    .slice(0, 120);
}

function drawArrowHead(
  ctx: CanvasRenderingContext2D,
  fromX: number,
  fromY: number,
  toX: number,
  toY: number,
  size: number
) {
  const angle = Math.atan2(toY - fromY, toX - fromX);
  ctx.beginPath();
  ctx.moveTo(toX, toY);
  ctx.lineTo(toX - size * Math.cos(angle - Math.PI / 6), toY - size * Math.sin(angle - Math.PI / 6));
  ctx.lineTo(toX - size * Math.cos(angle + Math.PI / 6), toY - size * Math.sin(angle + Math.PI / 6));
  ctx.closePath();
  ctx.fill();
}

function drawFallbackRadar(
  ctx: CanvasRenderingContext2D,
  frame: FrameTelemetry | null,
  pitchLen: number,
  pitchWid: number
) {
  const padX = 110;
  const padY = 54;
  const availW = CARD_W - padX * 2;
  const availH = STAGE_H - padY * 2;
  const scale = Math.min(availW / pitchLen, availH / pitchWid);
  const pw = pitchLen * scale;
  const ph = pitchWid * scale;
  const ox = (CARD_W - pw) / 2;
  const oy = STAGE_Y + (STAGE_H - ph) / 2;

  ctx.fillStyle = "#101713";
  ctx.fillRect(ox - 16, oy - 16, pw + 32, ph + 32);

  for (let i = 0; i < 10; i++) {
    ctx.fillStyle = i % 2 === 0 ? "#121D16" : "#16241B";
    ctx.fillRect(ox + (i * pw) / 10, oy, pw / 10, ph);
  }

  ctx.strokeStyle = "rgba(229,231,235,0.45)";
  ctx.lineWidth = 2;
  ctx.strokeRect(ox, oy, pw, ph);
  ctx.beginPath();
  ctx.moveTo(ox + pw / 2, oy);
  ctx.lineTo(ox + pw / 2, oy + ph);
  ctx.stroke();

  const cr = Math.min(9.15, pitchWid * 0.14) * scale;
  ctx.beginPath();
  ctx.arc(ox + pw / 2, oy + ph / 2, cr, 0, Math.PI * 2);
  ctx.stroke();

  if (frame) {
    for (const p of frame.players) {
      const px = ox + Math.max(0, Math.min(pitchLen, p.x_m)) * scale;
      const py = oy + Math.max(0, Math.min(pitchWid, p.y_m)) * scale;
      const isA = p.team === "A" || p.team === "team_a";
      ctx.fillStyle = p.role === "goalkeeper" ? "#E879F9" : isA ? "#38BDF8" : "#F97316";
      ctx.beginPath();
      ctx.arc(px, py, 14, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = "#F3F4F6";
      ctx.lineWidth = 2;
      ctx.stroke();
      ctx.fillStyle = "#0D0E10";
      ctx.font = "600 13px 'JetBrains Mono', monospace";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(String(p.jersey_number ?? p.track_id), px, py);
    }
    if (frame.ball.valid && frame.ball.x_m !== null && frame.ball.y_m !== null) {
      const bx = ox + frame.ball.x_m * scale;
      const by = oy + frame.ball.y_m * scale;
      ctx.fillStyle = "#F3F4F6";
      ctx.beginPath();
      ctx.arc(bx, by, 8, 0, Math.PI * 2);
      ctx.fill();
    }
  }
}

export const TacticalCardExporter: React.FC<TacticalCardExporterProps> = ({
  open,
  onClose,
  videoElement,
  telemetry,
  currentTime,
  matchTitle,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const snapshotRef = useRef<HTMLCanvasElement | null>(null);
  const [tool, setTool] = useState<ToolType>("curve");
  const [accentColor, setAccentColor] = useState<string>("#38BDF8");
  const [kpiPreset, setKpiPreset] = useState<KpiPreset>("control");
  const [noteInput, setNoteInput] = useState<string>("");
  const [annotations, setAnnotations] = useState<AnnotationItem[]>([]);
  const [draft, setDraft] = useState<AnnotationItem | null>(null);
  const [exportError, setExportError] = useState<string | null>(null);

  const pitchLen = telemetry.metadata.pitch_length_m || 105;
  const pitchWid = telemetry.metadata.pitch_width_m || 68;

  const nearestFrame: FrameTelemetry | null = (() => {
    if (!telemetry.frames.length) return null;
    let best = telemetry.frames[0];
    let bestDiff = Math.abs(best.timestamp_sec - currentTime);
    for (const f of telemetry.frames) {
      const d = Math.abs(f.timestamp_sec - currentTime);
      if (d < bestDiff) {
        best = f;
        bestDiff = d;
      }
    }
    return best;
  })();

  useEffect(() => {
    if (!open) return;
    setExportError(null);
    const snap = document.createElement("canvas");
    snap.width = CARD_W;
    snap.height = STAGE_H;
    const sctx = snap.getContext("2d");
    if (!sctx) return;

    sctx.fillStyle = "#0D0E10";
    sctx.fillRect(0, 0, CARD_W, STAGE_H);

    let capturedVideo = false;
    if (videoElement && videoElement.videoWidth > 0 && videoElement.videoHeight > 0) {
      try {
        const scale = Math.min(CARD_W / videoElement.videoWidth, STAGE_H / videoElement.videoHeight);
        const dw = videoElement.videoWidth * scale;
        const dh = videoElement.videoHeight * scale;
        const dx = (CARD_W - dw) / 2;
        const dy = (STAGE_H - dh) / 2;
        sctx.drawImage(videoElement, dx, dy, dw, dh);
        sctx.getImageData(0, 0, 1, 1);
        capturedVideo = true;
      } catch {
        sctx.fillStyle = "#0D0E10";
        sctx.fillRect(0, 0, CARD_W, STAGE_H);
      }
    }

    if (!capturedVideo) {
      sctx.save();
      sctx.translate(0, -STAGE_Y);
      drawFallbackRadar(sctx, nearestFrame, pitchLen, pitchWid);
      sctx.restore();
    }
    snapshotRef.current = snap;
  }, [open, videoElement, nearestFrame, pitchLen, pitchWid]);

  const redraw = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    ctx.fillStyle = "#0D0E10";
    ctx.fillRect(0, 0, CARD_W, CARD_H);

    ctx.fillStyle = "#141619";
    ctx.fillRect(0, 0, CARD_W, HEADER_H);
    ctx.fillRect(0, CARD_H - FOOTER_H, CARD_W, FOOTER_H);
    ctx.strokeStyle = "#23262B";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(0, HEADER_H);
    ctx.lineTo(CARD_W, HEADER_H);
    ctx.moveTo(0, CARD_H - FOOTER_H);
    ctx.lineTo(CARD_W, CARD_H - FOOTER_H);
    ctx.stroke();

    ctx.fillStyle = "#F3F4F6";
    ctx.font = "600 24px Inter, sans-serif";
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText(matchTitle.slice(0, 68), 44, HEADER_H / 2);

    ctx.fillStyle = "#9CA3AF";
    ctx.font = "500 20px 'JetBrains Mono', monospace";
    ctx.textAlign = "right";
    ctx.fillText(
      `t = ${currentTime.toFixed(2)}s  ·  ${pitchLen.toFixed(0)}×${pitchWid.toFixed(0)}m`,
      CARD_W - 44,
      HEADER_H / 2
    );

    if (snapshotRef.current) {
      ctx.drawImage(snapshotRef.current, 0, STAGE_Y);
    }

    const items = draft ? [...annotations, draft] : annotations;
    for (const item of items) {
      ctx.save();
      ctx.strokeStyle = item.color;
      ctx.fillStyle = item.color;
      ctx.lineWidth = 5;
      ctx.lineCap = "round";
      if (item.kind === "arrow") {
        ctx.beginPath();
        ctx.moveTo(item.x0, item.y0);
        ctx.lineTo(item.x1, item.y1);
        ctx.stroke();
        drawArrowHead(ctx, item.x0, item.y0, item.x1, item.y1, 18);
      } else if (item.kind === "curve") {
        const mx = (item.x0 + item.x1) / 2;
        const my = (item.y0 + item.y1) / 2;
        const dx = item.x1 - item.x0;
        const dy = item.y1 - item.y0;
        const cx = mx - dy * 0.24;
        const cy = my + dx * 0.24;
        ctx.beginPath();
        ctx.moveTo(item.x0, item.y0);
        ctx.quadraticCurveTo(cx, cy, item.x1, item.y1);
        ctx.stroke();
        drawArrowHead(ctx, cx, cy, item.x1, item.y1, 18);
      } else if (item.kind === "ring") {
        const r = Math.max(20, Math.hypot(item.x1 - item.x0, item.y1 - item.y0));
        ctx.beginPath();
        ctx.arc(item.x0, item.y0, r, 0, Math.PI * 2);
        ctx.stroke();
      } else if (item.kind === "note" && item.text) {
        const clean = sanitizeNote(item.text);
        if (clean) {
          ctx.font = "500 22px 'JetBrains Mono', monospace";
          const tw = ctx.measureText(clean).width;
          const bx = Math.max(24, Math.min(CARD_W - tw - 56, item.x0));
          const by = Math.max(STAGE_Y + 24, Math.min(CARD_H - FOOTER_H - 54, item.y0));
          ctx.fillStyle = "#141619";
          ctx.fillRect(bx - 12, by - 22, tw + 24, 44);
          ctx.strokeStyle = item.color;
          ctx.lineWidth = 2;
          ctx.strokeRect(bx - 12, by - 22, tw + 24, 44);
          ctx.fillStyle = "#F3F4F6";
          ctx.textAlign = "left";
          ctx.textBaseline = "middle";
          ctx.fillText(clean, bx, by);
        }
      }
      ctx.restore();
    }

    const kpiY = CARD_H - FOOTER_H / 2;
    const ta = telemetry.teams.team_a;
    const tb = telemetry.teams.team_b;
    const kpiLine =
      kpiPreset === "control"
        ? `TERRITORY A ${ta.avg_voronoi_control_pct.toFixed(1)}% / B ${tb.avg_voronoi_control_pct.toFixed(1)}%` +
          (ta.avg_xt_control_pct !== undefined
            ? `   ·   xT CONTROL A ${ta.avg_xt_control_pct.toFixed(1)}% / B ${(tb.avg_xt_control_pct ?? 50).toFixed(1)}%`
            : "")
        : kpiPreset === "possession"
        ? `POSSESSION A ${ta.possession_pct.toFixed(1)}% / B ${tb.possession_pct.toFixed(1)}%   ·   OPEN LANES A ${telemetry.passing_lanes_summary.team_a_open_lanes} / B ${telemetry.passing_lanes_summary.team_b_open_lanes}`
        : `COMPACTNESS HULL A ${ta.avg_compactness_m2 !== null ? `${ta.avg_compactness_m2.toFixed(0)} m²` : "Partial"}   ·   B ${tb.avg_compactness_m2 !== null ? `${tb.avg_compactness_m2.toFixed(0)} m²` : "Partial"}`;

    ctx.fillStyle = "#D1D5DB";
    ctx.font = "500 20px 'JetBrains Mono', monospace";
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText(kpiLine, 44, kpiY);

    ctx.fillStyle = "#6B7280";
    ctx.font = "600 22px Inter, sans-serif";
    ctx.textAlign = "right";
    ctx.fillText("PitchRadar", CARD_W - 44, kpiY);
  }, [annotations, draft, currentTime, kpiPreset, matchTitle, pitchLen, pitchWid, telemetry]);

  useEffect(() => {
    if (open) redraw();
  }, [open, redraw]);

  if (!open) return null;

  const toCanvasCoords = (e: React.MouseEvent<HTMLCanvasElement>): [number, number] => {
    const rect = e.currentTarget.getBoundingClientRect();
    return [
      ((e.clientX - rect.left) / rect.width) * CARD_W,
      ((e.clientY - rect.top) / rect.height) * CARD_H,
    ];
  };

  const handleMouseDown = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const [x, y] = toCanvasCoords(e);
    if (y < STAGE_Y || y > CARD_H - FOOTER_H) return;
    if (tool === "note") {
      const clean = sanitizeNote(noteInput);
      if (!clean) return;
      setAnnotations((prev) => [...prev, { kind: "note", x0: x, y0: y, x1: x, y1: y, color: accentColor, text: clean }]);
      setNoteInput("");
      return;
    }
    setDraft({ kind: tool, x0: x, y0: y, x1: x, y1: y, color: accentColor });
  };

  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!draft) return;
    const [x, y] = toCanvasCoords(e);
    setDraft((prev) => (prev ? { ...prev, x1: x, y1: y } : null));
  };

  const handleMouseUp = () => {
    if (!draft) return;
    const dist = Math.hypot(draft.x1 - draft.x0, draft.y1 - draft.y0);
    if (dist >= 12) {
      setAnnotations((prev) => [...prev, draft]);
    }
    setDraft(null);
  };

  const handleDownload = () => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    try {
      const dataUrl = canvas.toDataURL("image/png");
      const a = document.createElement("a");
      a.href = dataUrl;
      a.download = `pitchradar_card_${currentTime.toFixed(1)}s.png`;
      a.click();
    } catch {
      setExportError("Unable to export PNG from this browser context.");
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-4">
      <div className="w-full max-w-5xl rounded-lg border border-[#23262B] bg-[#141619] p-5">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-2 border-b border-[#23262B] pb-3">
          <div>
            <h2 className="text-sm font-semibold text-[#F3F4F6]">Export Tactical Card (1920×1080 PNG)</h2>
            <p className="mt-0.5 text-xs text-[#6B7280]">
              Drag on the frame to draw arrows/rings, or enter a plain-text note and click to place.
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close card exporter"
            className="rounded border border-[#23262B] p-1.5 text-[#9CA3AF] transition hover:text-[#F3F4F6]"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="mb-3 flex flex-wrap items-center justify-between gap-2 text-xs">
          <div className="flex flex-wrap items-center gap-1.5">
            {(
              [
                { id: "arrow", label: "Straight", Icon: MoveUpRight },
                { id: "curve", label: "Curved Pass", Icon: Spline },
                { id: "ring", label: "Highlight Ring", Icon: Circle },
                { id: "note", label: "Text Note", Icon: Type },
              ] as const
            ).map(({ id, label, Icon }) => (
              <button
                key={id}
                type="button"
                onClick={() => setTool(id)}
                className={`inline-flex items-center gap-1.5 rounded border px-2.5 py-1 font-medium transition ${
                  tool === id
                    ? "border-[#38BDF8] bg-[#0D0E10] text-[#F3F4F6]"
                    : "border-[#23262B] bg-[#0D0E10] text-[#9CA3AF] hover:text-[#F3F4F6]"
                }`}
              >
                <Icon className="h-3.5 w-3.5" />
                {label}
              </button>
            ))}

            <div className="ml-1 flex items-center gap-1.5 border-l border-[#23262B] pl-2.5">
              {["#38BDF8", "#F97316", "#22C55E", "#F3F4F6"].map((col) => (
                <button
                  key={col}
                  type="button"
                  aria-label={`Color ${col}`}
                  onClick={() => setAccentColor(col)}
                  style={{ backgroundColor: col }}
                  className={`h-4 w-4 rounded-full border ${
                    accentColor === col ? "border-white scale-110" : "border-[#23262B]"
                  }`}
                />
              ))}
            </div>
          </div>

          <div className="flex items-center gap-1.5">
            <select
              value={kpiPreset}
              onChange={(e) => setKpiPreset(e.target.value as KpiPreset)}
              className="rounded border border-[#23262B] bg-[#0D0E10] px-2 py-1 font-mono text-[11px] text-[#D1D5DB]"
            >
              <option value="control">KPI: Territory &amp; xT</option>
              <option value="possession">KPI: Possession &amp; Lanes</option>
              <option value="compactness">KPI: Compactness Hulls</option>
            </select>
            <button
              type="button"
              onClick={() => setAnnotations((prev) => prev.slice(0, -1))}
              disabled={annotations.length === 0}
              className="inline-flex items-center gap-1 rounded border border-[#23262B] bg-[#0D0E10] px-2.5 py-1 text-[#9CA3AF] hover:text-[#F3F4F6] disabled:opacity-40"
            >
              <RotateCcw className="h-3 w-3" />
              Undo
            </button>
            <button
              type="button"
              onClick={() => setAnnotations([])}
              disabled={annotations.length === 0}
              className="inline-flex items-center gap-1 rounded border border-[#23262B] bg-[#0D0E10] px-2.5 py-1 text-[#9CA3AF] hover:text-[#F3F4F6] disabled:opacity-40"
            >
              <Trash2 className="h-3 w-3" />
              Clear
            </button>
          </div>
        </div>

        {tool === "note" && (
          <div className="mb-3 flex items-center gap-2">
            <input
              type="text"
              maxLength={120}
              value={noteInput}
              onChange={(e) => setNoteInput(e.target.value)}
              placeholder="Type plain-text tactical note, then click on the frame to place..."
              className="w-full rounded border border-[#23262B] bg-[#0D0E10] px-3 py-1.5 font-mono text-xs text-[#F3F4F6] placeholder-[#6B7280] focus:border-[#38BDF8] focus:outline-none"
            />
          </div>
        )}

        <div className="overflow-hidden rounded border border-[#23262B] bg-[#0D0E10]">
          <canvas
            ref={canvasRef}
            width={CARD_W}
            height={CARD_H}
            onMouseDown={handleMouseDown}
            onMouseMove={handleMouseMove}
            onMouseUp={handleMouseUp}
            onMouseLeave={handleMouseUp}
            className="block h-auto w-full cursor-crosshair"
          />
        </div>

        {exportError && (
          <p className="mt-2 font-mono text-xs text-red-400">{exportError}</p>
        )}

        <div className="mt-4 flex items-center justify-end gap-2">
          <button
            type="button"
            onClick={onClose}
            className="rounded-md border border-[#23262B] px-3.5 py-1.5 text-xs font-medium text-[#9CA3AF] hover:text-[#F3F4F6]"
          >
            Cancel
          </button>
          <button
            type="button"
            onClick={handleDownload}
            className="inline-flex items-center gap-1.5 rounded-md bg-[#F3F4F6] px-4 py-1.5 text-xs font-semibold text-[#0D0E10] transition hover:bg-white"
          >
            <Download className="h-3.5 w-3.5" />
            Download 1920×1080 PNG
          </button>
        </div>
      </div>
    </div>
  );
};
