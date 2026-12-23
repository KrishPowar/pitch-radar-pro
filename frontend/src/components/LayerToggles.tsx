import React from "react";
import { RenderLayerConfig } from "../api/client";

interface LayerTogglesProps {
  layers: RenderLayerConfig;
  onChange: (next: RenderLayerConfig) => void;
}

const LAYER_OPTIONS: {
  key: keyof RenderLayerConfig;
  label: string;
  description: string;
  surface: string;
}[] = [
  {
    key: "voronoi",
    label: "Voronoi Pitch Control",
    description: "Territorial ownership shading and cell boundaries",
    surface: "Radar",
  },
  {
    key: "passing_lanes",
    label: "Passing Lanes",
    description: "Open and tight passing corridors from ball carrier",
    surface: "Radar",
  },
  {
    key: "team_hulls",
    label: "Team Compactness Hulls",
    description: "Outfield convex hull envelopes and m² area",
    surface: "Radar",
  },
  {
    key: "speed_tags",
    label: "Speed Tags",
    description: "Savitzky-Golay km/h velocity tags",
    surface: "Broadcast",
  },
  {
    key: "broadcast_ellipses",
    label: "Broadcast Ellipses",
    description: "Ground perspective rings and track IDs",
    surface: "Broadcast",
  },
  {
    key: "ball_trail",
    label: "Ball Trajectory Trail",
    description: "Cubic-interpolated multi-frame ball trail",
    surface: "Both",
  },
  {
    key: "velocity_arrows",
    label: "Velocity Vectors",
    description: "Directional sprint vectors scaled by speed",
    surface: "Both",
  },
  {
    key: "officials",
    label: "Officials (Referees)",
    description: "Neutral gray hollow diamonds (excluded from team math)",
    surface: "Both",
  },
  {
    key: "offside_line",
    label: "Offside Line",
    description: "Dynamic second-last defender hairline (analytical indicator)",
    surface: "Both",
  },
  {
    key: "tactical_zones",
    label: "18-Zone Grid",
    description: "Numbered Z1-Z18 positional zones & Zone 14 pocket",
    surface: "Radar",
  },
  {
    key: "busquets_lens",
    label: "Busquets Lens",
    description: "Cover shadows, free man between lines & passing triangles",
    surface: "Radar",
  },
];

export const LayerToggles: React.FC<LayerTogglesProps> = ({ layers, onChange }) => {
  const toggle = (key: keyof RenderLayerConfig) => {
    onChange({ ...layers, [key]: !layers[key] });
  };

  return (
    <div className="rounded-lg border border-[#23262B] bg-[#141619] p-5">
      <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-sm font-semibold text-[#F3F4F6]">Tactical Overlay Layers</h2>
          <p className="mt-0.5 text-xs text-[#9CA3AF]">
            Configure which telemetry overlays are rendered into the split-screen MP4.
          </p>
        </div>

        <div className="flex items-center gap-2 text-xs">
          <button
            type="button"
            onClick={() =>
              onChange({
                voronoi: true,
                passing_lanes: true,
                team_hulls: true,
                speed_tags: true,
                broadcast_ellipses: true,
                ball_trail: true,
                velocity_arrows: true,
                officials: false,
                offside_line: true,
                tactical_zones: true,
                busquets_lens: true,
              })
            }
            className="rounded border border-[#23262B] px-2.5 py-1 text-[#9CA3AF] transition hover:text-[#F3F4F6]"
          >
            All On
          </button>
          <button
            type="button"
            onClick={() =>
              onChange({
                voronoi: true,
                passing_lanes: false,
                team_hulls: false,
                speed_tags: false,
                broadcast_ellipses: true,
                ball_trail: true,
                velocity_arrows: false,
                officials: false,
                offside_line: false,
                tactical_zones: false,
                busquets_lens: false,
              })
            }
            className="rounded border border-[#23262B] px-2.5 py-1 text-[#9CA3AF] transition hover:text-[#F3F4F6]"
          >
            Minimal
          </button>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-px overflow-hidden rounded-md border border-[#23262B] bg-[#23262B] sm:grid-cols-2 lg:grid-cols-4">
        {LAYER_OPTIONS.map((opt) => {
          const active = layers[opt.key];
          return (
            <button
              key={opt.key}
              type="button"
              onClick={() => toggle(opt.key)}
              className="flex flex-col justify-between bg-[#0D0E10] p-4 text-left transition hover:bg-[#141619]"
            >
              <div className="flex items-center justify-between gap-2">
                <span className="font-mono text-[10px] uppercase tracking-wider text-[#6B7280]">
                  {opt.surface}
                </span>
                <span
                  className={`inline-flex h-4 w-7 items-center rounded-full p-0.5 transition-colors ${
                    active ? "bg-[#38BDF8]" : "bg-[#23262B]"
                  }`}
                >
                  <span
                    className={`h-3 w-3 rounded-full bg-[#0D0E10] transition-transform ${
                      active ? "translate-x-3" : "translate-x-0"
                    }`}
                  />
                </span>
              </div>
              <div className="mt-3">
                <div className={`text-xs font-medium ${active ? "text-[#F3F4F6]" : "text-[#6B7280]"}`}>
                  {opt.label}
                </div>
                <p className="mt-0.5 text-[11px] leading-snug text-[#6B7280]">{opt.description}</p>
              </div>
            </button>
          );
        })}
      </div>
    </div>
  );
};
