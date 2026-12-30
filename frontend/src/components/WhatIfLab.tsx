import React, { useEffect, useMemo, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Play, Plus, RotateCcw, Trash2 } from "lucide-react";
import {
  EvolutionCatalog,
  WhatIfPreset,
  WhatIfSimulationResult,
  WhatIfSwapInput,
  fetchEvolutionCatalog,
  runWhatIfSimulationApi,
} from "../api/client";
import { COL_EDGES_NORM, ROW_EDGES_NORM } from "../utils/busquetsZones";
import { DEFAULT_WHAT_IF_PRESETS, runClientWhatIfSimulation } from "../utils/whatIfEngine";

interface WhatIfLabProps {
  backendOnline: boolean;
}

const TEAM_A_COLOR = "#38BDF8";
const TEAM_B_COLOR = "#F97316";
const EMERALD = "#22C55E";

export const WhatIfLab: React.FC<WhatIfLabProps> = ({ backendOnline }) => {
  const [catalog, setCatalog] = useState<EvolutionCatalog | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [baseTeamId, setBaseTeamId] = useState<string>("argentina_2022");
  const [opponentId, setOpponentId] = useState<string>("spain_2024");
  const [swaps, setSwaps] = useState<WhatIfSwapInput[]>([
    { slot_role: "RW", player_dna_id: "dybala_2026" },
  ]);
  const [lineShiftM, setLineShiftM] = useState<number>(1.5);
  const [pressIntensity, setPressIntensity] = useState<number>(1.05);
  const [simResult, setSimResult] = useState<WhatIfSimulationResult | null>(null);
  const [simRunning, setSimRunning] = useState(false);
  const [replayStep, setReplayStep] = useState<number>(3);
  const [isPlayingReplay, setIsPlayingReplay] = useState<boolean>(false);

  useEffect(() => {
    let alive = true;
    setLoading(true);
    fetchEvolutionCatalog(backendOnline)
      .then((cat) => {
        if (alive) setCatalog(cat);
      })
      .catch((err) => {
        if (alive) setError(err instanceof Error ? err.message : "Failed to load What-If Lab.");
      })
      .finally(() => {
        if (alive) setLoading(false);
      });
    return () => {
      alive = false;
    };
  }, [backendOnline]);

  useEffect(() => {
    if (!catalog) return;
    let alive = true;
    const payload = {
      base_team_id: baseTeamId,
      opponent_id: opponentId,
      swaps,
      line_shift_m: lineShiftM,
      press_intensity: pressIntensity,
      n_rollouts: 500,
    };

    const localRes = runClientWhatIfSimulation(catalog, payload);
    setSimResult(localRes);

    if (backendOnline) {
      setSimRunning(true);
      runWhatIfSimulationApi(payload)
        .then((apiRes) => {
          if (alive) setSimResult(apiRes);
        })
        .catch(() => {
          // Keep instant client-side simulation result cleanly
        })
        .finally(() => {
          if (alive) setSimRunning(false);
        });
    }
    return () => {
      alive = false;
    };
  }, [catalog, backendOnline, baseTeamId, opponentId, swaps, lineShiftM, pressIntensity]);

  useEffect(() => {
    if (!isPlayingReplay) return;
    const timer = window.setInterval(() => {
      setReplayStep((prev) => {
        if (prev >= 3) {
          setIsPlayingReplay(false);
          return 3;
        }
        return prev + 1;
      });
    }, 850);
    return () => window.clearInterval(timer);
  }, [isPlayingReplay]);

  const presets: WhatIfPreset[] = useMemo(
    () => catalog?.what_if_presets ?? DEFAULT_WHAT_IF_PRESETS,
    [catalog]
  );

  const selectedDynasty = useMemo(
    () => catalog?.dynasties.find((d) => d.id === baseTeamId) ?? catalog?.dynasties[0] ?? null,
    [catalog, baseTeamId]
  );

  const availableSlots = useMemo(() => {
    if (!selectedDynasty) return ["RW", "AM", "DM", "ST"];
    return selectedDynasty.phases.mid_block.slice(1).map((p) => p.role);
  }, [selectedDynasty]);

  const applyPreset = (p: WhatIfPreset) => {
    setBaseTeamId(p.base_team_id);
    setOpponentId(p.opponent_id);
    setSwaps(p.swaps);
    setLineShiftM(p.line_shift_m);
    setPressIntensity(p.press_intensity);
    setReplayStep(0);
    setIsPlayingReplay(true);
  };

  const chartData = useMemo(() => {
    if (!simResult) return [];
    return [
      {
        metric: "xT ×100",
        Baseline: Number((simResult.baseline.xt_per_10_poss * 100).toFixed(1)),
        Counterfactual: Number((simResult.counterfactual.xt_per_10_poss * 100).toFixed(1)),
      },
      {
        metric: "Zone 14 %",
        Baseline: simResult.baseline.zone14_entry_pct,
        Counterfactual: simResult.counterfactual.zone14_entry_pct,
      },
      {
        metric: "Half-Space %",
        Baseline: simResult.baseline.half_space_pct,
        Counterfactual: simResult.counterfactual.half_space_pct,
      },
      {
        metric: "Retention %",
        Baseline: simResult.baseline.press_retention_pct,
        Counterfactual: simResult.counterfactual.press_retention_pct,
      },
    ];
  }, [simResult]);

  if (loading) {
    return (
      <div className="rounded-lg border border-[#23262B] bg-[#141619] p-12 text-center font-mono text-xs text-[#6B7280]">
        Initializing Counterfactual What-If Lab...
      </div>
    );
  }

  if (error || !catalog || !simResult) {
    return (
      <div className="rounded-lg border border-[#23262B] bg-[#141619] p-8 text-center text-xs text-red-300">
        {error ?? "What-If Lab unavailable."}
      </div>
    );
  }

  const cfPath = simResult.replay.counterfactual_ball_path;
  const basePath = simResult.replay.baseline_ball_path;
  const visibleCfPath = cfPath.slice(0, Math.max(1, Math.min(cfPath.length, replayStep + 1)));
  const visibleBasePath = basePath.slice(0, Math.max(1, Math.min(basePath.length, replayStep + 1)));
  const cfBall = visibleCfPath[visibleCfPath.length - 1] ?? [52.5, 34];

  return (
    <div className="space-y-8">
      {/* Header */}
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-[#23262B] pb-5">
        <div>
          <div className="font-mono text-[11px] uppercase tracking-wider text-[#22C55E]">
            v4.0 · Counterfactual &amp; Fantasy XI Simulation Lab
          </div>
          <h1 className="mt-1 text-xl font-semibold tracking-tight text-[#F3F4F6] sm:text-2xl">
            What-If Matchup &amp; Player DNA Rollout Engine
          </h1>
          <p className="mt-1 text-xs text-[#9CA3AF]">
            Swap time-stamped Player DNA profiles into any tactical system and run 500 paired Monte Carlo possession rollouts over xT, press resistance &amp; defender gravity.
          </p>
        </div>
        <span className="rounded border border-[#23262B] bg-[#141619] px-2.5 py-1 font-mono text-[11px] tabular-nums text-[#9CA3AF]">
          {simRunning ? "Syncing API..." : `${simResult.n_rollouts} Paired Rollouts · Seeded`}
        </span>
      </div>

      {/* Featured Scenarios */}
      <section className="grid grid-cols-1 gap-2.5 sm:grid-cols-2 lg:grid-cols-4">
        {presets.map((p) => {
          const isActive =
            p.base_team_id === baseTeamId &&
            p.opponent_id === opponentId &&
            p.swaps[0]?.player_dna_id === swaps[0]?.player_dna_id;
          return (
            <button
              key={p.id}
              type="button"
              onClick={() => applyPreset(p)}
              className={`rounded-md border p-3.5 text-left transition ${
                isActive
                  ? "border-[#22C55E]/60 bg-[#141619]"
                  : "border-[#23262B] bg-[#141619] hover:border-[#353A42]"
              }`}
            >
              <div className="font-mono text-[10px] uppercase tracking-wider text-[#22C55E]">
                Scenario Preset
              </div>
              <div className="mt-1 text-xs font-semibold text-[#F3F4F6]">{p.title}</div>
              <p className="mt-1 text-[11px] leading-snug text-[#6B7280]">{p.subtitle}</p>
            </button>
          );
        })}
      </section>

      {/* Main Lab Grid: Controls + Animated Counterfactual Pitch */}
      <section className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Left: Fantasy XI Builder & Tactical Modifiers */}
        <div className="space-y-4 rounded-lg border border-[#23262B] bg-[#141619] p-5 lg:col-span-5">
          <div>
            <h2 className="text-sm font-semibold text-[#F3F4F6]">Matchup &amp; Fantasy XI Swaps</h2>
            <p className="mt-0.5 text-xs text-[#6B7280]">
              Every inserted player uses strictly time-stamped real-game tendencies up to their cutoff date
            </p>
          </div>

          <div className="grid grid-cols-2 gap-2.5">
            <div>
              <label className="block font-mono text-[10px] uppercase text-[#6B7280]">Your System</label>
              <select
                value={baseTeamId}
                onChange={(e) => setBaseTeamId(e.target.value)}
                className="mt-1 w-full rounded border border-[#23262B] bg-[#0D0E10] px-2.5 py-1.5 font-mono text-xs text-[#38BDF8] focus:outline-none"
              >
                {catalog.dynasties.map((d) => (
                  <option key={d.id} value={d.id}>
                    {d.short_name}
                  </option>
                ))}
              </select>
            </div>
            <div>
              <label className="block font-mono text-[10px] uppercase text-[#6B7280]">Opponent Press</label>
              <select
                value={opponentId}
                onChange={(e) => setOpponentId(e.target.value)}
                className="mt-1 w-full rounded border border-[#23262B] bg-[#0D0E10] px-2.5 py-1.5 font-mono text-xs text-[#F97316] focus:outline-none"
              >
                {catalog.dynasties.map((d) => (
                  <option key={d.id} value={d.id}>
                    {d.short_name} (PPDA {d.metrics.ppda})
                  </option>
                ))}
              </select>
            </div>
          </div>

          {/* Player Swaps (Up to 3) */}
          <div className="space-y-2 border-t border-[#23262B] pt-3">
            <div className="flex items-center justify-between">
              <span className="font-mono text-[10px] uppercase tracking-wider text-[#9CA3AF]">
                Inserted Player DNA ({swaps.length}/3)
              </span>
              {swaps.length < 3 && (
                <button
                  type="button"
                  onClick={() =>
                    setSwaps((prev) => [
                      ...prev,
                      {
                        slot_role: availableSlots[prev.length % availableSlots.length] ?? "CM",
                        player_dna_id: catalog.player_dna[(prev.length + 3) % catalog.player_dna.length].id,
                      },
                    ])
                  }
                  className="inline-flex items-center gap-1 rounded border border-[#23262B] bg-[#0D0E10] px-2 py-0.5 font-mono text-[10px] text-[#F3F4F6] hover:border-[#353A42]"
                >
                  <Plus className="h-3 w-3" /> Add Swap
                </button>
              )}
            </div>

            {swaps.length === 0 ? (
              <div className="rounded border border-dashed border-[#23262B] bg-[#0D0E10] py-4 text-center font-mono text-[11px] text-[#6B7280]">
                No swaps active — running baseline tactical system
              </div>
            ) : (
              swaps.map((sw, idx) => (
                <div
                  key={idx}
                  className="flex items-center gap-2 rounded border border-[#23262B] bg-[#0D0E10] p-2"
                >
                  <select
                    value={sw.slot_role}
                    onChange={(e) =>
                      setSwaps((prev) =>
                        prev.map((item, i) => (i === idx ? { ...item, slot_role: e.target.value } : item))
                      )
                    }
                    className="w-16 rounded border border-[#23262B] bg-[#141619] px-1.5 py-1 font-mono text-[11px] text-[#9CA3AF]"
                  >
                    {availableSlots.map((slot) => (
                      <option key={slot} value={slot}>
                        {slot}
                      </option>
                    ))}
                  </select>
                  <select
                    value={sw.player_dna_id}
                    onChange={(e) =>
                      setSwaps((prev) =>
                        prev.map((item, i) => (i === idx ? { ...item, player_dna_id: e.target.value } : item))
                      )
                    }
                    className="flex-1 rounded border border-[#23262B] bg-[#141619] px-2 py-1 font-mono text-[11px] text-[#22C55E]"
                  >
                    {catalog.player_dna.map((dna) => (
                      <option key={dna.id} value={dna.id}>
                        {dna.name} ({dna.as_of_date})
                      </option>
                    ))}
                  </select>
                  <button
                    type="button"
                    onClick={() => setSwaps((prev) => prev.filter((_, i) => i !== idx))}
                    className="p-1 text-[#6B7280] hover:text-red-400"
                    title="Remove swap"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </div>
              ))
            )}
          </div>

          {/* Tactical Modifiers */}
          <div className="space-y-3 border-t border-[#23262B] pt-3 font-mono text-[11px] tabular-nums">
            <div>
              <div className="flex justify-between text-[#9CA3AF]">
                <span>Defensive Line Shift</span>
                <span className="text-[#F3F4F6]">
                  {lineShiftM >= 0 ? "+" : ""}
                  {lineShiftM.toFixed(1)} m
                </span>
              </div>
              <input
                type="range"
                min={-6}
                max={6}
                step={0.5}
                value={lineShiftM}
                onChange={(e) => setLineShiftM(Number(e.target.value))}
                className="mt-1 w-full accent-[#38BDF8]"
              />
            </div>

            <div>
              <div className="flex justify-between text-[#9CA3AF]">
                <span>Counter-Press Intensity</span>
                <span className="text-[#F3F4F6]">{pressIntensity.toFixed(2)}×</span>
              </div>
              <input
                type="range"
                min={0.7}
                max={1.3}
                step={0.05}
                value={pressIntensity}
                onChange={(e) => setPressIntensity(Number(e.target.value))}
                className="mt-1 w-full accent-[#22C55E]"
              />
            </div>
          </div>

          {/* Plain-English Counterfactual Report */}
          <div className="rounded-md border border-[#23262B] bg-[#0D0E10] p-3">
            <div className="font-mono text-[10px] uppercase tracking-wider text-[#22C55E]">
              Counterfactual Takeaways
            </div>
            <ul className="mt-2 space-y-1.5 text-[11px] leading-relaxed text-[#D1D5DB]">
              {simResult.tactical_report.map((note, idx) => (
                <li key={idx}>• {note}</li>
              ))}
            </ul>
          </div>
        </div>

        {/* Right: Animated 2D Counterfactual Pitch */}
        <div className="flex flex-col justify-between rounded-lg border border-[#23262B] bg-[#141619] p-5 lg:col-span-7">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-sm font-semibold text-[#F3F4F6]">
                Counterfactual 2D Rollout &amp; Defender Gravity
              </h2>
              <p className="mt-0.5 font-mono text-[11px] text-[#6B7280]">
                {simResult.base_team.short_name} vs {simResult.opponent.short_name} · Solid emerald = What-If sequence · Dashed gray = Baseline
              </p>
            </div>
            <div className="flex items-center gap-1.5 font-mono text-[11px]">
              <button
                type="button"
                onClick={() => {
                  setReplayStep(0);
                  setIsPlayingReplay(true);
                }}
                className="inline-flex items-center gap-1 rounded border border-[#22C55E]/50 bg-[#22C55E]/10 px-2.5 py-1 text-[#22C55E] hover:bg-[#22C55E]/20"
              >
                <Play className="h-3 w-3" /> Replay Rollout
              </button>
              <button
                type="button"
                onClick={() => {
                  setIsPlayingReplay(false);
                  setReplayStep(3);
                }}
                className="rounded border border-[#23262B] bg-[#0D0E10] p-1 text-[#9CA3AF] hover:text-[#F3F4F6]"
                title="Show full sequence"
              >
                <RotateCcw className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>

          <div className="relative overflow-hidden rounded-md border border-[#23262B] bg-[#101713]">
            <div className="relative w-full" style={{ aspectRatio: "105 / 68" }}>
              <svg viewBox="0 0 105 68" className="absolute inset-0 h-full w-full">
                {Array.from({ length: 12 }).map((_, i) => (
                  <rect
                    key={i}
                    x={i * (105 / 12)}
                    y={0}
                    width={105 / 12 + 0.05}
                    height={68}
                    fill={i % 2 === 0 ? "#111A14" : "#141F18"}
                  />
                ))}

                {/* Subtle 18-Zone Grid + Zone 14 Highlight */}
                {COL_EDGES_NORM.slice(1, -1).map((f, i) => (
                  <line
                    key={`vc-${i}`}
                    x1={f * 105}
                    y1={0}
                    x2={f * 105}
                    y2={68}
                    stroke="rgba(229,231,235,0.12)"
                    strokeWidth={0.2}
                    strokeDasharray="1.2 1.4"
                  />
                ))}
                {ROW_EDGES_NORM.slice(1, -1).map((f, i) => (
                  <line
                    key={`hr-${i}`}
                    x1={0}
                    y1={f * 68}
                    x2={105}
                    y2={f * 68}
                    stroke="rgba(229,231,235,0.12)"
                    strokeWidth={0.2}
                    strokeDasharray="1.2 1.4"
                  />
                ))}
                <rect
                  x={COL_EDGES_NORM[4] * 105}
                  y={ROW_EDGES_NORM[1] * 68}
                  width={(COL_EDGES_NORM[5] - COL_EDGES_NORM[4]) * 105}
                  height={(ROW_EDGES_NORM[2] - ROW_EDGES_NORM[1]) * 68}
                  fill="rgba(34,197,94,0.08)"
                />
                <text
                  x={0.5 * (COL_EDGES_NORM[4] + COL_EDGES_NORM[5]) * 105}
                  y={34}
                  textAnchor="middle"
                  dominantBaseline="central"
                  fill="rgba(34,197,94,0.45)"
                  fontSize={2.2}
                  fontWeight="700"
                  fontFamily="JetBrains Mono, monospace"
                >
                  Z14
                </text>

                <g stroke="rgba(229,231,235,0.34)" strokeWidth={0.32} fill="none">
                  <rect x={0.4} y={0.4} width={104.2} height={67.2} />
                  <line x1={52.5} y1={0.4} x2={52.5} y2={67.6} />
                  <circle cx={52.5} cy={34} r={9.15} />
                  <rect x={0.4} y={13.84} width={16.5} height={40.32} />
                  <rect x={88.1} y={13.84} width={16.5} height={40.32} />
                </g>

                {/* Baseline ball path (dashed muted gray) */}
                {visibleBasePath.length >= 2 && (
                  <polyline
                    points={visibleBasePath.map(([x, y]) => `${x},${y}`).join(" ")}
                    fill="none"
                    stroke="#9CA3AF"
                    strokeOpacity={0.55}
                    strokeWidth={0.48}
                    strokeDasharray="1.5 1.2"
                  />
                )}

                {/* Counterfactual ball path (solid emerald) */}
                {visibleCfPath.length >= 2 && (
                  <polyline
                    points={visibleCfPath.map(([x, y]) => `${x},${y}`).join(" ")}
                    fill="none"
                    stroke={EMERALD}
                    strokeOpacity={0.92}
                    strokeWidth={0.7}
                  />
                )}

                {/* Gravity Rings & Dragged Opponent Vectors */}
                {simResult.replay.swapped_markers.map((m, idx) => (
                  <g key={`grav-${idx}`}>
                    <circle
                      cx={m.new_xy[0]}
                      cy={m.new_xy[1]}
                      r={m.gravity_m * 2.2}
                      fill="rgba(34,197,94,0.10)"
                      stroke={EMERALD}
                      strokeOpacity={0.55}
                      strokeWidth={0.3}
                      strokeDasharray="1.2 1.0"
                    />
                    <line
                      x1={m.orig_xy[0]}
                      y1={m.orig_xy[1]}
                      x2={m.new_xy[0]}
                      y2={m.new_xy[1]}
                      stroke={TEAM_A_COLOR}
                      strokeOpacity={0.5}
                      strokeWidth={0.3}
                      strokeDasharray="0.9 0.9"
                    />
                  </g>
                ))}

                {simResult.replay.dragged_defenders.map((d, idx) => (
                  <g key={`drag-${idx}`}>
                    <line
                      x1={d.from_xy[0]}
                      y1={d.from_xy[1]}
                      x2={d.to_xy[0]}
                      y2={d.to_xy[1]}
                      stroke={TEAM_B_COLOR}
                      strokeWidth={0.5}
                      strokeDasharray="1.1 0.8"
                    />
                    <text
                      x={d.to_xy[0]}
                      y={Math.max(3, d.to_xy[1] - 2.6)}
                      textAnchor="middle"
                      fill={TEAM_B_COLOR}
                      fontSize={1.65}
                      fontFamily="JetBrains Mono, monospace"
                    >
                      PULLED +{d.pull_m}m
                    </text>
                  </g>
                ))}

                {/* Opponent Players */}
                {simResult.replay.opponent_players.map((p, idx) => (
                  <g key={`opp-${idx}`}>
                    <circle cx={p.x_m} cy={p.y_m} r={1.6} fill="#0D0E10" stroke={TEAM_B_COLOR} strokeWidth={0.48} />
                    <text
                      x={p.x_m}
                      y={p.y_m}
                      textAnchor="middle"
                      dominantBaseline="central"
                      fill={TEAM_B_COLOR}
                      fontSize={1.1}
                      fontFamily="JetBrains Mono, monospace"
                    >
                      {p.role.slice(0, 3)}
                    </text>
                  </g>
                ))}

                {/* Your Fantasy XI */}
                {simResult.replay.team_players.map((p, idx) => (
                  <g key={`tm-${idx}`}>
                    {p.swapped && (
                      <circle cx={p.x_m} cy={p.y_m} r={2.65} fill="none" stroke={EMERALD} strokeWidth={0.45} />
                    )}
                    <circle
                      cx={p.x_m}
                      cy={p.y_m}
                      r={1.75}
                      fill={p.swapped ? EMERALD : TEAM_A_COLOR}
                      stroke="#0D0E10"
                      strokeWidth={0.32}
                    />
                    <text
                      x={p.x_m}
                      y={p.y_m}
                      textAnchor="middle"
                      dominantBaseline="central"
                      fill="#0D0E10"
                      fontSize={1.15}
                      fontWeight="800"
                      fontFamily="JetBrains Mono, monospace"
                    >
                      {p.role.slice(0, 3)}
                    </text>
                    {p.swapped && (
                      <text
                        x={p.x_m}
                        y={Math.min(66, p.y_m + 3.8)}
                        textAnchor="middle"
                        fill={EMERALD}
                        fontSize={1.75}
                        fontWeight="700"
                        fontFamily="JetBrains Mono, monospace"
                      >
                        {p.role}
                      </text>
                    )}
                  </g>
                ))}

                {/* Live Rollout Ball Token */}
                <circle
                  cx={cfBall[0]}
                  cy={cfBall[1]}
                  r={1.05}
                  fill="#F3F4F6"
                  stroke="#0D0E10"
                  strokeWidth={0.35}
                />
              </svg>
            </div>
          </div>

          {/* 4-Column Causal Delta Strip */}
          <div className="mt-4 grid grid-cols-2 gap-2.5 font-mono tabular-nums sm:grid-cols-4">
            {[
              {
                label: "Eval Bar Shift",
                val: `${simResult.deltas.eval_delta >= 0 ? "+" : ""}${simResult.deltas.eval_delta.toFixed(2)}`,
                pos: simResult.deltas.eval_delta >= 0,
              },
              {
                label: "Win Prob Delta",
                val: `${simResult.deltas.win_prob_delta_pct >= 0 ? "+" : ""}${simResult.deltas.win_prob_delta_pct.toFixed(1)}%`,
                pos: simResult.deltas.win_prob_delta_pct >= 0,
              },
              {
                label: "xT / 10 Poss",
                val: `${simResult.deltas.xt_per_10_poss >= 0 ? "+" : ""}${simResult.deltas.xt_per_10_poss.toFixed(3)}`,
                pos: simResult.deltas.xt_per_10_poss >= 0,
              },
              {
                label: "Zone 14 Entries",
                val: `${simResult.deltas.zone14_entry_pct >= 0 ? "+" : ""}${simResult.deltas.zone14_entry_pct.toFixed(1)}%`,
                pos: simResult.deltas.zone14_entry_pct >= 0,
              },
            ].map((k) => (
              <div key={k.label} className="rounded border border-[#23262B] bg-[#0D0E10] px-3 py-2">
                <div className="text-[10px] uppercase text-[#6B7280]">{k.label}</div>
                <div className={`mt-1 text-base font-semibold ${k.pos ? "text-[#22C55E]" : "text-[#F97316]"}`}>
                  {k.val}
                </div>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* Bottom Comparison Chart: Baseline vs Counterfactual across 500 rollouts */}
      <section className="rounded-lg border border-[#23262B] bg-[#141619] p-5">
        <div className="mb-3 flex flex-wrap items-baseline justify-between gap-2">
          <div>
            <h2 className="text-sm font-semibold text-[#F3F4F6]">
              Baseline vs. Counterfactual Distribution ({simResult.n_rollouts} Paired Rollouts)
            </h2>
            <p className="mt-0.5 text-xs text-[#6B7280]">
              Paired random seeds isolate the exact causal lift of the inserted Player DNA &amp; tactical overrides
            </p>
          </div>
          <div className="flex items-center gap-4 font-mono text-[11px]">
            <span className="flex items-center gap-1.5 text-[#9CA3AF]">
              <span className="h-2 w-2 rounded-sm bg-[#6B7280]" />
              Baseline ({simResult.base_team.short_name})
            </span>
            <span className="flex items-center gap-1.5 text-[#22C55E]">
              <span className="h-2 w-2 rounded-sm bg-[#22C55E]" />
              Counterfactual What-If
            </span>
          </div>
        </div>

        <div className="h-52 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={chartData} margin={{ top: 8, right: 12, left: -12, bottom: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1F2228" vertical={false} />
              <XAxis
                dataKey="metric"
                stroke="#6B7280"
                tickLine={false}
                axisLine={{ stroke: "#23262B" }}
                tick={{ fontSize: 11, fontFamily: "JetBrains Mono, monospace" }}
              />
              <YAxis
                stroke="#6B7280"
                tickLine={false}
                axisLine={false}
                tick={{ fontSize: 10, fontFamily: "JetBrains Mono, monospace" }}
              />
              <Tooltip
                contentStyle={{
                  backgroundColor: "#0D0E10",
                  borderColor: "#23262B",
                  fontSize: "11px",
                  fontFamily: "JetBrains Mono, monospace",
                }}
              />
              <Bar dataKey="Baseline" fill="#4B5563" radius={[3, 3, 0, 0]} isAnimationActive={false} />
              <Bar dataKey="Counterfactual" fill={EMERALD} radius={[3, 3, 0, 0]} isAnimationActive={false} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </section>
    </div>
  );
};
