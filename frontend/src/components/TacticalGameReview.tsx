import React, { useState } from "react";
import {
  Area,
  AreaChart,
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { GameReviewReport, GradedPlay, PlayGrade } from "../api/client";

interface TacticalGameReviewProps {
  review: GameReviewReport;
  currentTime: number;
  selectedPlayId: string | null;
  onSelectPlay: (play: GradedPlay | null) => void;
  onSeek: (timestampSec: number) => void;
}

type ReviewTab = "plays" | "dominoes" | "impact" | "tempo";

const TEAM_A_COLOR = "#38BDF8";
const TEAM_B_COLOR = "#F97316";

export const GRADE_STYLE: Record<
  PlayGrade,
  { label: string; symbol: string; color: string; bg: string; border: string }
> = {
  brilliant: {
    label: "Brilliant",
    symbol: "!!",
    color: "#22D3EE",
    bg: "rgba(34,211,238,0.12)",
    border: "rgba(34,211,238,0.45)",
  },
  best: {
    label: "Best",
    symbol: "!",
    color: "#22C55E",
    bg: "rgba(34,197,94,0.12)",
    border: "rgba(34,197,94,0.45)",
  },
  good: {
    label: "Good",
    symbol: "✓",
    color: "#9CA3AF",
    bg: "rgba(156,163,175,0.10)",
    border: "rgba(156,163,175,0.32)",
  },
  inaccuracy: {
    label: "Inaccuracy",
    symbol: "?!",
    color: "#F59E0B",
    bg: "rgba(245,158,11,0.12)",
    border: "rgba(245,158,11,0.42)",
  },
  mistake: {
    label: "Mistake",
    symbol: "?",
    color: "#F97316",
    bg: "rgba(249,115,22,0.12)",
    border: "rgba(249,115,22,0.45)",
  },
  blunder: {
    label: "Blunder",
    symbol: "??",
    color: "#EF4444",
    bg: "rgba(239,68,68,0.12)",
    border: "rgba(239,68,68,0.45)",
  },
};

const GRADE_ORDER: PlayGrade[] = ["brilliant", "best", "good", "inaccuracy", "mistake", "blunder"];

export const TacticalGameReview: React.FC<TacticalGameReviewProps> = ({
  review,
  currentTime,
  selectedPlayId,
  onSelectPlay,
  onSeek,
}) => {
  const [activeTab, setActiveTab] = useState<ReviewTab>("plays");
  const [teamFilter, setTeamFilter] = useState<"all" | "A" | "B">("all");

  const filteredPlays = review.graded_plays.filter(
    (p) => teamFilter === "all" || p.team === teamFilter
  );

  return (
    <section className="rounded-lg border border-[#23262B] bg-[#141619] p-5">
      <div className="flex flex-wrap items-start justify-between gap-4 border-b border-[#23262B] pb-4">
        <div>
          <div className="flex items-center gap-2.5">
            <h2 className="text-sm font-semibold text-[#F3F4F6]">
              Tactical Game Review
            </h2>
            <span className="rounded border border-[#23262B] bg-[#0D0E10] px-2 py-0.5 font-mono text-[10px] uppercase tracking-wider text-[#9CA3AF]">
              Move Grading &amp; Domino Effects
            </span>
          </div>
          <p className="mt-1 text-xs text-[#6B7280]">
            Every pass, progressive carry, and turnover graded against the optimal Busquets Free-Man engine line
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-4 font-mono tabular-nums">
          <div className="rounded-md border border-[#23262B] bg-[#0D0E10] px-3 py-1.5">
            <div className="text-[10px] uppercase tracking-wider text-[#6B7280]">Team A Accuracy</div>
            <div className="mt-0.5 flex items-baseline gap-2">
              <span className="text-base font-semibold text-[#38BDF8]">
                {review.team_a.accuracy_pct.toFixed(1)}%
              </span>
              <span className="text-[10px] text-[#6B7280]">
                {review.team_a.total_graded} graded
              </span>
            </div>
          </div>

          <div className="rounded-md border border-[#23262B] bg-[#0D0E10] px-3 py-1.5">
            <div className="text-[10px] uppercase tracking-wider text-[#6B7280]">Team B Accuracy</div>
            <div className="mt-0.5 flex items-baseline gap-2">
              <span className="text-base font-semibold text-[#F97316]">
                {review.team_b.accuracy_pct.toFixed(1)}%
              </span>
              <span className="text-[10px] text-[#6B7280]">
                {review.team_b.total_graded} graded
              </span>
            </div>
          </div>
        </div>
      </div>

      {/* Grade distribution strip + sub-navigation */}
      <div className="mt-3.5 flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-1.5 font-mono text-[11px] tabular-nums">
          {GRADE_ORDER.map((g) => {
            const st = GRADE_STYLE[g];
            const total = (review.team_a.counts[g] ?? 0) + (review.team_b.counts[g] ?? 0);
            return (
              <span
                key={g}
                className="inline-flex items-center gap-1.5 rounded border px-2 py-0.5"
                style={{
                  borderColor: total > 0 ? st.border : "#23262B",
                  backgroundColor: total > 0 ? st.bg : "#0D0E10",
                  color: total > 0 ? st.color : "#6B7280",
                }}
              >
                <span className="font-bold">{st.symbol}</span>
                <span>{st.label}</span>
                <span className="text-[#F3F4F6]">{total}</span>
              </span>
            );
          })}
        </div>

        <div className="inline-flex rounded-md border border-[#23262B] bg-[#0D0E10] p-0.5 font-mono text-[11px]">
          {(
            [
              { id: "plays", label: `Graded Plays (${review.graded_plays.length})` },
              { id: "dominoes", label: `Domino Chains (${review.domino_chains.length})` },
              { id: "impact", label: "Player Impact" },
              { id: "tempo", label: "Eval & Tempo" },
            ] as const
          ).map((t) => (
            <button
              key={t.id}
              type="button"
              onClick={() => setActiveTab(t.id)}
              className={`rounded px-2.5 py-1 transition ${
                activeTab === t.id
                  ? "bg-[#23262B] text-[#F3F4F6]"
                  : "text-[#6B7280] hover:text-[#9CA3AF]"
              }`}
            >
              {t.label}
            </button>
          ))}
        </div>
      </div>

      {/* Tab 1: Graded Plays with Show Best Line */}
      {activeTab === "plays" && (
        <div className="mt-4">
          <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2 text-xs">
            <span className="text-[#6B7280]">
              Click any play to seek the Live 2D Radar and compare <span className="text-[#F3F4F6]">Actual Play</span> vs.{" "}
              <span className="text-[#22C55E]">Engine Best Line</span>
            </span>
            <div className="flex items-center gap-2">
              {selectedPlayId && (
                <button
                  type="button"
                  onClick={() => onSelectPlay(null)}
                  className="font-mono text-[11px] text-[#9CA3AF] underline hover:text-[#F3F4F6]"
                >
                  Clear Best Line overlay
                </button>
              )}
              <div className="inline-flex rounded border border-[#23262B] bg-[#0D0E10] p-0.5 font-mono text-[10px]">
                {(["all", "A", "B"] as const).map((t) => (
                  <button
                    key={t}
                    type="button"
                    onClick={() => setTeamFilter(t)}
                    className={`rounded px-2 py-0.5 transition ${
                      teamFilter === t
                        ? "bg-[#23262B] text-[#F3F4F6]"
                        : "text-[#6B7280] hover:text-[#9CA3AF]"
                    }`}
                  >
                    {t === "all" ? "All" : `Team ${t}`}
                  </button>
                ))}
              </div>
            </div>
          </div>

          {filteredPlays.length === 0 ? (
            <div className="rounded-md border border-[#23262B] bg-[#0D0E10] py-8 text-center font-mono text-xs text-[#6B7280]">
              No graded passes, carries, or turnovers detected for this filter.
            </div>
          ) : (
            <div className="max-h-[310px] divide-y divide-[#1D2025] overflow-auto rounded-md border border-[#23262B] bg-[#0D0E10]">
              {filteredPlays.map((play) => {
                const st = GRADE_STYLE[play.grade];
                const isSelected = selectedPlayId === play.id;
                return (
                  <button
                    key={play.id}
                    type="button"
                    onClick={() => {
                      if (isSelected) {
                        onSelectPlay(null);
                      } else {
                        onSelectPlay(play);
                        onSeek(Math.max(0, play.timestamp_sec - 0.4));
                      }
                    }}
                    className={`flex w-full flex-wrap items-center justify-between gap-3 px-3.5 py-2.5 text-left transition ${
                      isSelected ? "bg-[#191D24]" : "hover:bg-[#141619]"
                    }`}
                  >
                    <div className="flex items-center gap-3">
                      <span
                        className="inline-flex h-6 w-7 shrink-0 items-center justify-center rounded border font-mono text-xs font-bold"
                        style={{
                          color: st.color,
                          backgroundColor: st.bg,
                          borderColor: st.border,
                        }}
                      >
                        {st.symbol}
                      </span>
                      <div>
                        <div className="flex flex-wrap items-center gap-2 font-mono text-xs tabular-nums">
                          <span className="text-[#6B7280]">{play.timestamp_sec.toFixed(1)}s</span>
                          <span
                            className="font-semibold"
                            style={{ color: play.team === "A" ? TEAM_A_COLOR : TEAM_B_COLOR }}
                          >
                            Team {play.team}
                          </span>
                          <span className="font-medium text-[#F3F4F6]">{play.action_label}</span>
                          <span className="text-[#6B7280]">
                            {play.from_zone} → {play.to_zone}
                          </span>
                        </div>
                        <div className="mt-0.5 text-[11px] text-[#9CA3AF]">{play.reason}</div>
                      </div>
                    </div>

                    <div className="flex items-center gap-3 font-mono text-[11px] tabular-nums">
                      {play.best_line && (
                        <span className="rounded border border-[#22C55E]/40 bg-[#22C55E]/10 px-1.5 py-0.5 text-[10px] text-[#22C55E]">
                          Best Line → #{play.best_line.to_track_id} ({play.best_line.to_zone})
                        </span>
                      )}
                      <span
                        className={`w-14 text-right font-semibold ${
                          play.delta_eval >= 0.2
                            ? "text-[#22C55E]"
                            : play.delta_eval <= -0.4
                            ? "text-[#EF4444]"
                            : "text-[#9CA3AF]"
                        }`}
                      >
                        {play.delta_eval >= 0 ? "+" : ""}
                        {play.delta_eval.toFixed(2)}
                      </span>
                    </div>
                  </button>
                );
              })}
            </div>
          )}
        </div>
      )}

      {/* Tab 2: Domino-Effect Causal Chains */}
      {activeTab === "dominoes" && (
        <div className="mt-4">
          {review.domino_chains.length === 0 ? (
            <div className="rounded-md border border-[#23262B] bg-[#0D0E10] py-8 text-center font-mono text-xs text-[#6B7280]">
              No multi-step off-ball domino chains detected in this sequence.
            </div>
          ) : (
            <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
              {review.domino_chains.map((chain) => (
                <button
                  key={chain.id}
                  type="button"
                  onClick={() => {
                    const linked = review.graded_plays.find((p) => p.id === chain.play_id) ?? null;
                    onSelectPlay(linked);
                    onSeek(Math.max(0, chain.start_sec - 0.5));
                  }}
                  className="flex flex-col justify-between rounded-md border border-[#23262B] bg-[#0D0E10] p-3.5 text-left transition hover:border-[#353A42] hover:bg-[#16191E]"
                >
                  <div className="mb-2 flex items-center justify-between font-mono text-[11px] tabular-nums">
                    <span
                      className="font-semibold"
                      style={{ color: chain.team === "A" ? TEAM_A_COLOR : TEAM_B_COLOR }}
                    >
                      Team {chain.team} Domino · {chain.start_sec.toFixed(1)}s → {chain.end_sec.toFixed(1)}s
                    </span>
                    <span className="text-[#22C55E]">
                      {chain.delta_eval >= 0 ? "+" : ""}
                      {chain.delta_eval.toFixed(2)} eval
                    </span>
                  </div>
                  <ol className="space-y-1.5 text-xs text-[#D1D5DB]">
                    {chain.steps.map((step, sIdx) => (
                      <li key={sIdx} className="flex items-start gap-2">
                        <span className="mt-0.5 inline-flex h-4 w-4 shrink-0 items-center justify-center rounded-full border border-[#23262B] bg-[#141619] font-mono text-[10px] text-[#9CA3AF]">
                          {sIdx + 1}
                        </span>
                        <span>{step}</span>
                      </li>
                    ))}
                  </ol>
                </button>
              ))}
            </div>
          )}
        </div>
      )}

      {/* Tab 3: Collective Player Impact Rankings */}
      {activeTab === "impact" && (
        <div className="mt-4 overflow-auto rounded-md border border-[#23262B]">
          {review.player_impact.length === 0 ? (
            <div className="bg-[#0D0E10] py-8 text-center font-mono text-xs text-[#6B7280]">
              No individual player impact ratings recorded yet.
            </div>
          ) : (
            <table className="w-full border-collapse text-left text-xs">
              <thead className="border-b border-[#23262B] bg-[#0D0E10] font-mono text-[10px] uppercase tracking-wider text-[#6B7280]">
                <tr>
                  <th className="px-3.5 py-2.5">Player</th>
                  <th className="px-3.5 py-2.5 text-right">Net Impact (ΔEval)</th>
                  <th className="px-3.5 py-2.5 text-right">Accuracy</th>
                  <th className="px-3.5 py-2.5 text-right">!! / ! Plays</th>
                  <th className="px-3.5 py-2.5 text-right">Off-Ball Dominoes</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#1D2025] bg-[#0D0E10] font-mono tabular-nums">
                {review.player_impact.map((row) => (
                  <tr key={row.track_id} className="hover:bg-[#141619]">
                    <td className="px-3.5 py-2">
                      <span className="inline-flex items-center gap-2">
                        <span
                          className="h-2 w-0.5 rounded-full"
                          style={{ backgroundColor: row.team === "A" ? TEAM_A_COLOR : TEAM_B_COLOR }}
                        />
                        <span className="font-medium text-[#F3F4F6]">
                          #{String(row.jersey_number ?? row.track_id).padStart(2, "0")}
                        </span>
                        <span className="font-sans text-[11px] text-[#6B7280]">Team {row.team}</span>
                      </span>
                    </td>
                    <td
                      className={`px-3.5 py-2 text-right font-semibold ${
                        row.impact_score > 0
                          ? "text-[#22C55E]"
                          : row.impact_score < 0
                          ? "text-[#EF4444]"
                          : "text-[#9CA3AF]"
                      }`}
                    >
                      {row.impact_score >= 0 ? "+" : ""}
                      {row.impact_score.toFixed(2)}
                    </td>
                    <td className="px-3.5 py-2 text-right text-[#F3F4F6]">{row.accuracy_pct.toFixed(1)}%</td>
                    <td className="px-3.5 py-2 text-right text-[#22D3EE]">{row.brilliant_or_best}</td>
                    <td className="px-3.5 py-2 text-right text-[#9CA3AF]">{row.offball_dominoes}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      )}

      {/* Tab 4: Eval Curve & Tempo Shifts */}
      {activeTab === "tempo" && (
        <div className="mt-4 grid grid-cols-1 gap-4 lg:grid-cols-2">
          <div className="rounded-md border border-[#23262B] bg-[#0D0E10] p-3.5">
            <div className="mb-2 flex items-center justify-between font-mono text-[11px]">
              <span className="font-semibold text-[#F3F4F6]">Tactical Advantage Curve (Eval)</span>
              <span className="text-[#6B7280]">+Team A · -Team B</span>
            </div>
            <div className="h-44 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart
                  data={review.eval_timeline}
                  margin={{ top: 4, right: 6, left: -16, bottom: 0 }}
                  onClick={(state) => {
                    const lbl = state?.activeLabel;
                    if (typeof lbl === "number" || typeof lbl === "string") onSeek(Number(lbl));
                  }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#1F2228" vertical={false} />
                  <XAxis
                    dataKey="timestamp_sec"
                    stroke="#6B7280"
                    tickLine={false}
                    axisLine={{ stroke: "#23262B" }}
                    tick={{ fontSize: 10, fontFamily: "JetBrains Mono, monospace" }}
                    tickFormatter={(v: number) => `${v}s`}
                  />
                  <YAxis
                    domain={[-4, 4]}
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
                  <ReferenceLine y={0} stroke="#4B5563" />
                  <ReferenceLine x={Number(currentTime.toFixed(1))} stroke="#F3F4F6" strokeDasharray="3 3" />
                  <Area
                    type="monotone"
                    dataKey="eval_score"
                    name="Eval"
                    stroke={TEAM_A_COLOR}
                    strokeWidth={1.6}
                    fill={TEAM_A_COLOR}
                    fillOpacity={0.14}
                    isAnimationActive={false}
                  />
                </AreaChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="rounded-md border border-[#23262B] bg-[#0D0E10] p-3.5">
            <div className="mb-2 flex items-center justify-between font-mono text-[11px]">
              <span className="font-semibold text-[#F3F4F6]">Tempo &amp; Momentum Index</span>
              <span className="text-[#6B7280]">Ball speed + circulation tempo</span>
            </div>
            <div className="h-44 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart
                  data={review.eval_timeline}
                  margin={{ top: 4, right: 6, left: -16, bottom: 0 }}
                  onClick={(state) => {
                    const lbl = state?.activeLabel;
                    if (typeof lbl === "number" || typeof lbl === "string") onSeek(Number(lbl));
                  }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#1F2228" vertical={false} />
                  <XAxis
                    dataKey="timestamp_sec"
                    stroke="#6B7280"
                    tickLine={false}
                    axisLine={{ stroke: "#23262B" }}
                    tick={{ fontSize: 10, fontFamily: "JetBrains Mono, monospace" }}
                    tickFormatter={(v: number) => `${v}s`}
                  />
                  <YAxis
                    domain={[0, 100]}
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
                  <ReferenceLine x={Number(currentTime.toFixed(1))} stroke="#F3F4F6" strokeDasharray="3 3" />
                  <Line
                    type="monotone"
                    dataKey="tempo_index"
                    name="Tempo"
                    stroke="#22C55E"
                    strokeWidth={1.6}
                    dot={false}
                    isAnimationActive={false}
                  />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      )}
    </section>
  );
};
