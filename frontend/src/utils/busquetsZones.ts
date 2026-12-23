import {
  FramePlayerTelemetry,
  FrameTelemetry,
  PlayerZoneProfile,
  TeamZoneEntries,
  TelemetryExport,
  ZoneTransition,
  ZonesSummary,
} from "../api/client";

export const COL_EDGES_NORM = [0.0, 0.16, 0.33, 0.5, 0.67, 0.84, 1.0] as const;
export const ROW_EDGES_NORM = [0.0, 0.3333, 0.6667, 1.0] as const;

export interface ZoneInfo {
  zoneId: number;
  code: string;
  col: number;
  row: number;
  lane: string;
  third: string;
  label: string;
}

export interface CoverShadowGeom {
  defenderId: number;
  polygonM: [number, number][];
  shadowedIds: number[];
}

export interface FreeManGeom {
  trackId: number;
  jerseyNumber: number | null;
  team: "A" | "B";
  xM: number;
  yM: number;
  zoneCode: string;
  lane: string;
  nearestOppM: number;
  score: number;
}

export interface PassingTriangleGeom {
  trackIds: [number, number, number];
  pointsM: [number, number][];
  team: "A" | "B";
}

export interface BusquetsFrameAnalysis {
  attackingTeam: "A" | "B" | null;
  ballXY: [number, number] | null;
  originXY: [number, number] | null;
  coverShadows: CoverShadowGeom[];
  shadowedIds: Set<number>;
  freeMen: FreeManGeom[];
  triangles: PassingTriangleGeom[];
  headline: string;
}

function isTeamACode(team: string | null | undefined): boolean {
  if (!team) return false;
  const t = team.toLowerCase();
  return t === "a" || t === "team_a";
}

export function inferTeamAAttacksRight(telemetry: TelemetryExport): boolean {
  if (telemetry.zones_summary && typeof telemetry.zones_summary.team_a_attacks_right === "boolean") {
    return telemetry.zones_summary.team_a_attacks_right;
  }
  let gkASum = 0;
  let gkACnt = 0;
  let gkBSum = 0;
  let gkBCnt = 0;
  let sumA = 0;
  let cntA = 0;
  let sumB = 0;
  let cntB = 0;
  const stride = Math.max(1, Math.floor(telemetry.frames.length / 40));
  for (let i = 0; i < telemetry.frames.length; i += stride) {
    for (const p of telemetry.frames[i].players) {
      if (isTeamACode(p.team)) {
        sumA += p.x_m;
        cntA++;
        if (p.role === "goalkeeper") {
          gkASum += p.x_m;
          gkACnt++;
        }
      } else if (p.team) {
        sumB += p.x_m;
        cntB++;
        if (p.role === "goalkeeper") {
          gkBSum += p.x_m;
          gkBCnt++;
        }
      }
    }
  }
  const half = (telemetry.metadata.pitch_length_m || 105) * 0.5;
  if (gkACnt > 0 && gkBCnt > 0) return gkASum / gkACnt < gkBSum / gkBCnt;
  if (gkACnt > 0) return gkASum / gkACnt < half;
  if (gkBCnt > 0) return gkBSum / gkBCnt > half;
  if (cntA > 0 && cntB > 0) return sumA / cntA <= sumB / cntB;
  return true;
}

export function classifyPitchZone(
  xM: number,
  yM: number,
  attacksRight: boolean,
  pitchLen: number,
  pitchWid: number
): ZoneInfo {
  let nx = Math.max(0, Math.min(0.9999, xM / Math.max(pitchLen, 1)));
  let ny = Math.max(0, Math.min(0.9999, yM / Math.max(pitchWid, 1)));
  if (!attacksRight) {
    nx = 1 - nx;
    ny = 1 - ny;
  }

  let col = 5;
  for (let i = 0; i < 6; i++) {
    if (nx >= COL_EDGES_NORM[i] && nx < COL_EDGES_NORM[i + 1]) {
      col = i;
      break;
    }
  }
  let row = 2;
  for (let i = 0; i < 3; i++) {
    if (ny >= ROW_EDGES_NORM[i] && ny < ROW_EDGES_NORM[i + 1]) {
      row = i;
      break;
    }
  }

  const zoneId = col * 3 + row + 1;
  const code = `Z${zoneId}`;
  const lane =
    ny < 0.18
      ? "Left Wing"
      : ny < 0.36
      ? "Left Half-Space"
      : ny <= 0.64
      ? "Central"
      : ny <= 0.82
      ? "Right Half-Space"
      : "Right Wing";
  const third = col <= 1 ? "Defensive" : col <= 3 ? "Middle" : "Attacking";
  const label =
    zoneId === 14
      ? "Zone 14 · Pocket"
      : zoneId === 17
      ? "Z17 · Central Box"
      : col === 5
      ? `${code} · Box Channel`
      : col === 0
      ? `${code} · Own Box`
      : `${code} · ${lane}`;

  return { zoneId, code, col, row, lane, third, label };
}

export function buildClientZonesSummary(
  telemetry: TelemetryExport,
  teamAAttacksRight: boolean
): ZonesSummary {
  if (telemetry.zones_summary && telemetry.zones_summary.transitions) {
    return telemetry.zones_summary;
  }

  const pitchLen = telemetry.metadata.pitch_length_m || 105;
  const pitchWid = telemetry.metadata.pitch_width_m || 68;
  const fps = telemetry.metadata.fps || 25;
  const minHold = Math.max(2, Math.round(0.35 * fps));

  const confirmed = new Map<number, ZoneInfo>();
  const pending = new Map<number, { zoneId: number; streak: number }>();
  const countsByTrack = new Map<number, Map<string, number>>();
  const pathByTrack = new Map<number, string[]>();
  const metaByTrack = new Map<number, { team: "A" | "B"; jersey: number | null }>();
  const transitions: ZoneTransition[] = [];

  const entries: Record<"A" | "B", TeamZoneEntries> = {
    A: { zone14_entries: 0, half_space_runs: 0, final_third_entries: 0, box_entries: 0 },
    B: { zone14_entries: 0, half_space_runs: 0, final_third_entries: 0, box_entries: 0 },
  };

  for (const fr of telemetry.frames) {
    for (const p of fr.players) {
      if (!p.team) continue;
      const team: "A" | "B" = isTeamACode(p.team) ? "A" : "B";
      const attRight = team === "A" ? teamAAttacksRight : !teamAAttacksRight;
      const z = classifyPitchZone(p.x_m, p.y_m, attRight, pitchLen, pitchWid);

      metaByTrack.set(p.track_id, { team, jersey: p.jersey_number ?? null });
      let cMap = countsByTrack.get(p.track_id);
      if (!cMap) {
        cMap = new Map<string, number>();
        countsByTrack.set(p.track_id, cMap);
      }
      cMap.set(z.code, (cMap.get(z.code) ?? 0) + 1);

      const prev = confirmed.get(p.track_id);
      if (!prev) {
        confirmed.set(p.track_id, z);
        pathByTrack.set(p.track_id, [z.code]);
        continue;
      }
      if (prev.zoneId === z.zoneId) {
        pending.delete(p.track_id);
        continue;
      }

      const pend = pending.get(p.track_id);
      const streak = pend && pend.zoneId === z.zoneId ? pend.streak + 1 : 1;
      pending.set(p.track_id, { zoneId: z.zoneId, streak });

      if (streak >= minHold) {
        confirmed.set(p.track_id, z);
        pending.delete(p.track_id);
        const path = pathByTrack.get(p.track_id) ?? [];
        if (path[path.length - 1] !== z.code) {
          path.push(z.code);
          pathByTrack.set(p.track_id, path);
        }

        let tag: ZoneTransition["tag"] = "zone_shift";
        if (z.zoneId === 14) {
          tag = "zone14_entry";
          entries[team].zone14_entries += 1;
        } else if (z.col === 5 && prev.col < 5) {
          tag = "box_entry";
          entries[team].box_entries += 1;
        } else if (z.third === "Attacking" && prev.third !== "Attacking") {
          tag = "final_third_entry";
          entries[team].final_third_entries += 1;
        } else if (z.lane.includes("Half-Space") && !prev.lane.includes("Half-Space")) {
          tag = "half_space_run";
          entries[team].half_space_runs += 1;
        }

        transitions.push({
          frame: fr.frame_idx,
          timestamp_sec: Number(fr.timestamp_sec.toFixed(2)),
          track_id: p.track_id,
          jersey_number: p.jersey_number ?? null,
          team,
          from_zone: prev.code,
          to_zone: z.code,
          to_lane: z.lane,
          tag,
        });
      }
    }
  }

  const players: Record<string, PlayerZoneProfile> = {};
  for (const [tid, cMap] of countsByTrack.entries()) {
    let total = 0;
    for (const cnt of cMap.values()) total += cnt;
    const sorted = Array.from(cMap.entries())
      .sort((a, b) => b[1] - a[1])
      .slice(0, 4)
      .map(([zone, cnt]) => ({ zone, pct: Number(((100 * cnt) / Math.max(1, total)).toFixed(1)) }));
    const meta = metaByTrack.get(tid);
    players[String(tid)] = {
      track_id: tid,
      jersey_number: meta?.jersey ?? null,
      team: meta?.team ?? "A",
      primary_zone: sorted[0]?.zone ?? "Z8",
      zone_path: (pathByTrack.get(tid) ?? []).slice(-8),
      top_zones: sorted,
    };
  }

  return {
    team_a_attacks_right: teamAAttacksRight,
    team_a: entries.A,
    team_b: entries.B,
    transitions: transitions.slice(-120),
    players,
  };
}

function pointToSegmentDist(
  px: number,
  py: number,
  ax: number,
  ay: number,
  bx: number,
  by: number
): [number, number] {
  const abx = bx - ax;
  const aby = by - ay;
  const ab2 = abx * abx + aby * aby;
  if (ab2 < 1e-9) return [Math.hypot(px - ax, py - ay), 0];
  const t = ((px - ax) * abx + (py - ay) * aby) / ab2;
  const tc = Math.max(0, Math.min(1, t));
  return [Math.hypot(px - (ax + tc * abx), py - (ay + tc * aby)), t];
}

function angleDiff(a: number, b: number): number {
  let d = (a - b + Math.PI) % (2 * Math.PI);
  if (d < 0) d += 2 * Math.PI;
  return Math.abs(d - Math.PI);
}

export function analyzeBusquetsFrameClient(
  frame: FrameTelemetry,
  teamAAttacksRight: boolean,
  pitchLen: number,
  pitchWid: number
): BusquetsFrameAnalysis {
  if (!frame.ball.valid || frame.ball.x_m === null || frame.ball.y_m === null || !frame.players.length) {
    return {
      attackingTeam: null,
      ballXY: null,
      originXY: null,
      coverShadows: [],
      shadowedIds: new Set<number>(),
      freeMen: [],
      triangles: [],
      headline: "NO CONFIRMED BALL · SCANNING TEAM STRUCTURE",
    };
  }

  const ballXY: [number, number] = [frame.ball.x_m, frame.ball.y_m];
  const carrier: FramePlayerTelemetry | null =
    frame.players.find((p) => p.track_id === frame.ball_carrier_id) ?? null;

  let attTeam: "A" | "B";
  if (carrier?.team) {
    attTeam = isTeamACode(carrier.team) ? "A" : "B";
  } else if (frame.in_possession_team) {
    attTeam = isTeamACode(frame.in_possession_team) ? "A" : "B";
  } else {
    let bestP = frame.players[0];
    let bestD = Infinity;
    for (const p of frame.players) {
      const d = Math.hypot(p.x_m - ballXY[0], p.y_m - ballXY[1]);
      if (d < bestD) {
        bestD = d;
        bestP = p;
      }
    }
    attTeam = isTeamACode(bestP.team) ? "A" : "B";
  }

  const attRight = attTeam === "A" ? teamAAttacksRight : !teamAAttacksRight;
  const attackers = frame.players.filter((p) => (attTeam === "A" ? isTeamACode(p.team) : !isTeamACode(p.team)));
  const defenders = frame.players.filter((p) => (attTeam === "A" ? !isTeamACode(p.team) : isTeamACode(p.team)));

  const sortedDefs = [...defenders].sort(
    (a, b) => Math.hypot(a.x_m - ballXY[0], a.y_m - ballXY[1]) - Math.hypot(b.x_m - ballXY[0], b.y_m - ballXY[1])
  );

  const coverShadows: CoverShadowGeom[] = [];
  const shadowedIds = new Set<number>();
  const clampX = (x: number) => Math.max(0, Math.min(pitchLen, x));
  const clampY = (y: number) => Math.max(0, Math.min(pitchWid, y));

  for (const d of sortedDefs.slice(0, 4)) {
    const dx = d.x_m - ballXY[0];
    const dy = d.y_m - ballXY[1];
    const dist = Math.hypot(dx, dy);
    if (dist < 1.2 || dist > 18.0) continue;
    const baseAng = Math.atan2(dy, dx);
    const halfAng = Math.max((8 * Math.PI) / 180, Math.min((26 * Math.PI) / 180, Math.atan2(1.35, Math.max(dist, 1.5))));
    const farDist = dist + 13.0;
    const poly: [number, number][] = [
      [clampX(ballXY[0] + dist * Math.cos(baseAng - halfAng)), clampY(ballXY[1] + dist * Math.sin(baseAng - halfAng))],
      [clampX(ballXY[0] + dist * Math.cos(baseAng + halfAng)), clampY(ballXY[1] + dist * Math.sin(baseAng + halfAng))],
      [clampX(ballXY[0] + farDist * Math.cos(baseAng + halfAng)), clampY(ballXY[1] + farDist * Math.sin(baseAng + halfAng))],
      [clampX(ballXY[0] + farDist * Math.cos(baseAng - halfAng)), clampY(ballXY[1] + farDist * Math.sin(baseAng - halfAng))],
    ];

    const blockedHere: number[] = [];
    for (const att of attackers) {
      if (carrier && att.track_id === carrier.track_id) continue;
      const adx = att.x_m - ballXY[0];
      const ady = att.y_m - ballXY[1];
      const adist = Math.hypot(adx, ady);
      if (adist > dist && adist <= dist + 16.0) {
        const aang = Math.atan2(ady, adx);
        if (angleDiff(aang, baseAng) <= halfAng * 1.15) {
          blockedHere.push(att.track_id);
          shadowedIds.add(att.track_id);
        }
      }
    }
    coverShadows.push({ defenderId: d.track_id, polygonM: poly, shadowedIds: blockedHere });
  }

  const originXY: [number, number] = carrier ? [carrier.x_m, carrier.y_m] : ballXY;
  const freeMen: FreeManGeom[] = [];
  for (const att of attackers) {
    if (att.role === "goalkeeper") continue;
    if (carrier && att.track_id === carrier.track_id) continue;
    if (shadowedIds.has(att.track_id)) continue;
    const dOrig = Math.hypot(att.x_m - originXY[0], att.y_m - originXY[1]);
    if (dOrig < 5.0 || dOrig > 38.0) continue;

    let nearestOpp = 12.0;
    for (const d of defenders) {
      const dd = Math.hypot(att.x_m - d.x_m, att.y_m - d.y_m);
      if (dd < nearestOpp) nearestOpp = dd;
    }
    if (nearestOpp < 4.0) continue;

    let blocked = false;
    for (const d of defenders) {
      const [dPerp, tProj] = pointToSegmentDist(d.x_m, d.y_m, originXY[0], originXY[1], att.x_m, att.y_m);
      if (tProj >= 0.08 && tProj <= 0.94 && dPerp < 1.8) {
        blocked = true;
        break;
      }
    }
    if (blocked) continue;

    const z = classifyPitchZone(att.x_m, att.y_m, attRight, pitchLen, pitchWid);
    const prog = attRight ? att.x_m - originXY[0] : originXY[0] - att.x_m;
    const zoneBonus = z.zoneId === 14 ? 3.2 : z.lane.includes("Half-Space") ? 2.0 : 0.8;
    const thirdBonus = z.third === "Attacking" ? 1.5 : z.third === "Middle" ? 0.6 : 0.0;
    const score = nearestOpp * 0.65 + Math.max(0, prog) * 0.14 + zoneBonus + thirdBonus;
    freeMen.push({
      trackId: att.track_id,
      jerseyNumber: att.jersey_number ?? null,
      team: attTeam,
      xM: att.x_m,
      yM: att.y_m,
      zoneCode: z.code,
      lane: z.lane,
      nearestOppM: Number(nearestOpp.toFixed(1)),
      score: Number(score.toFixed(2)),
    });
  }
  freeMen.sort((a, b) => b.score - a.score);

  const triangles: PassingTriangleGeom[] = [];
  if (carrier) {
    const support = attackers
      .filter((p) => {
        if (p.track_id === carrier.track_id || shadowedIds.has(p.track_id)) return false;
        const d = Math.hypot(p.x_m - carrier.x_m, p.y_m - carrier.y_m);
        return d >= 5.0 && d <= 26.0;
      })
      .sort(
        (a, b) =>
          Math.hypot(a.x_m - carrier.x_m, a.y_m - carrier.y_m) -
          Math.hypot(b.x_m - carrier.x_m, b.y_m - carrier.y_m)
      )
      .slice(0, 6);

    let bestScore = -1e9;
    let bestTri: PassingTriangleGeom | null = null;
    for (let i = 0; i < support.length; i++) {
      for (let j = i + 1; j < support.length; j++) {
        const p1 = support[i];
        const p2 = support[j];
        const e12 = Math.hypot(p2.x_m - p1.x_m, p2.y_m - p1.y_m);
        if (e12 < 5.0 || e12 > 28.0) continue;
        const v1x = p1.x_m - carrier.x_m;
        const v1y = p1.y_m - carrier.y_m;
        const v2x = p2.x_m - carrier.x_m;
        const v2y = p2.y_m - carrier.y_m;
        const n1 = Math.hypot(v1x, v1y);
        const n2 = Math.hypot(v2x, v2y);
        if (n1 < 1e-6 || n2 < 1e-6) continue;
        const cosA = Math.max(-1, Math.min(1, (v1x * v2x + v1y * v2y) / (n1 * n2)));
        const deg = (Math.acos(cosA) * 180) / Math.PI;
        if (deg < 24 || deg > 135) continue;
        const area = 0.5 * Math.abs(v1x * v2y - v1y * v2x);
        if (area < 15) continue;
        const sc = area - 0.8 * Math.abs(deg - 65);
        if (sc > bestScore) {
          bestScore = sc;
          bestTri = {
            trackIds: [carrier.track_id, p1.track_id, p2.track_id],
            pointsM: [
              [carrier.x_m, carrier.y_m],
              [p1.x_m, p1.y_m],
              [p2.x_m, p2.y_m],
            ],
            team: attTeam,
          };
        }
      }
    }
    if (bestTri) triangles.push(bestTri);
  }

  const parts: string[] = [];
  if (freeMen.length) {
    const top = freeMen[0];
    parts.push(`FREE MAN #${top.jerseyNumber ?? top.trackId} IN ${top.zoneCode} (${top.lane}, ${top.nearestOppM.toFixed(1)}m)`);
  }
  if (shadowedIds.size > 0) {
    parts.push(`${shadowedIds.size} IN COVER SHADOW`);
  }
  if (triangles.length) {
    const [a, b, c] = triangles[0].trackIds;
    parts.push(`TRIANGLE #${a}-#${b}-#${c}`);
  }

  return {
    attackingTeam: attTeam,
    ballXY,
    originXY,
    coverShadows,
    shadowedIds,
    freeMen: freeMen.slice(0, 2),
    triangles,
    headline: parts.length ? parts.join(" · ") : "COMPACT SHAPE · SCANNING FOR POCKET OPENING",
  };
}
