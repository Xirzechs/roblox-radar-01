// Undervisited Radar: rank the Roblox games under 25,000 visits most likely to
// pass 100,000 visits within the 30 days after the snapshot.
//
// Forecaster, fitted on the 12 public practice snapshots:
//  - Week type from the platform-wide median log growth of daily visits
//    (recent 7 days vs early 7 days). No-breakout weeks sit near -0.12 or
//    lower, breakout weeks at -0.06 or higher; below -0.09 we output [].
//  - Per game, a robust recent daily rate (median of the last 7 nonzero
//    days) plus a log-linear growth slope, fitted on nonzero days and again
//    on the last 7 nonzero days. The slope is down-weighted when few nonzero
//    days exist (new launches: a 3-point slope is mostly noise).
//  - Single-day spikes fade within days: games whose biggest recent day is
//    more than 3.5x their recent median never broke out in practice, so they
//    are excluded; above 2.5x they take a penalty.
//  - Staying power helps, noisily: favorites/visits ratio and session length.
//  - Headroom: the score is the log of the 30-day flat-rate projection over
//    the visits still needed to reach 100,000, boosted by the growth slope.
//  - New launches (6 or fewer nonzero days) are judged on their recent rate:
//    300-1,600/day with under 7,000 visits is the sweet spot; below 300/day
//    or above 1,600/day they mostly fade.
//  - List length adapts to the week: viral weeks take up to 10 picks, normal
//    up to 8, quiet weeks only the top 3 (extra wrong picks cost DCG).
// Deterministic: no randomness, no clock, no network. Stdlib only.
import { readFileSync, readdirSync, writeFileSync, mkdirSync } from "node:fs";
import { join, basename } from "node:path";

type Game = {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
};

type Features = {
  r0: number;
  slope: number;
  slope7: number;
  spike: number;
  fav: number;
  sess: number;
  nz: number;
  visits: number;
};

const TARGET = 100000;
const ELIGIBLE_MAX = 25000;
const MEDLOG_CUT = -0.09;
const SPIKE_CUT = 3.5;
const SPIKE_PEN_AT = 2.5;
const SPIKE_PEN = 0.4;
const SLOPE_CAP = 0.2;
const SLOPE_FLOOR = -0.05;
const REL_N = 7;
const W_SLOPE = 0.8;
const W_SLOPE7 = 0.8;
const W_FAV = 1.0;
const W_SESS = 0.3;
const NEW_LOW_PEN = 0.5;
const NEW_HIGH_PEN = 0.8;

function median(values: number[]): number {
  const s = [...values].sort((a, b) => a - b);
  const n = s.length;
  if (n === 0) return 0;
  return n % 2 === 1 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2;
}

// Least-squares slope of log(value) against day index, over nonzero days.
// Fewer than 3 points: no slope signal.
function logSlope(pairs: Array<[number, number]>): number {
  if (pairs.length < 3) return 0;
  let mx = 0;
  let my = 0;
  for (const [x, v] of pairs) {
    mx += x;
    my += Math.log(v);
  }
  mx /= pairs.length;
  my /= pairs.length;
  let num = 0;
  let den = 0;
  for (const [x, v] of pairs) {
    const dx = x - mx;
    num += dx * (Math.log(v) - my);
    den += dx * dx;
  }
  return den === 0 ? 0 : num / den;
}

function extractFeatures(g: Game): Features | null {
  const d = g.daily_visits;
  const nz: Array<[number, number]> = [];
  for (let i = 0; i < d.length; i++) {
    if (d[i] > 0) nz.push([i, d[i]]);
  }
  if (nz.length === 0) return null;
  const lastVals = nz.slice(-7).map(([, v]) => v);
  const r0 = median(lastVals);
  if (r0 <= 0) return null;
  const spike = Math.max(...lastVals) / r0;
  if (spike > SPIKE_CUT) return null;
  return {
    r0,
    slope: logSlope(nz),
    slope7: logSlope(nz.slice(-7)),
    spike,
    fav: g.favorites / Math.max(1, g.visits),
    sess: g.avg_session_min,
    nz: nz.length,
    visits: g.visits,
  };
}

function scoreGame(g: Game, f: Features): number {
  const head = TARGET - g.visits;
  // Slope is noisy on few nonzero days: scale it by min(nz, 7) / 7.
  const rel = Math.min(f.nz, REL_N) / REL_N;
  const sl = Math.min(Math.max(f.slope, SLOPE_FLOOR), SLOPE_CAP) * rel;
  const sl7 = Math.min(Math.max(f.slope7, SLOPE_FLOOR), SLOPE_CAP) * rel;
  let s = Math.log((30 * f.r0) / head);
  s += W_SLOPE * sl * 10 + W_SLOPE7 * sl7 * 10;
  s += W_FAV * Math.min(f.fav, 0.15) * 10;
  s += W_SESS * Math.min(f.sess, 30) / 30;
  if (f.spike > SPIKE_PEN_AT) s -= SPIKE_PEN;
  s += newLaunchAdjustment(f);
  return s;
}

// New launches are judged on their recent rate alone: the 300-1,600/day
// band with under 7,000 visits is the sweet spot, while very low or very
// high launch rates mostly fade.
function newLaunchAdjustment(f: Features): number {
  if (f.nz > 6) return 0;
  if (f.r0 >= 300 && f.r0 <= 1600 && f.visits < 7000) return 0;
  return f.r0 < 300 ? -NEW_LOW_PEN : -NEW_HIGH_PEN;
}

// Platform-wide median log growth (recent 7 days vs early 7 days).
// Viral weeks drift up, quiet drift down, no-breakout weakest.
function weekMedlog(games: Game[]): number {
  const vals: number[] = [];
  for (const g of games) {
    const d = g.daily_visits;
    if (d.length < 14) continue;
    let early = 0;
    let recent = 0;
    for (let i = 0; i < 7; i++) early += d[i];
    for (let i = 7; i < 14; i++) recent += d[i];
    if (early > 0 && recent > 0) vals.push(Math.log(recent / early));
  }
  return vals.length === 0 ? 0 : median(vals);
}

function rankGames(games: Game[]): string[] {
  const medlog = weekMedlog(games);
  if (medlog < MEDLOG_CUT) return [];
  const scored: Array<{ id: string; s: number }> = [];
  for (const g of games) {
    if (g.visits >= ELIGIBLE_MAX) continue;
    const f = extractFeatures(g);
    if (f === null) continue;
    scored.push({ id: g.id, s: scoreGame(g, f) });
  }
  scored.sort((a, b) => (b.s - a.s) || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
  let maxN: number;
  let thr: number;
  if (medlog >= 0.15) {
    maxN = 10;
    thr = -1.2;
  } else if (medlog >= 0) {
    maxN = 8;
    thr = -1.2;
  } else {
    maxN = 3;
    thr = 0.0;
  }
  const picks: string[] = [];
  for (const c of scored) {
    if (picks.length >= maxN) break;
    if (c.s < thr) break;
    picks.push(c.id);
  }
  return picks;
}

function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? "/input";
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";
  const files = readdirSync(inputDir)
    .filter((f) => f.endsWith(".in"))
    .sort();
  if (files.length === 0) return;
  const inFile = files[0];
  const id = basename(inFile, ".in");
  const snap = JSON.parse(readFileSync(join(inputDir, inFile), "utf8")) as {
    games: Game[];
  };
  const ranked = rankGames(snap.games ?? []);
  mkdirSync(outputDir, { recursive: true });
  writeFileSync(join(outputDir, `${id}.out`), JSON.stringify({ ranked }) + "\n", "utf8");
}

main();
