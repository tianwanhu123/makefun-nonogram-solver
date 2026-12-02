// A nonogram solver for make.fun's "Build the best nonogram solver, 2 December 2026".
//
// Method: exact line solving to a fixed point, then depth-first search that branches
// on a whole line at a time. A line is solved with a forward/backward dynamic program
// over its blocks: every placement of the blocks consistent with the known cells is
// weighed, the cells every placement agrees on are forced, and the number of
// placements is counted. After propagation stalls, the search picks the line with the
// fewest placements left (at least two) and tries each of its placements in turn;
// a line with very many placements falls back to trying one of its cells both ways.
// Every choice is made in a fixed order, so two runs write identical bytes.
// No clock is read anywhere: the work budget is a count of search nodes, never time.
//
// Usage (as the kit's starter): MAKEFUN_INPUT_DIR=practice/input
// MAKEFUN_OUTPUT_DIR=out node main.ts — one run answers all ten instances.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;
// Placement counts above this are all "large": only their order against small ones matters.
const COUNT_CAP = 1000000000;
// Branch on a whole line's placements while it has at most this many of them.
const ENUM_CAP = 64;
// Deterministic work budgets per puzzle (no clock is read): search nodes, and
// line solves (the unit the work is counted in, as in the kit's reference).
// The line-solve budget is tiered by the puzzle's larger side: the small tier
// solves in under a thousand, the 40-50 tier in tens of thousands, and the
// 60-70 tier does not yield to this search at all, so it gets a small cap
// that bounds the attempt instead of eating the whole set's wall budget.
const MAX_NODES = 50000;

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

/** The puzzle puzzle.txt's text holds: "width height", then the row clues top to
 *  bottom, then the column clues left to right; an empty line's clue is "0". */
function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number);
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  return {
    width: width!,
    height: height!,
    rows: lines.slice(1, 1 + height!).map(clue),
    cols: lines.slice(1 + height!, 1 + height! + width!).map(clue),
  };
}

/** solution.txt's text for a grid: one line a row, '#' filled and '.' anything else. */
function gridText(puzzle: Puzzle, grid: Int8Array): string {
  const out: string[] = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

/** The clues of one line of cells. */
function lineClue(cells: Int8Array): number[] {
  const out: number[] = [];
  let run = 0;
  for (let i = 0; i < cells.length; i++) {
    if (cells[i] === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

class Solver {
  W: number;
  H: number;
  rows: number[][];
  cols: number[][];
  SW1: number;
  SW2: number;
  line: Int8Array;
  out: Int8Array;
  emptyBefore: Int32Array;
  filledBefore: Int32Array;
  fwd: Uint8Array;
  bwd: Uint8Array;
  cnt: Float64Array;
  canEmpty: Uint8Array;
  fillMark: Int32Array;
  rowCount: Float64Array;
  colCount: Float64Array;
  rowDirty: Uint8Array;
  colDirty: Uint8Array;
  rowBuf: Int8Array;
  rowOut: Int8Array;
  colBuf: Int8Array;
  colOut: Int8Array;
  nodes: number;
  work: number;
  maxWork: number;
  exhausted: boolean;
  best: Int8Array | null;
  bestUnknown: number;
  lastUnknown: number;

  constructor(puzzle: Puzzle) {
    this.W = puzzle.width;
    this.H = puzzle.height;
    this.rows = puzzle.rows;
    this.cols = puzzle.cols;
    const maxL = Math.max(this.W, this.H);
    this.SW1 = maxL + 1;
    this.SW2 = maxL + 2;
    let maxK = 0;
    for (const c of this.rows) maxK = Math.max(maxK, c.length);
    for (const c of this.cols) maxK = Math.max(maxK, c.length);
    this.line = new Int8Array(maxL);
    this.out = new Int8Array(maxL);
    this.emptyBefore = new Int32Array(maxL + 1);
    this.filledBefore = new Int32Array(maxL + 1);
    this.fwd = new Uint8Array((maxK + 1) * this.SW1);
    this.bwd = new Uint8Array((maxK + 1) * this.SW2);
    this.cnt = new Float64Array((maxK + 1) * this.SW1);
    this.canEmpty = new Uint8Array(maxL);
    this.fillMark = new Int32Array(maxL + 1);
    this.rowCount = new Float64Array(this.H);
    this.colCount = new Float64Array(this.W);
    this.rowDirty = new Uint8Array(this.H);
    this.colDirty = new Uint8Array(this.W);
    this.rowBuf = new Int8Array(this.W);
    this.rowOut = new Int8Array(this.W);
    this.colBuf = new Int8Array(this.H);
    this.colOut = new Int8Array(this.H);
    this.nodes = 0;
    this.work = 0;
    const side = Math.max(puzzle.width, puzzle.height);
    this.maxWork = side <= 30 ? 30000 : side <= 50 ? 150000 : 60000;
    this.exhausted = false;
    this.best = null;
    this.bestUnknown = Infinity;
    this.lastUnknown = 0;
  }

  /**
   * The forward/backward tables for `line` against `clue`, left in the scratch
   * arrays. fwd[j][i]: the first j blocks fit in the first i cells; bwd[j][i]:
   * blocks j.. fit in cells i..; cnt[j][i]: how many ways the first j blocks fit
   * in the first i cells (capped at COUNT_CAP). Answers whether any placement
   * fits at all, and how many do.
   */
  computeTables(line: Int8Array, clue: number[]): { ok: boolean; total: number } {
    const L = line.length;
    const k = clue.length;
    const SW1 = this.SW1;
    const SW2 = this.SW2;
    const { emptyBefore, filledBefore, fwd, bwd, cnt } = this;
    // The tables are reused scratch: clear them, since the recurrences read
    // boundary entries (fwd[j][0], bwd[j][L]) the loops below never write.
    fwd.fill(0);
    bwd.fill(0);
    cnt.fill(0);
    emptyBefore[0] = 0;
    filledBefore[0] = 0;
    for (let i = 0; i < L; i++) {
      emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
      filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
    }
    const noEmpty = (a: number, b: number): boolean => emptyBefore[b]! - emptyBefore[a]! === 0;
    const noFilled = (a: number, b: number): boolean => filledBefore[b]! - filledBefore[a]! === 0;
    for (let i = 0; i <= L; i++) {
      const v = noFilled(0, i) ? 1 : 0;
      fwd[i] = v;
      cnt[i] = v;
    }
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const base = j * SW1;
      const prev = (j - 1) * SW1;
      for (let i = 1; i <= L; i++) {
        let ok = 0;
        let c = 0;
        if (line[i - 1] !== FILLED && fwd[base + i - 1]) {
          ok = 1;
          c = cnt[base + i - 1]!;
        }
        const s = i - len;
        if (s >= 0 && noEmpty(s, i)) {
          let pc = 0;
          if (j === 1) pc = cnt[s]!;
          else if (s >= 1 && line[s - 1] !== FILLED) pc = cnt[prev + s - 1]!;
          if (pc > 0) {
            ok = 1;
            c = Math.min(COUNT_CAP, c + pc);
          }
        }
        fwd[base + i] = ok;
        cnt[base + i] = c;
      }
    }
    const total = cnt[k * SW1 + L]!;
    if (!fwd[k * SW1 + L]) return { ok: false, total: 0 };
    for (let i = 0; i <= L; i++) bwd[k * SW2 + i] = noFilled(i, L) ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j]!;
      const base = j * SW2;
      const next = (j + 1) * SW2;
      for (let i = L - 1; i >= 0; i--) {
        let ok = 0;
        if (line[i] !== FILLED && bwd[base + i + 1]) ok = 1;
        const e = i + len;
        if (!ok && e <= L && noEmpty(i, e)) {
          if (j === k - 1) ok = bwd[k * SW2 + e] ? 1 : 0;
          else if (e < L && line[e] !== FILLED && bwd[next + e + 1]) ok = 1;
        }
        bwd[base + i] = ok;
      }
    }
    return { ok: true, total };
  }

  /**
   * One line solved exactly: every placement of the blocks consistent with the
   * known cells is weighed, the cells every placement agrees on are written to
   * `out`, and the placement count is answered. False when no placement fits.
   */
  solveLine(line: Int8Array, clue: number[], out: Int8Array): { ok: boolean; count: number } {
    this.work++;
    if (this.work > this.maxWork) this.exhausted = true;
    const L = line.length;
    const k = clue.length;
    const SW1 = this.SW1;
    const SW2 = this.SW2;
    const t = this.computeTables(line, clue);
    if (!t.ok) return { ok: false, count: 0 };
    const { fwd, bwd, canEmpty, fillMark } = this;
    canEmpty.fill(0, 0, L);
    fillMark.fill(0, 0, L + 1);
    for (let c = 0; c < L; c++) {
      if (line[c] === FILLED) continue;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * SW1 + c] && bwd[j * SW2 + c + 1]) {
          canEmpty[c] = 1;
          break;
        }
      }
    }
    for (let j = 0; j < k; j++) {
      const len = clue[j]!;
      for (let s = 0; s + len <= L; s++) {
        if (this.emptyBefore[s + len]! - this.emptyBefore[s]! !== 0) continue;
        const left = j === 0 ? fwd[s] : s >= 1 && line[s - 1] !== FILLED && fwd[j * SW1 + s - 1];
        if (!left) continue;
        const e = s + len;
        const right =
          j === k - 1 ? bwd[k * SW2 + e] : e < L && line[e] !== FILLED && bwd[(j + 1) * SW2 + e + 1];
        if (!right) continue;
        fillMark[s]!++;
        fillMark[e]!--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += fillMark[c]!;
      const f = run > 0;
      const e = canEmpty[c] === 1;
      if (!f && !e) return { ok: false, count: 0 };
      out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
    }
    return { ok: true, count: t.total };
  }

  /** Whether a full grid satisfies every clue. */
  verify(grid: Int8Array): boolean {
    const { W, H, rows, cols } = this;
    const same = (a: number[], b: number[]): boolean => a.length === b.length && a.every((v, i) => v === b[i]);
    for (let y = 0; y < H; y++) {
      if (!same(lineClue(grid.subarray(y * W, (y + 1) * W)), rows[y]!)) return false;
    }
    for (let x = 0; x < W; x++) {
      const col = new Int8Array(H);
      for (let y = 0; y < H; y++) col[y] = grid[y * W + x]!;
      if (!same(lineClue(col), cols[x]!)) return false;
    }
    return true;
  }

  /**
   * Line solving to a fixed point on `grid` (changed in place). Only the lines
   * `rowInit`/`colInit` name (null: every line) are solved first; a change
   * marks the lines it crosses dirty, so a search node re-solves only what its
   * branch touched. rowCount/colCount hold each line's placement count from
   * its latest solve, fresh at the fixed point.
   * 'solved' | 'stuck' | 'contradiction'.
   */
  propagate(grid: Int8Array, rowInit: Uint8Array | null, colInit: Uint8Array | null): string {
    const { W, H, rows, cols } = this;
    const rowDirty = this.rowDirty;
    const colDirty = this.colDirty;
    const rowBuf = this.rowBuf;
    const rowOut = this.rowOut;
    const colBuf = this.colBuf;
    const colOut = this.colOut;
    for (let y = 0; y < H; y++) rowDirty[y] = rowInit ? rowInit[y]! : 1;
    for (let x = 0; x < W; x++) colDirty[x] = colInit ? colInit[x]! : 1;
    for (;;) {
      let changed = false;
      for (let y = 0; y < H; y++) {
        if (!rowDirty[y]) continue;
        rowDirty[y] = 0;
        let unk = 0;
        for (let x = 0; x < W; x++) {
          rowBuf[x] = grid[y * W + x]!;
          if (rowBuf[x] === UNKNOWN) unk++;
        }
        if (unk === 0) {
          this.rowCount[y] = 1;
          continue;
        }
        const r = this.solveLine(rowBuf, rows[y]!, rowOut);
        if (!r.ok) return 'contradiction';
        this.rowCount[y] = r.count;
        for (let x = 0; x < W; x++) {
          if (rowOut[x] !== rowBuf[x]) {
            grid[y * W + x] = rowOut[x]!;
            colDirty[x] = 1;
            changed = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!colDirty[x]) continue;
        colDirty[x] = 0;
        let unk = 0;
        for (let y = 0; y < H; y++) {
          colBuf[y] = grid[y * W + x]!;
          if (colBuf[y] === UNKNOWN) unk++;
        }
        if (unk === 0) {
          this.colCount[x] = 1;
          continue;
        }
        const r = this.solveLine(colBuf, cols[x]!, colOut);
        if (!r.ok) return 'contradiction';
        this.colCount[x] = r.count;
        for (let y = 0; y < H; y++) {
          if (colOut[y] !== colBuf[y]) {
            grid[y * W + x] = colOut[y]!;
            rowDirty[y] = 1;
            changed = true;
          }
        }
      }
      if (!changed) break;
    }
    let unk = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unk++;
    this.lastUnknown = unk;
    if (unk === 0) return this.verify(grid) ? 'solved' : 'contradiction';
    return 'stuck';
  }

  /** One cell tried one way, on a copy: the copy and its propagate status. */
  trial(grid: Int8Array, cell: number, value: number): { grid: Int8Array; status: string } {
    const g = grid.slice();
    g[cell] = value;
    const rowInit = new Uint8Array(this.H);
    rowInit[(cell / this.W) | 0] = 1;
    const colInit = new Uint8Array(this.W);
    colInit[cell % this.W] = 1;
    const st = this.propagate(g, rowInit, colInit);
    return { grid: g, status: st };
  }

  /**
   * Probing: line solving, then every unknown cell tried filled and empty. A
   * value that contradicts is ruled out (the other trial's grid, with all its
   * propagations, is taken); the cells both trials agree on are set. It goes
   * on until a full pass moves nothing. 'solved' | 'stuck' | 'contradiction'.
   */
  probe(grid: Int8Array): string {
    // The grid arrives at a line-solving fixed point (settle propagates first).
    for (let moved = true; moved; ) {
      moved = false;
      for (let cell = 0; cell < grid.length; cell++) {
        if (grid[cell] !== UNKNOWN) continue;
        if (this.exhausted) return 'stuck';
        const a = this.trial(grid, cell, FILLED);
        if (a.status === 'solved') {
          grid.set(a.grid);
          return 'solved';
        }
        const b = this.trial(grid, cell, EMPTY);
        if (b.status === 'solved' && a.status === 'contradiction') {
          grid.set(b.grid);
          return 'solved';
        }
        if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
        let changed = false;
        if (a.status === 'contradiction') {
          grid.set(b.grid);
          changed = true;
        } else if (b.status === 'contradiction') {
          grid.set(a.grid);
          changed = true;
        } else {
          // The cells both trials agree on are forced. Re-solve only the
          // lines those cells touch: a full pass here would re-solve every
          // line for every probed cell, which dominates the probe's cost.
          const changedCells: number[] = [];
          for (let i = 0; i < grid.length; i++) {
            if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
              grid[i] = a.grid[i];
              changedCells.push(i);
              changed = true;
            }
          }
          if (changed) {
            const rowInit = new Uint8Array(this.H);
            const colInit = new Uint8Array(this.W);
            for (const c of changedCells) {
              rowInit[(c / this.W) | 0] = 1;
              colInit[c % this.W] = 1;
            }
            const r = this.propagate(grid, rowInit, colInit);
            if (r !== 'stuck') return r;
          }
        }
        if (changed) moved = true;
      }
    }
    return 'stuck';
  }

  /**
   * Settle a node: propagate, then probe, then one last propagate. The last
   * pass is load-bearing: probing works on copies and adopts trial grids, so
   * the shared line counts are stale until a full pass refreshes them for
   * the grid as it stands; branching reads those counts, so they must be
   * fresh here. It costs one pass per node, which is small beside a probe.
   */
  settle(grid: Int8Array, rowInit: Uint8Array | null, colInit: Uint8Array | null): string {
    let st = this.propagate(grid, rowInit, colInit);
    if (st !== 'stuck') return st;
    st = this.probe(grid);
    if (st !== 'stuck') return st;
    return this.propagate(grid, null, null);
  }

  /**
   * The line with the fewest placements left (at least two) among the lines
   * that still have unknown cells. Lines are scanned for unknowns directly,
   * so a stale count can only mis-rank, never pick a finished line.
   */
  pickBranch(grid: Int8Array): { isRow: boolean; idx: number; count: number } | null {
    let best: { isRow: boolean; idx: number; count: number } | null = null;
    for (let y = 0; y < this.H; y++) {
      let unk = 0;
      for (let x = 0; x < this.W; x++) if (grid[y * this.W + x] === UNKNOWN) unk++;
      if (unk === 0) continue;
      const c = this.rowCount[y]!;
      if (c >= 2 && (!best || c < best.count)) best = { isRow: true, idx: y, count: c };
    }
    for (let x = 0; x < this.W; x++) {
      let unk = 0;
      for (let y = 0; y < this.H; y++) if (grid[y * this.W + x] === UNKNOWN) unk++;
      if (unk === 0) continue;
      const c = this.colCount[x]!;
      if (c >= 2 && (!best || c < best.count)) best = { isRow: false, idx: x, count: c };
    }
    return best;
  }

  /** The cells of one line, copied out of the grid. */
  lineCells(grid: Int8Array, isRow: boolean, idx: number): Int8Array {
    if (isRow) return grid.slice(idx * this.W, (idx + 1) * this.W);
    const col = new Int8Array(this.H);
    for (let y = 0; y < this.H; y++) col[y] = grid[y * this.W + idx]!;
    return col;
  }

  /** Write a placement back into its line of the grid. */
  applyLine(grid: Int8Array, isRow: boolean, idx: number, placement: Int8Array): void {
    if (isRow) {
      for (let x = 0; x < this.W; x++) grid[idx * this.W + x] = placement[x]!;
    } else {
      for (let y = 0; y < this.H; y++) grid[y * this.W + idx] = placement[y]!;
    }
  }

  /** The first unknown cell of a line, as a grid index. */
  firstUnknownInLine(grid: Int8Array, isRow: boolean, idx: number): number {
    if (isRow) {
      for (let x = 0; x < this.W; x++) if (grid[idx * this.W + x] === UNKNOWN) return idx * this.W + x;
    } else {
      for (let y = 0; y < this.H; y++) if (grid[y * this.W + idx] === UNKNOWN) return y * this.W + idx;
    }
    return -1;
  }

  /**
   * Every placement of `line`'s blocks consistent with its known cells, in the
   * order the blocks fall left to right. Null when there are more than `cap`
   * of them (the caller then branches on a single cell instead).
   */
  enumPlacements(line: Int8Array, clue: number[], cap: number): Int8Array[] | null {
    const L = line.length;
    const k = clue.length;
    const SW1 = this.SW1;
    const SW2 = this.SW2;
    const t = this.computeTables(line, clue);
    if (!t.ok) return [];
    const { fwd, bwd, emptyBefore, filledBefore } = this;
    const noEmpty = (a: number, b: number): boolean => emptyBefore[b]! - emptyBefore[a]! === 0;
    const noFilled = (a: number, b: number): boolean => filledBefore[b]! - filledBefore[a]! === 0;
    const validBlock = (j: number, s: number): boolean => {
      const len = clue[j]!;
      const e = s + len;
      const left = j === 0 ? fwd[s] : s >= 1 && line[s - 1] !== FILLED && fwd[j * SW1 + s - 1];
      if (!left) return false;
      const right =
        j === k - 1 ? bwd[k * SW2 + e] : e < L && line[e] !== FILLED && bwd[(j + 1) * SW2 + e + 1];
      return !!right;
    };
    const placements: Int8Array[] = [];
    const cur = new Int8Array(L);
    let aborted = false;
    const rec = (j: number, pos: number): void => {
      if (aborted) return;
      if (placements.length > cap) {
        aborted = true;
        return;
      }
      if (j === k) {
        if (pos < L && !noFilled(pos, L)) return;
        const p = new Int8Array(L);
        const end = Math.min(pos, L);
        for (let i = 0; i < end; i++) p[i] = cur[i]!;
        for (let i = end; i < L; i++) p[i] = EMPTY;
        placements.push(p);
        return;
      }
      if (j > 0 && line[pos - 1] === FILLED) return;
      const len = clue[j]!;
      for (let s = pos; s + len <= L; s++) {
        if (aborted) return;
        if (!noFilled(pos, s)) break;
        if (!noEmpty(s, s + len)) continue;
        if (!validBlock(j, s)) continue;
        for (let i = pos; i < s; i++) cur[i] = EMPTY;
        for (let i = s; i < s + len; i++) cur[i] = FILLED;
        if (s + len < L) cur[s + len] = EMPTY;
        rec(j + 1, s + len + 1);
      }
    };
    rec(0, 0);
    return aborted ? null : placements;
  }

  /**
   * Depth-first search: propagate, then branch on the most constrained line.
   * Returns a solved grid, or null when the node budget runs out (best partial
   * grid is kept in this.best) or the tree is exhausted without a solution.
   */
  dfs(grid: Int8Array, rowInit: Uint8Array | null, colInit: Uint8Array | null): Int8Array | null {
    this.nodes++;
    if (this.nodes > MAX_NODES) {
      this.exhausted = true;
      return null;
    }
    const st = this.settle(grid, rowInit, colInit);
    if (st === 'contradiction') return null;
    if (st === 'solved') return grid;
    if (this.lastUnknown < this.bestUnknown) {
      this.bestUnknown = this.lastUnknown;
      this.best = grid.slice();
    }
    if (this.exhausted) return null;
    const br = this.pickBranch(grid);
    if (!br) return null;
    const line = this.lineCells(grid, br.isRow, br.idx);
    const clue = br.isRow ? this.rows[br.idx]! : this.cols[br.idx]!;
    if (br.count <= ENUM_CAP) {
      const placements = this.enumPlacements(line, clue, ENUM_CAP);
      if (placements) {
        for (const p of placements) {
          const g2 = grid.slice();
          this.applyLine(g2, br.isRow, br.idx, p);
          let r2: Uint8Array | null = null;
          let c2: Uint8Array | null = null;
          if (br.isRow) {
            r2 = new Uint8Array(this.H);
            r2[br.idx] = 1;
            c2 = new Uint8Array(this.W).fill(1);
          } else {
            c2 = new Uint8Array(this.W);
            c2[br.idx] = 1;
            r2 = new Uint8Array(this.H).fill(1);
          }
          const r = this.dfs(g2, r2, c2);
          if (r) return r;
          if (this.exhausted) return null;
        }
        return null;
      }
    }
    const cell = this.firstUnknownInLine(grid, br.isRow, br.idx);
    if (cell < 0) return null;
    const cx = cell % this.W;
    const cy = (cell / this.W) | 0;
    for (const v of [FILLED, EMPTY]) {
      const g2 = grid.slice();
      g2[cell] = v;
      const r2 = new Uint8Array(this.H);
      r2[cy] = 1;
      const c2 = new Uint8Array(this.W);
      c2[cx] = 1;
      const r = this.dfs(g2, r2, c2);
      if (r) return r;
      if (this.exhausted) return null;
    }
    return null;
  }

  /** A solved grid, or the fullest partial grid the search reached. */
  solve(): Int8Array {
    const grid = new Int8Array(this.W * this.H);
    const r = this.dfs(grid, null, null);
    if (r) return r;
    return this.best ?? grid;
  }
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const grid = new Solver(puzzle).solve();
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}
