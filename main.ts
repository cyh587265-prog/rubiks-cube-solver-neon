// Cyclic-Shift Two-Phase Rubik's Cube solver (Node 22, erasable TypeScript, deterministic work-budgeted).
// Combines:
//  1. Symmetry-reduced FlipSliceSym (64,430 BFS-sorted D4h classes) x Twist (2,187) exact Phase 1 pruning
//     (128 KB L1/L2 bloom + 1 MB exact d<=6 hash + 35.3 MB L3 2-bit table for d<=7, 8, 9, >=10).
//  2. Four D4h-reduced Phase 2 pruning tables (MCPerm, MEPerm, CCombP x EPerm, ECombP x CPerm).
//  3. Cyclic-Shift Two-Phase search (left-shift P of length k=0..5 + Phase 1 + Phase 2 across 3 axes x fwd/inv),
//     which finds solutions whose G1 subgroup segment sits anywhere in the solution (start, middle, or end).
//  4. Deterministic weighted cross-cube priority budgeting across the 10-instance set (zero clock calls).

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ------------------------------------------------------------------ 1. Cubie model & facelet I/O

const FACES = 'URFDLB';
const fIdx = (face: string, n: number): number => 9 * FACES.indexOf(face) + n - 1;
const CORNER_FACELET: readonly (readonly number[])[] = [
  [fIdx('U', 9), fIdx('R', 1), fIdx('F', 3)], [fIdx('U', 7), fIdx('F', 1), fIdx('L', 3)],
  [fIdx('U', 1), fIdx('L', 1), fIdx('B', 3)], [fIdx('U', 3), fIdx('B', 1), fIdx('R', 3)],
  [fIdx('D', 3), fIdx('F', 9), fIdx('R', 7)], [fIdx('D', 1), fIdx('L', 9), fIdx('F', 7)],
  [fIdx('D', 7), fIdx('B', 9), fIdx('L', 7)], [fIdx('D', 9), fIdx('R', 9), fIdx('B', 7)],
];
const EDGE_FACELET: readonly (readonly number[])[] = [
  [fIdx('U', 6), fIdx('R', 2)], [fIdx('U', 8), fIdx('F', 2)], [fIdx('U', 4), fIdx('L', 2)], [fIdx('U', 2), fIdx('B', 2)],
  [fIdx('D', 6), fIdx('R', 8)], [fIdx('D', 2), fIdx('F', 8)], [fIdx('D', 4), fIdx('L', 8)], [fIdx('D', 8), fIdx('B', 8)],
  [fIdx('F', 6), fIdx('R', 4)], [fIdx('F', 4), fIdx('L', 6)], [fIdx('B', 6), fIdx('L', 4)], [fIdx('B', 4), fIdx('R', 6)],
];
const CORNER_COLOR = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOR = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];

interface BasicMove {
  cp: readonly number[];
  co: readonly number[];
  ep: readonly number[];
  eo: readonly number[];
}

const BASIC: readonly BasicMove[] = [
  { cp: [3, 0, 1, 2, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [4, 1, 2, 0, 7, 5, 6, 3], co: [2, 0, 0, 1, 1, 0, 0, 2], ep: [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [1, 5, 2, 3, 0, 4, 6, 7], co: [1, 2, 0, 0, 2, 1, 0, 0], ep: [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11], eo: [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0] },
  { cp: [0, 1, 2, 3, 5, 6, 7, 4], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [0, 2, 6, 3, 4, 1, 5, 7], co: [0, 1, 2, 0, 0, 2, 1, 0], ep: [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [0, 1, 3, 7, 4, 5, 2, 6], co: [0, 0, 1, 2, 0, 0, 2, 1], ep: [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7], eo: [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1] },
];

class Cube {
  cp: Int8Array;
  co: Int8Array;
  ep: Int8Array;
  eo: Int8Array;

  constructor(o?: Cube) {
    this.cp = o ? Int8Array.from(o.cp) : Int8Array.from([0, 1, 2, 3, 4, 5, 6, 7]);
    this.co = o ? Int8Array.from(o.co) : new Int8Array(8);
    this.ep = o ? Int8Array.from(o.ep) : Int8Array.from([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]);
    this.eo = o ? Int8Array.from(o.eo) : new Int8Array(12);
  }

  clone(): Cube { return new Cube(this); }

  multiply(m: BasicMove): this {
    const cp = new Int8Array(8), co = new Int8Array(8);
    for (let to = 0; to < 8; to++) {
      const from = m.cp[to];
      cp[to] = this.cp[from];
      co[to] = (this.co[from] + m.co[to]) % 3;
    }
    const ep = new Int8Array(12), eo = new Int8Array(12);
    for (let to = 0; to < 12; to++) {
      const from = m.ep[to];
      ep[to] = this.ep[from];
      eo[to] = this.eo[from] ^ m.eo[to];
    }
    this.cp = cp; this.co = co; this.ep = ep; this.eo = eo;
    return this;
  }

  turn(m: number): this {
    const face = BASIC[(m / 3) | 0];
    for (let k = 0; k <= m % 3; k++) this.multiply(face);
    return this;
  }

  apply(moves: readonly number[]): this {
    for (let i = 0; i < moves.length; i++) this.turn(moves[i]);
    return this;
  }

  isSolved(): boolean {
    for (let i = 0; i < 8; i++) if (this.cp[i] !== i || this.co[i] !== 0) return false;
    for (let i = 0; i < 12; i++) if (this.ep[i] !== i || this.eo[i] !== 0) return false;
    return true;
  }

  toFacelets(): string {
    const out = new Array<string>(54);
    for (let i = 0; i < 6; i++) out[9 * i + 4] = FACES[i];
    for (let i = 0; i < 8; i++) for (let n = 0; n < 3; n++) out[CORNER_FACELET[i][(n + this.co[i]) % 3]] = CORNER_COLOR[this.cp[i]][n];
    for (let i = 0; i < 12; i++) for (let n = 0; n < 2; n++) out[EDGE_FACELET[i][(n + this.eo[i]) % 2]] = EDGE_COLOR[this.ep[i]][n];
    return out.join('');
  }

  static fromFacelets(s: string): Cube {
    const c = new Cube();
    for (let i = 0; i < 8; i++) {
      let ori = 0;
      while (ori < 3 && s[CORNER_FACELET[i][ori]] !== 'U' && s[CORNER_FACELET[i][ori]] !== 'D') ori++;
      const c0 = s[CORNER_FACELET[i][ori]];
      const c1 = s[CORNER_FACELET[i][(ori + 1) % 3]];
      const c2 = s[CORNER_FACELET[i][(ori + 2) % 3]];
      const j = CORNER_COLOR.findIndex((cc) => cc[0] === c0 && cc[1] === c1 && cc[2] === c2);
      c.cp[i] = j;
      c.co[i] = ori;
    }
    for (let i = 0; i < 12; i++) {
      const a = s[EDGE_FACELET[i][0]], b = s[EDGE_FACELET[i][1]];
      let j = EDGE_COLOR.findIndex((ec) => ec[0] === a && ec[1] === b);
      let o = 0;
      if (j < 0) { j = EDGE_COLOR.findIndex((ec) => ec[0] === b && ec[1] === a); o = 1; }
      c.ep[i] = j;
      c.eo[i] = o;
    }
    return c;
  }
}

const moveName = (m: number): string => FACES[(m / 3) | 0] + ['', '2', "'"][m % 3];

function invertCube(c: Cube): Cube {
  const inv = new Cube();
  for (let i = 0; i < 8; i++) { inv.cp[c.cp[i]] = i; inv.co[c.cp[i]] = (3 - c.co[i]) % 3; }
  for (let i = 0; i < 12; i++) { inv.ep[c.ep[i]] = i; inv.eo[c.ep[i]] = c.eo[i]; }
  return inv;
}

// ------------------------------------------------------------------ 2. Exact 48 cube symmetries

interface Sym { perm: Int8Array; faceMap: Int8Array; }

const SYM: Sym[] = [];
{
  const FACE_BASIS = [
    [[0, 1, 0], [1, 0, 0], [0, 0, 1]],
    [[1, 0, 0], [0, 0, -1], [0, -1, 0]],
    [[0, 0, 1], [1, 0, 0], [0, -1, 0]],
    [[0, -1, 0], [1, 0, 0], [0, 0, -1]],
    [[-1, 0, 0], [0, 0, 1], [0, -1, 0]],
    [[0, 0, -1], [-1, 0, 0], [0, -1, 0]],
  ];
  const faceletKey = new Map<string, number>();
  const faceletPos: number[][] = [];
  for (let f = 0; f < 6; f++) {
    const [n, rx, dy] = FACE_BASIS[f];
    for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) {
      const dr = r - 1, dc = c - 1;
      const px = n[0] + dc * rx[0] + dr * dy[0], py = n[1] + dc * rx[1] + dr * dy[1], pz = n[2] + dc * rx[2] + dr * dy[2];
      faceletPos.push([px, py, pz, n[0], n[1], n[2]]);
      faceletKey.set(`${px},${py},${pz},${n[0]},${n[1]},${n[2]}`, f * 9 + r * 3 + c);
    }
  }
  const makeSym = (fn: (x: number, y: number, z: number) => [number, number, number]): Sym => {
    const perm = new Int8Array(54), faceMap = new Int8Array(6);
    for (let i = 0; i < 54; i++) {
      const [px, py, pz, nx, ny, nz] = faceletPos[i];
      const [qx, qy, qz] = fn(px, py, pz), [mx, my, mz] = fn(nx, ny, nz);
      perm[i] = faceletKey.get(`${qx},${qy},${qz},${mx},${my},${mz}`)!;
    }
    for (let f = 0; f < 6; f++) faceMap[f] = (perm[f * 9 + 4] / 9) | 0;
    return { perm, faceMap };
  };
  const compose = (a: Sym, b: Sym): Sym => {
    const perm = new Int8Array(54), faceMap = new Int8Array(6);
    for (let i = 0; i < 54; i++) perm[i] = b.perm[a.perm[i]];
    for (let f = 0; f < 6; f++) faceMap[f] = b.faceMap[a.faceMap[f]];
    return { perm, faceMap };
  };
  const S_URF3 = makeSym((x, y, z) => [z, x, y]);
  const S_F2   = makeSym((x, y, z) => [-x, -y, z]);
  const S_U4   = makeSym((x, y, z) => [-z, y, x]);
  const S_LR2  = makeSym((x, y, z) => [-x, y, z]);
  let cURF = makeSym((x, y, z) => [x, y, z]);
  for (let urf3 = 0; urf3 < 3; urf3++) {
    let cF2 = cURF;
    for (let f2 = 0; f2 < 2; f2++) {
      let cU4 = cF2;
      for (let u4 = 0; u4 < 4; u4++) {
        let cLR2 = cU4;
        for (let lr2 = 0; lr2 < 2; lr2++) { SYM.push(cLR2); cLR2 = compose(cLR2, S_LR2); }
        cU4 = compose(cU4, S_U4);
      }
      cF2 = compose(cF2, S_F2);
    }
    cURF = compose(cURF, S_URF3);
  }
}

function conjCube(cube: Cube, s: number): Cube {
  const f = cube.toFacelets(), out = new Array<string>(54), { perm, faceMap } = SYM[s];
  for (let i = 0; i < 54; i++) out[perm[i]] = FACES[faceMap[FACES.indexOf(f[i])]];
  return Cube.fromFacelets(out.join(''));
}

const symInv = new Int8Array(48);
const symMult16 = new Int8Array(16 * 16);
{
  const symKey = new Map<string, number>();
  for (let s = 0; s < 48; s++) symKey.set(SYM[s].perm.join(','), s);
  const comp = new Int8Array(54);
  for (let i = 0; i < 48; i++) {
    for (let j = 0; j < 48; j++) {
      for (let t = 0; t < 54; t++) comp[t] = SYM[j].perm[SYM[i].perm[t]];
      const k = symKey.get(comp.join(','))!;
      if (k === 0) symInv[i] = j;
      if (i < 16 && j < 16) symMult16[(i << 4) | j] = k;
    }
  }
}

const baseMoves = Array.from({ length: 18 }, (_, m) => new Cube().turn(m));
const moveConj = new Int8Array(18 * 48);
const moveConj16 = new Int8Array(18 * 16);
const moveInv = new Int8Array(18);
{
  const moveKey = new Map<string, number>(baseMoves.map((c, m) => [c.toFacelets(), m]));
  for (let m = 0; m < 18; m++) {
    moveInv[m] = ((m / 3) | 0) * 3 + (2 - (m % 3));
    for (let s = 0; s < 48; s++) {
      const k = moveKey.get(conjCube(baseMoves[m], s).toFacelets())!;
      moveConj[m * 48 + s] = k;
      if (s < 16) moveConj16[(m << 4) | s] = k;
    }
  }
}

const mCp = baseMoves.map((c) => Int8Array.from(c.cp));
const mCo = baseMoves.map((c) => Int8Array.from(c.co));
const mEp = baseMoves.map((c) => Int8Array.from(c.ep));
const mEo = baseMoves.map((c) => Int8Array.from(c.eo));

const MOVES2 = [0, 1, 2, 4, 7, 9, 10, 11, 13, 16];
const NON_MOVES2 = Int8Array.from([3, 5, 6, 8, 12, 14, 15, 17]);
const IN_MOVES2 = new Uint8Array(18);
for (const m of MOVES2) IN_MOVES2[m] = 1;
const MOVE_FACE = Int8Array.from({ length: 18 }, (_, m) => (m / 3) | 0);
const M2_FACE = Int8Array.from(MOVES2.map((m) => (m / 3) | 0));

const NEXT1 = Array.from({ length: 7 }, (_, last) => {
  const out: number[] = [];
  for (let f = 0; f < 6; f++) if (last === 6 || (f !== last && f !== last - 3)) for (let p = 0; p < 3; p++) out.push(f * 3 + p);
  return Int8Array.from(out);
});
const NEXT1_MS = Array.from({ length: 7 * 16 }, (_, idx) => {
  const last = idx >> 4, s = idx & 15, n = NEXT1[last], out = new Int8Array(n.length);
  for (let i = 0; i < n.length; i++) out[i] = moveConj16[(n[i] << 4) | s];
  return out;
});
const ALLOW_MS_MASK = new Int32Array(7 * 16);
for (let idx = 0; idx < 7 * 16; idx++) {
  const nms = NEXT1_MS[idx];
  let m = 0;
  for (let i = 0; i < nms.length; i++) m |= (1 << nms[i]);
  ALLOW_MS_MASK[idx] = m;
}
const NEXT_NON2 = Array.from({ length: 7 }, (_, last) =>
  Int8Array.from(Array.from(NON_MOVES2).filter((m) => { const f = (m / 3) | 0; return last === 6 || (f !== last && f !== last - 3); })),
);
const NEXT2 = Array.from({ length: 7 }, (_, last) => {
  const out: number[] = [];
  for (let m2 = 0; m2 < 10; m2++) { const f = M2_FACE[m2]; if (last === 6 || (f !== last && f !== last - 3)) out.push(m2); }
  return Int8Array.from(out);
});
const NEXT2_FIRST = Array.from({ length: 7 }, (_, last) => {
  const out: number[] = [];
  for (let m2 = 0; m2 < 10; m2++) { const f = M2_FACE[m2]; if (last === 6 || f !== last) out.push(m2); }
  return Int8Array.from(out);
});

// ------------------------------------------------------------------ 3. Coordinates & Move/Pruning Tables

const Cnk = Array.from({ length: 13 }, () => new Int32Array(13));
for (let n = 0; n <= 12; n++) { Cnk[n][0] = 1; for (let k = 1; k <= n; k++) Cnk[n][k] = Cnk[n - 1][k - 1] + Cnk[n - 1][k]; }
const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];

const maskToSlice = new Uint16Array(4096);
for (let mask = 0; mask < 4096; mask++) {
  let bits = 0; for (let j = 0; j < 12; j++) if ((mask >> j) & 1) bits++;
  if (bits !== 4) continue;
  let a = 0, x = 0; for (let j = 11; j >= 0; j--) if ((mask >> j) & 1) { a += Cnk[11 - j][x + 1]; x++; }
  maskToSlice[mask] = a;
}

function getTwistArr(co: Int8Array): number { let v = 0; for (let i = 0; i < 7; i++) v = v * 3 + co[i]; return v; }
function setTwistArr(co: Int8Array, v: number): void { let s = 0; for (let i = 6; i >= 0; i--) { const o = v % 3; co[i] = o; s += o; v = (v / 3) | 0; } co[7] = (3 - (s % 3)) % 3; }
function getFlipArr(eo: Int8Array): number { let v = 0; for (let i = 0; i < 11; i++) v = (v << 1) | eo[i]; return v; }
function setFlipArr(eo: Int8Array, v: number): void { let s = 0; for (let i = 10; i >= 0; i--) { const o = v & 1; eo[i] = o; s ^= o; v >>= 1; } eo[11] = s; }
function setSliceArr(ep: Int8Array, a: number): void { let x = 3, se = 8, oe = 0; for (let j = 0; j < 12; j++) { const cn = Cnk[11 - j][x + 1]; if (a >= cn) { ep[j] = se++; a -= cn; x--; } else ep[j] = oe++; } }
function getPerm8(arr: Int8Array): number { let v = 0; for (let i = 0; i < 7; i++) { let s = 0; for (let j = i + 1; j < 8; j++) if (arr[j] < arr[i]) s++; v = (v + s) * (7 - i); } return v; }
const _used8 = new Uint8Array(8);
function setPerm8(arr: Int8Array, idx: number): void { const used = _used8; used.fill(0); for (let i = 0; i < 8; i++) { const f = FACT[7 - i]; let q = (idx / f) | 0; idx -= q * f; let x = 0; while (used[x] || q-- > 0) x++; arr[i] = x; used[x] = 1; } }
function getSubsetPerm(arr: Int8Array, n: number, start: number, count: number, fromEnd: boolean): number {
  let a = 0, x = 0; const our = new Int8Array(count);
  if (fromEnd) { for (let j = n - 1; j >= 0; j--) if (arr[j] >= start && arr[j] < start + count) { a += Cnk[n - 1 - j][x + 1]; our[count - 1 - x] = arr[j] - start; x++; } }
  else { for (let j = 0; j < n; j++) if (arr[j] >= start && arr[j] < start + count) { a += Cnk[j][x + 1]; our[x] = arr[j] - start; x++; } }
  let b = 0; for (let i = 0; i < count - 1; i++) { let s = 0; for (let j = i + 1; j < count; j++) if (our[j] < our[i]) s++; b = (b + s) * (count - 1 - i); }
  return a * FACT[count] + b;
}
function setSubsetPerm(arr: Int8Array, n: number, start: number, count: number, fromEnd: boolean, index: number): void {
  const maxB = FACT[count]; let b = index % maxB, a = (index / maxB) | 0;
  const our = new Int8Array(count), used = new Uint8Array(count);
  for (let i = 0; i < count; i++) { const f = FACT[count - 1 - i]; let q = (b / f) | 0; b -= q * f; let x = 0; while (used[x] || q-- > 0) x++; our[i] = x + start; used[x] = 1; }
  arr.fill(-1, 0, n); let x = count - 1;
  if (fromEnd) { for (let j = 0; j < n; j++) { const c = Cnk[n - 1 - j][x + 1]; if (a >= c) { arr[j] = our[count - 1 - x]; a -= c; x--; } } }
  else { for (let j = n - 1; j >= 0; j--) { const c = Cnk[j][x + 1]; if (a >= c) { arr[j] = our[x]; a -= c; x--; } } }
}
function getComb8(arr: Int8Array): number { let a = 0, x = 0; for (let j = 0; j < 8; j++) if (arr[j] < 4) { a += Cnk[j][x + 1]; x++; } return a; }
function getParity(arr: Int8Array, n: number): number { let s = 0; for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) if (arr[i] > arr[j]) s++; return s & 1; }

const N_TWIST = 2187, N_FLIP = 2048, N_SLICE = 495, N_FS = N_SLICE * N_FLIP, N_FS_CLASS = 64430;
const N_FRtoBR = 11880, N_CPERM = 40320, N_EPERM = 40320, N_MPERM = 24, N_COMB = 70;

const twistMove = new Uint16Array(N_TWIST * 18);
const flipMove = new Uint16Array(N_FLIP * 18);
const frtobrMove = new Uint16Array(N_FRtoBR * 18);
const sliceMove = new Uint16Array(N_SLICE * 18);
const cpermMove = new Uint16Array(N_CPERM * 18);
const urtoulMove = new Uint16Array(1320 * 18);
const ubtodfMove = new Uint16Array(1320 * 18);
const epermMove2 = new Uint16Array(N_EPERM * 10);
const cpermMove2 = new Uint16Array(N_CPERM * 10);
const mpermMove2 = new Uint8Array(N_MPERM * 10);

{
  const a8 = new Int8Array(8), b8 = new Int8Array(8), a12 = new Int8Array(12), b12 = new Int8Array(12);
  for (let i = 0; i < N_TWIST; i++) { setTwistArr(a8, i); for (let m = 0; m < 18; m++) { const mcp = mCp[m], mco = mCo[m]; for (let j = 0; j < 8; j++) b8[j] = (a8[mcp[j]] + mco[j]) % 3; twistMove[i * 18 + m] = getTwistArr(b8); } }
  for (let i = 0; i < N_FLIP; i++) { setFlipArr(a12, i); for (let m = 0; m < 18; m++) { const mep = mEp[m], meo = mEo[m]; for (let j = 0; j < 12; j++) b12[j] = a12[mep[j]] ^ meo[j]; flipMove[i * 18 + m] = getFlipArr(b12); } }
  for (let i = 0; i < N_FRtoBR; i++) { setSubsetPerm(a12, 12, 8, 4, true, i); for (let m = 0; m < 18; m++) { const mep = mEp[m]; for (let j = 0; j < 12; j++) b12[j] = a12[mep[j]]; frtobrMove[i * 18 + m] = getSubsetPerm(b12, 12, 8, 4, true); } }
  for (let sl = 0; sl < N_SLICE; sl++) for (let m = 0; m < 18; m++) sliceMove[sl * 18 + m] = (frtobrMove[sl * 24 * 18 + m] / 24) | 0;
  for (let mp = 0; mp < N_MPERM; mp++) for (let m2 = 0; m2 < 10; m2++) mpermMove2[mp * 10 + m2] = frtobrMove[mp * 18 + MOVES2[m2]];
  for (let i = 0; i < 1320; i++) {
    setSubsetPerm(a12, 12, 0, 3, false, i); for (let m = 0; m < 18; m++) { const mep = mEp[m]; for (let j = 0; j < 12; j++) b12[j] = a12[mep[j]]; urtoulMove[i * 18 + m] = getSubsetPerm(b12, 12, 0, 3, false); }
    setSubsetPerm(a12, 12, 3, 3, false, i); for (let m = 0; m < 18; m++) { const mep = mEp[m]; for (let j = 0; j < 12; j++) b12[j] = a12[mep[j]]; ubtodfMove[i * 18 + m] = getSubsetPerm(b12, 12, 3, 3, false); }
  }
  const m2Ep = MOVES2.map((m) => mEp[m]);
  const eGen = [0, 3, 4, 5, 8, 9];
  for (let i = 0; i < N_CPERM; i++) {
    setPerm8(a8, i);
    const cB = i * 18, eB = i * 10;
    for (let f = 0; f < 6; f++) {
      const m = f * 3, mcp = mCp[m];
      for (let j = 0; j < 8; j++) b8[j] = a8[mcp[j]];
      cpermMove[cB + m] = getPerm8(b8);
    }
    for (let gi = 0; gi < 6; gi++) {
      const m2 = eGen[gi], mep = m2Ep[m2];
      for (let j = 0; j < 8; j++) b8[j] = a8[mep[j]];
      epermMove2[eB + m2] = getPerm8(b8);
    }
  }
  for (let i = 0; i < N_CPERM; i++) {
    const cB = i * 18, eB = i * 10;
    for (let f = 0; f < 6; f++) {
      const m0 = f * 3;
      const p1 = cpermMove[cB + m0];
      const p2 = cpermMove[p1 * 18 + m0];
      cpermMove[cB + m0 + 1] = p2;
      cpermMove[cB + m0 + 2] = cpermMove[p2 * 18 + m0];
    }
    for (let m2 = 0; m2 < 10; m2++) cpermMove2[eB + m2] = cpermMove[cB + MOVES2[m2]];
    const u1 = epermMove2[eB], u2 = epermMove2[u1 * 10];
    epermMove2[eB + 1] = u2; epermMove2[eB + 2] = epermMove2[u2 * 10];
    const d1 = epermMove2[eB + 5], d2 = epermMove2[d1 * 10 + 5];
    epermMove2[eB + 6] = d2; epermMove2[eB + 7] = epermMove2[d2 * 10 + 5];
  }
}

const mergeEdge = new Int16Array(336 * 336).fill(-1);
{
  const a12 = new Int8Array(12), b12 = new Int8Array(12);
  for (let x = 0; x < 336; x++) {
    setSubsetPerm(a12, 12, 0, 3, false, x);
    for (let y = 0; y < 336; y++) {
      setSubsetPerm(b12, 12, 3, 3, false, y);
      let ok = true;
      for (let i = 0; i < 8; i++) if (a12[i] !== -1) { if (b12[i] !== -1) { ok = false; break; } b12[i] = a12[i]; }
      if (ok) mergeEdge[x * 336 + y] = getSubsetPerm(b12, 8, 0, 6, false);
    }
  }
}

const urtodfToEPerm = new Uint16Array(20160 * 2);
const cpermParity = new Uint8Array(N_CPERM), mpermParity = new Uint8Array(N_MPERM);
const cpermComb = new Uint8Array(N_CPERM), epermComb = new Uint8Array(N_EPERM);
{
  const arr = new Int8Array(8), e12 = new Int8Array(12), mArr = new Int8Array(4);
  for (let i = 0; i < N_CPERM; i++) {
    setPerm8(arr, i); const p = getParity(arr, 8), comb = getComb8(arr);
    cpermParity[i] = p; cpermComb[i] = comb; epermComb[i] = comb;
    urtodfToEPerm[getSubsetPerm(arr, 8, 0, 6, false) * 2 + p] = i;
  }
  for (let mp = 0; mp < N_MPERM; mp++) {
    setSubsetPerm(e12, 12, 8, 4, true, mp);
    for (let i = 0; i < 4; i++) mArr[i] = e12[8 + i] - 8;
    mpermParity[mp] = getParity(mArr, 4);
  }
}

const d4hCMap = Array.from({ length: 16 }, () => new Int8Array(8));
const d4hEMap = Array.from({ length: 16 }, () => new Int8Array(12));
const d4hEFlip = Array.from({ length: 16 }, () => new Int8Array(12));
{
  const cSlotOf = new Int8Array(54).fill(-1); for (let i = 0; i < 8; i++) cSlotOf[CORNER_FACELET[i][0]] = i;
  const eSlotOf = new Int8Array(54).fill(-1), eOriOf = new Int8Array(54).fill(0);
  for (let i = 0; i < 12; i++) { eSlotOf[EDGE_FACELET[i][0]] = i; eOriOf[EDGE_FACELET[i][0]] = 0; eSlotOf[EDGE_FACELET[i][1]] = i; eOriOf[EDGE_FACELET[i][1]] = 1; }
  for (let s = 0; s < 16; s++) {
    const { perm } = SYM[s];
    for (let i = 0; i < 8; i++) d4hCMap[s][i] = cSlotOf[perm[CORNER_FACELET[i][0]]];
    for (let i = 0; i < 12; i++) { const p0 = perm[EDGE_FACELET[i][0]]; d4hEMap[s][i] = eSlotOf[p0]; d4hEFlip[s][i] = eOriOf[p0]; }
  }
}

const twistConj = new Uint16Array(N_TWIST * 16);
const fsRawToSym = new Int32Array(N_FS).fill(-1);
const fsMove = new Int32Array(N_FS_CLASS * 18);
const CLS_LIMIT = new Int32Array(12).fill(N_FS_CLASS);
const ROW_WORDS1 = 69;
const prunLe8 = new Uint32Array(N_FS_CLASS * ROW_WORDS1);
const prunLe9 = new Uint32Array(N_FS_CLASS * ROW_WORDS1);
const prunLe2 = new Uint32Array(8 * ROW_WORDS1);
const prunLe3 = new Uint32Array(48 * ROW_WORDS1);
const prunLe4 = new Uint32Array(368 * ROW_WORDS1);
const fsMask1 = new Int32Array(8);
const fsMask2 = new Int32Array(48);
const fsMask3 = new Int32Array(368);
const fsMask4 = new Int32Array(3024);
const fsMask5 = new Int32Array(18088);
const fsMask6 = new Int32Array(53256);
const bloom5 = new Uint32Array(1 << 13);     // 32 KB 3-bit bloom for d<=5 (6,379 states, FP ~0.035%)
const smallBloom = new Uint32Array(1 << 17); // 512 KB 3-bit bloom for d<=6 (74,743 states, FP ~0.015%)
const HASH_MASK = (1 << 17) - 1, smallHash = new Int32Array(1 << 17);
const bloom7 = new Uint32Array(1 << 20);     // 4 MB 3-bit bloom for d<=7 (851,311 states, FP ~0.04%)
const D1_GOAL: Int8Array[] = new Array(16);
let D1_TW = 0;
const twistMoveConj = new Uint16Array(18 * 16 * N_TWIST);

{
  const sliceConj = new Uint16Array(N_SLICE * 16), sliceFlipXor = new Uint16Array(N_SLICE * 16), flipPerm = new Uint16Array(N_FLIP * 16);
  const co = new Int8Array(8), co2 = new Int8Array(8);
  for (let s = 0; s < 16; s++) {
    const isMirror = (s & 1) !== 0, cm = d4hCMap[s];
    for (let tw = 0; tw < N_TWIST; tw++) {
      setTwistArr(co, tw);
      for (let i = 0; i < 8; i++) { const o = co[i]; co2[cm[i]] = isMirror ? (o === 0 ? 0 : 3 - o) : o; }
      twistConj[(tw << 4) | s] = getTwistArr(co2);
    }
  }
  const ep = new Int8Array(12), eo = new Int8Array(12);
  for (let sl = 0; sl < N_SLICE; sl++) {
    setSliceArr(ep, sl);
    for (let s = 0; s < 16; s++) {
      const em = d4hEMap[s], ef = d4hEFlip[s], sfb = ef[8];
      let mask = 0, xorBits = 0;
      for (let i = 0; i < 12; i++) {
        const isp = ep[i] >= 8 ? 1 : 0, j = em[i];
        if (isp) mask |= (1 << j);
        if ((ef[i] ^ (isp ? sfb : 0)) && j < 11) xorBits |= (1 << (10 - j));
      }
      sliceConj[(sl << 4) | s] = maskToSlice[mask];
      sliceFlipXor[(sl << 4) | s] = xorBits;
    }
  }
  for (let fl = 0; fl < N_FLIP; fl++) {
    setFlipArr(eo, fl);
    for (let s = 0; s < 16; s++) {
      const em = d4hEMap[s]; let out = 0;
      for (let i = 0; i < 12; i++) { const j = em[i]; if (eo[i] && j < 11) out |= (1 << (10 - j)); }
      flipPerm[(fl << 4) | s] = out;
    }
  }

  // BFS-sorted FlipSliceSym classes
  const fsClassToRaw = new Int32Array(N_FS_CLASS), fsSelfSym = new Uint16Array(N_FS_CLASS);
  const reg = (raw: number, cls: number): void => {
    const sl = raw >> 11, fl = raw & 2047;
    fsClassToRaw[cls] = raw;
    let selfMask = 0;
    for (let s = 0; s < 16; s++) {
      const raw2 = (sliceConj[(sl << 4) | s] << 11) | (flipPerm[(fl << 4) | s] ^ sliceFlipXor[(sl << 4) | s]);
      if (raw2 === raw) selfMask |= (1 << s);
      if (fsRawToSym[raw2] === -1) fsRawToSym[raw2] = (cls << 4) | symInv[s];
    }
    fsSelfSym[cls] = selfMask;
  };
  let nClass = 0; reg(0, nClass++); CLS_LIMIT[0] = nClass;
  let head = 0;
  for (let d = 0; head < nClass; d++) {
    const levelEnd = nClass;
    while (head < levelEnd) {
      const raw = fsClassToRaw[head++], sl = raw >> 11, fl = raw & 2047;
      for (let m = 0; m < 18; m++) {
        const raw2 = (sliceMove[sl * 18 + m] << 11) | flipMove[fl * 18 + m];
        if (fsRawToSym[raw2] === -1) reg(raw2, nClass++);
      }
    }
    if (d + 1 < CLS_LIMIT.length) CLS_LIMIT[d + 1] = nClass;
  }
  for (let cls = 0; cls < N_FS_CLASS; cls++) {
    const raw = fsClassToRaw[cls], sl = raw >> 11, fl = raw & 2047, base = cls * 18;
    for (let m = 0; m < 18; m++) fsMove[base + m] = fsRawToSym[(sliceMove[sl * 18 + m] << 11) | flipMove[fl * 18 + m]];
  }
  {
    const c2 = CLS_LIMIT[2], c3 = CLS_LIMIT[3], c4 = CLS_LIMIT[4], c5 = CLS_LIMIT[5], c6 = CLS_LIMIT[6], c7 = CLS_LIMIT[7];
    for (let cls = 0; cls < c7; cls++) {
      const base = cls * 18;
      let m1 = 0, m2 = 0, m3 = 0, m4 = 0, m5 = 0, m6 = 0;
      for (let ms = 0; ms < 18; ms++) {
        const nc = fsMove[base + ms] >> 4;
        const bit = 1 << ms;
        if (nc < c6) {
          m6 |= bit;
          if (nc < c5) {
            m5 |= bit;
            if (nc < c4) {
              m4 |= bit;
              if (nc < c3) {
                m3 |= bit;
                if (nc < c2) {
                  m2 |= bit;
                  if (nc === 1) m1 |= bit;
                }
              }
            }
          }
        }
      }
      fsMask6[cls] = m6;
      if (cls < c6) fsMask5[cls] = m5;
      if (cls < c5) fsMask4[cls] = m4;
      if (cls < c4) fsMask3[cls] = m3;
      if (cls < c3) fsMask2[cls] = m2;
      if (cls < c2) fsMask1[cls] = m1;
    }
  }

  // Build exact prunLe2/3/4 + bloom5/smallBloom/bloom7 + smallHash + 1-bit prunLe8/prunLe9
  const insertB7 = (idx: number): void => {
    const h = Math.imul(idx + 1, 2654435761) >>> 0;
    bloom7[h >>> 12] |= (1 << (h & 31)) | (1 << ((h >>> 5) & 31)) | (1 << (((h >>> 10) ^ (h >>> 22)) & 31));
  };
  const insertSmall = (idx: number, d: number): void => {
    const h = Math.imul(idx + 1, 2654435761) >>> 0;
    const bm3 = (1 << (h & 31)) | (1 << ((h >>> 5) & 31)) | (1 << (((h >>> 10) ^ (h >>> 22)) & 31));
    smallBloom[h >>> 15] |= bm3;
    if (d <= 5) bloom5[h >>> 19] |= bm3;
    let slot = (h >>> 15) & HASH_MASK;
    const val = ((idx + 1) << 3) | d;
    while (smallHash[slot] !== 0) slot = (slot + 1) & HASH_MASK;
    smallHash[slot] = val;
  };
  prunLe8[0] = 1;
  let q = new Int32Array(100000), qNext = new Int32Array(800000);
  q[0] = 0; let qLen = 1;
  for (let depth = 0; depth <= 6; depth++) {
    const nextD = depth + 1; let nLen = 0;
    for (let qi = 0; qi < qLen; qi++) {
      const idx = q[qi], cls = (idx / N_TWIST) | 0, tw = idx - cls * N_TWIST, fsBase = cls * 18, twBase = tw * 18;
      for (let m = 0; m < 18; m++) {
        const fm = fsMove[fsBase + m], cls2 = fm >> 4, s2 = fm & 15, rW = cls2 * ROW_WORDS1;
        const tw2 = twistConj[(twistMove[twBase + m] << 4) | s2], w = rW + (tw2 >> 5), bit = 1 << (tw2 & 31);
        if ((prunLe8[w] & bit) === 0) {
          prunLe8[w] |= bit;
          if (nextD === 1) D1_TW = tw2;
          if (nextD <= 2) prunLe2[w] |= bit;
          if (nextD <= 3) prunLe3[w] |= bit;
          if (nextD <= 4) prunLe4[w] |= bit;
          const idx2 = cls2 * N_TWIST + tw2;
          if (nextD <= 6) insertSmall(idx2, nextD);
          insertB7(idx2);
          qNext[nLen++] = idx2;
          const self = fsSelfSym[cls2];
          if (self !== 1) {
            const tw2Base = tw2 << 4;
            for (let s = 1; s < 16; s++) if ((self >> s) & 1) {
              const tw3 = twistConj[tw2Base | s], w3 = rW + (tw3 >> 5), bit3 = 1 << (tw3 & 31);
              if ((prunLe8[w3] & bit3) === 0) {
                prunLe8[w3] |= bit3;
                if (nextD <= 2) prunLe2[w3] |= bit3;
                if (nextD <= 3) prunLe3[w3] |= bit3;
                if (nextD <= 4) prunLe4[w3] |= bit3;
                const idx3 = cls2 * N_TWIST + tw3;
                if (nextD <= 6) insertSmall(idx3, nextD);
                insertB7(idx3);
                qNext[nLen++] = idx3;
              }
            }
          }
        }
      }
    }
    const tmp = q; q = qNext; qNext = tmp; qLen = nLen;
    if (depth < 5 && qNext.length < nLen * 12) qNext = new Int32Array(Math.min(800000, nLen * 12));
  }
  for (let m = 0; m < 18; m++) for (let s = 0; s < 16; s++) {
    const base = (m * 16 + s) * N_TWIST;
    for (let tw = 0; tw < N_TWIST; tw++) twistMoveConj[base + tw] = twistConj[(twistMove[tw * 18 + m] << 4) | s];
  }
  const prunLe7 = prunLe8.slice();
  for (let qi = 0; qi < qLen; qi++) {
    const idx = q[qi], cls = (idx / N_TWIST) | 0, tw = idx - cls * N_TWIST, fsBase = cls * 18;
    for (let m = 0; m < 18; m++) {
      const fm = fsMove[fsBase + m], cls2 = fm >> 4, s2 = fm & 15;
      const tw2 = twistMoveConj[(m * 16 + s2) * N_TWIST + tw];
      prunLe8[cls2 * ROW_WORDS1 + (tw2 >> 5)] |= (1 << (tw2 & 31));
    }
  }
  const twList = new Uint16Array(N_TWIST);
  for (let cls = 0; cls < N_FS_CLASS; cls++) {
    const self = fsSelfSym[cls];
    if (self === 1) continue;
    const r1 = cls * ROW_WORDS1;
    let cnt = 0;
    for (let wi = 0; wi < ROW_WORDS1; wi++) {
      let m1 = prunLe8[r1 + wi] & ~prunLe7[r1 + wi];
      if (m1 === 0) continue;
      const baseTw = wi << 5;
      while (m1 !== 0) {
        const lsb = m1 & -m1;
        const tw = baseTw + (31 - Math.clz32(lsb));
        if (tw < N_TWIST) twList[cnt++] = tw;
        m1 ^= lsb;
      }
    }
    for (let i = 0; i < cnt; i++) {
      const twBase = twList[i] << 4;
      for (let s = 1; s < 16; s++) if ((self >> s) & 1) {
        const tw3 = twistConj[twBase | s];
        prunLe8[r1 + (tw3 >> 5)] |= (1 << (tw3 & 31));
      }
    }
  }
  prunLe9.set(prunLe8);
  for (let cls = 0; cls < N_FS_CLASS; cls++) {
    const r1 = cls * ROW_WORDS1; let cnt = 0;
    for (let wi = 0; wi < ROW_WORDS1; wi++) {
      let m1 = prunLe8[r1 + wi] & ~prunLe7[r1 + wi];
      if (m1 === 0) continue;
      const baseTw = wi << 5;
      while (m1 !== 0) {
        const lsb = m1 & -m1;
        const tw = baseTw + (31 - Math.clz32(lsb));
        if (tw < N_TWIST) twList[cnt++] = tw;
        m1 ^= lsb;
      }
    }
    if (cnt === 0) continue;
    const fsBase = cls * 18;
    for (let m = 0; m < 18; m++) {
      const fm = fsMove[fsBase + m], cls2 = fm >> 4, s2 = fm & 15, rW2 = cls2 * ROW_WORDS1;
      const tmcBase = (m * 16 + s2) * N_TWIST;
      for (let i = 0; i < cnt; i++) {
        const tw2 = twistMoveConj[tmcBase + twList[i]];
        prunLe9[rW2 + (tw2 >> 5)] |= (1 << (tw2 & 31));
      }
    }
  }
  for (let cls = 0; cls < N_FS_CLASS; cls++) {
    const self = fsSelfSym[cls];
    if (self === 1) continue;
    const r1 = cls * ROW_WORDS1; let cnt = 0;
    for (let wi = 0; wi < ROW_WORDS1; wi++) {
      let m2 = prunLe9[r1 + wi] & ~prunLe8[r1 + wi];
      if (m2 === 0) continue;
      const baseTw = wi << 5;
      while (m2 !== 0) {
        const lsb = m2 & -m2;
        const tw = baseTw + (31 - Math.clz32(lsb));
        if (tw < N_TWIST) twList[cnt++] = tw;
        m2 ^= lsb;
      }
    }
    for (let i = 0; i < cnt; i++) {
      const twBase = twList[i] << 4;
      for (let s = 1; s < 16; s++) if ((self >> s) & 1) {
        const tw3 = twistConj[twBase | s];
        prunLe9[r1 + (tw3 >> 5)] |= (1 << (tw3 & 31));
      }
    }
  }
  prunLe8[0] &= ~1;
  prunLe9[0] &= ~1;
  for (let s = 0; s < 16; s++) {
    const gm: number[] = [];
    for (let m = 0; m < 18; m++) {
      if (IN_MOVES2[m]) continue;
      const ms = moveConj16[(m << 4) | s], fm = fsMove[18 + ms];
      if ((fm >> 4) === 0 && twistConj[(twistMove[D1_TW * 18 + ms] << 4) | (fm & 15)] === 0) gm.push(m);
    }
    D1_GOAL[s] = Int8Array.from(gm);
  }
}

interface PermSym { rawToSym: Int32Array; classToRaw: number[]; selfSym: number[]; }

function buildPermSym(d4hMap: Int8Array[]): PermSym {
  const rawToSym = new Int32Array(40320).fill(-1), classToRaw: number[] = [], selfSym: number[] = [];
  const p = new Int8Array(8), p2 = new Int8Array(8);
  for (let i = 0; i < 40320; i++) {
    if (rawToSym[i] !== -1) continue;
    const cls = classToRaw.length; classToRaw.push(i); setPerm8(p, i); let mask = 0;
    for (let s = 0; s < 16; s++) {
      const mp = d4hMap[s]; for (let k = 0; k < 8; k++) p2[mp[k]] = mp[p[k]];
      const j = getPerm8(p2); if (j === i) mask |= (1 << s);
      if (rawToSym[j] === -1) rawToSym[j] = (cls << 4) | symInv[s];
    }
    selfSym.push(mask);
  }
  return { rawToSym, classToRaw, selfSym };
}

const cpSym = buildPermSym(d4hCMap), epSym = buildPermSym(d4hEMap);
const cpRawToSym = cpSym.rawToSym, epRawToSym = epSym.rawToSym;
const mpermConj = new Uint8Array(N_MPERM * 16);
const ccombConj = new Uint8Array(N_COMB * 16);
const ecombConj = new Uint8Array(N_COMB * 16);
const ccombMove2 = new Uint8Array(N_COMB * 10);
const ecombMove2 = new Uint8Array(N_COMB * 10);

{
  const e12 = new Int8Array(12), mArr = new Int8Array(4), mArr2 = new Int8Array(4);
  for (let mp = 0; mp < N_MPERM; mp++) {
    setSubsetPerm(e12, 12, 8, 4, true, mp); for (let i = 0; i < 4; i++) mArr[i] = e12[8 + i] - 8;
    for (let s = 0; s < 16; s++) {
      const em = d4hEMap[s]; for (let i = 0; i < 4; i++) mArr2[em[8 + i] - 8] = em[8 + mArr[i]] - 8;
      for (let i = 0; i < 4; i++) e12[8 + i] = mArr2[i] + 8;
      mpermConj[(mp << 4) | s] = getSubsetPerm(e12, 12, 8, 4, true);
    }
  }
  const slots = new Int8Array(8), slots2 = new Int8Array(8);
  const buildCombConj = (d4hMap: Int8Array[], out: Uint8Array): void => {
    const seen = new Uint8Array(N_COMB);
    for (let p = 0; p < 40320; p++) {
      const comb = cpermComb[p]; if (seen[comb]) continue; seen[comb] = 1; setPerm8(slots, p);
      for (let s = 0; s < 16; s++) {
        const mp = d4hMap[s], flipUD = mp[0] >= 4;
        for (let i = 0; i < 8; i++) slots2[mp[i]] = ((slots[i] < 4) !== flipUD) ? 0 : 4;
        out[(comb << 4) | s] = getComb8(slots2);
      }
    }
  };
  buildCombConj(d4hCMap, ccombConj);
  buildCombConj(d4hEMap, ecombConj);
  const seenC = new Uint8Array(N_COMB), seenE = new Uint8Array(N_COMB);
  for (let p = 0; p < 40320; p++) {
    const cc = cpermComb[p]; if (!seenC[cc]) { seenC[cc] = 1; for (let m2 = 0; m2 < 10; m2++) ccombMove2[cc * 10 + m2] = cpermComb[cpermMove2[p * 10 + m2]]; }
    const ec = epermComb[p]; if (!seenE[ec]) { seenE[ec] = 1; for (let m2 = 0; m2 < 10; m2++) ecombMove2[ec * 10 + m2] = epermComb[epermMove2[p * 10 + m2]]; }
  }
}

function buildPhase2Prun(symInfo: PermSym, move2: Uint16Array, nAux: number, auxMove2: Uint8Array, auxConj: Uint8Array, parDelta: readonly number[] | null): Uint8Array {
  const hasParity = parDelta !== null, nCls = symInfo.classToRaw.length, stride = hasParity ? nAux * 2 : nAux;
  const table = new Uint8Array(nCls * stride).fill(255); table[0] = 0;
  const q = new Int32Array(table.length); let head = 0, tail = 0; q[tail++] = 0;
  while (head < tail) {
    const idx = q[head++], d = table[idx], cls = (idx / stride) | 0, rem = idx - cls * stride;
    const par = hasParity ? (rem & 1) : 0, aux = hasParity ? (rem >> 1) : rem, raw = symInfo.classToRaw[cls];
    for (let m2 = 0; m2 < 10; m2++) {
      const sym2 = symInfo.rawToSym[move2[raw * 10 + m2]], cls2 = sym2 >> 4, s2 = sym2 & 15;
      const aux2 = auxConj[(auxMove2[aux * 10 + m2] << 4) | s2], par2 = hasParity ? (par ^ parDelta[m2]) : 0;
      const j = cls2 * stride + (hasParity ? ((aux2 << 1) | par2) : aux2);
      if (table[j] === 255) {
        table[j] = d + 1; q[tail++] = j;
        const self = symInfo.selfSym[cls2];
        if (self !== 1) for (let s = 1; s < 16; s++) if ((self >> s) & 1) {
          const j2 = cls2 * stride + (hasParity ? ((auxConj[(aux2 << 4) | s] << 1) | par2) : auxConj[(aux2 << 4) | s]);
          if (table[j2] === 255) { table[j2] = d + 1; q[tail++] = j2; }
        }
      }
    }
  }
  return table;
}

const mcpermPrun = buildPhase2Prun(cpSym, cpermMove2, N_MPERM, mpermMove2, mpermConj, null);
const mepermPrun = buildPhase2Prun(epSym, epermMove2, N_MPERM, mpermMove2, mpermConj, null);
const ccombEPermPrun = buildPhase2Prun(epSym, epermMove2, N_COMB, ccombMove2, ccombConj, [1, 0, 1, 0, 0, 1, 0, 1, 0, 0]);
const ecombCPermPrun = buildPhase2Prun(cpSym, cpermMove2, N_COMB, ecombMove2, ecombConj, [1, 0, 1, 1, 1, 1, 0, 1, 1, 1]);


// 1.51 MB 2-bit exact cornerPrun2 (0: <=6, 1: 7, 2: 8, 3: >=9) + 32 KB cBloom5 + 128 KB cHash5 (exact d<=5)
const N_CP_CLS = cpSym.classToRaw.length;
const CP_ROW_WORDS = 137;
const cornerPrun2 = new Uint32Array(N_CP_CLS * CP_ROW_WORDS);
cornerPrun2.fill(0xFFFFFFFF);
const cBloom5 = new Uint32Array(1 << 13); // 32 KB 3-bit bloom for corner d<=5
const CHASH_MASK = (1 << 15) - 1, cHash5 = new Int32Array(1 << 15); // 128 KB exact corner d<=5
{
  const insertC5 = (idx: number, dist: number): void => {
    const h = Math.imul(idx + 1, 2654435761) >>> 0;
    cBloom5[h >>> 19] |= (1 << (h & 31)) | (1 << ((h >>> 5) & 31)) | (1 << (((h >>> 10) ^ (h >>> 22)) & 31));
    let slot = (h >>> 17) & CHASH_MASK;
    const val = ((idx + 1) << 3) | dist;
    while (cHash5[slot] !== 0) slot = (slot + 1) & CHASH_MASK;
    cHash5[slot] = val;
  };
  const cpSymMove = new Int32Array(N_CP_CLS * 18);
  for (let cls = 0; cls < N_CP_CLS; cls++) {
    const raw = cpSym.classToRaw[cls], base = cls * 18;
    for (let m = 0; m < 18; m++) cpSymMove[base + m] = cpRawToSym[cpermMove[raw * 18 + m]];
  }
  cornerPrun2[0] = 0xFFFFFFFC;
  insertC5(0, 0);
  let q = new Int32Array(120000), qNext = new Int32Array(500000);
  q[0] = 0; let qLen = 1;
  for (let d = 0; d <= 6; d++) {
    let nLen = 0; const nextD = d + 1, code = d < 6 ? 0 : 1; // d=0..5 -> nextD=1..6 (code 0); d=6 -> nextD=7 (code 1)
    for (let qi = 0; qi < qLen; qi++) {
      const idx = q[qi], cls = (idx / N_TWIST) | 0, tw = idx - cls * N_TWIST, cB = cls * 18;
      for (let m = 0; m < 18; m++) {
        const sm = cpSymMove[cB + m], cls2 = sm >> 4, s2 = sm & 15;
        const tw2 = twistMoveConj[(m * 16 + s2) * N_TWIST + tw];
        const w = cls2 * CP_ROW_WORDS + (tw2 >> 4), sh = (tw2 & 15) << 1;
        if (((cornerPrun2[w] >>> sh) & 3) === 3) {
          cornerPrun2[w] = (cornerPrun2[w] & ~(3 << sh)) | (code << sh);
          const idx2 = cls2 * N_TWIST + tw2;
          if (nextD <= 5) insertC5(idx2, nextD);
          qNext[nLen++] = idx2;
          const self = cpSym.selfSym[cls2];
          if (self !== 1) {
            const tw2B = tw2 << 4, rW = cls2 * CP_ROW_WORDS;
            for (let s = 1; s < 16; s++) if ((self >> s) & 1) {
              const tw3 = twistConj[tw2B | s], w3 = rW + (tw3 >> 4), sh3 = (tw3 & 15) << 1;
              if (((cornerPrun2[w3] >>> sh3) & 3) === 3) {
                cornerPrun2[w3] = (cornerPrun2[w3] & ~(3 << sh3)) | (code << sh3);
                const idx3 = cls2 * N_TWIST + tw3;
                if (nextD <= 5) insertC5(idx3, nextD);
                qNext[nLen++] = idx3;
              }
            }
          }
        }
      }
    }
    const tmp = q; q = qNext; qNext = tmp; qLen = nLen;
    if (d < 5 && qNext.length < nLen * 12) qNext = new Int32Array(Math.min(500000, nLen * 12));
  }
  // Forward d=7 -> 8 (code 2)
  for (let qi = 0; qi < qLen; qi++) {
    const idx = q[qi], cls = (idx / N_TWIST) | 0, tw = idx - cls * N_TWIST, cB = cls * 18;
    for (let m = 0; m < 18; m++) {
      const sm = cpSymMove[cB + m], cls2 = sm >> 4, s2 = sm & 15;
      const tw2 = twistMoveConj[(m * 16 + s2) * N_TWIST + tw];
      const w = cls2 * CP_ROW_WORDS + (tw2 >> 4), sh = (tw2 & 15) << 1;
      if (((cornerPrun2[w] >>> sh) & 3) === 3) {
        cornerPrun2[w] = (cornerPrun2[w] & ~(3 << sh)) | (2 << sh);
        const self = cpSym.selfSym[cls2];
        if (self !== 1) {
          const tw2B = tw2 << 4, rW = cls2 * CP_ROW_WORDS;
          for (let s = 1; s < 16; s++) if ((self >> s) & 1) {
            const tw3 = twistConj[tw2B | s], w3 = rW + (tw3 >> 4), sh3 = (tw3 & 15) << 1;
            if (((cornerPrun2[w3] >>> sh3) & 3) === 3) cornerPrun2[w3] = (cornerPrun2[w3] & ~(3 << sh3)) | (2 << sh3);
          }
        }
      }
    }
  }
}

const symDiff16 = new Uint8Array(16 * 16);
for (let a = 0; a < 16; a++) for (let b = 0; b < 16; b++) symDiff16[(a << 4) | b] = symMult16[(symInv[a] << 4) | b];

// Left-coset pair tables for non-G1 faces R(1), F(2), L(4), B(5): f_CCW = f2 * f_CW where f2 in G1
const NON2_FACE_ID = Int8Array.from([1, 2, 4, 5]);
const NON2_CW      = Int8Array.from([3, 6, 12, 15]);
const NON2_CCW     = Int8Array.from([5, 8, 14, 17]);
const NON2_HALF    = Int8Array.from([4, 7, 13, 16]);
const NEXT_NON2_FI = Array.from({ length: 7 }, (_, last) => {
  const out: number[] = [];
  for (let fi = 0; fi < 4; fi++) { const f = NON2_FACE_ID[fi]; if (last === 6 || (f !== last && f !== last - 3)) out.push(fi); }
  return Int8Array.from(out);
});
const cpSym16 = new Uint16Array(N_CPERM);
for (let i = 0; i < N_CPERM; i++) cpSym16[i] = cpRawToSym[i];
const leftCp2 = new Uint16Array(4 * N_CPERM);
const leftCpSym2 = new Uint16Array(4 * N_CPERM);
const leftEp2 = new Uint16Array(4 * N_EPERM);
const leftMp2 = new Uint8Array(4 * N_MPERM);
{
  const a8 = new Int8Array(8), b8 = new Int8Array(8), e12 = new Int8Array(12), e12b = new Int8Array(12);
  const m2Cps = [mCp[4], mCp[7], mCp[13], mCp[16]], m2Eps = [mEp[4], mEp[7], mEp[13], mEp[16]];
  for (let i = 0; i < N_CPERM; i++) {
    setPerm8(a8, i);
    for (let fi = 0; fi < 4; fi++) {
      const mcp = m2Cps[fi], mep = m2Eps[fi];
      for (let j = 0; j < 8; j++) b8[j] = mcp[a8[j]];
      const c2 = getPerm8(b8); leftCp2[fi * N_CPERM + i] = c2; leftCpSym2[fi * N_CPERM + i] = cpSym16[c2];
      for (let j = 0; j < 8; j++) b8[j] = mep[a8[j]];
      leftEp2[fi * N_EPERM + i] = getPerm8(b8);
    }
  }
  for (let fi = 0; fi < 4; fi++) {
    const mep = m2Eps[fi], baseM = fi * N_MPERM;
    for (let mp = 0; mp < N_MPERM; mp++) {
      setSubsetPerm(e12, 12, 8, 4, true, mp);
      for (let j = 0; j < 12; j++) e12b[j] = e12[j] >= 8 ? mep[e12[j]] : -1;
      leftMp2[baseM + mp] = getSubsetPerm(e12b, 12, 8, 4, true);
    }
  }
}
// ------------------------------------------------------------------ 4. Paired Cyclic-Shift Two-Phase Search

function getPrun1(cls: number, tw: number): number {
  if (cls === 0 && tw === 0) return 0;
  const w = cls * ROW_WORDS1 + (tw >> 5), sh = tw & 31;
  if (((prunLe9[w] >>> sh) & 1) === 0) return 10;
  if (((prunLe8[w] >>> sh) & 1) === 0) return 9;
  const idx = cls * N_TWIST + tw, h = Math.imul(idx + 1, 2654435761) >>> 0;
  const bm = (1 << (h & 31)) | (1 << ((h >>> 5) & 31)) | (1 << (((h >>> 10) ^ (h >>> 22)) & 31));
  if ((bloom7[h >>> 12] & bm) !== bm) return 8;
  if ((smallBloom[h >>> 15] & bm) !== bm) return 7;
  let slot = (h >>> 15) & HASH_MASK; const key = idx + 1;
  for (;;) { const hv = smallHash[slot]; if (hv === 0) return 7; if ((hv >>> 3) === key) return hv & 7; slot = (slot + 1) & HASH_MASK; }
}

function getSmallPrun(cls: number, tw: number): number {
  if (cls === 0 && tw === 0) return 0;
  const idx = cls * N_TWIST + tw, h = Math.imul(idx + 1, 2654435761) >>> 0;
  const bm = (1 << (h & 31)) | (1 << ((h >>> 5) & 31)) | (1 << (((h >>> 10) ^ (h >>> 22)) & 31));
  if ((smallBloom[h >>> 15] & bm) !== bm) return 7;
  let slot = (h >>> 15) & HASH_MASK; const key = idx + 1;
  for (;;) { const hv = smallHash[slot]; if (hv === 0) return 7; if ((hv >>> 3) === key) return hv & 7; slot = (slot + 1) & HASH_MASK; }
}

function dist2(cp: number, ep: number, mp: number): number {
  const cps = cpRawToSym[cp], cpCls = cps >> 4, cpS = cps & 15;
  let d = mcpermPrun[cpCls * N_MPERM + mpermConj[(mp << 4) | cpS]];
  const eps = epRawToSym[ep], epCls = eps >> 4, epS = eps & 15;
  let t = mepermPrun[epCls * N_MPERM + mpermConj[(mp << 4) | epS]];
  if (t > d) d = t;
  t = ccombEPermPrun[epCls * 140 + ((ccombConj[(cpermComb[cp] << 4) | epS] << 1) | cpermParity[cp])];
  if (t > d) d = t;
  t = ecombCPermPrun[cpCls * 140 + ((ecombConj[(epermComb[ep] << 4) | cpS] << 1) | cpermParity[ep])];
  return t > d ? t : d;
}

function simplifyMoves(moves: number[]): number[] {
  const out = moves.slice(); let changed = true;
  while (changed) {
    changed = false;
    for (let i = 0; i + 1 < out.length; i++) {
      const f1 = MOVE_FACE[out[i]], f2 = MOVE_FACE[out[i + 1]];
      if (f1 === f2) {
        const p = ((out[i] % 3) + 1 + (out[i + 1] % 3) + 1) % 4;
        if (p === 0) out.splice(i, 2); else out.splice(i, 2, f1 * 3 + (p - 1));
        changed = true; break;
      }
      if (f1 > f2 && f1 - f2 === 3) { const tmp = out[i]; out[i] = out[i + 1]; out[i + 1] = tmp; changed = true; break; }
    }
  }
  return out;
}

const path = new Int8Array(40), shiftMoves = new Int8Array(12);
const cpStk = new Uint16Array(40), frStk = new Uint16Array(40), ulStk = new Uint16Array(40), dfStk = new Uint16Array(40);
const shCp = Array.from({ length: 10 }, () => new Int8Array(8));
const shCo = Array.from({ length: 10 }, () => new Int8Array(8));
const shEp = Array.from({ length: 10 }, () => new Int8Array(12));
const shEo = Array.from({ length: 10 }, () => new Int8Array(12));
const eSlotBit = new Int32Array(12), eFlipBit = new Int32Array(12);

let gLeafCp: Int8Array = shCp[0], gLeafEp: Int8Array = shEp[0];
let gDir = 0, gInvSym = 0, gK = 0, gD1 = 0, gMinD1 = 0, gMaxD1 = 0, gMinH0 = 0, gMaxH0 = 12;
let gPairFi = -1, gPairCpB = 0, gPairEpB = 0, gPairMpB = 0;
let gBest: number[] | null = null, gBestLen = 30, gSpent = 0, gLimit = 0, gStop = false;
let gValidCp = -1, gValidFr = -1, gValidUlDf = -1;

function recordSol(lenA: number): void {
  const raw = new Array<number>(lenA + gK);
  for (let i = 0; i < lenA; i++) raw[i] = path[i];
  for (let i = 0; i < gK; i++) raw[lenA + i] = shiftMoves[i];
  const sBack = gInvSym, full = new Array<number>(raw.length);
  if (gDir === 0) for (let i = 0; i < raw.length; i++) full[i] = moveConj[raw[i] * 48 + sBack];
  else for (let i = 0; i < raw.length; i++) full[i] = moveInv[moveConj[raw[raw.length - 1 - i] * 48 + sBack]];
  const simp = simplifyMoves(full);
  if (simp.length < gBestLen) { gBest = simp; gBestLen = simp.length; }
}

function phase2(depth: number, togo: number, cp: number, ep: number, mp: number, last: number): boolean {
  if ((gSpent += 3) > gLimit) { gStop = true; return false; }
  if (togo === 0) return cp === 0 && ep === 0 && mp === 0;
  const next = NEXT2[last], rem = togo - 1;
  const cpB = cp * 10, epB = ep * 10, mpB = mp * 10;
  for (let k = 0; k < next.length; k++) {
    const m2 = next[k];
    const ncp = cpermMove2[cpB + m2], nep = epermMove2[epB + m2], nmp = mpermMove2[mpB + m2];
    const h2 = dist2(ncp, nep, nmp);
    if (h2 > rem) continue;
    if (h2 === 0 && rem > 0) continue;
    path[depth] = MOVES2[m2];
    if (phase2(depth + 1, rem, ncp, nep, nmp, M2_FACE[m2])) return true;
    if (gStop) return false;
  }
  return false;
}

function phase2First(depth: number, togo: number, cp: number, ep: number, mp: number, last: number): boolean {
  if (togo === 0) return cp === 0 && ep === 0 && mp === 0;
  const next = NEXT2_FIRST[last], rem = togo - 1;
  const cpB = cp * 10, epB = ep * 10, mpB = mp * 10;
  for (let k = 0; k < next.length; k++) {
    const m2 = next[k];
    const ncp = cpermMove2[cpB + m2], nep = epermMove2[epB + m2], nmp = mpermMove2[mpB + m2];
    const h2 = dist2(ncp, nep, nmp);
    if (h2 > rem) continue;
    if (h2 === 0 && rem > 0) continue;
    path[depth] = MOVES2[m2];
    if (phase2(depth + 1, rem, ncp, nep, nmp, M2_FACE[m2])) return true;
    if (gStop) return false;
  }
  return false;
}

function runPhase2For(d1: number, cp: number, ep: number, mp: number, last: number): void {
  const maxD2 = gBestLen - 1 - gK - d1;
  if (maxD2 < 0) return;
  const d2min = dist2(cp, ep, mp);
  if (d2min > maxD2) return;
  if (d2min === 0) { if (cp === 0 && ep === 0 && mp === 0) recordSol(d1); return; }
  for (let d2 = d2min; d2 <= gBestLen - 1 - gK - d1; d2++) {
    if (phase2First(d1, d2, cp, ep, mp, last)) { recordSol(d1 + d2); return; }
    if (gStop) return;
  }
}

function startPhase2(alive: number, cpIn: number): void {
  const d1 = gD1, maxD2 = gBestLen - 1 - gK - d1;
  if (maxD2 < 0) return;
  let cp0: number;
  if (cpIn >= 0) {
    cp0 = cpIn;
  } else {
    if (gValidCp < 0) { cpStk[0] = getPerm8(gLeafCp); gValidCp = 0; }
    for (let i = gValidCp; i < d1; i++) cpStk[i + 1] = cpermMove[cpStk[i] * 18 + path[i]];
    gValidCp = d1;
    cp0 = cpStk[d1];
  }
  if (gValidFr < 0) { frStk[0] = getSubsetPerm(gLeafEp, 12, 8, 4, true); gValidFr = 0; }
  for (let i = gValidFr; i < d1; i++) frStk[i + 1] = frtobrMove[frStk[i] * 18 + path[i]];
  gValidFr = d1;

  const mp0 = frStk[d1];
  let ok0 = false, ok1 = false, cp1 = 0, mp1 = 0;
  if (alive & 1) {
    const cps0 = cpSym16[cp0];
    ok0 = mcpermPrun[(cps0 >> 4) * N_MPERM + mpermConj[(mp0 << 4) | (cps0 & 15)]] <= maxD2;
  }
  if (alive & 2) {
    cp1 = leftCp2[gPairCpB + cp0];
    mp1 = leftMp2[gPairMpB + mp0];
    const cps1 = cpSym16[cp1];
    ok1 = mcpermPrun[(cps1 >> 4) * N_MPERM + mpermConj[(mp1 << 4) | (cps1 & 15)]] <= maxD2;
  }
  if (!ok0 && !ok1) return;

  if (gValidUlDf < 0) {
    ulStk[0] = getSubsetPerm(gLeafEp, 12, 0, 3, false);
    dfStk[0] = getSubsetPerm(gLeafEp, 12, 3, 3, false);
    gValidUlDf = 0;
  }
  for (let i = gValidUlDf; i < d1; i++) {
    const m = path[i];
    ulStk[i + 1] = urtoulMove[ulStk[i] * 18 + m];
    dfStk[i + 1] = ubtodfMove[dfStk[i] * 18 + m];
  }
  gValidUlDf = d1;
  const ep0 = urtodfToEPerm[mergeEdge[ulStk[d1] * 336 + dfStk[d1]] * 2 + (cpermParity[cp0] ^ mpermParity[mp0])];
  const last = d1 === 0 ? 6 : MOVE_FACE[path[d1 - 1]];

  if (ok0) runPhase2For(d1, cp0, ep0, mp0, last);
  if (ok1 && !gStop && gK + d1 < gBestLen) {
    const saved = shiftMoves[0];
    shiftMoves[0] = NON2_CCW[gPairFi];
    runPhase2For(d1, cp1, leftEp2[gPairEpB + ep0], mp1, last);
    shiftMoves[0] = saved;
  }
}

function cornerAlive68(ncp: number, ns: number, nt: number, maxCode: number, alive: number): number {
  const nsB = ns << 4, ntB = nt << 4;
  let na = 0;
  if (alive & 1) {
    const cs = cpSym16[ncp];
    const tw = twistConj[ntB | symDiff16[nsB | (cs & 15)]];
    if (((cornerPrun2[(cs >> 4) * CP_ROW_WORDS + (tw >> 4)] >>> ((tw & 15) << 1)) & 3) <= maxCode) na |= 1;
  }
  if (alive & 2) {
    const cs2 = leftCpSym2[gPairCpB + ncp];
    const tw2 = twistConj[ntB | symDiff16[nsB | (cs2 & 15)]];
    if (((cornerPrun2[(cs2 >> 4) * CP_ROW_WORDS + (tw2 >> 4)] >>> ((tw2 & 15) << 1)) & 3) <= maxCode) na |= 2;
  }
  return na;
}

function cornerAliveLe5(ncp: number, ns: number, nt: number, remTotal: number, alive: number): number {
  if (remTotal <= 0) {
    let na = 0;
    if ((alive & 1) && ncp === 0 && nt === 0) na |= 1;
    if ((alive & 2) && leftCp2[gPairCpB + ncp] === 0 && nt === 0) na |= 2;
    return na;
  }
  const nsB = ns << 4, ntB = nt << 4;
  let na = 0;
  if (alive & 1) {
    const cs = cpSym16[ncp], cls = cs >> 4;
    const tw = twistConj[ntB | symDiff16[nsB | (cs & 15)]];
    const idx = cls * N_TWIST + tw, h = Math.imul(idx + 1, 2654435761) >>> 0;
    const bm = (1 << (h & 31)) | (1 << ((h >>> 5) & 31)) | (1 << (((h >>> 10) ^ (h >>> 22)) & 31));
    if ((cBloom5[h >>> 19] & bm) === bm) {
      let slot = (h >>> 17) & CHASH_MASK; const key = idx + 1;
      for (;;) { const v = cHash5[slot]; if (v === 0) break; if ((v >>> 3) === key) { if ((v & 7) <= remTotal) na |= 1; break; } slot = (slot + 1) & CHASH_MASK; }
    }
  }
  if (alive & 2) {
    const cs2 = leftCpSym2[gPairCpB + ncp], cls2 = cs2 >> 4;
    const tw2 = twistConj[ntB | symDiff16[nsB | (cs2 & 15)]];
    const idx = cls2 * N_TWIST + tw2, h = Math.imul(idx + 1, 2654435761) >>> 0;
    const bm = (1 << (h & 31)) | (1 << ((h >>> 5) & 31)) | (1 << (((h >>> 10) ^ (h >>> 22)) & 31));
    if ((cBloom5[h >>> 19] & bm) === bm) {
      let slot = (h >>> 17) & CHASH_MASK; const key = idx + 1;
      for (;;) { const v = cHash5[slot]; if (v === 0) break; if ((v >>> 3) === key) { if ((v & 7) <= remTotal) na |= 2; break; } slot = (slot + 1) & CHASH_MASK; }
    }
  }
  return na;
}

function cornerAlive(ncp: number, ns: number, nt: number, remTotal: number, alive: number): number {
  return remTotal >= 6 ? cornerAlive68(ncp, ns, nt, remTotal - 6, alive) : cornerAliveLe5(ncp, ns, nt, remTotal, alive);
}

function syncCpBase(depth: number): number {
  if (gValidCp < 0) { cpStk[0] = getPerm8(gLeafCp); gValidCp = 0; }
  for (let i = gValidCp; i < depth; i++) cpStk[i + 1] = cpermMove[cpStk[i] * 18 + path[i]];
  gValidCp = depth;
  return cpStk[depth] * 18;
}

function phase1(depth: number, togo: number, cls: number, s: number, tw: number, last: number, alive: number, cp: number): void {
  if ((gSpent += 3) > gLimit) { gStop = true; return; }
  const rem = togo - 1;

  if (rem === 0) {
    if (cls !== 1 || tw !== D1_TW) return;
    const gm = D1_GOAL[s];
    const cpBase = cp >= 0 ? cp * 18 : -1;
    for (let k = 0; k < gm.length; k++) {
      const m = gm[k], f = MOVE_FACE[m];
      if (last !== 6 && (f === last || f === last - 3)) continue;
      path[depth] = m;
      startPhase2(alive, cpBase >= 0 ? cpermMove[cpBase + m] : -1);
      if (cp < 0 && gValidCp > depth) gValidCp = depth;
      if (gValidFr > depth) gValidFr = depth;
      if (gValidUlDf > depth) gValidUlDf = depth;
      if (gStop || gK + gD1 >= gBestLen) return;
    }
    return;
  }

  if (rem === 1) {
    if (cls >= CLS_LIMIT[2]) return;
    let mask = fsMask1[cls] & ALLOW_MS_MASK[(last << 4) | s];
    if (mask === 0) return;
    const clsB = cls * 18, twB = tw * 18, sInv = symInv[s];
    let remTotal = 1 + gBestLen - 1 - gK - gD1;
    let cpB = cp >= 0 ? cp * 18 : -1;
    while (mask !== 0) {
      const lsb = mask & -mask; mask ^= lsb;
      const ms = 31 - Math.clz32(lsb);
      const ns2 = fsMove[clsB + ms] & 15;
      const nt = twistConj[(twistMove[twB + ms] << 4) | ns2];
      if (nt !== D1_TW) continue;
      const m = moveConj16[(ms << 4) | sInv], ns = symMult16[(s << 4) | ns2];
      let na = alive, ncp = -1;
      if (remTotal <= 8) {
        if (cpB < 0) cpB = syncCpBase(depth);
        ncp = cpermMove[cpB + m];
        na = remTotal >= 6 ? cornerAlive68(ncp, ns, nt, remTotal - 6, alive) : cornerAliveLe5(ncp, ns, nt, remTotal, alive);
        if (na === 0) continue;
      } else if (cpB >= 0) ncp = cpermMove[cpB + m];
      path[depth] = m;
      phase1(depth + 1, 1, 1, ns, nt, MOVE_FACE[m], na, ncp);
      if (cp < 0 && gValidCp > depth) gValidCp = depth;
      if (gValidFr > depth) gValidFr = depth;
      if (gValidUlDf > depth) gValidUlDf = depth;
      if (gStop || gK + gD1 >= gBestLen) return;
      remTotal = 1 + gBestLen - 1 - gK - gD1;
    }
    return;
  }

  if (rem <= 4) {
    if (cls >= CLS_LIMIT[rem + 1]) return;
    const maskTab = rem === 4 ? fsMask4 : (rem === 3 ? fsMask3 : fsMask2);
    let mask = maskTab[cls] & ALLOW_MS_MASK[(last << 4) | s];
    if (mask === 0) return;
    const pTab = rem === 4 ? prunLe4 : (rem === 3 ? prunLe3 : prunLe2);
    const clsB = cls * 18, twB = tw * 18, sInv = symInv[s];
    let remTotal = rem + gBestLen - 1 - gK - gD1;
    let cpB = cp >= 0 ? cp * 18 : -1;
    while (mask !== 0) {
      const lsb = mask & -mask; mask ^= lsb;
      const ms = 31 - Math.clz32(lsb);
      const fm = fsMove[clsB + ms], nc = fm >> 4, ns2 = fm & 15;
      const nt = twistConj[(twistMove[twB + ms] << 4) | ns2];
      if (((pTab[nc * ROW_WORDS1 + (nt >> 5)] >>> (nt & 31)) & 1) === 0) continue;
      const m = moveConj16[(ms << 4) | sInv], ns = symMult16[(s << 4) | ns2];
      let na = alive, ncp = -1;
      if (remTotal <= 8) {
        if (cpB < 0) cpB = syncCpBase(depth);
        ncp = cpermMove[cpB + m];
        na = remTotal >= 6 ? cornerAlive68(ncp, ns, nt, remTotal - 6, alive) : cornerAliveLe5(ncp, ns, nt, remTotal, alive);
        if (na === 0) continue;
      } else if (cpB >= 0) ncp = cpermMove[cpB + m];
      path[depth] = m;
      phase1(depth + 1, rem, nc, ns, nt, MOVE_FACE[m], na, ncp);
      if (cp < 0 && gValidCp > depth) gValidCp = depth;
      if (gValidFr > depth) gValidFr = depth;
      if (gValidUlDf > depth) gValidUlDf = depth;
      if (gStop || gK + gD1 >= gBestLen) return;
      remTotal = rem + gBestLen - 1 - gK - gD1;
    }
    return;
  }

  if (rem === 5) {
    if (cls >= CLS_LIMIT[6]) return;
    let mask = fsMask5[cls] & ALLOW_MS_MASK[(last << 4) | s];
    if (mask === 0) return;
    const clsB = cls * 18, twB = tw * 18, sInv = symInv[s];
    let remTotal = 5 + gBestLen - 1 - gK - gD1;
    let cpB = cp >= 0 ? cp * 18 : -1;
    while (mask !== 0) {
      const lsb = mask & -mask; mask ^= lsb;
      const ms = 31 - Math.clz32(lsb);
      const fm = fsMove[clsB + ms], nc = fm >> 4, ns2 = fm & 15;
      const nt = twistConj[(twistMove[twB + ms] << 4) | ns2];
      const idx = nc * N_TWIST + nt, h = Math.imul(idx + 1, 2654435761) >>> 0;
      const bm = (1 << (h & 31)) | (1 << ((h >>> 5) & 31)) | (1 << (((h >>> 10) ^ (h >>> 22)) & 31));
      if ((bloom5[h >>> 19] & bm) !== bm) continue;
      if (nc === 0 && nt === 0) continue;
      const m = moveConj16[(ms << 4) | sInv], ns = symMult16[(s << 4) | ns2];
      let na = alive, ncp = -1;
      if (remTotal <= 8) {
        if (cpB < 0) cpB = syncCpBase(depth);
        ncp = cpermMove[cpB + m];
        na = remTotal >= 6 ? cornerAlive68(ncp, ns, nt, remTotal - 6, alive) : cornerAliveLe5(ncp, ns, nt, remTotal, alive);
        if (na === 0) continue;
      } else if (cpB >= 0) ncp = cpermMove[cpB + m];
      path[depth] = m;
      phase1(depth + 1, 5, nc, ns, nt, MOVE_FACE[m], na, ncp);
      if (cp < 0 && gValidCp > depth) gValidCp = depth;
      if (gValidFr > depth) gValidFr = depth;
      if (gValidUlDf > depth) gValidUlDf = depth;
      if (gStop || gK + gD1 >= gBestLen) return;
      remTotal = 5 + gBestLen - 1 - gK - gD1;
    }
    return;
  }

  if (rem === 6) {
    if (cls >= CLS_LIMIT[7]) return;
    let mask = fsMask6[cls] & ALLOW_MS_MASK[(last << 4) | s];
    if (mask === 0) return;
    const clsB = cls * 18, twB = tw * 18, sInv = symInv[s];
    let remTotal = 6 + gBestLen - 1 - gK - gD1;
    let cpB = cp >= 0 ? cp * 18 : -1;
    while (mask !== 0) {
      const lsb = mask & -mask; mask ^= lsb;
      const ms = 31 - Math.clz32(lsb);
      const fm = fsMove[clsB + ms], nc = fm >> 4, ns2 = fm & 15;
      const nt = twistConj[(twistMove[twB + ms] << 4) | ns2];
      const idx = nc * N_TWIST + nt, h = Math.imul(idx + 1, 2654435761) >>> 0;
      const bm = (1 << (h & 31)) | (1 << ((h >>> 5) & 31)) | (1 << (((h >>> 10) ^ (h >>> 22)) & 31));
      if ((smallBloom[h >>> 15] & bm) !== bm) continue;
      if (nc === 0 && nt === 0) continue;
      const m = moveConj16[(ms << 4) | sInv], ns = symMult16[(s << 4) | ns2];
      let na = alive, ncp = -1;
      if (remTotal <= 8) {
        if (cpB < 0) cpB = syncCpBase(depth);
        ncp = cpermMove[cpB + m];
        na = remTotal >= 6 ? cornerAlive68(ncp, ns, nt, remTotal - 6, alive) : cornerAliveLe5(ncp, ns, nt, remTotal, alive);
        if (na === 0) continue;
      } else if (cpB >= 0) ncp = cpermMove[cpB + m];
      path[depth] = m;
      phase1(depth + 1, 6, nc, ns, nt, MOVE_FACE[m], na, ncp);
      if (cp < 0 && gValidCp > depth) gValidCp = depth;
      if (gValidFr > depth) gValidFr = depth;
      if (gValidUlDf > depth) gValidUlDf = depth;
      if (gStop || gK + gD1 >= gBestLen) return;
      remTotal = 6 + gBestLen - 1 - gK - gD1;
    }
    return;
  }

  const nextM = NEXT1[last], nextMs = NEXT1_MS[(last << 4) | s], nLen = nextM.length;
  const clsB = cls * 18, twB = tw * 18;
  let remTotal = rem + gBestLen - 1 - gK - gD1;
  let cpB = cp >= 0 ? cp * 18 : -1;

  if (rem === 7) {
    const lim = CLS_LIMIT[7];
    for (let k = 0; k < nLen; k++) {
      const ms = nextMs[k], fm = fsMove[clsB + ms], nc = fm >> 4;
      if (nc >= lim) continue;
      const ns2 = fm & 15, nt = twistConj[(twistMove[twB + ms] << 4) | ns2];
      const idx = nc * N_TWIST + nt, h = Math.imul(idx + 1, 2654435761) >>> 0;
      const mask = (1 << (h & 31)) | (1 << ((h >>> 5) & 31)) | (1 << (((h >>> 10) ^ (h >>> 22)) & 31));
      if ((bloom7[h >>> 12] & mask) !== mask) continue;
      if (nc === 0 && nt === 0) continue;
      const m = nextM[k], ns = symMult16[(s << 4) | ns2];
      let na = alive, ncp = -1;
      if (remTotal <= 8) {
        if (cpB < 0) cpB = syncCpBase(depth);
        ncp = cpermMove[cpB + m];
        na = cornerAlive68(ncp, ns, nt, remTotal - 6, alive);
        if (na === 0) continue;
      } else if (cpB >= 0) ncp = cpermMove[cpB + m];
      path[depth] = m;
      phase1(depth + 1, 7, nc, ns, nt, MOVE_FACE[m], na, ncp);
      if (cp < 0 && gValidCp > depth) gValidCp = depth;
      if (gValidFr > depth) gValidFr = depth;
      if (gValidUlDf > depth) gValidUlDf = depth;
      if (gStop || gK + gD1 >= gBestLen) return;
      remTotal = 7 + gBestLen - 1 - gK - gD1;
    }
  } else if (rem === 8) {
    const lim = CLS_LIMIT[8];
    for (let k = 0; k < nLen; k++) {
      const ms = nextMs[k], fm = fsMove[clsB + ms], nc = fm >> 4;
      if (nc >= lim) continue;
      const ns2 = fm & 15, nt = twistConj[(twistMove[twB + ms] << 4) | ns2];
      if (((prunLe8[nc * ROW_WORDS1 + (nt >> 5)] >>> (nt & 31)) & 1) === 0) continue;
      const m = nextM[k], ns = symMult16[(s << 4) | ns2];
      let na = alive, ncp = -1;
      if (remTotal <= 8) {
        if (cpB < 0) cpB = syncCpBase(depth);
        ncp = cpermMove[cpB + m];
        na = cornerAlive68(ncp, ns, nt, 2, alive);
        if (na === 0) continue;
      } else if (cpB >= 0) ncp = cpermMove[cpB + m];
      path[depth] = m;
      phase1(depth + 1, 8, nc, ns, nt, MOVE_FACE[m], na, ncp);
      if (cp < 0 && gValidCp > depth) gValidCp = depth;
      if (gValidFr > depth) gValidFr = depth;
      if (gValidUlDf > depth) gValidUlDf = depth;
      if (gStop || gK + gD1 >= gBestLen) return;
      remTotal = 8 + gBestLen - 1 - gK - gD1;
    }
  } else if (rem === 9) {
    for (let k = 0; k < nLen; k++) {
      const ms = nextMs[k], fm = fsMove[clsB + ms], nc = fm >> 4;
      const ns2 = fm & 15, nt = twistConj[(twistMove[twB + ms] << 4) | ns2];
      if (((prunLe9[nc * ROW_WORDS1 + (nt >> 5)] >>> (nt & 31)) & 1) === 0) continue;
      const m = nextM[k], ns = symMult16[(s << 4) | ns2];
      path[depth] = m;
      phase1(depth + 1, 9, nc, ns, nt, MOVE_FACE[m], alive, -1);
      if (cp < 0 && gValidCp > depth) gValidCp = depth;
      if (gValidFr > depth) gValidFr = depth;
      if (gValidUlDf > depth) gValidUlDf = depth;
      if (gStop || gK + gD1 >= gBestLen) return;
      remTotal = rem + gBestLen - 1 - gK - gD1;
    }
  } else {
    for (let k = 0; k < nLen; k++) {
      const ms = nextMs[k], fm = fsMove[clsB + ms], nc = fm >> 4, ns2 = fm & 15;
      const nt = twistConj[(twistMove[twB + ms] << 4) | ns2];
      if (nc === 0 && nt === 0) continue;
      const m = nextM[k];
      path[depth] = m;
      phase1(depth + 1, rem, nc, symMult16[(s << 4) | ns2], nt, MOVE_FACE[m], alive, -1);
      if (cp < 0 && gValidCp > depth) gValidCp = depth;
      if (gValidFr > depth) gValidFr = depth;
      if (gValidUlDf > depth) gValidUlDf = depth;
      if (gStop || gK + gD1 >= gBestLen) return;
    }
  }
}

const MOD3 = new Uint8Array([0, 1, 2, 0, 1, 2]);
const FACE_EDGES = [
  [0, 4, 8, 11],  // R
  [1, 5, 8, 9],   // F
  [2, 6, 9, 10],  // L
  [3, 7, 10, 11], // B
];

function enumShiftRange(depth: number, k: number, lastFace: number): void {
  if (gStop || gK + gMinD1 >= gBestLen) return;
  const srcCp = shCp[depth], srcCo = shCo[depth], srcEp = shEp[depth], srcEo = shEo[depth];

  if (depth === k - 1) {
    const maxD1 = Math.min(gMaxD1, gBestLen - 1 - gK);
    if (maxD1 < gMinH0) return;
    const faces = NEXT_NON2_FI[lastFace];
    const clsLim = maxD1 < 10 ? CLS_LIMIT[maxD1] : N_FS_CLASS;
    const useSmallOnly = maxD1 <= 6; const useB7 = maxD1 === 7;

    // 4-XOR Delta precomputation once per parent (shared across 2-4 faces = 4-8 moves!)
    let baseSlMask = 0, baseFl = 0;
    for (let j = 0; j < 11; j++) {
      const p = srcEp[j];
      const sb = 1 << j, fb = 1 << (10 - j);
      if (p >= 8) baseSlMask |= sb;
      if (srcEo[j]) baseFl |= fb;
      eSlotBit[p] = sb; eFlipBit[p] = fb;
    }
    const p11 = srcEp[11];
    if (p11 >= 8) baseSlMask |= 2048;
    eSlotBit[p11] = 2048; eFlipBit[p11] = 0;

    const cp0 = srcCp[0], cp1 = srcCp[1], cp2 = srcCp[2], cp3 = srcCp[3], cp4 = srcCp[4], cp5 = srcCp[5], cp6 = srcCp[6];
    const co0 = srcCo[0], co1 = srcCo[1], co2 = srcCo[2], co3 = srcCo[3], co4 = srcCo[4], co5 = srcCo[5], co6 = srcCo[6];

    for (let i = 0; i < faces.length; i++) {
      if (++gSpent > gLimit) { gStop = true; return; }
      const fi = faces[i];
      const fe = FACE_EDGES[fi];
      const p0 = fe[0], p1 = fe[1], p2 = fe[2], p3 = fe[3];
      const slMask = baseSlMask ^ eSlotBit[p0] ^ eSlotBit[p1] ^ eSlotBit[p2] ^ eSlotBit[p3];
      const fl = (fi & 1) !== 0 ? (baseFl ^ eFlipBit[p0] ^ eFlipBit[p1] ^ eFlipBit[p2] ^ eFlipBit[p3]) : baseFl;

      const fsSym = fsRawToSym[(maskToSlice[slMask] << 11) | fl];
      const c0 = fsSym >> 4;
      if (c0 >= clsLim) continue;

      const s0 = fsSym & 15;
      const m = NON2_CW[fi];
      const mco = mCo[m];
      let rawTw = MOD3[mco[cp0] + co0];
      rawTw = rawTw * 3 + MOD3[mco[cp1] + co1];
      rawTw = rawTw * 3 + MOD3[mco[cp2] + co2];
      rawTw = rawTw * 3 + MOD3[mco[cp3] + co3];
      rawTw = rawTw * 3 + MOD3[mco[cp4] + co4];
      rawTw = rawTw * 3 + MOD3[mco[cp5] + co5];
      rawTw = rawTw * 3 + MOD3[mco[cp6] + co6];
      const t0_ = twistConj[(rawTw << 4) | s0];
      let h0: number;
      if (gMinH0 === 10) {
        if ((c0 === 0 && t0_ === 0) || ((prunLe9[c0 * ROW_WORDS1 + (t0_ >> 5)] >>> (t0_ & 31)) & 1) !== 0) continue;
        h0 = 10;
      } else if (gMinH0 === 9 && gMaxH0 === 9) {
        if (c0 === 0 && t0_ === 0) continue;
        const w = c0 * ROW_WORDS1 + (t0_ >> 5), sh = t0_ & 31;
        if (((prunLe9[w] >>> sh) & 1) === 0 || ((prunLe8[w] >>> sh) & 1) !== 0) continue;
        h0 = 9;
      } else if (useSmallOnly) {
        h0 = getSmallPrun(c0, t0_);
        if (h0 > maxD1 || h0 < gMinH0 || h0 > gMaxH0) continue;
      } else if (useB7) {
        if (c0 === 0 && t0_ === 0) {
          h0 = 0;
        } else {
          const idx = c0 * N_TWIST + t0_, h = Math.imul(idx + 1, 2654435761) >>> 0;
          const mask = (1 << (h & 31)) | (1 << ((h >>> 5) & 31)) | (1 << (((h >>> 10) ^ (h >>> 22)) & 31));
          if ((bloom7[h >>> 12] & mask) !== mask) continue;
          h0 = getSmallPrun(c0, t0_);
        }
        if (h0 > maxD1 || h0 < gMinH0 || h0 > gMaxH0) continue;
      } else if (maxD1 === 8) {
        if (c0 === 0 && t0_ === 0) {
          h0 = 0;
          if (h0 < gMinH0 || h0 > gMaxH0) continue;
        } else {
          if (((prunLe8[c0 * ROW_WORDS1 + (t0_ >> 5)] >>> (t0_ & 31)) & 1) === 0) continue;
          if (gMinH0 === 8 && gMaxH0 === 8) {
            const idx = c0 * N_TWIST + t0_, h = Math.imul(idx + 1, 2654435761) >>> 0;
            const mask = (1 << (h & 31)) | (1 << ((h >>> 5) & 31)) | (1 << (((h >>> 10) ^ (h >>> 22)) & 31));
            if ((bloom7[h >>> 12] & mask) === mask) continue;
            h0 = 8;
          } else {
            h0 = getPrun1(c0, t0_);
            if (h0 > maxD1 || h0 < gMinH0 || h0 > gMaxH0) continue;
          }
        }
      } else {
        h0 = getPrun1(c0, t0_);
        if (h0 > maxD1 || h0 < gMinH0 || h0 > gMaxH0) continue;
      }

      const mcp = mCp[m], mep = mEp[m], dstCp = shCp[depth + 1], dstEp = shEp[depth + 1];
      for (let j = 0; j < 8; j++) dstCp[j] = mcp[srcCp[j]];
      for (let j = 0; j < 12; j++) dstEp[j] = mep[srcEp[j]];
      shiftMoves[0] = m;
      gLeafCp = dstCp; gLeafEp = dstEp;
      gPairFi = fi; gPairCpB = fi * N_CPERM; gPairEpB = fi * N_EPERM; gPairMpB = fi * N_MPERM;
      gValidCp = -1; gValidFr = -1; gValidUlDf = -1;

      const startD = h0 > gMinD1 ? h0 : gMinD1;
      for (let d1 = startD; d1 <= maxD1 && gK + d1 < gBestLen && !gStop; d1++) {
        gD1 = d1;
        if (gValidCp > 0) gValidCp = 0; if (gValidFr > 0) gValidFr = 0; if (gValidUlDf > 0) gValidUlDf = 0;
        if (d1 === 0) startPhase2(3, -1);
        else phase1(0, d1, c0, s0, t0_, 6, 3, -1);
      }
      if (gStop || gK + gMinD1 >= gBestLen) return;
    }
    return;
  }

  const dstCp = shCp[depth + 1], dstCo = shCo[depth + 1], dstEp = shEp[depth + 1], dstEo = shEo[depth + 1];
  const moves = NEXT1[lastFace];
  for (let i = 0; i < moves.length; i++) {
    const m = moves[i];
    const mcp = mCp[m], mco = mCo[m], mep = mEp[m], meo = mEo[m];
    for (let j = 0; j < 8; j++) { const s = srcCp[j]; dstCp[j] = mcp[s]; dstCo[j] = MOD3[mco[s] + srcCo[j]]; }
    for (let j = 0; j < 12; j++) { const s = srcEp[j]; dstEp[j] = mep[s]; dstEo[j] = meo[s] ^ srcEo[j]; }
    shiftMoves[k - 1 - depth] = m;
    enumShiftRange(depth + 1, k, MOVE_FACE[m]);
    if (gStop || gK + gMinD1 >= gBestLen) return;
  }
}

// ------------------------------------------------------------------ 5. Deterministic Cross-Cube Scheduler

interface Task { k: number; minD1: number; maxD1: number; sharded: boolean; nViews: number; minH0?: number; maxH0?: number; stage?: number; }
interface CubeView { dir: number; invSym: number; cp: Int8Array; co: Int8Array; ep: Int8Array; eo: Int8Array; }
interface CubeJob { cube: Cube; views: CubeView[]; best: number[] | null; bestLen: number; taskIdx: number; vi: number; m0: number; spent: number; did143First: boolean; }

const TASK_PLAN: readonly Task[] = [
  // Stage 11: Ultra-fast D <= 11, k=0..3 (~10ms/cube)
  { k: 0, minD1: 0, maxD1: 11, sharded: false, nViews: 6, stage: 11 },
  { k: 1, minD1: 0, maxD1: 10, sharded: false, nViews: 6, stage: 11 },
  { k: 2, minD1: 0, maxD1: 9,  sharded: false, nViews: 6, stage: 11 },
  { k: 3, minD1: 0, maxD1: 8,  sharded: false, nViews: 6, stage: 11 },
  // Stage 12: Complete D <= 12 (~0.4s/cube)
  { k: 2, minD1: 10, maxD1: 10, sharded: false, nViews: 6, stage: 12 },
  { k: 3, minD1: 9,  maxD1: 9,  sharded: false, nViews: 6, stage: 12 },
  { k: 1, minD1: 11, maxD1: 11, sharded: false, nViews: 6, stage: 12 },
  { k: 4, minD1: 0,  maxD1: 8,  sharded: true,  nViews: 6, stage: 12 },
  { k: 0, minD1: 12, maxD1: 12, sharded: false, nViews: 6, stage: 12 },
  { k: 5, minD1: 0,  maxD1: 7,  sharded: true,  nViews: 6, stage: 12 },
  // Stage 13: D = 13 across k=0..5 (k=2,3,4,5 unstratified; defer high-slack d1-h0>=4 on k=0,1)
  { k: 3, minD1: 10, maxD1: 10, sharded: true,  nViews: 6, stage: 13 },
  { k: 2, minD1: 11, maxD1: 11, sharded: true,  nViews: 6, stage: 13 },
  { k: 1, minD1: 12, maxD1: 12, sharded: true,  nViews: 6, minH0: 9,  maxH0: 12, stage: 13 },
  { k: 4, minD1: 9,  maxD1: 9,  sharded: true,  nViews: 6, stage: 13 },
  { k: 5, minD1: 8,  maxD1: 8,  sharded: true,  nViews: 6, stage: 13 },
  { k: 0, minD1: 13, maxD1: 13, sharded: true,  nViews: 6, minH0: 10, maxH0: 12, stage: 13 },
  // Stage 141: D = 14 PASS 1a high-ROI core (k=4 3.2M, k=3 4.7M, k=2 5.5M, k=1 5.5M)
  { k: 4, minD1: 10, maxD1: 10, sharded: true,  nViews: 6, minH0: 10, maxH0: 12, stage: 141 },
  { k: 3, minD1: 11, maxD1: 11, sharded: true,  nViews: 6, minH0: 10, maxH0: 12, stage: 141 },
  { k: 2, minD1: 12, maxD1: 12, sharded: true,  nViews: 6, minH0: 10, maxH0: 12, stage: 141 },
  { k: 1, minD1: 13, maxD1: 13, sharded: true,  nViews: 6, minH0: 10, maxH0: 12, stage: 141 },
  // Stage 1415: D = 14 PASS 1b (k=5 7.6M/hit; len>=19 runs before len=18 Stage 13, len=18 runs after all k=1..4)
  { k: 5, minD1: 9,  maxD1: 9,  sharded: true,  nViews: 6, minH0: 9,  maxH0: 9,  stage: 1415 },
  // Stage 135: Deferred Stage 13 high-slack tail (d1-h0>=4 on k=1,0)
  { k: 1, minD1: 12, maxD1: 12, sharded: true,  nViews: 6, minH0: 0,  maxH0: 8,  stage: 135 },
  { k: 0, minD1: 13, maxD1: 13, sharded: true,  nViews: 6, minH0: 0,  maxH0: 9,  stage: 135 },
  // Stage 142: D = 14 PASS 2 (h0==9 for k=2,3,1,4 + h0==8 for k=5 -> ~94% of ALL D=14!)
  { k: 2, minD1: 12, maxD1: 12, sharded: true,  nViews: 6, minH0: 9,  maxH0: 9,  stage: 142 },
  { k: 3, minD1: 11, maxD1: 11, sharded: true,  nViews: 6, minH0: 9,  maxH0: 9,  stage: 142 },
  { k: 1, minD1: 13, maxD1: 13, sharded: true,  nViews: 6, minH0: 9,  maxH0: 9,  stage: 142 },
  { k: 4, minD1: 10, maxD1: 10, sharded: true,  nViews: 6, minH0: 9,  maxH0: 9,  stage: 142 },
  { k: 5, minD1: 9,  maxD1: 9,  sharded: true,  nViews: 6, minH0: 8,  maxH0: 8,  stage: 142 },
  // Stage 143: D = 14 PASS 3 (low-h0 tail, only ~7.4M total!) BEFORE D = 13 k=6 (11.1M)
  { k: 5, minD1: 9,  maxD1: 9,  sharded: true,  nViews: 6, minH0: 0,  maxH0: 7,  stage: 143 },
  { k: 1, minD1: 13, maxD1: 13, sharded: true,  nViews: 6, minH0: 0,  maxH0: 8,  stage: 143 },
  { k: 2, minD1: 12, maxD1: 12, sharded: true,  nViews: 6, minH0: 0,  maxH0: 8,  stage: 143 },
  { k: 3, minD1: 11, maxD1: 11, sharded: true,  nViews: 6, minH0: 0,  maxH0: 8,  stage: 143 },
  { k: 4, minD1: 10, maxD1: 10, sharded: true,  nViews: 6, minH0: 0,  maxH0: 8,  stage: 143 },
  { k: 6, minD1: 0,  maxD1: 7,  sharded: true,  nViews: 6, stage: 144 },
  { k: 6, minD1: 8,  maxD1: 8,  sharded: true,  nViews: 6, minH0: 8,  maxH0: 8,  stage: 144 },
  { k: 0, minD1: 14, maxD1: 14, sharded: true,  nViews: 6, stage: 144 },
  // Stage 15: D = 15 PASS 1 (h0>=10 for k=5,4,3,2,1!)
  { k: 5, minD1: 10, maxD1: 10, sharded: true,  nViews: 6, minH0: 10, maxH0: 12, stage: 15 },
  { k: 4, minD1: 11, maxD1: 11, sharded: true,  nViews: 6, minH0: 10, maxH0: 12, stage: 15 },
  { k: 3, minD1: 12, maxD1: 12, sharded: true,  nViews: 6, minH0: 10, maxH0: 12, stage: 15 },
  { k: 2, minD1: 13, maxD1: 13, sharded: true,  nViews: 6, minH0: 10, maxH0: 12, stage: 15 },
  { k: 1, minD1: 14, maxD1: 14, sharded: true,  nViews: 6, minH0: 10, maxH0: 12, stage: 15 },
];

const IDX_142_START = TASK_PLAN.findIndex((t) => t.stage === 142);
const IDX_143_START = TASK_PLAN.findIndex((t) => t.stage === 143);
const IDX_144_START = TASK_PLAN.findIndex((t) => t.stage === 144);

function advanceTask(job: CubeJob): void {
  job.taskIdx++;
  if (job.taskIdx === IDX_142_START && job.bestLen >= 19 && !job.did143First) {
    job.did143First = true;
    job.taskIdx = IDX_143_START;
  } else if (job.taskIdx === IDX_144_START && job.did143First) {
    job.taskIdx = IDX_142_START;
  } else if (job.taskIdx === IDX_143_START && job.did143First) {
    job.taskIdx = IDX_144_START;
  }
}

function makeCubeJob(cube: Cube): CubeJob {
  if (cube.isSolved()) return { cube, views: [], best: [], bestLen: 0, taskIdx: TASK_PLAN.length, vi: 0, m0: 0, spent: 0, did143First: false };
  const invCube = invertCube(cube);
  const views: CubeView[] = [];
  for (let dir = 0; dir < 2; dir++) {
    const base = dir === 0 ? cube : invCube;
    for (let axis = 0; axis < 3; axis++) {
      const s = axis * 16, c = axis === 0 ? base : conjCube(base, s);
      views.push({
        dir, invSym: symInv[s],
        cp: Int8Array.from(c.cp), co: Int8Array.from(c.co),
        ep: Int8Array.from(c.ep), eo: Int8Array.from(c.eo),
      });
    }
  }
  return { cube, views, best: null, bestLen: 23, taskIdx: 0, vi: 0, m0: 0, spent: 0, did143First: false };
}

function runOneTaskUnit(job: CubeJob, maxWork: number): number {
  if (job.bestLen <= 14 || job.taskIdx >= TASK_PLAN.length) return 0;
  const task = TASK_PLAN[job.taskIdx];
  if (task.k + task.minD1 >= job.bestLen) { advanceTask(job); job.vi = 0; job.m0 = 0; return 0; }

  const v = job.views[job.vi];
  gDir = v.dir; gInvSym = v.invSym; gK = task.k; gMinD1 = task.minD1; gMaxD1 = task.maxD1;
  gMinH0 = task.minH0 ?? 0; gMaxH0 = task.maxH0 ?? 12;
  gBest = job.best; gBestLen = job.bestLen; gSpent = 0; gLimit = maxWork; gStop = false;
  let taskDone = false;

  if (!task.sharded) {
    job.vi++;
    if (job.vi === task.nViews) { job.vi = 0; taskDone = true; }
    shCp[0].set(v.cp); shCo[0].set(v.co); shEp[0].set(v.ep); shEo[0].set(v.eo);
    if (task.k === 0) {
      let slMask = 0, fl = 0;
      for (let j = 0; j < 11; j++) { if (v.ep[j] >= 8) slMask |= (1 << j); fl = (fl << 1) | v.eo[j]; }
      if (v.ep[11] >= 8) slMask |= (1 << 11);
      const fsSym = fsRawToSym[(maskToSlice[slMask] << 11) | fl];
      const c0 = fsSym >> 4, s0 = fsSym & 15, t0_ = twistConj[(getTwistArr(v.co) << 4) | s0];
      const h0 = getPrun1(c0, t0_);
      gLeafCp = v.cp; gLeafEp = v.ep; gPairFi = -1;
      gValidCp = -1; gValidFr = -1; gValidUlDf = -1;
      const startD = h0 > gMinD1 ? h0 : gMinD1;
      for (let d1 = startD; d1 <= gMaxD1 && d1 < gBestLen && !gStop; d1++) {
        gD1 = d1;
        if (gValidCp > 0) gValidCp = 0; if (gValidFr > 0) gValidFr = 0; if (gValidUlDf > 0) gValidUlDf = 0;
        if (d1 === 0) startPhase2(1, -1); else phase1(0, d1, c0, s0, t0_, 6, 1, -1);
      }
    } else {
      enumShiftRange(0, task.k, 6);
    }
  } else if (task.k === 0) {
    const m0 = job.m0;
    job.vi++;
    if (job.vi === task.nViews) { job.vi = 0; job.m0++; if (job.m0 === 18) { job.m0 = 0; taskDone = true; } }
    let slMask = 0, fl = 0;
    for (let j = 0; j < 11; j++) { if (v.ep[j] >= 8) slMask |= (1 << j); fl = (fl << 1) | v.eo[j]; }
    if (v.ep[11] >= 8) slMask |= (1 << 11);
    const fsSym = fsRawToSym[(maskToSlice[slMask] << 11) | fl];
    const c0 = fsSym >> 4, s0 = fsSym & 15, t0_ = twistConj[(getTwistArr(v.co) << 4) | s0];
    const h0 = getPrun1(c0, t0_);
    if (h0 <= task.maxD1 && h0 >= gMinH0 && h0 <= gMaxH0) {
      const ms = moveConj16[(m0 << 4) | s0], fm = fsMove[c0 * 18 + ms], nc = fm >> 4, ns2 = fm & 15;
      const nt = twistConj[(twistMove[t0_ * 18 + ms] << 4) | ns2];
      if (!(nc === 0 && nt === 0)) {
        gLeafCp = v.cp; gLeafEp = v.ep; gPairFi = -1;
        gValidCp = -1; gValidFr = -1; gValidUlDf = -1;
        gD1 = task.minD1; path[0] = m0;
        phase1(1, gD1 - 1, nc, symMult16[(s0 << 4) | ns2], nt, MOVE_FACE[m0], 1, -1);
      }
    }
  } else if (task.k === 1) {
    const fi = job.m0;
    job.vi++;
    if (job.vi === task.nViews) { job.vi = 0; job.m0++; if (job.m0 === 4) { job.m0 = 0; taskDone = true; } }
    const m0 = NON2_CW[fi];
    const mcp = mCp[m0], mco = mCo[m0], mep = mEp[m0], meo = mEo[m0];
    const dstCp = shCp[1], dstCo = shCo[1], dstEp = shEp[1], dstEo = shEo[1];
    for (let j = 0; j < 8; j++) { const s = v.cp[j]; dstCp[j] = mcp[s]; dstCo[j] = MOD3[mco[s] + v.co[j]]; }
    for (let j = 0; j < 12; j++) { const s = v.ep[j]; dstEp[j] = mep[s]; dstEo[j] = meo[s] ^ v.eo[j]; }
    shiftMoves[0] = m0;
    let slMask = 0, fl = 0;
    for (let j = 0; j < 11; j++) { if (dstEp[j] >= 8) slMask |= (1 << j); fl = (fl << 1) | dstEo[j]; }
    if (dstEp[11] >= 8) slMask |= (1 << 11);
    const fsSym = fsRawToSym[(maskToSlice[slMask] << 11) | fl];
    const c0 = fsSym >> 4, s0 = fsSym & 15, t0_ = twistConj[(getTwistArr(dstCo) << 4) | s0];
    const h0 = getPrun1(c0, t0_);
    const maxD1 = Math.min(gMaxD1, gBestLen - 1 - gK);
    if (h0 <= maxD1 && h0 >= gMinH0 && h0 <= gMaxH0) {
      gLeafCp = dstCp; gLeafEp = dstEp;
      gPairFi = fi; gPairCpB = fi * N_CPERM; gPairEpB = fi * N_EPERM; gPairMpB = fi * N_MPERM;
      gValidCp = -1; gValidFr = -1; gValidUlDf = -1;
      const startD = h0 > gMinD1 ? h0 : gMinD1;
      for (let d1 = startD; d1 <= maxD1 && gK + d1 < gBestLen && !gStop; d1++) {
        gD1 = d1;
        if (gValidCp > 0) gValidCp = 0; if (gValidFr > 0) gValidFr = 0; if (gValidUlDf > 0) gValidUlDf = 0;
        if (d1 === 0) startPhase2(3, -1); else phase1(0, d1, c0, s0, t0_, 6, 3, -1);
      }
    }
  } else {
    const topMoves = NEXT1[6];
    const m0 = topMoves[job.m0];
    job.vi++;
    if (job.vi === task.nViews) { job.vi = 0; job.m0++; if (job.m0 === topMoves.length) { job.m0 = 0; taskDone = true; } }
    const mcp = mCp[m0], mco = mCo[m0], mep = mEp[m0], meo = mEo[m0];
    const dstCp = shCp[1], dstCo = shCo[1], dstEp = shEp[1], dstEo = shEo[1];
    for (let j = 0; j < 8; j++) { const s = v.cp[j]; dstCp[j] = mcp[s]; dstCo[j] = MOD3[mco[s] + v.co[j]]; }
    for (let j = 0; j < 12; j++) { const s = v.ep[j]; dstEp[j] = mep[s]; dstEo[j] = meo[s] ^ v.eo[j]; }
    shiftMoves[task.k - 1] = m0;
    enumShiftRange(1, task.k, MOVE_FACE[m0]);
  }

  job.best = gBest; job.bestLen = gBestLen; job.spent += gSpent;
  if (taskDone) advanceTask(job);
  return gSpent;
}

function roiOf(len: number, stage: number): number {
  if (len <= 14) return 0;
  if (len === 15) return stage <= 12 ? 0.15 : 0.001;
  if (stage <= 12) {
    if (len >= 19) return 40.0;
    if (len === 18) return 17.0;
    if (len === 17) return 8.0;
    return 2.5; // len === 16: D=12 catches 99% of all 15-move solutions in ~1.2M work
  }
  if (stage === 13) {
    if (len >= 20) return 20.0;
    if (len === 19) return 4.5;
    if (len === 18) return 2.0;
    if (len === 17) return 1.05; // D=13 on 17-move (~8M) catches ~11% of 16-move sols -> high ROI!
    return 0.02; // len === 16: <1% of 15-move sols miss D<=12
  }
  if (stage === 141) { // D=14 Pass 1a (k=4,3,2,1 h0>=10)
    if (len >= 20) return 12.0;
    if (len === 19) return 2.6;
    if (len === 18) return 0.90;
    if (len === 17) return 0.05;
    return 0.002;
  }
  if (stage === 1415) { // D=14 Pass 1b (k=5 h0==9, 7.6M/hit)
    if (len >= 20) return 10.0;
    if (len === 19) return 2.4;
    if (len === 18) return 0.65;
    if (len === 17) return 0.03;
    return 0.0015;
  }
  if (stage === 135) { // Deferred Stage 13 high-slack tail (d1-h0>=4 on k=1,0)
    if (len >= 20) return 8.0;
    if (len === 19) return 2.15;
    if (len === 18) return 0.50;
    if (len === 17) return 0.025;
    return 0.0012;
  }
  if (stage === 142) { // D=14 Pass 2 (next ~27% of D=14 in ~27M)
    if (len >= 20) return 4.0;
    if (len === 19) return 1.10;
    if (len === 18) return 0.35;
    if (len === 17) return 0.015;
    return 0.001;
  }
  if (stage === 143) { // D=14 Pass 3 low-h0 tail (~7.4M total; runs before 142 for len>=19)
    if (len >= 20) return 6.0;
    if (len === 19) return 1.25;
    if (len === 18) return 0.22;
    if (len === 17) return 0.008;
    return 0.0005;
  }
  if (stage === 144) { // D=13 k=6 + D=14 k=6/0
    if (len >= 20) return 2.5;
    if (len === 19) return 0.55;
    if (len === 18) return 0.12;
    if (len === 17) return 0.004;
    return 0.0005;
  }
  // stage === 15 (D=15 Pass 1)
  if (len >= 20) return 1.5;
  if (len === 19) return 0.25;
  if (len === 18) return 0.05;
  return 0.001;
}

const TOTAL_WORK_BUDGET = 130000000;

function solveSet(cubes: Cube[]): CubeJob[] {
  const jobs = cubes.map(makeCubeJob);
  let budgetLeft = TOTAL_WORK_BUDGET;

  for (const job of jobs) {
    while (job.taskIdx < 4 && job.bestLen > 14 && budgetLeft > 0) {
      budgetLeft -= runOneTaskUnit(job, budgetLeft);
    }
    if (job.best === null) {
      job.bestLen = 30; job.taskIdx = 0; job.vi = 0; job.m0 = 0; job.did143First = false;
      while (job.best === null && job.taskIdx < TASK_PLAN.length) runOneTaskUnit(job, 6_000_000);
    }
  }

  while (budgetLeft > 0) {
    let pick = -1, bestRoi = 0, bestTask = Infinity, bestSpent = Infinity;
    for (let i = 0; i < jobs.length; i++) {
      const j = jobs[i];
      if (j.bestLen <= 14 || j.taskIdx >= TASK_PLAN.length) continue;
      const r = roiOf(j.bestLen, TASK_PLAN[j.taskIdx].stage ?? 15);
      if (r <= 0) continue;
      if (r > bestRoi || (r === bestRoi && (j.taskIdx < bestTask || (j.taskIdx === bestTask && j.spent < bestSpent)))) {
        bestRoi = r; bestTask = j.taskIdx; bestSpent = j.spent; pick = i;
      }
    }
    if (pick === -1) break;
    budgetLeft -= runOneTaskUnit(jobs[pick], Math.min(budgetLeft, 4_500_000));
  }

  return jobs;
}

// ------------------------------------------------------------------ 6. Entrypoint

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? "/input";
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";

const ids = readdirSync(INPUT_DIR).sort();
const cubes = ids.map((id) => Cube.fromFacelets(readFileSync(join(INPUT_DIR, id, "cube.txt"), "utf8").trim()));
const jobs = solveSet(cubes);

for (let i = 0; i < ids.length; i++) {
  const moves = jobs[i].best ?? [];
  if (!cubes[i].clone().apply(moves).isSolved()) {
    throw new Error(`Verification failed on ${ids[i]}`);
  }
  mkdirSync(join(OUTPUT_DIR, ids[i]), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, ids[i], "solution.txt"), moves.map(moveName).join(" ") + "\n");
}
