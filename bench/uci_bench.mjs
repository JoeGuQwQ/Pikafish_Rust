// Simple UCI benchmark harness for comparing engines on the same positions.
// Usage: node bench/uci_bench.mjs
import { spawn } from 'node:child_process';
import { performance } from 'node:perf_hooks';

class Uci {
  constructor(exe, cwd) {
    this.exe = exe;
    this.cwd = cwd;
    this.proc = spawn(exe, [], { cwd, stdio: ['pipe', 'pipe', 'pipe'] });
    this.buf = '';
    this.lines = [];
    this.waiters = [];
    this.stderr = '';
    this.proc.stdout.on('data', (d) => this._onData(d.toString()));
    this.proc.stderr.on('data', (d) => { this.stderr += d.toString(); });
    this.proc.on('exit', (code) => {
      for (const w of this.waiters.splice(0)) w.reject(new Error(`engine exited ${code}: ${this.stderr}`));
    });
  }
  _onData(s) {
    this.buf += s;
    let idx;
    while ((idx = this.buf.indexOf('\n')) >= 0) {
      const line = this.buf.slice(0, idx).replace(/\r$/, '');
      this.buf = this.buf.slice(idx + 1);
      this.lines.push(line);
      for (let i = 0; i < this.waiters.length; i++) {
        if (this.waiters[i].re.test(line)) {
          const w = this.waiters.splice(i, 1)[0];
          clearTimeout(w.timer);
          w.resolve(line);
          i--;
        }
      }
    }
  }
  send(cmd) { this.proc.stdin.write(cmd + '\n'); }
  waitFor(re, timeoutMs = 120000) {
    return new Promise((resolve, reject) => {
      const w = { re, resolve, reject };
      w.timer = setTimeout(() => {
        const i = this.waiters.indexOf(w);
        if (i >= 0) this.waiters.splice(i, 1);
        reject(new Error(`timeout waiting for ${re} (${this.exe})`));
      }, timeoutMs);
      this.waiters.push(w);
    });
  }
  async init(opts = {}) {
    this.send('uci');
    await this.waitFor(/^uciok/);
    if (opts.threads !== undefined) this.send(`setoption name Threads value ${opts.threads}`);
    if (opts.hash !== undefined) this.send(`setoption name Hash value ${opts.hash}`);
    if (opts.multipv !== undefined) this.send(`setoption name MultiPV value ${opts.multipv}`);
    this.send('isready');
    await this.waitFor(/^readyok/);
    this.send('ucinewgame');
    this.send('isready');
    await this.waitFor(/^readyok/);
  }
  async search(posCmd, goCmd) {
    this.lines.length = 0;
    this.send(posCmd);
    const t0 = performance.now();
    this.send(goCmd);
    const bm = await this.waitFor(/^bestmove/);
    const elapsed = performance.now() - t0;
    let lastInfo = '';
    let infoAtTarget = '';
    for (const l of this.lines) {
      if (l.startsWith('info depth')) lastInfo = l;
    }
    const nodes = (lastInfo.match(/ nodes (\d+)/) || [])[1];
    const nps = (lastInfo.match(/ nps (\d+)/) || [])[1];
    const depth = (lastInfo.match(/^info depth (\d+)/) || [])[1];
    const score = (lastInfo.match(/score (cp|mate) (-?\d+)/) || []).slice(1).join(' ');
    const pv = (lastInfo.match(/ pv (.*)$/) || [])[1] || '';
    return {
      elapsed,
      depth: Number(depth),
      nodes: Number(nodes),
      nps: Number(nps),
      score,
      pv,
      bestmove: bm,
      info: lastInfo,
    };
  }
  quit() {
    try { this.send('quit'); } catch {}
    try { this.proc.kill(); } catch {}
  }
}

function fmt(r) {
  return `depth=${r.depth} nodes=${r.nodes} time=${r.elapsed.toFixed(1)}ms nps=${Math.round(r.nodes / (r.elapsed / 1000))} score=${r.score} pv=${r.pv}`;
}

async function benchEngine(name, exe, cwd, positions, goCmd, trials) {
  const results = [];
  const uci = new Uci(exe, cwd);
  try {
    await uci.init({ threads: 1, hash: 16 });
    for (const pos of positions) {
      const rs = [];
      for (let t = 0; t < trials; t++) {
        const r = await uci.search(pos, goCmd);
        rs.push(r);
      }
      rs.sort((a, b) => a.elapsed - b.elapsed);
      const best = rs[0];
      const med = rs[Math.floor(rs.length / 2)];
      results.push({ pos, best, med, all: rs });
      console.log(`[${name}] ${pos.slice(0, 60)} | ${goCmd}`);
      console.log(`   best: ${fmt(best)}`);
      console.log(`   med : ${fmt(med)}`);
    }
  } finally {
    uci.quit();
  }
  return results;
}

const RUST = 'D:/Pikafish_Rust/target/release/pikafish-rust.exe';
const RUST_CWD = 'D:/Pikafish_Rust';
const OFFICIAL = 'D:/皮卡鱼象棋/engines/pikafish/Pikafish-Windows-x86-64-universal.exe';
// Run official from the Rust repo dir so both engines load the exact same
// pikafish.nnue file.
const OFFICIAL_CWD = 'D:/Pikafish_Rust';

const positions = [
  'position startpos',
  'position startpos moves h2e2 h9g7',
  'position fen rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1 moves b2e2 b9c7',
];

const mode = process.argv[2] || 'depth';
const trials = Number(process.argv[3] || 5);
const goCmd = mode === 'depth' ? 'go depth 11' : 'go movetime 1500';

for (const [name, exe, cwd] of [['rust', RUST, RUST_CWD], ['official', OFFICIAL, OFFICIAL_CWD]]) {
  await benchEngine(name, exe, cwd, positions, goCmd, trials);
}
