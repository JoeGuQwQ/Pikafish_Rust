import { spawn } from 'node:child_process';
import { performance } from 'node:perf_hooks';

class Uci {
  constructor(exe, cwd, env) {
    this.proc = spawn(exe, [], { cwd, env, stdio: ['pipe', 'pipe', 'pipe'] });
    this.buf = ''; this.lines = []; this.waiters = []; this.stderr = '';
    this.proc.stdout.on('data', (d) => this._onData(d.toString()));
    this.proc.stderr.on('data', (d) => { this.stderr += d.toString(); });
    this.proc.on('exit', (c) => { for (const w of this.waiters.splice(0)) w.reject(new Error(`exit ${c} ${this.stderr}`)); });
  }
  _onData(s) {
    this.buf += s; let idx;
    while ((idx = this.buf.indexOf('\n')) >= 0) {
      const line = this.buf.slice(0, idx).replace(/\r$/, '');
      this.buf = this.buf.slice(idx + 1); this.lines.push(line);
      for (let i = 0; i < this.waiters.length; i++) {
        if (this.waiters[i].re.test(line)) { const w = this.waiters.splice(i, 1)[0]; clearTimeout(w.timer); w.resolve(line); i--; }
      }
    }
  }
  send(c) { this.proc.stdin.write(c + '\n'); }
  waitFor(re, timeoutMs = 60000) {
    return new Promise((resolve, reject) => {
      const w = { re, resolve, reject };
      w.timer = setTimeout(() => { const i = this.waiters.indexOf(w); if (i >= 0) this.waiters.splice(i, 1); reject(new Error(`timeout ${re}`)); }, timeoutMs);
      this.waiters.push(w);
    });
  }
  async init(opts = {}) {
    this.send('uci'); await this.waitFor(/^uciok/);
    if (opts.hash !== undefined) this.send(`setoption name Hash value ${opts.hash}`);
    if (opts.multipv !== undefined) this.send(`setoption name MultiPV value ${opts.multipv}`);
    if (opts.threads !== undefined) this.send(`setoption name Threads value ${opts.threads}`);
    this.send('isready'); await this.waitFor(/^readyok/);
  }
  async search(posCmd, goCmd) {
    this.lines.length = 0;
    this.send(posCmd); this.send(goCmd);
    await this.waitFor(/^bestmove/);
    let last = '';
    for (const l of this.lines) if (l.startsWith('info depth')) last = l;
    const g = (re) => { const m = last.match(re); return m ? m[1] : ''; };
    return { depth: g(/^info depth (\d+)/), nodes: g(/ nodes (\d+)/), score: g(/score (?:cp|mate) (-?\d+)/), pv: g(/ pv (.*)$/) };
  }
  quit() { try { this.send('quit'); } catch {} try { this.proc.kill(); } catch {} }
}

const mode = process.argv[2] || 'depth';
const maxArg = process.argv[3] || '8';
const posCmd = process.argv[4] || 'position startpos';
const envRust = { ...process.env };
const envRef = { ...process.env, PATH: 'D:\\enginepk\\.tools\\msys-mingw\\mingw64\\bin;' + process.env.PATH };
const rust = new Uci('D:/Pikafish_Rust/target/release/pikafish-rust.exe', 'D:/Pikafish_Rust', envRust);
const ref = new Uci('C:/Users/30938/AppData/Local/Temp/pfbuild/pf_ok.exe', 'C:/Users/30938/AppData/Local/Temp/pfbuild/mdir', envRef);
await rust.init({ hash: 16, threads: 1 });
await ref.init({ hash: 16, threads: 1 });
const steps = mode === 'depth' ? Array.from({ length: Number(maxArg) }, (_, i) => `go depth ${i + 1}`) : [maxArg];
for (const go of steps) {
  const t0 = performance.now(); const a = await rust.search(posCmd, go); const ta = performance.now() - t0;
  const t1 = performance.now(); const b = await ref.search(posCmd, go); const tb = performance.now() - t1;
  console.log(`${go}`);
  console.log(`  rust: d=${a.depth} n=${a.nodes} score=${a.score} t=${ta.toFixed(0)}ms pv=${a.pv.slice(0, 80)}`);
  console.log(`  ref : d=${b.depth} n=${b.nodes} score=${b.score} t=${tb.toFixed(0)}ms pv=${b.pv.slice(0, 80)}`);
}
rust.quit(); ref.quit();
