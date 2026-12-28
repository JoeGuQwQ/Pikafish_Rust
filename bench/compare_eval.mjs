// Compares raw NNUE evaluation between our engine and the reference C++ build.
import { spawnSync } from 'node:child_process';

const rustExe = 'D:/Pikafish_Rust/target/release/pikafish-rust.exe';
const refExe = 'C:/Users/30938/AppData/Local/Temp/pfbuild/pf_ok.exe';
const refCwd = 'C:/Users/30938/AppData/Local/Temp/pfbuild/mdir';
const n = Number(process.argv[2] || 40);
const seed = process.argv[3] || '12345';

const out = spawnSync(rustExe, ['genfens', String(n), seed], {
  cwd: 'D:/Pikafish_Rust',
  encoding: 'utf8',
  maxBuffer: 64 * 1024 * 1024,
});
const lines = out.stdout.trim().split('\n');
const cases = lines.map((l) => {
  const i = l.indexOf(' ');
  return { eval: Number(l.slice(0, i)), fen: l.slice(i + 1) };
});
console.log(`generated ${cases.length} positions`);

// Reference: single process, many eval commands.
const input = ['uci', 'isready', ...cases.flatMap((c) => [`position fen ${c.fen}`, 'eval']), 'quit'].join('\n') + '\n';
const env = { ...process.env, PATH: 'D:/enginepk/.tools/msys-mingw/mingw64/bin;' + (process.env.PATH || '') };
const ref = spawnSync(refExe, [], { cwd: refCwd, input, encoding: 'utf8', maxBuffer: 256 * 1024 * 1024, env });
const evalLines = ref.stdout.split('\n').filter((l) => l.includes('NNUE evaluation') && l.includes('(side to move'));
if (evalLines.length !== cases.length) {
  console.error('reference eval count mismatch', evalLines.length, cases.length);
  console.error(ref.stdout.slice(-500));
  process.exit(1);
}
let mismatches = 0;
for (let i = 0; i < cases.length; i++) {
  const m = evalLines[i].match(/NNUE evaluation\s+([+-]?\d+)/);
  const refEval = m ? Number(m[1]) : NaN;
  if (refEval !== cases[i].eval) {
    mismatches++;
    if (mismatches <= 10) {
      console.log(`MISMATCH #${i}: rust=${cases[i].eval} ref=${refEval} fen=${cases[i].fen}`);
    }
  }
}
console.log(`checked ${cases.length} positions, mismatches=${mismatches}`);
process.exit(mismatches === 0 ? 0 : 1);
