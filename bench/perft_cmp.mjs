import { spawnSync } from 'node:child_process';

const rustExe = 'D:/Pikafish_Rust/target/release/pikafish-rust.exe';
const refExe = 'C:/Users/30938/AppData/Local/Temp/pfbuild/pf_ok.exe';
const refCwd = 'C:/Users/30938/AppData/Local/Temp/pfbuild/mdir';
const n = Number(process.argv[2] || 30);
const depth = Number(process.argv[3] || 3);
const seed = process.argv[4] || '4242';

const out = spawnSync(rustExe, ['genfens', String(n), seed], {
  cwd: 'D:/Pikafish_Rust',
  encoding: 'utf8',
  maxBuffer: 64 * 1024 * 1024,
});
const fens = out.stdout.trim().split('\n').map((l) => l.slice(l.indexOf(' ') + 1)).filter((f) => f.includes(' w ') || f.includes(' b '));

const makeInput = () => ['uci', 'isready', ...fens.flatMap((f) => [`position fen ${f}`, `go perft ${depth}`]), 'quit'].join('\n') + '\n';
const env = { ...process.env, PATH: 'D:/enginepk/.tools/msys-mingw/mingw64/bin;' + (process.env.PATH || '') };
const r1 = spawnSync(rustExe, [], { cwd: 'D:/Pikafish_Rust', input: makeInput(), encoding: 'utf8', maxBuffer: 128 * 1024 * 1024, env });
const r2 = spawnSync(refExe, [], { cwd: refCwd, input: makeInput(), encoding: 'utf8', maxBuffer: 128 * 1024 * 1024, env });
const p1 = (r1.stdout.match(/Nodes searched: (\d+)/g) || []).map((s) => Number(s.split(' ')[2]));
const p2 = (r2.stdout.match(/Nodes searched: (\d+)/g) || []).map((s) => Number(s.split(' ')[2]));
console.log('rust counts', p1.length, 'ref counts', p2.length);
let mis = 0;
for (let i = 0; i < Math.min(p1.length, p2.length); i++) {
  if (p1[i] !== p2[i]) {
    mis++;
    if (mis <= 5) console.log('MISMATCH', i, p1[i], p2[i], fens[i]);
  }
}
console.log('perft depth', depth, 'positions', fens.length, 'mismatches', mis);
process.exit(mis === 0 ? 0 : 1);
