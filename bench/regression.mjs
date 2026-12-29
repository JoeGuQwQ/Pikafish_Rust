// Compare the K6H4 validation suite and exercise a single long-lived UCI process.
// node bench/regression.mjs --rust FILE --ref FILE --net FILE --suite FILE --out FILE
import {spawn, spawnSync} from 'node:child_process';
import {createHash} from 'node:crypto';
import {existsSync, readFileSync, writeFileSync} from 'node:fs';
import {createInterface} from 'node:readline';
import {resolve} from 'node:path';
import {parseArgs} from 'node:util';
import {strict as assert} from 'node:assert';

const names = ['rust', 'ref', 'net', 'suite', 'out'];
const {values: opts} = parseArgs({options: Object.fromEntries(names.map(k => [k,{type:'string'}]))});
for (const k of names) assert(opts[k], `missing --${k}`);
const [rust, ref, net, suite, out] = names.map(k => resolve(opts[k]));
assert(!existsSync(out), 'Use a new output path');
const positions = JSON.parse(readFileSync(suite, 'utf8'));
assert.equal(positions.length, 1000);
assert(positions.every(p => /^position fen [^\r\n]+$/.test(p)));
const sha = file => createHash('sha256').update(readFileSync(file)).digest('hex');
const report = {hashes: {rust:sha(rust), ref:sha(ref), net:sha(net), suite:sha(suite)}, stress:[], differences:[]};
const save = () => writeFileSync(out, JSON.stringify(report,null,2));
const init = ['uci',`setoption name EvalFile value ${net}`, 'setoption name Hash value 16', 'isready'];
function batch(exe, commands) {
  const p = spawnSync(exe, [], {encoding:'utf8',timeout:180000,maxBuffer:128*1024*1024,
    input:[...init,...commands,'quit',''].join('\n'), windowsHide:true});
  if (p.error) throw p.error;
  assert.equal(p.status,0,p.stderr.slice(-1024));
  assert(!/ERROR:|No such option|Unknown command/i.test(p.stdout), `UCI command failed for ${exe}`);
  return p.stdout;
}
function validation(exe) {
  const evaluations = batch(exe, positions.flatMap(p=>[p,'eval']));
  const rows = Array.from(evaluations.matchAll(/^(NNUE|Final) evaluation\s+([+-]?\d+(?:\.\d+)?)\s+\(([^)]+)\)/gm));
  assert.equal(rows.length,positions.length*3, 'missing NNUE scores');
  const scores = positions.map((_,i)=>{
    const [a,b,c] = rows.slice(3*i,3*i+3);
    assert.equal(a[1],'NNUE');assert.match(a[3],/internal units/);
    assert.equal(b[1],'NNUE');assert.equal(c[1],'Final');
    return [+a[2],+b[2],+c[2]];
  });
  const perft = batch(exe, ['position startpos','go perft 4',...positions.flatMap(p=>[p,'go perft 2'])]);
  const counts = Array.from(perft.matchAll(/Nodes searched:\s*(\d+)/g),m=>+m[1]);
  assert.equal(counts.length,positions.length+1, 'missing perft counts');
  assert.equal(counts.shift(),3290240);
  const divisions = perft.split(/Nodes searched:\s*\d+/).slice(1,-1).map(text=>
    Object.fromEntries(Array.from(text.matchAll(/^([a-i][0-9][a-i][0-9]):\s*(\d+)/gm),m=>[m[1],+m[2]]).sort()));
  assert.equal(divisions.length,positions.length);
  return {scores,counts,divisions};
}
async function stress(legal) {
  const child = spawn(rust,[],{windowsHide:true});
  const transcript=[];
  let waiting, unexpected, bestCount=0;
  const reject=err=>{unexpected=err;waiting?.reject(err)};
  child.on('error',reject); child.stdin.on('error',reject);
  child.stderr.on('data',s=>transcript.push('stderr '+s));
  const closed = new Promise(res=>child.on('close',code=>{res(code);waiting?.reject(Error(`exit ${code}`))}));
  createInterface({input:child.stdout}).on('line',l=>{
    transcript.push(l);
    if(l.startsWith('bestmove ')) bestCount++;
    if(waiting?.match.test(l)) waiting.resolve(l);
  });
  async function ask(cmd,match,timeout=15000) {
    if(unexpected) throw unexpected;
    let timer;
    try {
      return await new Promise((resolve,reject)=>{
        waiting={match,resolve,reject};
        timer=setTimeout(()=>reject(Error(`timeout: ${cmd}`)),timeout);
        child.stdin.write(cmd+'\n');
      });
    } finally {clearTimeout(timer);waiting=null;}
  }
  const ready=cmd=>ask(cmd+'\nisready',/^readyok$/);
  const best=cmd=>ask(cmd,/^bestmove /);
  try {
    await ask('uci',/^uciok$/);
    await ready(init.slice(1,-1).join('\n'));
    let i=0;
    for(const n of [1,2,4,8,1]) {
      await ready(`setoption name Threads value ${n}\nucinewgame`);
      for(let j=0;j<20;j++,i++) {
        const line=await best(positions[i]+'\ngo depth 5');
        const move=line.split(' ')[1];
        assert(Object.hasOwn(legal[i],move),`invalid bestmove ${line} at ${i}`);
        report.stress.push({i,n,line});
      }
    }
    assert.equal(bestCount,100);
    report.reload=[];
    for(const file of [net,out+'.absent.nnue',net]) {
      const start=transcript.length;
      await ready(`setoption name EvalFile value ${file}`);
      const load=transcript.slice(start);
      assert.equal(load.some(l=>l.includes('ERROR:')),file!==net,load.join('\n'));
      await ready('ucinewgame\nposition startpos');
      const line=await best('go depth 11');
      assert.match(line,/^bestmove h2e2 ponder h9g7$/);
      report.reload.push({load,line});
    }
    for(const [go,signal] of [['go infinite','stop'],['go ponder nodes 1024','ponderhit']]) {
      const count=bestCount;
      await ask('position startpos\n'+go,/^info depth 6 /);
      await ask('isready',/^readyok$/);
      assert.equal(bestCount,count,`premature bestmove for ${go}`);
      const line=await best(signal);
      assert.match(line,/^bestmove [a-i][0-9][a-i][0-9]/);
      assert.equal(bestCount,count+1);
      report[signal]=line;
    }
    await ask('position startpos\ngo infinite',/^info depth 3 /);
    child.stdin.end('quit\n');
    let timer;
    try {
      report.exit=await Promise.race([closed,new Promise((_,reject)=>{timer=setTimeout(()=>reject(Error('quit timed out')),10000)})]);
      assert.equal(report.exit,0);
    } finally {clearTimeout(timer)}
  } finally {
    if(child.exitCode===null)child.kill();
    writeFileSync(out+'.uci.log',transcript.join('\n'));
  }
}
try {
  const baseline=validation(ref),candidate=validation(rust);
  for(const [i,pos] of positions.entries()) {
    const extract=r=>[r.scores[i],r.counts[i],r.divisions[i]];
    if(JSON.stringify(extract(candidate))!==JSON.stringify(extract(baseline)))
      report.differences.push({i,pos,rust:extract(candidate),ref:extract(baseline)});
  }
  report.checked=positions.length;
  report.startPerft4=3290240;
  report.dividedMoves=baseline.divisions.reduce((n,x)=>n+Object.keys(x).length,0);
  assert(report.dividedMoves>0,'no perft divide lines');
  assert.equal(report.differences.length,0,'evaluation or perft mismatch');
  save();
  await stress(baseline.divisions);
  report.passed=true;
  console.log('validation',report.checked,'moves',report.dividedMoves,'searches',report.stress.length,'exit',report.exit);
} catch(err) {
  report.error=String(err);throw err;
} finally {save()}
