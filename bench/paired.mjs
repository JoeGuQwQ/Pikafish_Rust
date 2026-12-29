// Paired UCI measurements. Node 20+, standard modules only.
import {spawn,spawnSync} from 'node:child_process';
import {createInterface} from 'node:readline';
import {appendFileSync,readFileSync,writeFileSync,existsSync} from 'node:fs';
import {resolve} from 'node:path';
import {createHash} from 'node:crypto';
import {parseArgs} from 'node:util';
import {cpus} from 'node:os';

const keys='rust ref net suite threads hash rounds warmup out pin mode budget completed'.split(' ');
const {values:o}=parseArgs({options:Object.fromEntries(keys.map(k=>[k,{type:'string'}]))});
const net=resolve(o.net??'pikafish.nnue'),out=o.out??'pairs.json',mode=o.mode??'nodes';
const threads=(o.threads??'1,2,4,8').split(',').map(Number),rounds=+(o.rounds??7),warm=+(o.warmup??2),hash=+(o.hash??16);
const budgets=(o.budget??({nodes:'1000000',depth:'11',movetime:'1000,5000'})[mode]??'').split(',').map(Number);
if(!o.rust||!o.ref||!o.suite||!['nodes','depth','movetime'].includes(mode)||
   ![undefined,'required'].includes(o.completed)||
   ![rounds,warm+1,hash,...threads,...budgets].every(x=>Number.isSafeInteger(x)&&x>0))
  throw Error('Required: --rust FILE --ref FILE --suite JSON');
const files={rust:resolve(o.rust),ref:resolve(o.ref)};
const suite=JSON.parse(readFileSync(o.suite,'utf8')),positions=suite.fens??suite;
if(!Array.isArray(positions)||!positions.length||positions.some(f=>!/^position (fen |startpos)/.test(f)||/[\r\n]/.test(f))) throw Error('Invalid suite');
if(existsSync(out)||existsSync(out+'.jsonl')) throw Error('Use a new output file');
const sha=f=>createHash('sha256').update(readFileSync(f)).digest('hex');
const report={o,cpu:cpus()[0]?.model,date:new Date(),hashes:{rust:sha(files.rust),ref:sha(files.ref),net:sha(net),suite:sha(o.suite)},positions,runs:[]};
const log=x=>appendFileSync(out+'.jsonl',JSON.stringify(x)+'\n');
log(report);
class Uci {
  constructor(file,n){
    const mask=((1n<<BigInt(n))-1n).toString();
    const p=this.p=spawn(o.pin??file,o.pin?[mask,file]:[],{windowsHide:true});
    this.errors='';this.lines=[];
    p.stderr.on('data',d=>this.errors=(this.errors+d).slice(-4096));
    p.stdin.on('error',e=>this.pending?.reject(e));
    p.on('error',e=>this.pending?.reject(e));
    p.on('close',code=>this.pending?.reject(Error(`exit ${code}: ${this.errors}`)));
    createInterface({input:p.stdout}).on('line',l=>{
      const w=this.pending;if(!w)return;
      this.lines.push(l);
      if(/ERROR:|No such option|Unknown command/i.test(l))w.reject(Error(l));
      else if(w.re.test(l))w.resolve({lines:this.lines,ms:performance.now()-w.start});
    });
  }
  async request(cmd,re,timeout=15000){
    let timer;this.lines=[];
    try{return await new Promise((resolve,reject)=>{
      this.pending={resolve,reject,re,start:performance.now()};
      timer=setTimeout(()=>reject(Error(`timeout: ${cmd} ${this.errors}`)),timeout);
      this.p.stdin.write(cmd+'\n');
    });}finally{clearTimeout(timer);this.pending=null;}
  }
  async init(n){
    await this.request('uci',/^uciok/);
    await this.request(`setoption name EvalFile value ${net}\nsetoption name Threads value ${n}\nsetoption name Hash value ${hash}\nsetoption name MultiPV value 1\nsetoption name Ponder value false\nisready`,/^readyok/);
  }
  async search(pos,budget){
    await this.request(`ucinewgame\n${pos}\nisready`,/^readyok/);
    const timeout=Math.max(15000,mode==='movetime'?budget*5:mode==='nodes'?budget/100:60000);
    const {lines,ms}=await this.request(`go ${mode} ${budget}`,/^bestmove /,timeout);
    const trace=lines.filter(l=>/^info depth /.test(l)).map(l=>({
      depth:Number(l.match(/^info depth (\d+)/)[1]),nodes:Number(l.match(/\bnodes (\d+)/)?.[1]),
      score:l.match(/score (?:cp|mate) -?\d+(?: upperbound| lowerbound)?/)?.[0],pv:l.split(' pv ')[1]??''
    }));
    const last=trace.at(-1),best=lines.at(-1);
    if(!last?.nodes||!last.score||best.startsWith('bestmove 0000'))throw Error(`No usable search: ${lines.slice(-3)}`);
    const marker=lines.find(l=>/^info string completed_depth \d+$/.test(l));
    const completedDepth=marker===undefined?undefined:Number(marker.split(' ').at(-1));
    if(o.completed==='required'&&completedDepth===undefined)throw Error('Missing completed_depth marker');
    return {ms,trace,best,completedDepth,nps:1000*last.nodes/ms,backend:lines.find(l=>l.includes('SIMD backend'))};
  }
  async close(failed){
    const p=this.p;if(p.exitCode!==null||!p.pid)return;
    const exit=new Promise(r=>p.once('close',r));
    p.stdin.end(failed?'stop\nquit\n':'quit\n');
    let timer;await Promise.race([exit,new Promise(r=>{timer=setTimeout(r,2000)})]);clearTimeout(timer);
    if(p.exitCode===null&&!p.signalCode){
      if(process.platform==='win32')spawnSync('taskkill',['/pid',String(p.pid),'/t','/f'],{timeout:4000});
      else p.kill('SIGKILL');
    }
  }
}
const median=a=>{const b=[...a].sort((x,y)=>x-y);return (b[b.length>>1]+b[(b.length-1)>>1])/2};
const geo=a=>Math.exp(a.reduce((s,v)=>s+Math.log(v),0)/a.length);
function ci(values){
  let seed=137;
  const draw=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return values[Math.floor(seed/4294967296*values.length)]};
  const b=Array.from({length:10000},()=>geo(values.map(draw))).sort((a,b)=>a-b);
  return [b[250],b[9749]];
}
for(const count of threads){
  const clients={};let failed=true;
  try{
    for(const [k,file] of Object.entries(files)){clients[k]=new Uci(file,count);await clients[k].init(count);}
    for(const unit of budgets){
      const budget=mode==='nodes'?unit*count:unit;
      const pairs=positions.map(()=>[]);let mismatches=0,first=null;
      for(let round=-warm;round<rounds;round++){
        for(const [i,pos] of positions.entries()){
          const pair={count,budget,round,i};
          for(const k of ((round+i)&1?['ref','rust']:['rust','ref'])){
            try{pair[k]=await clients[k].search(pos,budget);}
            catch(e){log({...pair,failedEngine:k,error:String(e)});throw e;}
          }
          const {rust,ref}=pair;
          const diff=rust.trace.findIndex((v,j)=>JSON.stringify(v)!==JSON.stringify(ref.trace[j]));
          pair.equal=diff<0&&rust.trace.length===ref.trace.length&&rust.best===ref.best;
          if(round>=0){
            if(!pair.equal){mismatches++;first??={i,round,depth:diff<0?'length/best':rust.trace[diff].depth};}
            pairs[i].push(pair);
          }
          log(pair);
        }
      }
      const measure=f=>pairs.map(a=>median(a.map(f)));
      const ratios=measure(p=>p.rust.nps/p.ref.nps);
      const summary={count,budget,rounds,positions:positions.length,mismatches,first,
        rustNps:geo(measure(p=>p.rust.nps)),refNps:geo(measure(p=>p.ref.nps)),
        ratio:geo(ratios),ci95:ci(ratios),timeRatio:geo(measure(p=>p.ref.ms/p.rust.ms)),
        reportedDepthDelta:median(measure(p=>p.rust.trace.at(-1).depth-p.ref.trace.at(-1).depth))};
      if(o.completed==='required'){
        summary.rustCompleted=median(measure(p=>p.rust.completedDepth));
        summary.refCompleted=median(measure(p=>p.ref.completedDepth));
        summary.completedDelta=median(measure(p=>p.rust.completedDepth-p.ref.completedDepth));
      }
      console.log(JSON.stringify(summary));report.runs.push(summary);writeFileSync(out,JSON.stringify(report,null,2));
    }
    failed=false;
  }catch(e){log({error:String(e),count,diagnostics:Object.values(clients).map(c=>[c.errors,c.lines.slice(-3)])});throw e;}
  finally{await Promise.all(Object.values(clients).map(c=>c.close(failed)));}
}
