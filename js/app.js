/* ======================================================================
   ML CORE: synthetic Db2 history + logistic regression trained in-browser
   ====================================================================== */
function mulberry32(a){return function(){a|=0;a=a+0x6D2B79F5|0;let t=Math.imul(a^a>>>15,1|a);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296}}
const MERCHANTS=["Grocery","Restaurant","Fuel","Pharmacy","Travel","Online shop","Electronics","Jewellery","Gift cards"];
const HIGH_RISK=new Set(["Electronics","Jewellery","Gift cards"]);
const BASE_AMT={Grocery:45,Restaurant:30,Fuel:45,Pharmacy:25,Travel:120,"Online shop":45,Electronics:110,Jewellery:160,"Gift cards":40};
const FEATURES=["Amount","Night-time","Distance from home","High-risk merchant","Card not present","Swipes in last hour","Foreign"];

function makeGen(rand){
  const gauss=()=>{let u=0,v=0;while(!u)u=rand();while(!v)v=rand();return Math.sqrt(-2*Math.log(u))*Math.cos(2*Math.PI*v)};
  const pick=(items,weights)=>{let s=weights.reduce((a,b)=>a+b,0),r=rand()*s;for(let i=0;i<items.length;i++){r-=weights[i];if(r<=0)return items[i]}return items[items.length-1]};
  const logU=(a,b)=>Math.exp(Math.log(a)+rand()*(Math.log(b)-Math.log(a)));
  const cap=(v,a,b)=>Math.max(a,Math.min(b,v));
  function normal(){
    const merchant=pick(MERCHANTS,[22,18,12,8,6,16,6,2,2]);
    const amount=cap(BASE_AMT[merchant]*Math.exp(gauss()*0.8),2,2500);
    const hour=rand()<0.04?Math.floor(rand()*6):cap(Math.round(14+gauss()*3.5),6,23);
    const distance=rand()<0.08?logU(150,6000):cap(Math.exp(1.4+gauss()*1.1),0,120);
    const present=merchant==="Online shop"?false:rand()>0.06;
    const swipes=pick([0,1,2,3],[45,35,15,5]);
    const foreign=distance>1000?rand()<0.6:rand()<0.02;
    return {merchant,amount,hour,distance,present,swipes,foreign,fraud:false,kind:"normal"};
  }
  function fraudOld(obvious){ // original pattern: big, far away, often at night
    const merchant=pick(MERCHANTS,[2,1,1,0,10,15,35,20,16]);
    const amount=logU(350,3000);
    const hour=rand()<(obvious?0.85:0.65)?Math.floor(rand()*6):Math.floor(rand()*24);
    const distance=rand()<(obvious?0.9:0.7)?logU(400,9000):logU(20,400);
    const present=rand()<(obvious?0.08:0.2);
    const swipes=pick([0,1,2,3],[30,35,25,10]);
    const foreign=rand()<0.55;
    return {merchant,amount,hour,distance,present,swipes,foreign,fraud:true,kind:"old"};
  }
  function fraudNew(){ // new tactic: many small, rapid online charges
    const merchant=pick(MERCHANTS,[8,0,0,0,0,52,10,0,30]);
    const amount=logU(3,40);
    const hour=Math.floor(rand()*24);
    const distance=logU(3,300);
    const present=rand()<0.05;
    const swipes=5+Math.floor(rand()*8);
    const foreign=rand()<0.2;
    return {merchant,amount,hour,distance,present,swipes,foreign,fraud:true,kind:"new"};
  }
  return {normal,fraudOld,fraudNew,rand};
}
function features(t){
  const night=t.hour<6?1:(t.hour>=22?0.5:0);
  return [
    Math.min(1,Math.log(1+Math.max(0,t.amount))/Math.log(3001)),
    night,
    Math.min(1,Math.log(1+Math.max(0,t.distance))/Math.log(10001)),
    HIGH_RISK.has(t.merchant)?1:0,
    t.present?0:1,
    Math.min(1,Math.max(0,t.swipes)/6),
    t.foreign?1:0
  ];
}
const sigmoid=z=>1/(1+Math.exp(-z));
function makeDataset(seed,n,recent){
  const g=makeGen(mulberry32(seed));const out=[];
  for(let i=0;i<n;i++){
    let t;
    if(g.rand()<0.20)t=(recent&&g.rand()<0.5)?g.fraudNew():g.fraudOld(); else t=g.normal();
    out.push({x:features(t),y:t.fraud?1:0});
  }
  return out;
}
// One epoch of full-batch gradient descent with momentum. Returns loss.
function makeTrainer(data){
  const d=7,w=new Array(d).fill(0),vw=new Array(d).fill(0),lr=1.5,mu=0.9,l2=0.0005,n=data.length;let b=0,vb=0;
  return {
    epoch(){
      const gw=new Array(d).fill(0);let gb=0,loss=0;
      for(const s of data){let z=b;for(let j=0;j<d;j++)z+=w[j]*s.x[j];const p=sigmoid(z),err=p-s.y;
        for(let j=0;j<d;j++)gw[j]+=err*s.x[j];gb+=err;loss+=-(s.y*Math.log(p+1e-12)+(1-s.y)*Math.log(1-p+1e-12));}
      for(let j=0;j<d;j++){vw[j]=mu*vw[j]-lr*(gw[j]/n+l2*w[j]);w[j]+=vw[j];}
      vb=mu*vb-lr*gb/n;b+=vb;return loss/n;
    },
    model(){return {w:w.slice(),b}}
  };
}
function score(m,t){const x=features(t);let z=m.b;for(let j=0;j<7;j++)z+=m.w[j]*x[j];return sigmoid(z)}
function evaluate(m,data,th){let tp=0,fn=0,fp=0,tn=0;for(const s of data){let z=m.b;for(let j=0;j<7;j++)z+=m.w[j]*s.x[j];const blk=sigmoid(z)>th;if(s.y){blk?tp++:fn++}else{blk?fp++:tn++}}return{catch:tp/(tp+fn),fpr:fp/(fp+tn)}}

/* ======================================================================
   STATE
   ====================================================================== */
const $=id=>document.getElementById(id);
const fmtMoney=v=>"$"+Math.round(v).toLocaleString("en-US");
const fmtMoney2=v=>"$"+v.toLocaleString("en-US",{minimumFractionDigits:2,maximumFractionDigits:2});
const pad2=n=>String(n).padStart(2,"0");
const live=makeGen(Math.random);
const FRAUD_RATE=0.08, NEW_TACTIC_SHARE=0.4, BATCH_SIZE=40;

const S={
  running:false, speed:1, mode:"on", th:0.90, tactics:false, training:false,
  model:null, version:0, txnId:0, feed:[], burstCard:null, burstLeft:0,
  stats:{
    on:{tx:0,fraud:0,blocked:0,lost:0,found:0,fp:0,msSum:0,msN:0},
    off:{tx:0,fraud:0,blocked:0,lost:0,found:0,fp:0,msSum:0,msN:0}
  },
  catchHist:[], catchEvents:[], batchQueue:[], lastBatch:null, captionOverride:0
};

/* ======================================================================
   PIPELINE + COBOL rendering
   ====================================================================== */
const ICONS={
  card:'<svg viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="2"><rect x="3" y="5.5" width="18" height="13" rx="2.5"/><line x1="3" y1="10" x2="21" y2="10"/></svg>',
  server:'<svg viewBox="0 0 24 24" fill="#fff"><rect x="4" y="4" width="16" height="7" rx="1.8"/><rect x="4" y="13" width="16" height="7" rx="1.8"/><circle cx="7.5" cy="7.5" r="1.1" fill="#1a73e8"/><circle cx="7.5" cy="16.5" r="1.1" fill="#1a73e8"/></svg>',
  chip:'<svg viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="1.8"><rect x="6.5" y="6.5" width="11" height="11" rx="1.5"/><rect x="9.5" y="9.5" width="5" height="5" fill="#fff"/><path d="M9 3.5v3M12 3.5v3M15 3.5v3M9 17.5v3M12 17.5v3M15 17.5v3M3.5 9h3M3.5 12h3M3.5 15h3M17.5 9h3M17.5 12h3M17.5 15h3"/></svg>',
  shield:'<svg viewBox="0 0 24 24"><path d="M12 2.5 4.5 5.5v6c0 4.7 3.2 8.6 7.5 10 4.3-1.4 7.5-5.3 7.5-10v-6z" fill="#fff"/><path class="inner" d="m8.6 12.2 2.4 2.4 4.6-4.8" fill="none" stroke="#188038" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/></svg>',
  shieldX:'<svg viewBox="0 0 24 24"><path d="M12 2.5 4.5 5.5v6c0 4.7 3.2 8.6 7.5 10 4.3-1.4 7.5-5.3 7.5-10v-6z" fill="#fff"/><path d="m9.3 9.3 5.4 5.4m0-5.4-5.4 5.4" stroke="#d93025" stroke-width="2.2" stroke-linecap="round"/></svg>',
  shieldWarn:'<svg viewBox="0 0 24 24"><path d="M12 2.5 4.5 5.5v6c0 4.7 3.2 8.6 7.5 10 4.3-1.4 7.5-5.3 7.5-10v-6z" fill="#fff"/><circle cx="12" cy="12" r="3.6" fill="#f9ab00"/></svg>',
  cloud:'<svg viewBox="0 0 24 24" fill="#fff"><path d="M7 18.5h10.5a4 4 0 0 0 .6-7.95A5.5 5.5 0 0 0 7.6 9.1 4.7 4.7 0 0 0 7 18.5z"/></svg>'
};
function nodeHTML(role,col,icoClass,icon,title){
  return `<div class="node${role==="cloud"?" cloud":""}" data-role="${role}" data-col="${col}">
    <div class="ico ${icoClass}">${icon}</div><div class="t">${title}</div>
    <div class="s" data-f="s">&nbsp;</div><div class="b" data-f="b">&nbsp;</div></div>`;
}
function renderPipeline(){
  const p=$("pipeline");
  p.querySelectorAll(".node").forEach(n=>n.remove());
  p.classList.toggle("off",S.mode==="off");
  $("zlabel").textContent=S.mode==="on"?"Inside IBM Z, about 1 ms":"Inside IBM Z";
  let html;
  if(S.mode==="on"){
    html=nodeHTML("swipe",1,"blue",ICONS.card,"Card swipe")+nodeHTML("cics",2,"blue",ICONS.server,"CICS transaction")+
         nodeHTML("ai",3,"red",ICONS.chip,"AI scoring (Telum)")+nodeHTML("decision",4,"green",ICONS.shield,"Decision");
  }else{
    html=nodeHTML("swipe",1,"blue",ICONS.card,"Card swipe")+nodeHTML("cics",2,"blue",ICONS.server,"CICS transaction")+
         nodeHTML("decision",3,"green",ICONS.shield,"Decision")+nodeHTML("cloud",4,"grey",ICONS.cloud,"Cloud ML server");
  }
  p.insertAdjacentHTML("beforeend",html);
  setNode("swipe","waiting for a card","");
  setNode("cics","EXEC CICS RECEIVE","");
  if(S.mode==="on"){setNode("ai",S.model?`model v${S.version}`:"training…","");setNode("decision","",""); }
  else{setNode("decision","no score yet","");updateCloud();}
  renderCobol();
}
function node(role){return $("pipeline").querySelector(`.node[data-role="${role}"]`)}
function setNode(role,s,b,bClass){
  const n=node(role);if(!n)return;
  n.querySelector('[data-f="s"]').innerHTML=s||"&nbsp;";
  const be=n.querySelector('[data-f="b"]');be.innerHTML=b||"&nbsp;";be.className="b"+(bClass?" "+bClass:"");
}
function flashNode(role,color,ms){
  const n=node(role);if(!n)return;
  n.classList.remove("hl-blue","hl-red","hl-green");n.classList.add("hl-"+color);
  clearTimeout(n._t);n._t=setTimeout(()=>n.classList.remove("hl-"+color),ms);
}
function moveDot(fromRole,toRole,ms){
  const a=node(fromRole),b=node(toRole),dot=$("dot"),p=$("pipeline");if(!a||!b)return;
  const pr=p.getBoundingClientRect(),ar=a.getBoundingClientRect(),br=b.getBoundingClientRect();
  const y=ar.top-pr.top+43-6+1;
  const x0=ar.right-pr.left-6, x1=br.left-pr.left-6;
  dot.animate([{transform:`translate(${x0}px,${y}px)`,opacity:1},{transform:`translate(${x1}px,${y}px)`,opacity:1},{transform:`translate(${x1}px,${y}px)`,opacity:0}],{duration:ms,easing:"linear",fill:"forwards"});
}
function updateCloud(){
  if(S.mode!=="off")return;
  if(S.lastBatch && performance.now()-S.lastBatch.at<2500){
    setNode("cloud",`batch ran: ${S.lastBatch.found} fraud found`,"already spent","r");
  }else setNode("cloud",`${S.batchQueue.length} waiting for batch`,`<span style="color:var(--red)">scores hours later</span>`);
}

const COBOL_ON=()=>[
  {id:"c0",h:`<span class="c">      * FRDCHK: runs for every card payment</span>`},
  {id:"recv",h:`       <span class="k">EXEC CICS RECEIVE</span> INTO(TXNDATA) <span class="k">END-EXEC</span>`},
  {id:"call",h:`       <span class="k">CALL</span> <span class="str">'FRAUDSCR'</span> <span class="k">USING</span> TXNDATA FRAUDSCORE`},
  {id:"if",h:`       <span class="k">IF</span> FRAUDSCORE &gt; <span class="n">${S.th.toFixed(2)}</span>`},
  {id:"block",h:`          <span class="k">PERFORM</span> BLOCKCARD`},
  {id:"else",h:`       <span class="k">ELSE</span>`},
  {id:"appr",h:`          <span class="k">PERFORM</span> APPROVE`},
  {id:"endif",h:`       <span class="k">END-IF</span>`}
];
const COBOL_OFF=()=>[
  {id:"c0",h:`<span class="c">      * FRDCHK: model lives off platform</span>`},
  {id:"recv",h:`       <span class="k">EXEC CICS RECEIVE</span> INTO(TXNDATA) <span class="k">END-EXEC</span>`},
  {id:"appr",h:`       <span class="k">PERFORM</span> APPROVE`},
  {id:"write",h:`       <span class="k">WRITE</span> EXTRACT-REC <span class="k">FROM</span> TXNDATA`},
  {id:"c1",h:`<span class="c">      * nightly job ships EXTRACT to the cloud</span>`},
  {id:"c2",h:`<span class="c">      * fraud found there is already spent</span>`}
];
function renderCobol(){
  const lines=S.mode==="on"?COBOL_ON():COBOL_OFF();
  $("cobol").innerHTML=lines.map(l=>`<span class="ln" data-id="${l.id}">${l.h.replace(/^(<span class="c">)? {5}/,"$1")}</span>`).join("");
}
function hlCobol(ids){
  $("cobol").querySelectorAll(".ln").forEach(el=>el.classList.toggle("hl",ids.includes(el.dataset.id)));
}

/* ======================================================================
   TRANSACTION STREAM
   ====================================================================== */
function nextTxn(){
  let t;
  if(S.burstLeft>0){t=live.fraudNew();t.card=S.burstCard;S.burstLeft--;}
  else if(live.rand()<FRAUD_RATE){
    if(S.tactics&&live.rand()<NEW_TACTIC_SHARE){t=live.fraudNew();S.burstCard=randCard();t.card=S.burstCard;S.burstLeft=Math.floor(live.rand()*2);}
    else t=live.fraudOld(true);
  } else t=live.normal();
  if(!t.card)t.card=randCard();
  t.minute=Math.floor(live.rand()*60);
  return t;
}
function randCard(){return "****"+String(Math.floor(1000+Math.random()*9000))}

function processTxn(t,opts={}){
  const mode=S.mode, st=S.stats[mode], id=++S.txnId, T=opts.T||Math.min(1000,1000/S.speed);
  const hold=Math.max(T*0.95,140);
  const timeStr=`${pad2(t.hour)}:${pad2(t.minute)}`;
  t.id=id;t.time=timeStr;t.mode=mode;
  const sc=S.model?score(S.model,t):0;
  t.score=sc;
  const ms=0.55+Math.random()*0.44;
  const blocked=mode==="on"&&sc>S.th;
  t.blocked=blocked;

  // ---- stats (your own swipe only counts as a transaction) ----
  st.tx++;
  if(!t.yours){
    if(t.fraud){
      st.fraud++;
      if(blocked)st.blocked++; else st.lost+=t.amount;
      if(mode==="on"){S.catchHist.push(blocked?1:0);}
    }else if(blocked)st.fp++;
  }
  if(mode==="on"){st.msSum+=ms;st.msN++;}
  else{S.batchQueue.push(t);if(S.batchQueue.length>=BATCH_SIZE)runBatch();}

  // ---- visuals ----
  const live_=()=>S.mode===mode;
  setNode("swipe",`${fmtMoney2(t.amount)} at ${timeStr}`,`<span style="color:var(--ink)">${t.merchant}</span>`);
  flashNode("swipe","blue",hold);
  moveDot("swipe","cics",T*0.22);
  setTimeout(()=>{if(!live_())return;
    setNode("cics","EXEC CICS RECEIVE",`txn ${String(id).padStart(6,"0")}`);flashNode("cics","blue",hold);hlCobol(["recv"]);
    if(mode==="on")moveDot("cics","ai",T*0.22); else moveDot("cics","decision",T*0.22);
  },T*0.22);
  if(mode==="on"){
    setTimeout(()=>{if(!live_())return;
      setNode("ai",`model v${S.version}, ${ms.toFixed(2)} ms`,`score ${sc.toFixed(sc>0.995?3:3)}`,blocked?"r":"");
      flashNode("ai","red",hold);hlCobol(["call"]);moveDot("ai","decision",T*0.22);
    },T*0.45);
    setTimeout(()=>{if(!live_())return;
      const d=node("decision");
      d.querySelector(".ico").innerHTML=blocked?ICONS.shieldX:ICONS.shield;
      d.querySelector(".ico").className="ico "+(blocked?"red":"green");
      setNode("decision",blocked?"PERFORM BLOCKCARD":"PERFORM APPROVE",blocked?"Blocked":"Approved",blocked?"r":"g");
      flashNode("decision",blocked?"red":"green",hold);
      hlCobol(blocked?["if","block","endif"]:["if","else","appr","endif"]);
      addRow(t);
    },T*0.68);
  }else{
    setTimeout(()=>{if(!live_())return;
      const d=node("decision");
      d.querySelector(".ico").innerHTML=t.fraud&&!t.yours?ICONS.shieldWarn:ICONS.shield;
      setNode("decision","no score yet","Approved","g");flashNode("decision","green",hold);
      hlCobol(["appr","write"]);moveDot("decision","cloud",T*0.22);addRow(t);
    },T*0.45);
    setTimeout(()=>{if(!live_())return;updateCloud();},T*0.68);
  }
  renderStats();
}
function runBatch(){
  const m=S.model;let found=0;
  for(const t of S.batchQueue){if(t.fraud&&!t.yours&&score(m,t)>S.th)found++;}
  S.stats.off.found+=found;S.batchQueue=[];S.lastBatch={found,at:performance.now()};
  updateCloud();setTimeout(updateCloud,2600);
}
function addRow(t){
  S.feed.unshift(t);if(S.feed.length>10)S.feed.length=10;
  renderFeed();
}
function pillFor(t){
  if(t.yours){
    if(t.mode==="off")return `<span class="pill you">Your swipe: approved, scored later</span>`;
    return t.blocked?`<span class="pill you">Your swipe: blocked</span>`:`<span class="pill you">Your swipe: approved</span>`;
  }
  if(t.blocked)return t.fraud?`<span class="pill bad">Blocked</span>`:`<span class="pill fa" title="A genuine payment that looked unusual: a false positive">Blocked, was genuine</span>`;
  return t.fraud?`<span class="pill bad">Fraud approved</span>`:`<span class="pill ok">Approved</span>`;
}
function renderFeed(){
  $("feed").innerHTML=S.feed.map((t,i)=>`<tr class="${i===0?"new":""}"><td>${t.time}</td><td>${t.card}</td><td>${t.merchant}</td>
    <td class="num">${fmtMoney2(t.amount)}</td><td class="num">${t.mode==="off"?"later":t.score.toFixed(2)}</td><td>${pillFor(t)}</td></tr>`).join("");
  renderCaption();
}
function renderCaption(){
  let c;
  if(performance.now()<S.captionOverride)c="Your payment just ran through CICS. It is the top row of the feed.";
  else if(!S.model)c="Training model v1…";
  else if(S.mode==="off")c="Off platform: the payment is approved before any model sees it.";
  else c=`Model v${S.version} scores every payment inline.`+(S.tactics?" Fraudsters have switched to small, rapid online charges.":"");
  $("caption").textContent=c;
}
function renderStats(){
  const st=S.stats[S.mode];
  $("stTx").textContent=st.tx.toLocaleString("en-US");
  $("stBlocked").textContent=st.blocked;
  $("stLost").textContent=fmtMoney(st.lost);
  $("stFp").textContent=st.fp;
  renderCompare();renderCatch();
}
function renderCompare(){
  const a=S.stats.on,b=S.stats.off;
  const pct=s=>s.fraud?Math.round(100*s.blocked/s.fraud)+"%":"–";
  const rows=[
    ["Payments processed",a.tx,b.tx],
    ["Fraud attempts",a.fraud,b.fraud],
    ["Stopped before money left",pct(a),b.fraud?"0%":"–"],
    ["Money lost to fraud",fmtMoney(a.lost),fmtMoney(b.lost)],
    ["Fraud found after the sale",0,b.found],
    ["Good customers declined",a.fp,b.fp],
    ["Time to a decision",a.msN?(a.msSum/a.msN).toFixed(2)+" ms (simulated)":"–","hours (next batch)"]
  ];
  $("cmp").innerHTML=rows.map(r=>`<tr><td>${r[0]}</td><td>${r[1]}</td><td>${r[2]}</td></tr>`).join("");
}

/* ---------- stream loop ---------- */
let loopTimer=null;
function tick(){
  if(!S.running||!S.model)return;
  processTxn(nextTxn());
  loopTimer=setTimeout(tick,1000/S.speed);
}
function setRunning(r){
  S.running=r;$("pauseBtn").textContent=r?"Pause stream":"Resume stream";
  clearTimeout(loopTimer);if(r)loopTimer=setTimeout(tick,150);
}

/* ======================================================================
   CHARTS
   ====================================================================== */
function svgSize(svg){const r=svg.getBoundingClientRect();return {w:Math.max(200,r.width),h:r.height||210}}
function drawLoss(losses,total){
  const svg=$("lossChart"),{w,h}=svgSize(svg);svg.setAttribute("viewBox",`0 0 ${w} ${h}`);
  const L=40,R=w-30,T=12,B=h-36,maxY=0.8;
  const x=i=>L+(R-L)*i/(total-1), y=v=>B-(B-T)*Math.min(v,maxY)/maxY;
  const SKIP=12;let d="";losses.forEach((v,i)=>{if(i<SKIP)return;d+=(i>SKIP?"L":"M")+x(i).toFixed(1)+","+y(v).toFixed(1)});
  svg.innerHTML=`<text x="${L-28}" y="${T+4}">0.8</text><text x="${L-24}" y="${B+5}">0</text>
    <line x1="${L}" y1="${B}" x2="${R}" y2="${B}" stroke="#dadce0"/>
    <text x="${R}" y="${B+24}" text-anchor="end">epochs →</text>
    <path d="${d}" fill="none" stroke="#d93025" stroke-width="2.2"/>`;
}
function renderCatch(){
  const svg=$("catchChart"),{w,h}=svgSize(svg);svg.setAttribute("viewBox",`0 0 ${w} ${h}`);
  const L=48,R=w-14,T=12,B=h-36;
  const hist=S.catchHist,n=hist.length,span=Math.max(n,40);
  const x=i=>L+(R-L)*i/(span-1||1), y=v=>B-(B-T)*v;
  const pts=[];for(let i=0;i<n;i++){const s=Math.max(0,i-19),win=hist.slice(s,i+1);pts.push(win.reduce((a,b)=>a+b,0)/win.length)}
  let path="";pts.forEach((v,i)=>{path+=(i?"L":"M")+x(i).toFixed(1)+","+y(v).toFixed(1)});
  if(n===1)path+=`L${(x(0)+14).toFixed(1)},${y(pts[0]).toFixed(1)}`;
  let marks="";
  for(const e of S.catchEvents){const xx=x(Math.max(0,e.at-0.5));const col=e.kind==="shift"?"#d93025":"#188038";
    marks+=`<line x1="${xx}" y1="${T}" x2="${xx}" y2="${B}" stroke="${col}" stroke-dasharray="3 3" stroke-width="1.2"/>
            <text x="${xx}" y="${B+20}" text-anchor="middle" style="fill:${col}">${e.label}</text>`;}
  const grid=[1,0.5,0].map(v=>`<line x1="${L}" y1="${y(v)}" x2="${R}" y2="${y(v)}" stroke="#e8eaed"/><text x="${L-8}" y="${y(v)+4}" text-anchor="end">${v*100}%</text>`).join("");
  svg.innerHTML=grid+marks+`<path d="${path}" fill="none" stroke="#1a73e8" stroke-width="2.2" stroke-linejoin="round"/>`;
  $("catchNote").textContent=n?`Now ${Math.round(pts[n-1]*100)}% of recent fraud attempts are blocked at the swipe.`:(S.mode==="off"&&S.stats.on.tx===0?"Switch to On platform to measure the catch rate.":"No fraud attempts yet.");
}

/* ======================================================================
   MODEL LIFECYCLE (Collect → Train → Convert → Deploy → Score)
   ====================================================================== */
function setStep(k){for(let i=1;i<=5;i++)$("step"+i).classList.toggle("active",i===k)}
const sleep=ms=>new Promise(r=>setTimeout(r,ms));
async function trainVersion(){
  S.training=true;$("retrainBtn").disabled=true;
  const v=S.version+1, recent=v>1&&S.tactics;
  const label=recent?"recent":"original";
  $("liveModel").textContent=S.model?`Training v${v} on ${label} data. v${S.version} keeps scoring live traffic, no downtime.`:"Training v1…";
  // 1 Collect
  setStep(1);
  const seed=1000+v*17;
  const data=makeDataset(recent?21+v:11+v*0,3600,recent);
  const hold=makeDataset(seed+5,4000,recent);
  $("sd1").textContent=`3,600 labelled payments (${label} patterns)`;
  $("sd2").textContent="Epoch 0 of 900";$("sd3").textContent="…";$("sd4").textContent="…";
  await sleep(450);
  // 2 Train (animated, but real)
  setStep(2);
  const tr=makeTrainer(data),losses=[];const EPOCHS=900;
  while(losses.length<EPOCHS){
    for(let k=0;k<30&&losses.length<EPOCHS;k++)losses.push(tr.epoch());
    $("sd2").textContent=`Epoch ${losses.length} of ${EPOCHS}, loss ${losses[losses.length-1].toFixed(3)}`;
    drawLoss(losses,EPOCHS);
    await new Promise(r=>requestAnimationFrame(r));
  }
  const m=tr.model();
  const ev=evaluate(m,hold,S.th);
  $("holdout").textContent=`Holdout test: blocks ${Math.round(ev.catch*100)}% of fraud and declines ${(ev.fpr*100).toFixed(2)}% of good customers.`;
  // 3 Convert
  setStep(3);await sleep(350);
  $("sd3").textContent=`Exported fraudscr_v${v}: 7 weights and a bias`;
  renderWeights(m,v);
  await sleep(400);
  // 4 Deploy (hot swap: no payment is stopped)
  setStep(4);await sleep(300);
  S.model=m;S.version=v;
  $("sd4").textContent=v===1?"v1 live, first version":`v${v} live, v${v-1} retired`;
  if(v>1)S.catchEvents.push({kind:"v",label:"v"+v,at:S.catchHist.length});
  $("liveModel").textContent=`Live model: v${v}, trained on ${label} fraud patterns.`;
  $("kvVer").textContent=`v${v}, trained on ${label} fraud patterns`;
  await sleep(300);
  // 5 Score
  setStep(5);
  S.training=false;$("retrainBtn").disabled=false;
  const ai=node("ai");if(ai&&S.mode==="on")setNode("ai",`model v${v}`,"");
  renderCaption();updateSwipe();renderCatch();
}
function renderWeights(m,v){
  const max=Math.max(7.5,...m.w.map(Math.abs));
  $("weights").innerHTML=FEATURES.map((f,i)=>`<div class="wrow"><span>${f}</span><span class="bar"><i style="width:${Math.max(3,Math.abs(m.w[i])/max*100)}%"></i></span><span class="val">${m.w[i].toFixed(1)}</span></div>`).join("");
  $("json").textContent=`fraudscr_v${v}.json\n{"w":\n[${m.w.map(x=>x.toFixed(3)).join(",")}],\n "b":${m.b.toFixed(3)}}`;
  if(S.model||m.w.some(x=>x!==0)){
    const names=["amount","night","distance","high-risk","not-present","swipes","foreign"];
    $("formulaLive").textContent=`v${v}: z = ${m.b.toFixed(2)} `+m.w.map((w,i)=>`${w<0?"−":"+"} ${Math.abs(w).toFixed(2)}·${names[i]}`).join(" ");
  }
}

/* ======================================================================
   SWIPE A CARD YOURSELF
   ====================================================================== */
const PRESETS={
  coffee:{amount:4.75,merchant:"Restaurant",hour:8,distance:2,swipes:0,present:true,foreign:false},
  laptop:{amount:1899,merchant:"Electronics",hour:2,distance:6200,swipes:1,present:false,foreign:true},
  burst:{amount:6.99,merchant:"Gift cards",hour:15,distance:40,swipes:9,present:false,foreign:false}
};
function readForm(){
  return {amount:parseFloat($("fAmount").value)||0, merchant:$("fMerchant").value, hour:Math.max(0,Math.min(23,parseInt($("fHour").value)||0)),
    distance:parseFloat($("fDist").value)||0, swipes:parseInt($("fSwipes").value)||0, present:$("fPresent").checked, foreign:$("fForeign").checked};
}
function applyPreset(k){
  const p=PRESETS[k];
  $("fAmount").value=p.amount;$("fMerchant").value=p.merchant;$("fHour").value=p.hour;$("fDist").value=p.distance;
  $("fSwipes").value=p.swipes;$("fPresent").checked=p.present;$("fForeign").checked=p.foreign;
  document.querySelectorAll(".chip").forEach(c=>c.classList.toggle("active",c.dataset.preset===k));
  updateSwipe();
}
function updateSwipe(){
  if(!S.model)return;
  const t=readForm(),x=features(t),m=S.model,sc=score(m,t),blk=sc>S.th;
  $("bigScore").textContent=sc.toFixed(2);$("bigScore").style.color=blk?"var(--red)":"var(--green)";
  $("verdict").textContent=blk?"BLOCKCARD":"APPROVE";$("verdict").style.color=blk?"var(--red)":"var(--green)";
  $("verdictSub").textContent=`Model v${S.version}, block threshold ${S.th.toFixed(2)}`;
  const max=Math.max(3.5,...m.w.map(Math.abs));
  $("contrib").innerHTML=FEATURES.map((f,i)=>{const c=m.w[i]*x[i];
    return `<div class="crow"><span>${f}</span><span class="bar"><i class="${c<0?"neg":""}" style="width:${Math.min(100,Math.abs(c)/max*100)}%"></i></span><span class="val">${c>=0?"+":"−"}${Math.abs(c).toFixed(1)}</span></div>`}).join("")+
    `<div class="crow"><span>Starting point</span><span></span><span class="val">${m.b<0?"−":"+"}${Math.abs(m.b).toFixed(1)}</span></div>`;
}

/* ======================================================================
   WIRING
   ====================================================================== */
$("fMerchant").innerHTML=MERCHANTS.map(m=>`<option>${m}</option>`).join("");
$("fMerchant").value="Electronics";
["fAmount","fMerchant","fHour","fDist","fSwipes","fPresent","fForeign"].forEach(id=>{
  $(id).addEventListener("input",()=>{document.querySelectorAll(".chip").forEach(c=>c.classList.remove("active"));updateSwipe()});
});
document.querySelectorAll(".chip").forEach(c=>c.addEventListener("click",()=>applyPreset(c.dataset.preset)));

$("pauseBtn").onclick=()=>setRunning(!S.running);
document.querySelectorAll("#speedSeg button").forEach(b=>b.onclick=()=>{
  document.querySelectorAll("#speedSeg button").forEach(x=>x.classList.toggle("active",x===b));
  S.speed=+b.dataset.speed;if(S.running){clearTimeout(loopTimer);loopTimer=setTimeout(tick,1000/S.speed)}
});
document.querySelectorAll("#modeSeg button").forEach(b=>b.onclick=()=>{
  if(S.mode===b.dataset.mode)return;
  document.querySelectorAll("#modeSeg button").forEach(x=>x.classList.toggle("active",x===b));
  S.mode=b.dataset.mode;S.feed=[];renderFeed();renderPipeline();renderStats();
});
$("thr").addEventListener("input",e=>{
  S.th=+e.target.value;$("thrOut").textContent=S.th.toFixed(2);$("kvTh").textContent=S.th.toFixed(2);
  e.target.style.setProperty("--fill",((S.th-0.05)/(0.99-0.05)*100)+"%");
  const n=$("cobol").querySelector('[data-id="if"] .n');if(n)n.textContent=S.th.toFixed(2);
  updateSwipe();
});
$("thr").style.setProperty("--fill",((0.90-0.05)/(0.99-0.05)*100)+"%");
$("tacticsBtn").onclick=()=>{
  S.tactics=!S.tactics;
  $("tacticsBtn").textContent=S.tactics?"Tactics changed: small, rapid charges":"Fraudsters change tactics";
  $("tacticsBtn").title=S.tactics?"Click again to go back to the original fraud patterns":"";
  S.catchEvents.push(S.tactics?{kind:"shift",label:"shift",at:S.catchHist.length}:{kind:"shift",label:"back",at:S.catchHist.length});
  renderCaption();renderCatch();
};
$("retrainBtn").onclick=()=>{if(!S.training)trainVersion()};
$("sendBtn").onclick=()=>{
  if(!S.model)return;
  const t=Object.assign(readForm(),{yours:true,fraud:false,card:randCard(),minute:0});
  setRunning(false);
  window.scrollTo({top:0,behavior:"smooth"});
  setTimeout(()=>{S.captionOverride=performance.now()+8000;processTxn(t,{T:1000});setTimeout(renderCaption,8100);},450);
};
window.addEventListener("resize",()=>{renderCatch();});

// boot
renderPipeline();renderCompare();renderCatch();drawLoss([],900);
renderWeights({w:[0,0,0,0,0,0,0],b:0},1);
(async()=>{await trainVersion();applyPreset("laptop");setRunning(true);})();
