const $=id=>document.getElementById(id);
let prior="", busy=false, generation=0;
const names=["Fixed deposits & wealth","Payments & UPI","Credit cards","Savings accounts","Personal loans","KYC & security"];
const welcome=$("welcome").cloneNode(true);
function el(tag,cls,text){const n=document.createElement(tag);if(cls)n.className=cls;if(text!==undefined)n.textContent=text;return n}
async function api(path,options){const res=await fetch(path,options);if(!res.ok)throw Error("Request failed ("+res.status+")");return res.json()}
async function init(){
 try{const h=await api("/api/health");$("status").textContent=h.provider==="extractive"?"Offline evidence mode":h.provider+" · "+h.model;
 const docs=await api("/api/documents");docs.forEach((d,i)=>{const a=el("a","doclink");a.href="/api/source/"+encodeURIComponent(d.file);a.target="_blank";a.rel="noopener";a.append(el("span","docicon","▤"));const t=el("div","",names[i]||d.title);t.append(el("small","",d.pages+" pages"));a.append(t);$("documents").append(a)})}
 catch(e){$("status").textContent="Service unavailable"}
}
function scroll(){const c=$("conversation");c.scrollTop=c.scrollHeight}
function append(role,text){$("welcome")?.remove();const row=el("article","message "+role);if(role==="assistant")row.append(el("div","avatar","F"));const bubble=el("div","bubble",text);row.append(bubble);$("conversation").append(row);scroll();return bubble}
function renderSource(s,i,used){const box=el("div","source");const link=el("a","",(used?"["+ (i+1)+"] ":"")+s.title);link.href="/api/source/"+encodeURIComponent(s.file)+"#page="+s.page_start;link.target="_blank";link.rel="noopener";box.append(link);box.append(el("div","",s.section+" · "+s.file+" · p. "+s.page_start+(s.page_end!==s.page_start?"–"+s.page_end:"")));const details=el("details");details.append(el("summary","","Evidence excerpt · similarity "+s.score.toFixed(3)),el("p","",s.excerpt));box.append(details);return box}
function answer(b,r){b.textContent=r.answer;if(r.notice)b.append(el("div","notice",r.notice));if(r.sources.length){b.append(el("div","sourcehead","Cited sources"));r.sources.forEach((s,i)=>b.append(renderSource(s,i,true)))}if(r.retrieved.length){const d=el("details","retrieved");d.append(el("summary","","Retrieved evidence ("+r.retrieved.length+")"));r.retrieved.forEach((s,i)=>d.append(renderSource(s,i,false)));b.append(d)}b.append(el("div","meta",r.mode+" · "+r.latency_ms+" ms · Similarity scores are not probabilities"));scroll()}
async function ask(q){q=q.trim();if(!q||busy)return;busy=true;let current=++generation;append("user",q);$("question").value="";$("send").disabled=true;const b=append("assistant","Searching policy documents…");
 try{const r=await api("/api/ask",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({question:q,previous_question:prior})});if(current!==generation)return;answer(b,r);prior=r.retrieval_query===q?q:r.retrieval_query.slice(0,600);}
 catch(e){if(current===generation)b.textContent="The assistant could not complete the request. Please try again."}
 finally{if(current===generation){busy=false;$("send").disabled=false;$("question").focus()}}}
$("askForm").addEventListener("submit",e=>{e.preventDefault();ask($("question").value)});
$("question").addEventListener("keydown",e=>{if(e.key==="Enter"&&!e.shiftKey){e.preventDefault();$("askForm").requestSubmit()}});
$("conversation").addEventListener("click",e=>{const b=e.target.closest("[data-q]");if(b)ask(b.dataset.q)});
$("newchat").addEventListener("click",()=>{generation++;prior="";busy=false;$("send").disabled=false;$("conversation").replaceChildren(welcome.cloneNode(true));$("question").value="";$("question").focus()});
$("closeEval").addEventListener("click",()=>$("evalDialog").close());
$("evalBtn").addEventListener("click",async()=>{$("evalDialog").showModal();const c=$("evalContent");c.textContent="Loading measured evaluation…";try{const e=await api("/api/evaluation");c.replaceChildren(el("p","",e.description));const metrics=el("div","metrics");for(const [k,v] of Object.entries(e.metrics)){const m=el("div","metric");m.append(el("strong","",typeof v==="number"?(v*100).toFixed(0)+"%":String(v)),el("small","",k.replaceAll("_"," ")));metrics.append(m)}c.append(metrics,el("p","",e.note));const list=el("ul","eval-list");e.cases.forEach(x=>{const li=el("li","");li.append(el("strong",x.correct?"pass":"fail",x.correct?"Pass · ":"Review · "),document.createTextNode(x.question));list.append(li)});c.append(list)}catch(e){c.textContent="Evaluation results unavailable. Run python evaluate.py."}});
init();
