const $ = id => document.getElementById(id);
const paths = {
 scan:'M8 3H5a2 2 0 0 0-2 2v3m13-5h3a2 2 0 0 1 2 2v3M3 16v3a2 2 0 0 0 2 2h3m13-5v3a2 2 0 0 1-2 2h-3M4 12h16',
 history:'M3 11a9 9 0 1 1 2 7M3 4v7h6m3-4v5l3 2',
 bars:'M3 3v18h18M8 16v-5m5 5V5m5 11V8',
 help:'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M9 9a3 3 0 1 1 4 2.8q-1 .4-1 2.2m0 3h.01',
 cpu:'M5 5h14v14H5zM9 9h6v6H9zM9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3',
 down:'m6 9 6 6 6-6', message:'M21 15a3 3 0 0 1-3 3H9l-6 4V6a3 3 0 0 1 3-3h12a3 3 0 0 1 3 3zM7 8h10M7 12h6',
 trash:'M3 6h18M9 6V3h6v3M5 6l1 15h12l1-15M10 10v7m4-7v7',
 paste:'M8 5H5v16h14V5h-3M8 3h8v5H8zM9 12h6m-6 4h4',
 shield:'M12 2 3 6v6c0 5 5 9 9 10 4-1 9-5 9-10V6zM8 12l3 3 5-6',
 download:'M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5',
 arrow:'M4 12h16m-6-6 6 6-6 6',external:'M7 17 18 6M8 6h10v10',
 lock:'M5 10h14v11H5zM8 10V7a4 4 0 1 1 8 0v3m-4 5v2',
 close:'m6 6 12 12M6 18 18 6',filter:'M3 4h18l-7 8v7l-4 2v-9z',
 warn:'M10.3 4a2 2 0 0 1 3.4 0l8 14a2 2 0 0 1-1.7 3H4a2 2 0 0 1-1.7-3zM12 9v4m0 4h.01'
};
const icon = k => '<svg aria-hidden="true" class="ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="'+paths[k]+'"/></svg>';
document.querySelectorAll('[data-i]').forEach(e=>e.outerHTML=icon(e.dataset.i));
const escapeHTML = text => String(text).replace(/[&<>"']/g, ch=>'&#'+ch.charCodeAt(0)+';');
const title = s => s.charAt(0).toUpperCase()+s.slice(1);
const pct = (v,d=1)=>(100*v).toFixed(d)+'%';
const examples = {
 'KYC alert':'URGENT! Your bank account will be blocked today. Verify your KYC now at https://verify.example and share your OTP to restore access.',
 'Hindi OTP':'आपका खाता बंद हो जाएगा। अभी ओटीपी भेजें।',
 'Hinglish':'Bank login karte waqt screen share karo',
 'Bank notice':'Your monthly statement is ready to view in the banking app.'
};
const msg=$('message'), model=$('model'), submit=$('submit');
let models={}, records=[], current=null, version=0, pending=false, bench;
function empty(text,kind='shield'){
 $('result').innerHTML='<div class="empty">'+icon(kind)+'<p>'+escapeHTML(text)+'</p></div>';
 $('export').hidden=true;
}
function modal(title,text,confirm){
 $('heading').textContent=title;
 $('body').replaceChildren();
 text.forEach(s=>{const p=document.createElement('p');p.textContent=s;$('body').append(p)});
 if(confirm){
  const b=document.createElement('button');b.className='primary';b.textContent='Clear history';
  b.onclick=()=>{confirm();$('dialog').close()};$('body').append(b);
 }
 $('dialog').showModal();
}
$('close').onclick=()=>$('dialog').close();
$('help').onclick=()=>modal('How scanning works',[
 'The scanner starts with a sample. Paste your own message or choose an example and press Scan message. Remove private details first.',
 'The suspicion score is a model estimate, not a verified probability of fraud. A score at or above the selected model’s cutoff is flagged. Rules can also mark lower scores for review.',
 'Risk combines that decision with keyword and credential request checks. Matches use normalized text. Warnings about scams may also trigger rules. Llama reads up to 256 tokens.',
 'Messages stay on this machine. This tab holds up to 50 scans until you clear history or reload. Report downloads omit your message.',
 'Confirm financial requests independently. A low score cannot guarantee safety.'
]);
function route(){
 const view=['history','benchmarks'].includes(location.hash.slice(1))?location.hash.slice(1):'scanner';
 document.querySelectorAll('main>section').forEach(e=>e.hidden=e.id!==view);
 document.querySelectorAll('nav a').forEach(e=>{
  const active=e.hash==='#'+view;e.classList.toggle('active',active);
  if(active)e.setAttribute('aria-current','page');else e.removeAttribute('aria-current');
 });
 if(view==='benchmarks')renderBench();
 window.scrollTo(0,0);
}
window.addEventListener('hashchange',route);
function reset(){
 version++;current=null;
 $('count').textContent=msg.value.length.toLocaleString('en-US')+' / 5,000';
 const setup=models[model.value]?.setup;
 submit.disabled=pending||!msg.value.trim()||!!setup||!models[model.value];
 $('clear').disabled=!msg.value;
 for(const b of $('examples').children)b.classList.toggle('selected',examples[b.textContent]===msg.value);
 empty(setup||'Scan a message to see the risk level, matched phrases and safety advice.',setup?'cpu':'shield');
}
function fill(text){msg.value=text;reset()}
for(const [key,text] of Object.entries(examples)){
 const b=document.createElement('button');b.textContent=key;b.onclick=()=>{fill(text);msg.focus()};$('examples').append(b)
}
$('paste').onclick=async()=>{
 try{
  const pasted=await navigator.clipboard.readText();
  if(pasted.length>5000)return modal('Message too long',['Paste up to 5,000 characters at a time.']);
  fill(pasted);
 }
 catch{modal('Paste a message',['Clipboard access is unavailable. Click inside the message box and use ⌘V or Ctrl+V.'])}
};
$('clear').onclick=()=>{fill('');msg.focus()};
msg.oninput=reset;model.onchange=reset;
msg.onkeydown=e=>{if(e.key==='Enter'&&(e.ctrlKey||e.metaKey)&&!submit.disabled)scan()};
const badge=r=>'<span class="chip '+r+'">'+title(r)+' risk</span>';
function gauge(v){
 const point=t=>[110-91*Math.cos(Math.PI*t),106-91*Math.sin(Math.PI*t)];
 const coords=t=>point(t).join(' ');
 const [x,y]=point(v);
 const arcs=Array.from({length:40},(_,i)=>{
  const c=i<13?'#12ad8b':i<21?'#f3c043':i<29?'#f29147':'#ed5b59';
  return '<path d="M'+coords(i/40)+' A91 91 0 0 1 '+coords((i+0.8)/40)+'" stroke="'+c+'" stroke-width="14" fill="none"/>';
 }).join('');
 return '<svg class="gauge" viewBox="0 0 220 127" role="img" aria-label="Suspicion score '+pct(v)+'">'+arcs+
 '<circle cx="'+x+'" cy="'+y+'" r="8" stroke="white" stroke-width="3" fill="#263447"/>'+
 '<text x="110" y="85" text-anchor="middle" font-weight="700" font-size="33" letter-spacing="-1.4" fill="#152338">'+pct(v)+'</text>'+
 '<text x="110" y="106" text-anchor="middle" font-size="13" fill="#627186">Suspicion score</text></svg>';
}
function show(record){
 current=record;
 const r=record.result;
 const hits=Object.entries(r.evidence);
 const summary={suspicious:'Suspicious message',review:'Review recommended','likely benign':'Likely benign'};
 $('result').innerHTML='<div class="summary">'+gauge(r.suspicious_score)+'<div>'+badge(r.risk)+'<h3>'+summary[r.classification]+'</h3>'+
 '<p>Model · '+escapeHTML(r.model_label)+' ('+pct(r.model_confidence)+')</p><p>Decision cutoff · '+pct(r.cutoff,0)+'</p></div></div>'+
 '<div class="signals"><h3>Detected signals ('+hits.length+')</h3>'+
 (hits.length?hits.map(([k,v])=>'<div class="signal">'+icon('warn')+escapeHTML(title(k))+'<span>'+escapeHTML(v)+'</span></div>').join(''):'<p>No matching keywords found.</p>')+
 '</div><div class="advice"><h3>'+icon('shield')+'Safety recommendations</h3><ul>'+r.recommendations.map(t=>'<li>'+escapeHTML(t)+'</li>').join('')+'</ul></div>';
 $('export').hidden=false;
}
async function api(path,config){
 const response=await fetch('/api/'+path,config);
 const body=await response.json();
 if(!response.ok)throw Error(body.detail||'Request failed. Please retry.');
 return body;
}
async function scan(manual=true){
 if(pending||submit.disabled)return;
 const text=msg.value, id=++version;
 current=null;pending=true;submit.disabled=true;
 document.querySelector('.assessment').setAttribute('aria-busy','true');
 submit.querySelector('span').textContent='Scanning…';
 empty('Analyzing your message…','scan');
 try{
  const result=await api('scan',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({text,model:model.value})});
  if(id!==version)return;
  const record={text,result,time:new Date()};
  records.unshift(record);records.length=Math.min(records.length,50);show(record);tables();
  if(manual&&innerWidth<790)document.querySelector('.assessment').scrollIntoView({block:'start'});
 }catch(e){if(id===version)empty(e.message,'warn')}
 finally{
  pending=false;submit.disabled=!msg.value.trim()||!!models[model.value]?.setup;
  submit.querySelector('span').textContent='Scan message';
  document.querySelector('.assessment').setAttribute('aria-busy','false');
 }
}
submit.onclick=scan;
$('export').onclick=()=>{
 if(!current)return;
 const a=document.createElement('a');a.download='finguard-scan.json';
 a.href=URL.createObjectURL(new Blob([JSON.stringify({time:current.time,...current.result},null,2)],{type:'application/json'}));
 a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)
};
function table(head,rows){
 return '<div class="scroll"><table><thead><tr>'+head.map(h=>'<th>'+h+'</th>').join('')+'</tr></thead><tbody>'+rows.join('')+'</tbody></table></div>';
}
function tables(){
 const filtered=records.filter(o=>!$('filter').value||$('filter').value===o.result.risk);
 $('total').textContent=filtered.length+' scans';
 $('erase').disabled=!records.length;
 for(const [slot,items] of [['latest',records.slice(0,3)],['past',filtered]]){
  $(slot).innerHTML=items.length?table(['Message','Risk level','Score','Model','Time'],items.map(o=>{
   const r=o.result;
   const preview=o.text.replace(/\d{4,}/g,'••••').replace(/\S+@\S+/g,'[email]').replace(/https?:\/\/\S+/gi,'[link]');
   return '<tr><td><button data-open="'+records.indexOf(o)+'">'+escapeHTML(preview)+'</button></td><td>'+badge(r.risk)+'</td><td>'+pct(r.suspicious_score)+'</td><td>'+escapeHTML(models[r.model].name)+'</td><td>'+o.time.toLocaleTimeString([],{hour:'2-digit',minute:'2-digit'})+'</td></tr>';
  })):'<p class="note">No scans to show.</p>';
 }
 document.querySelectorAll('[data-open]').forEach(b=>b.onclick=()=>{
  const item=records[Number(b.dataset.open)];model.value=item.result.model;fill(item.text);show(item);location.hash='scanner';window.scrollTo(0,0);
 });
}
$('filter').onchange=tables;
$('erase').onclick=()=>modal('Clear scan history?',['This removes all scans and clears the message input for this tab.'],()=>{records=[];fill('');tables()});
async function renderBench(){
 try{
  if(!bench)bench=await api('benchmarks');
  const key=$('split').value, rows=bench.splits[key], test=key.startsWith('test');
  const names=['logistic','nb','qlora','lora'].sort((a,b)=>rows[b].macro_f1-rows[a].macro_f1);
  const body=names.map(m=>{
   const r=rows[m];
   return '<tr><td>'+escapeHTML(models[m].name)+'</td><td>'+pct(r.macro_f1,2)+'<div class="bar"><span style="width:'+pct(r.macro_f1,2)+'"></span></div></td><td>'+pct(r.precision,2)+'</td><td>'+pct(r.recall,2)+'</td><td>'+r.fp+'</td><td>'+r.fn+'</td></tr>';
  });
  $('bench').innerHTML='<article class="card recent"><div class="row"><h2>'+icon('bars')+rows.nb.n.toLocaleString('en-US')+' messages</h2></div>'+table(['Model','Macro-F1','Precision','Recall','False positives','Missed positives'],body)+
  '<p class="note">'+(test?'Public labels include spam and suspected scams. Language groups differ in class balance.':'The challenge covers 18 authored financial scenarios translated across three language variants.')+' These scores exclude the scanner’s keyword rules.</p></article>'+
  '<article class="card recent"><div class="row"><h2>'+icon('cpu')+'Training comparison</h2></div>'+table(['Adapter','GPU','Training time','Peak allocation','Trainable'],['qlora','lora'].map(m=>{
   const r=bench.runs[m];
   return '<tr><td>'+m.toUpperCase()+'</td><td>'+escapeHTML(r.gpu)+'</td><td>'+Math.floor(r.training_seconds/3600)+'h '+Math.floor(r.training_seconds%3600/60)+'m</td><td>'+r.peak_allocated_gib.toFixed(2)+' GiB</td><td>'+r.trainable_pct.toFixed(4)+'%</td></tr>';
  }))+'</article>';
 }catch(e){$('bench').textContent='Could not load benchmark results.'}
}
$('split').onchange=renderBench;
async function init(){
 submit.disabled=true;
 try{
  models=await api('models');
  model.replaceChildren(...Object.entries(models).map(([id,m])=>new Option(m.name+(m.setup?' · Setup required':''),id)));
  $('status').textContent='Local API online';
  route();tables();fill(Object.values(examples)[0]);await scan(false);
 }catch(e){$('status').textContent='API offline';$('status').className='off';empty('Start the local API and reload the page.','warn')}
}
init();
