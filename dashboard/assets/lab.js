(() => {
'use strict';
const earlyEl=document.getElementById('early-grid');const futureEl=document.getElementById('future-grid');
const $=s=>document.querySelector(s);
const state={early:[1,1,0,1], future:Array(48).fill(0), preset:'return'};
const applyPreset=name=>{
 state.preset=name;
 if(name==='steady'){state.early=[1,1,1,1];state.future=Array.from({length:48},(_,i)=>Number(i<34));}
 else if(name==='fade'){state.early=[1,1,1,0];state.future=Array.from({length:48},(_,i)=>Number(i<3));}
 else if(name==='custom'){state.early=[1,0,0,0];state.future=Array(48).fill(0);}
 else {state.early=[1,1,0,1];state.future=Array.from({length:48},(_,i)=>Number(i<5||(i>=13&&i<21)));}
 render(true);
};
const reentries=(a)=>{let n=0, seen=false, wasPresent=false;for(const x of a){if(x&&!wasPresent&&seen)n++;if(x)seen=true;wasPresent=Boolean(x);}return n;};
function render(reveal=false){
 const group=(values,first)=>values.map((v,i)=>`<button type="button" class="week ${v?'on':''}" data-series="${first===1?'early':'future'}" data-index="${i}" aria-pressed="${Boolean(v)}" aria-label="Week ${first+i}: ${v?'on the Top 200':'absent'}" title="Week ${first+i} · ${v?'Present':'Absent'}" ${reveal?`style="--delay:${Math.min(800,i*15)}ms"`:''}><span class="sr-only">Week ${first+i}</span></button>`).join('');
 earlyEl.innerHTML=group(state.early,1);futureEl.innerHTML=group(state.future,5);
 const count=state.future.reduce((a,b)=>a+b,0);const e=state.early.reduce((a,b)=>a+b,0);
 $('#early-count').innerHTML=`${e} <small>/ 4</small>`;$('#future-count').innerHTML=`${count} <small>/ 48</small>`;$('#reentries').textContent=String(reentries(state.future));
 let message='';
 if(count===0)message='This song never appears in weeks 5–52. Its future chart-presence count is zero.';
 else if(reentries(state.future)>0)message=`The song returns after ${reentries(state.future)} gap${reentries(state.future)>1?'s':''}. Each return contributes to ${count} future chart appearance${count===1?'':'s'} — absence does not reset the count.`;
 else message=`This pattern contains ${count} future chart appearance${count===1?'':'s'}. Later weeks only count when the song is actually on the chart.`;
 $('#insight-text').textContent=message;
 document.querySelectorAll('.preset').forEach(b=>{const active=b.dataset.preset===state.preset;b.classList.toggle('active',active);b.setAttribute('aria-pressed',String(active));});
}
document.addEventListener('click',ev=>{const b=ev.target.closest('button');if(!b)return;
 if(b.dataset.preset){applyPreset(b.dataset.preset);return;}
 if(b.id==='replay'){render(true);return;}
 if(!b.dataset.series)return;
 const series=state[b.dataset.series];const i=Number(b.dataset.index);if(!Number.isInteger(i)||i<0||i>=series.length)return;
 series[i]=series[i]?0:1;state.preset='manual';render(false);
});
applyPreset('return');
})();