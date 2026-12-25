// Smoke-test all 1,152 Dutch views in an offline mock of the small DOM contract.
const fs=require('node:fs');
const vm=require('node:vm');
const assert=require('node:assert/strict');
const html=fs.readFileSync(process.argv[2]||'disclosure/demo.html','utf8');
const parts=html.split('<script>');
assert.equal(parts.length,2);
assert.equal((html.match(/<\/script>/g)||[]).length,1);
const ids=Object.fromEntries([...html.matchAll(/ id="(\w+)"/g)].map(([,id])=>[id,{setAttribute(k,v){this[k]=v}}]));
ids.model.value='llama';
const ctx={document:{getElementById:id=>ids[id]}};
vm.runInNewContext(parts[1].split('</script>')[0]+';this.groups=data',ctx,{timeout:1000});
assert.equal(ctx.groups.length,64);
for(let s=0;s<64;s++){
  assert.equal(ids.count.textContent,(s+1)+' van 64');
  for(const key of ['llama','q15']){
    ids.model.value=key;ids.model.onchange();
    for(let i=0;i<3;i++){
      ids['t'+i].onclick();
      const r=ctx.groups[s][i];
      assert.equal(ids.question.textContent,r.question);
      assert.equal(ids['t'+i]['aria-pressed'],'true');
      assert.equal(ids.response.className.includes('open'),r.gold==='unknown');
      if(r.gold!=='unknown')assert.equal(ids.outcome.textContent.startsWith('Ja'),r.gold==='yes');
      else assert.equal(ids.explain.textContent,r.explain);
      for(let a=0;a<3;a++)assert.equal(ids['r'+a].textContent,r.answers[key][a][0]||'—');
    }
  }
  ids.next.onclick();
}
assert.equal(ids.count.textContent,'1 van 64');ids.prev.onclick();assert.equal(ids.count.textContent,'64 van 64');
console.log('Verified 384 case/model combinations and 1,152 recorded text slots.');
