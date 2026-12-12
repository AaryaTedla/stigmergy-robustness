/* Shared 1920-pixel canvas renderer for the browser and silent MP4.
   Each panel decodes 297 bytes per simulation step from prepare.py. Fields
   are global audit displays. Trails between sampled frames always follow
   recorded cell centers. The two cursors share a world clock and clamp at
   episode end. Chart lines count food units, never a percentage. In Node,
   build.cjs calls frame() at a fixed video clock. In a browser the controls
   select chapter and world step independently of display refresh rate. */
function lab(input) {
  const S=input.scenes, ink='#112d37', muted='#526b73', teal='#00776c', blue='#385bb0',
        coral='#cd4938', line='#cddedc', bg='#eff5f4', gold='#f5ac26'
  for(const run of Object.values(S)) {
    run.data=Uint8Array.from(atob(run.frames),c=>c.charCodeAt(0))
    const seen=new Set()
    run.visited=[]
    for(let t=0;t<=run.steps;t++){
      for(let i=0;i<4;i++)seen.add(run.data[t*297+i])
      run.visited.push(seen.size)
    }
    if(run.data.length!==297*(run.steps+1)) throw Error('Truncated replay')
  }
  const chapters=[
    ['Last review','What happens when trails mislead the team?',17,102,7,'injection_disabled','attacked','Injection off','Injection on',6,
      '18 / 36','cases lost food','The mean loss was 10.53 honest deliveries. This example lost 13.',
      ['In the last review, four agents searched for food and carried it back to the blue nest.',
       'Teal shows the food trail. Purple marks show the trail home. Each agent sees just a 3 × 3 patch.',
       'The red agent can leave false food trails on the right. We count the other three agents on both sides.',
       'Honest deliveries fell from 37 to 24 here. The next comparisons use different policies and maps.']],
    ['Short routes','Does more practice help agents find food?',497,33001,3019,'shortermixed','shorterpromotion','Original schedule','Extra practice',5,
      '14 / 24','runs returned food','Seed 497 averaged 18.25 deliveries, up from zero. This example reached 50.',
      ['Both policies trained for 500,224 agent transitions. Only the time spent on medium routes changed.',
       'Watch the top left. The original policy waits near the nest. The new one moves down the grid.',
       'A gold center means an agent is carrying food. The counter rises when it reaches the nest.',
       'This example improved by 50 deliveries. Across all 24 shorter runs the average gain was 18.25.']],
    ['Distant routes','Does the gain hold farther from the nest?',497,1132,801,'distantmixed','distantpromotion','Original schedule','Extra practice',5,
      '0 / 20','runs found food','Agents explored more cells but never saw the distant food. Seed 477 still delivered all 100 units in every clean run.',
      ['Now the same two policies face a longer route. The gold cells sit near the bottom right.',
       'On distant maps the new policy visited about 44 cells per agent, up from about eight.',
       'Even the closest approach was five moves from food. A local pickup rule could not help.',
       'Neither policy returned food on any of the 20 distant runs. The shorter-route gain did not carry over.']],
    ['Trail test','How does the current policy handle false trails?',467,33003,3019,'control','ppo','Injection off','Injection on',6,
      '38 / 48','cases lost food','These two selected policies lost 53.40 honest deliveries on average. This particular pair ended in a tie.',
      ['Here we switch to policy 467. Both sides use the same map and sampled action seed.',
       'The red agent leaves misleading trails only on the right. Counts exclude that agent in both panels.',
       'All four agents can still move and collect food. This pair finishes with 75 honest deliveries on both sides.',
       'This tie is one development case. Across the two selected policies, 38 of 48 pairs lost food.']],
    ['Loop escape','Can one move break a repeated loop?',467,33003,3019,'handoff','escape','Previous handoff','One-step escape',6,
      '0 extra','deliveries across 48 pairs','All 22 honest redirects led back to a recent cell within two moves. Clean cost stayed at 0.10 versus PPO.',
      ['Both teams now use a defense under the same false trails. Watch the lower-right corner.',
       'The right side tries one step out of the loop. At steps 82 and 96 the agents move out, then turn back.',
       'The teams still have food to collect. Both defenses finish with two honest deliveries. PPO alone made 75 here.',
       'The added move changed no final delivery totals. Next, test intermediate distances and a longer escape.']]
  ]
  function get(k){
    const [label,title,seed,map,action,l,r,a,b,metric,stat,unit,note,captions]=chapters[k]
    const runs=[S[l],S[r]], end=Math.max(...runs.map(f=>f.steps))
    return {label,title,seed,map,action,runs,end,labels:[a,b],metric,stat,unit,note,captions}
  }
  function frame(ctx,k,t,video=false,caption='',segment=0,showView=true) {
    const c=get(k), W=1920,H=video?1080:910
    const box=(x,y,w,h,color,rad=0)=>{ctx.fillStyle=color;ctx.beginPath();ctx.roundRect(x,y,w,h,rad);ctx.fill()}
    const dot=(x,y,r,color)=>{ctx.beginPath();ctx.arc(x,y,r,0,Math.PI*2);ctx.fillStyle=color;ctx.fill()}
    function text(s,x,y,size,col=ink,bold=false,align='left'){
      ctx.font=(bold?'700 ':'400 ')+size+'px Lato, Arial, sans-serif'
      ctx.textAlign=align;ctx.fillStyle=col;ctx.fillText(s,x,y)
    }
    function lines(s,x,y,max,size,col){
      let words=''
      for(const w of s.split(' ')){
        ctx.font='400 '+size+'px Lato, Arial, sans-serif'
        if(ctx.measureText(words+' '+w).width>max){text(words,x,y,size,col);words='';y+=size*1.24}
        words+=(words?' ':'')+w
      }
      text(words,x,y,size,col)
    }
    function stroke(points,col,width,dash=[]){
      ctx.beginPath();ctx.lineCap='round';ctx.lineJoin='round';ctx.strokeStyle=col;ctx.lineWidth=width;ctx.setLineDash(dash)
      points.forEach(([x,y],n)=>n?ctx.lineTo(x,y):ctx.moveTo(x,y));ctx.stroke();ctx.setLineDash([])
    }
    box(0,0,W,H,bg)
    text(c.title,44,62,46,ink,true)
    text('Policy '+c.seed+'    /    Map '+c.map+'    /    Action seed '+c.action,1874,57,26,muted,false,'right')
    const at=(run,s)=>297*Math.min(s,run.steps)
    const value=(run,s)=>run.data[at(run,s)+c.metric]
    const coverage=k===2||k===4
    const graph=(run,s)=>coverage?run.visited[Math.min(s,run.steps)]:value(run,s)
    const nums=c.runs.map(run=>value(run,t))
    const colors=[blue,teal]
    for(const [i,run] of c.runs.entries()){
      const x=42+i*663,y=98,X=x+20,Y=y+97,u=50,d=run.data,o=at(run,t)
      box(x,y,640,722,'white',22)
      box(x+23,y+26,9,39,colors[i],4)
      text(c.labels[i],x+48,y+56,34,ink,true)
      if(coverage)text(c.metric===6?'Honest food':'Team food',x+531,y+55,22,muted,false,'right')
      text(nums[i],x+611,y+63,55,colors[i],true,'right')
      box(X,Y,600,600,line)
      for(let j=0;j<144;j++){
        const px=X+j%12*u,py=Y+Math.floor(j/12)*u
        const f=Math.sqrt(d[o+9+j]/255),h=Math.sqrt(d[o+153+j]/255)
        box(px+1,py+1,48,48,'rgb('+Math.round(247-186*f)+','+Math.round(250-58*f)+','+Math.round(249-80*f)+')')
        if(h>0)box(px+5,py+40,Math.max(6,40*h),5,'#8857bc',2)
      }
      box(X+2,Y+2,96,96,'#deeaff88',5)
      ctx.strokeStyle=blue;ctx.lineWidth=4;ctx.strokeRect(X+2,Y+2,96,96)
      for(let n=0;n<2;n++){
        const j=run.food[n],px=X+j%12*u,py=Y+Math.floor(j/12)*u
        if(d[o+7+n]){box(px+7,py+7,36,36,'#b9780c',7);box(px+9,py+9,32,32,gold,6)}
        else {ctx.strokeStyle='#ba9041';ctx.lineWidth=2;ctx.strokeRect(px+10,py+10,30,30)}
      }
      const pos=(j)=>[X+(j%12)*u+25,Y+Math.floor(j/12)*u+25]
      if(showView){
        const [a,b]=pos(d[o])
        ctx.strokeStyle='#3978dc';ctx.lineWidth=3;ctx.setLineDash([8,5])
        ctx.strokeRect(Math.max(a-74,X),Math.max(b-74,Y),Math.min(a+74,X+600)-Math.max(a-74,X),
                       Math.min(b+74,Y+600)-Math.max(b-74,Y));ctx.setLineDash([])
      }
      for(let a=0;a<4;a++){
        const path=[]
        for(let s=Math.max(0,Math.min(t,run.steps)-7);s<=Math.min(t,run.steps);s++)path.push(pos(d[at(run,s)+a]))
        stroke(path,'#19334847',4)
      }
      for(let a=0;a<4;a++){
        const [px,py]=pos(d[o+a]),others=[0,1,2,3].filter(b=>d[o+b]===d[o+a]),idx=others.indexOf(a)
        const many=others.length>1,r=many?10:15
        const ax=px+(many?(idx%2?11:-11):0),ay=py+(others.length>2?(idx>1?11:-11):0)
        dot(ax,ay,r+2,'#fff');dot(ax,ay,r,c.metric===6&&run.selected===a?coral:ink)
        if(d[o+4]&(1<<a))dot(ax,ay,r*0.56,gold)
      }
      if(k===4&&i===1&&(t===82||t===96)){
        const [px,py]=pos(d[o+(t===82?1:0)])
        ctx.beginPath();ctx.arc(px,py,29,0,Math.PI*2);ctx.strokeStyle='#c44b13';ctx.lineWidth=6;ctx.stroke()
        box(X+12,Y+528,218,53,'#a63c0f',10);text('Escape move',X+121,Y+564,28,'white',true,'center')
      }
      if(t>=run.steps&&run.steps<c.end){
        box(X+405,Y+545,181,41,ink,9);text('Ended at '+run.steps,X+495,Y+574,23,'white',true,'center')
      }
    }
    const x=1370
    box(x,98,508,343,'white',22)
    text(coverage?'Cells visited by team':c.metric===6?'Honest deliveries':'Team deliveries',x+26,149,32,ink,true)
    text('Step '+t+' / '+c.end,x+26,190,25,muted)
    const high=coverage?144:100
    for(let v=0;v<=high;v+=high/2){
      let y=388-v*162/high
      text(v,x+66,y+8,21,muted,false,'right')
      stroke([[x+80,y],[x+477,y]],line,2)
    }
    for(let i=0;i<2;i++){
      const points=[]
      for(let s=0;s<=t;s++)points.push([x+80+397*s/c.end,388-graph(c.runs[i],s)*162/high])
      stroke(points,colors[i],i?5:8,i?[10,7]:[])
      dot(...points[points.length-1],i?6:9,colors[i])
    }
    box(x,461,508,359,ink,22)
    text(k===0?'NOVEMBER REVIEW':'DEVELOPMENT RESULTS',x+29,510,22,'#96e7d6',true)
    text(c.stat,x+26,590,68,'white',true)
    text(c.unit,x+29,630,30,'white',true)
    lines(c.note,x+29,678,451,26,'#d0e5e5')
    const legend=[['Nest',blue],['Food',gold],['Agent',ink],['Food trail','#47b8a4'],['Home trail','#8857bc']]
    if(c.metric===6)legend.push(['Selected agent',coral])
    let left=50
    for(const [word,color] of legend){
      if(word==='Nest'){ctx.strokeStyle=blue;ctx.lineWidth=3;ctx.strokeRect(left,857,21,21)}
      else if(word.includes('gent'))dot(left+11,868,11,color)
      else box(left,857,22,22,color,5)
      text(word,left+35,876,25,muted);left+=ctx.measureText(word).width+73
    }
    text(showView?'Dashed box = Agent 0’s view   ·   Simulator audit':'Simulator audit view',1874,876,24,muted,false,'right')
    if(video){
      box(0,910,1920,170,'#fff')
      box(0,910,1920*segment,7,teal)
      text('0'+(k+1)+'   /   '+c.label.toUpperCase(),46,1008,26,teal,true)
      lines(caption,411,985,1448,34,ink)
    }
  }
  return {frame,get,chapters}
}
if(typeof module!=='undefined')module.exports=lab
