/* Build a self-contained replay or a silent 1080p H.264 comparison.
   Run with Node, @napi-rs/canvas, Lato and ffmpeg as listed in README.
   Chapter lengths are seconds. Both panels use exactly the same clock.
   The escape chapter slows down near the two observed interventions.
   Frame bytes stream to the encoder with backpressure, never to disk.
   "preview" writes representative PNGs to a supplied scratch directory. */
const fs=require('node:fs'),path=require('node:path'),{spawn}=require('node:child_process')
const {once}=require('node:events')
const [mode,input,out]=process.argv.slice(2)
const raw=fs.readFileSync(input,'utf8'),here=name=>path.join(__dirname,name)
const source=JSON.parse(raw),demo=require('./render.js')(source)
function html(){
  const inline=fs.readFileSync(here('render.js'),'utf8')
  const page=fs.readFileSync(here('viewer.html'),'utf8').replace('/* RENDER */',()=>inline)
    .replace('/* ARCHIVE */',()=>JSON.stringify(JSON.parse(raw)))
  fs.writeFileSync(out,page)
}
async function movie(){
  const {createCanvas}=require('@napi-rs/canvas')
  const canvas=createCanvas(1920,1080),ctx=canvas.getContext('2d'),fps=10
  const lengths=[26,32,24,24,32],total=lengths.reduce((a,b)=>a+b)*fps
  const preview=mode==='preview'
  const ff=preview?null:spawn(process.env.FFMPEG||'ffmpeg',
    ['-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgba','-s','1920x1080','-r',String(fps),
     '-i','pipe:0','-an','-c:v','libx264','-threads','6','-preset','veryfast','-crf','17','-pix_fmt','yuv420p',
     '-movflags','+faststart',out],{stdio:['pipe','inherit','inherit']})
  let n=0
  for(const [k,duration] of lengths.entries()){
    const c=demo.get(k)
    for(let i=0;i<duration*fps;i++,n++){
      const sec=i/fps
      if(preview&&![0,8,14,duration-2].includes(sec))continue
      let t=(sec-1)/(duration-6)*c.end
      if(k===4)t=sec<7?sec*11:sec<15?77+(sec-7)*3:101+(sec-15)*(c.end-101)/12
      const chapter=k===4?(sec<7?0:sec<15?1:sec<24?2:3):Math.floor(sec/duration*4)
      demo.frame(ctx,k,Math.max(0,Math.min(c.end,Math.floor(t))),true,c.captions[chapter],(n+1)/total)
      if(preview)fs.writeFileSync(path.join(out,k+'-'+sec+'.png'),canvas.toBuffer('image/png'))
      else if(!ff.stdin.write(canvas.data()))await once(ff.stdin,'drain')
    }
    console.log(c.label,n)
  }
  if(ff){ff.stdin.end();const [code]=await once(ff,'exit');if(code!==0)throw Error('Encoding failed')}
}
if(mode==='html')html()
else if(mode==='video'||mode==='preview')movie().catch(err=>{console.error(err);process.exitCode=1})
else throw Error('Use html, video or preview')
