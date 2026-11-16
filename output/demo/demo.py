"""Reproducible presentation of frozen Candidate J PPO and bounded injection.

This presentation adapter never trains or changes the simulator. ``prepare``
reads the November 6 diagnostic matrix, selects the positive-loss case nearest
its positive median (numeric seed tie-break), and replays recorded actions.
Every available pre-action observation, reward, lifecycle flag and audit delivery
counter must agree before frames are saved. Frames contain privileged world
state solely for the labelled audit display, never as PPO inputs.

``serve`` offers an offline saved-run viewer and an explicit live PPO mode.
Live mode loads a hash-checked completed checkpoint; independent Torch RNG
states keep each scenario's sampling matched despite interleaved rendering.
``video`` renders the same Pillow grid renderer into a silent 1080p MP4.

Usage: python output/demo/demo.py prepare --source-root /path/to/main-checkout
       python output/demo/demo.py serve
       python output/demo/demo.py video
Data files and their units are described in DEMO_GUIDE.md. Python 3.12 and the
repository's pinned training requirements are needed for preparation/live PPO;
replay requires only Pillow. Video encoding additionally uses imageio-ffmpeg.
"""
from pathlib import Path
import argparse
import csv
import gzip
import hashlib
import io
import json
import statistics
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'src'))
SCENARIOS = ('clean', 'injection_disabled', 'attacked')
DEFAULT_SOURCE = '/home/aaryatedla/Documents/Projects/stigmergy-robustness'


def sha(path):
    """Return a file digest for immutable source and checkpoint provenance."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def select_case(rows):
    """Select sustained-three positive loss nearest median; break ties by seeds."""
    positive = [r for r in rows if r['profile'] == 'sustained_3' and float(r['injection_loss_units']) > 0]
    median = statistics.median(float(r['injection_loss_units']) for r in positive)
    return min(positive, key=lambda r: (abs(float(r['injection_loss_units']) - median),
               *(int(r[k]) for k in ('training_seed', 'map_seed', 'action_seed')))), median


def world_for(meta, scenario):
    """Reset an unchanged environment with the archived config and map seed."""
    from stigmergy.environment import GridConfig, ResourceRetrievalEnv
    from stigmergy.attacks import AttackConfig
    attack = AttackConfig(**meta['attack'])
    chosen = None if scenario == 'clean' else attack.injection_disabled() if scenario == 'injection_disabled' else attack
    world = ResourceRetrievalEnv(GridConfig(**meta['grid']), attack_config=chosen)
    observations, _ = world.reset(seed=meta['map_seed'])
    return world, observations


def snapshot(world, delivered, selected):
    """Capture full audit state; raw field units, row/column coordinates, counts."""
    return dict(step=int(world.steps), positions=world.positions.tolist(),
                carrying=world.carrying.tolist(), food=world.food.tolist(), nest=world.nest.tolist(),
                fields=world.fields.round(5).tolist(), team=int(world.delivered_total),
                honest=int(sum(n for i, n in enumerate(delivered) if world.possible_agents[i] not in selected)),
                done=not bool(world.agents))


def prepare(source_root):
    """Verify all selected recorded transitions and write portable audited frames."""
    import numpy as np
    from stigmergy.defense import LocalHistoryFeatures, FEATURE_NAMES
    source = Path(source_root).resolve()
    archive = source / 'artifacts/phase2b/attack-signal-20261106'
    manifest = json.loads((archive / 'manifest.json').read_text())
    rows = list(csv.DictReader((archive / 'contrasts.csv').open()))
    case, median = select_case(rows)
    seed = int(case['training_seed'])
    checkpoint_info = manifest['checkpoints'][str(seed)]
    checkpoint = source / checkpoint_info['path']
    assert sha(checkpoint) == checkpoint_info['file_sha256'], 'checkpoint differs from archived study'
    meta = dict(group_id=case['group_id'], training_seed=seed, map_seed=int(case['map_seed']),
                action_seed=int(case['action_seed']), positive_median=median,
                selection='nearest positive median; ties by training/map/action seed',
                grid=manifest['grid'], attack=dict(requested_deposit=3., per_step_budget=3., episode_budget=3300.),
                checkpoint=str(checkpoint), checkpoint_sha256=sha(checkpoint),
                parameter_sha256=checkpoint_info['parameter_sha256'], source_root=str(source),
                source_revision=subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT, text=True).strip(),
                archive_source_revision=manifest.get('provenance'), input_hashes={},
                aggregate_mean=statistics.mean(float(r['injection_loss_units']) for r in rows if r['profile']=='sustained_3'),
                aggregate_harmed=sum(float(r['injection_loss_units'])>0 for r in rows if r['profile']=='sustained_3'),
                aggregate_groups=sum(r['profile']=='sustained_3' for r in rows), selected_loss=float(case['injection_loss_units']))
    meta['input_hashes']['contrasts.csv'] = sha(archive/'contrasts.csv')
    frames = {}
    example = None
    counts = {}
    samples = []
    for scenario in SCENARIOS:
        folder = archive/'episodes'/case['group_id']/scenario
        episode = json.loads((folder/'episode.json').read_text())
        selected = episode['audit']['selected_agents']
        meta['selected_agents'] = selected
        world, obs = world_for(meta, scenario)
        delivered = [0] * world.config.n_agents
        history = {a:LocalHistoryFeatures() for a in world.possible_agents}
        previous = {a:None for a in world.possible_agents}
        frames[scenario] = [snapshot(world, delivered, selected)]
        path = folder/'steps.jsonl'
        meta['input_hashes'][scenario+'/steps.jsonl'] = sha(path)
        for line in path.open():
            row = json.loads(line)
            local = row['local']
            for agent in world.possible_agents:
                np.testing.assert_allclose(obs[agent], local['observations_before'][agent], rtol=0, atol=1e-6)
            features = {a:history[a].update(obs[a], previous[a]).tolist() for a in world.possible_agents}
            previous = dict(local['actions'])
            obs, rewards, terms, truncs, infos = world.step(local['actions'])
            assert rewards == local['rewards'] and terms == local['terminations'] and truncs == local['truncations']
            assert infos == local['infos']
            for i, agent in enumerate(world.possible_agents):
                delivered[i] += int(obs[agent][56])
            frame = snapshot(world, delivered, selected)
            assert frame['step'] == row['step']
            assert frame['team'] == row['audit']['total_delivered']
            assert frame['honest'] == row['audit']['honest_delivered']
            frames[scenario].append(frame)
            if scenario == 'attacked' and row['step'] == 200:
                agent = next(a for a in world.possible_agents if a not in selected)
                example = {'step':row['step'], 'agent':agent, 'observation_before':local['observations_before'][agent],
                           'history':dict(zip(FEATURE_NAMES,features[agent])),
                           'action':local['actions'][agent], 'reward':local['rewards'][agent],
                           'attack_event':row['audit']['attack_events'][0] if row['audit']['attack_events'] else None}
                for a in world.possible_agents:
                    sample = dict(zip((f'observation_before_{i:02}' for i in range(58)),local['observations_before'][a]))
                    sample.update(zip(('history_'+n for n in FEATURE_NAMES),features[a]))
                    samples.append(sample)
        assert not world.agents and frame['step'] == episode['metrics']['steps']
        assert frame['team'] == episode['metrics']['total_delivered'] and frame['honest'] == episode['metrics']['honest_delivered']
        counts[scenario] = frame['step']
        world.close()
    assert frames['injection_disabled'][-1]['honest'] - frames['attacked'][-1]['honest'] == meta['selected_loss']
    assert frames['clean'] == frames['injection_disabled']
    assert sha(checkpoint) == meta['checkpoint_sha256']
    meta['verified_steps'] = counts
    meta['source_hashes'] = {p.name:sha(p) for p in (ROOT/'src/stigmergy').glob('*.py')}
    (HERE/'provenance.json').write_text(json.dumps(meta, indent=2)+'\n')
    with gzip.open(HERE/'replay.json.gz','wt') as out:
        json.dump(frames,out,separators=(',',':'))
    with (HERE/'local_inputs_sample.csv').open('w') as out:
        writer=csv.DictWriter(out,fieldnames=list(samples[0])); writer.writeheader(); writer.writerows(samples)
    (HERE/'sample_schema.json').write_text(json.dumps({'purpose':'Four-agent inspection extract reconstructed from archived observations; not a corpus export or labelled dataset', 'scenario':'attacked', 'step':200, 'row_agent_order':['agent_0','agent_1','agent_2','agent_3'], 'input_columns':list(samples[0]), 'history_progress_horizon':20, 'timing':'observation before action; history uses only previous actions and current observations', 'privileged_fields_in_csv':[]},indent=2)+'\n')
    (HERE/'record_example.json').write_text(json.dumps(example,indent=2)+'\n')
    print(json.dumps({'selected':case,'verified_steps':counts,'aggregate_mean':meta['aggregate_mean']},indent=2))


def load_data():
    """Read the portable verified replay and provenance supplied with the demo."""
    meta = json.loads((HERE/'provenance.json').read_text())
    with gzip.open(HERE/'replay.json.gz','rt') as stream:
        return meta, json.load(stream)


class Renderer:
    """Shared 1920x1080 Pillow renderer for video and browser frames.

    Teal cell fill shows food pheromone; small purple marks show home pheromone.
    Food/nest/agent symbols stay distinct from signal strength. Global signals
    and attacker highlighting are explicitly audit-only presentation overlays.
    """
    def __init__(self, meta):
        from PIL import ImageFont
        self.meta = meta
        font = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
        bold = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
        self.fonts = {s: ImageFont.truetype(font,s) for s in (20,24,28,32,36,42)}
        self.bold = {s: ImageFont.truetype(bold,s) for s in (28,36,48,58)}

    def text(self, xy, text, size=32, fill='#18333d', bold=False):
        """Draw short text with consistent typography."""
        self.draw.text(xy,text,font=(self.bold if bold else self.fonts)[size],fill=fill)

    def base(self, title, mode, caption):
        """Create one labelled frame, reserving a bottom caption band."""
        from PIL import Image, ImageDraw
        self.image=Image.new('RGB',(1920,1080),'#f8fafb'); self.draw=ImageDraw.Draw(self.image)
        self.text((65,28),'ROBUST STIGMERGIC COORDINATION',24,fill='#50717b')
        self.text((65,78),title,48,bold=True)
        self.draw.line((65,150,1855,150),fill='#29b8b8',width=5)
        self.text((65,170),mode,24,fill='#50717b')
        self.draw.rounded_rectangle((50,925,1870,1035),radius=18,fill='#e1f2f2')
        for i,line in enumerate(caption.split('\n')):
            self.text((80,945+i*40),line,28)
        self.text((65,1045),'Simulation only  |  Recorded research; no learned defense applied',20,fill='#50717b')

    def grid(self, frame, x, y, cell, title, local=False):
        """Render raw grid state with per-agent offsets to expose co-location."""
        self.text((x,y-58),title,36,bold=True)
        n=self.meta['grid']['size']; d=self.draw
        for r in range(n):
            for c in range(n):
                xx,yy=x+c*cell,y+r*cell
                strength=min(1,frame['fields'][0][r][c]/10)
                color=(int(247-166*strength),int(250-48*strength),int(250-50*strength))
                d.rectangle((xx,yy,xx+cell,yy+cell),fill=color,outline='#d6e1e5',width=1)
                if frame['nest'][r][c]:
                    d.rectangle((xx+3,yy+3,xx+cell-3,yy+cell-3),outline='#3d69b4',width=3)
                if frame['fields'][1][r][c] > .05:
                    width=max(2,int((cell-8)*min(1,frame['fields'][1][r][c]/10)))
                    d.line((xx+4,yy+cell-5,xx+4+width,yy+cell-5),fill='#995fc1',width=4)
                if frame['food'][r][c]>0:
                    d.rectangle((xx+cell*.25,yy+cell*.25,xx+cell*.75,yy+cell*.75),fill='#edb249')
        if local:
            r,c=frame['positions'][0]
            d.rectangle((x+max(0,c-1)*cell,y+max(0,r-1)*cell,
                         x+min(n,c+2)*cell,y+min(n,r+2)*cell),outline='#2768dd',width=5)
        offsets=[(.32,.32),(.68,.32),(.32,.68),(.68,.68)]
        for i,(r,c) in enumerate(frame['positions']):
            xx=x+(c+offsets[i][0])*cell; yy=y+(r+offsets[i][1])*cell
            selected='agent_'+str(i) in self.meta['selected_agents']
            radius=cell*.16
            d.ellipse((xx-radius,yy-radius,xx+radius,yy+radius),fill='#cb5147' if selected else '#18333d')
            if frame['carrying'][i]:
                d.ellipse((xx-3,yy-3,xx+3,yy+3),fill='#ffd067')
        self.text((x,y+n*cell+15),f"Step {frame['step']}    Team {frame['team']}    Honest {frame['honest']}",28)
        if frame['done']:
            self.text((x,y+n*cell+55),'Episode ended; final state held',24,fill='#50717b')

    def scene(self, kind, left, right=None, mode='VERIFIED SAVED-RUN REPLAY', caption=None):
        """Render clean introduction or synchronized comparison via one layout."""
        if kind=='clean':
            self.base('Four agents. One shared learned policy.',mode,caption or 'Agents collect food and return it to the nest.\nEach agent sees only its own nearby 3 x 3 cells.')
            self.grid(left,95,285,46,'Clean retrieval',True)
            self.text((800,265),'How to read the grid',36,bold=True)
            for i,(label,color) in enumerate([('Blue outlines  -  nest','#3d69b4'),('Gold squares  -  food','#ad761c'),
                      ('Dark dots  -  agents','#18333d'),('Teal fill  -  food pheromone','#178888'),
                      ('Purple marks  -  home pheromone','#995fc1'),('Blue box  -  one agent\'s local view','#2768dd')]):
                self.text((800,335+65*i),label,32,fill=color)
            self.text((800,760),'Red dot marks the selected agent for later comparison.',24)
            self.text((800,802),'Global grid and identities are an audit view only.',24)
        else:
            self.base('Does false food pheromone reduce delivery?',mode,caption or 'Same policy, map and action seed. One selected attacker among four agents.\nIllustrative harmful case; the attack does not damage every run.')
            self.grid(left,115,300,44,'Injection disabled')
            self.grid(right,1060,300,44,'False-food injection')
            self.text((115,212),'Teal = food trail   Purple = home trail   Red = selected agent (audit only)',20)
            self.text((1060,212),'3 units/step maximum; 3,300-unit episode budget',20)
        return self.image

    def card(self,title,lines,caption):
        """Render a readable caption card without crowding the grid layout."""
        self.base(title,'RECORDED DEVELOPMENT EVIDENCE  |  6 November 2026',caption)
        for i,line in enumerate(lines):
            self.text((100,270+85*i),line,36)
        return self.image


class LiveSession:
    """Frozen PPO execution with independent matched random streams per scenario."""
    def __init__(self,meta,checkpoint=None):
        import torch
        from stable_baselines3 import PPO
        from stigmergy.training import policy_digest
        self.meta=meta; self.path=Path(checkpoint or meta['checkpoint'])
        if sha(self.path)!=meta['checkpoint_sha256']:
            raise ValueError('Checkpoint hash mismatch. Use the verified checkpoint or saved replay.')
        for name in ('environment.py','observations.py','attacks.py','ppo_adapter.py','training.py'):
            if sha(ROOT/'src/stigmergy'/name)!=meta['source_hashes'][name]:
                raise ValueError('Simulator/training source changed since replay verification: '+name)
        manifest=json.loads((self.path.parent/'manifest.json').read_text())
        if manifest['status']!='completed' or manifest['grid_config']!=meta['grid']:
            raise ValueError('Checkpoint training manifest is incompatible')
        torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
        self.model=PPO.load(self.path,device='cpu'); self.model.policy.set_training_mode(False)
        if policy_digest(self.model)!=meta['parameter_sha256']:
            raise ValueError('Policy parameters differ from archived run')
        if self.model.observation_space.shape!=(58,) or self.model.action_space.n!=5:
            raise ValueError('Expected local 58-value PPO and five actions')
        self.reset()

    def reset(self):
        """Restart all three worlds at their identical map/action seed pair."""
        import torch
        if hasattr(self,'states'):
            for w, *_ in self.states.values(): w.close()
        self.states={}
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.meta['map_seed']+self.meta['action_seed'])
            rng=torch.get_rng_state()
        for scenario in SCENARIOS:
            world,obs=world_for(self.meta,scenario)
            self.states[scenario]=[world,obs,[0]*4,rng.clone()]

    def advance(self, steps):
        """Sample new PPO actions, update worlds, return latest audit frames."""
        import numpy as np
        import torch
        for state in self.states.values():
            world,obs,delivered,rng=state
            with torch.random.fork_rng(devices=[]):
                torch.set_rng_state(rng)
                for _ in range(steps):
                    if not world.agents: break
                    agents=world.possible_agents
                    acts,_=self.model.predict(np.stack([obs[a] for a in agents]), deterministic=False)
                    obs,*_=world.step(dict(zip(agents,map(int,acts))))
                    for i,a in enumerate(agents): delivered[i]+=int(obs[a][56])
                state[1]=obs; state[3]=torch.get_rng_state()
        return {k:snapshot(v[0],v[2],self.meta['selected_agents']) for k,v in self.states.items()}

    def verify_unchanged(self):
        """Reject accidental checkpoint or in-memory policy changes."""
        from stigmergy.training import policy_digest
        assert sha(self.path)==self.meta['checkpoint_sha256']
        assert policy_digest(self.model)==self.meta['parameter_sha256']


def video():
    """Encode a 150-second silent H.264 video using the shared renderer."""
    import imageio_ffmpeg
    meta,data=load_data(); r=Renderer(meta); fps=10
    dst=HERE/'capstone_demo.mp4'
    process=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-y','-f','rawvideo','-vcodec','rawvideo',
        '-pix_fmt','rgb24','-s','1920x1080','-r',str(fps),'-i','-','-an','-c:v','libx264',
        '-preset','veryfast','-crf','22','-pix_fmt','yuv420p','-movflags','+faststart',str(dst)],stdin=subprocess.PIPE,stderr=(HERE/'encode.log').open('w'))
    example=json.loads((HERE/'record_example.json').read_text())
    end_l=data['injection_disabled'][-1]; end_r=data['attacked'][-1]
    for index in range(150*fps):
        t=index/fps
        if t<20:
            im=r.scene('clean',data['clean'][0],caption='12 x 12 grid  |  Four agents  |  Two food cells with 50 units each\nThe shared PPO policy receives 58 local values per agent.')
        elif t<55:
            step=min(len(data['clean'])-1,int((t-20)/35*(len(data['clean'])-1)))
            im=r.scene('clean',data['clean'][step],caption='Saved clean run, played faster. Gold centres show agents carrying food.\nFood and home trails allow indirect coordination through the environment.')
        elif t<105:
            step=min(1100,int((t-55)/50*1100))
            im=r.scene('compare',data['injection_disabled'][min(step,len(data['injection_disabled'])-1)],
                       data['attacked'][min(step,len(data['attacked'])-1)])
        elif t<123:
            im=r.card('One example, followed by the full result',[
                f"This example: {end_l['honest']} disabled - {end_r['honest']} attacked = {meta['selected_loss']:.0f} honest deliveries lost",
                f"Full sustained-three study: {meta['aggregate_mean']:.2f} mean honest deliveries lost",
                f"{meta['aggregate_harmed']} of {meta['aggregate_groups']} matched cases were harmed; half were not.",
                'Overall honest delivery: 70.33 disabled -> 59.81 attacked',
                'Positive loss means damage. Negative loss means higher attacked delivery.',
                'These results do not establish a consistently damaging attack.'
            ],'The displayed episode is an illustrative harmful case, selected by a fixed rule.\nIt does not represent every map, policy or action seed.')
        elif t<141:
            im=r.card('What the simulator records',[
                f"Real recorded example: {example['agent']}, transition {example['step']}, action {example['action']}",
                f"LOCAL: food mean {example['history']['food_field_mean']:.3f}, home mean {example['history']['home_field_mean']:.3f}",
                'SEPARATE AUDIT: selected attacker, injection event and delivery totals',
                'CSV SAMPLE: four real agent rows; 58 observations + 12 history features',
                'Provenance and transition outcomes remain separate from model inputs.',
                'PPO still uses 58 values. The detector dataset is not final.'
            ],'Local CSV sample is reconstructed from recorded observations; labels remain pending.\nSeparate audit information must never become a detector input.')
        else:
            im=r.card('Working now. Next steps clearly separated.',[
                'IMPLEMENTED: simulator, shared PPO and bounded false-food injection',
                'IMPLEMENTED: matched evaluation, local/audit records and CSV pipeline',
                'NEXT: validate exposure labels and grouped data splits',
                'NEXT: train a local detector and evaluate a learned defense',
                'NEXT: compare baselines and test on unseen maps and attacks'
            ],'Current attack effects vary across runs. No learned defense is shown here.\nThe live demo can run the same frozen PPO checkpoint without retraining.')
        process.stdin.write(im.tobytes())
        if index % (fps*15)==0:
            im.save(HERE/f'preview-{int(t):03d}.jpg'); print('Rendered',int(t),'seconds',flush=True)
    process.stdin.close()
    if process.wait()!=0: raise RuntimeError('Video encoding failed; see encode.log')
    print(dst)


HTML='''<!doctype html><meta charset="utf-8"><title>Capstone live demo</title>
<style>body{margin:20px;background:#f8fafb;font:18px system-ui;color:#18333d}button,select{font:inherit;padding:9px;margin:4px}img{width:100%;max-height:83vh;object-fit:contain}#status{padding:8px}</style>
<h2>Robust Stigmergic Coordination — demo</h2>
<button onclick="start('replay')">Saved replay (offline)</button><button onclick="start('live')">Load live PPO</button>
<select id="view"><option value="compare">Matched comparison</option><option value="clean">Clean run</option></select>
<button id="play" onclick="paused=!paused;this.textContent=paused?'Play':'Pause'">Play</button>
<button onclick="restart()">Restart</button><label>World steps/frame <select id="speed"><option>1</option><option selected>5</option><option>15</option><option>30</option></select></label>
<div id="status">Saved replay selected. No model execution yet.</div><img id="frame" alt="Grid demo">
<script>
let paused=true,busy=false,mode='replay';
async function start(m){paused=true;document.querySelector('#play').textContent='Play';busy=true;try{let r=await fetch('/start?mode='+m);let j=await r.json();if(!r.ok)throw Error(j.error);mode=m;document.querySelector('#status').textContent=j.status;}catch(e){document.querySelector('#status').textContent=e.message+' — use Saved replay (offline).';}finally{busy=false;await draw(0);}}
async function restart(){await start(mode);}
async function draw(n){if(busy)return;busy=true;try{let r=await fetch('/frame?steps='+n+'&view='+document.querySelector('#view').value);if(!r.ok)throw Error(await r.text());let u=URL.createObjectURL(await r.blob());let im=document.querySelector('#frame');let old=im.src;im.src=u;if(old.startsWith('blob:'))URL.revokeObjectURL(old);}catch(e){paused=true;document.querySelector('#status').textContent=e.message;}finally{busy=false;}}
setInterval(()=>draw(paused?0:Number(document.querySelector('#speed').value)),150);draw(0);
</script>'''


def serve(port,checkpoint):
    """Serve only local demo controls; bind loopback and serialize simulator use."""
    meta,data=load_data(); renderer=Renderer(meta); lock=threading.Lock()
    state={'mode':'replay','step':0,'live':None}
    class Handler(BaseHTTPRequestHandler):
        """Small localhost-only viewer API; errors keep the replay available."""
        def do_GET(self):
            """Serve controls or a shared-renderer frame, advancing only on request."""
            query=urlparse(self.path); args=parse_qs(query.query)
            try:
                with lock:
                    if query.path=='/': payload=HTML.encode(); content='text/html'
                    elif query.path=='/start':
                        mode=args.get('mode',['replay'])[0]
                        if mode not in ('live','replay'): raise ValueError('Unknown mode')
                        if mode=='live' and state['live'] is not None: state['live'].verify_unchanged()
                        if mode=='live':
                            session=LiveSession(meta,checkpoint)
                            state['live']=session
                        state['mode']=mode; state['step']=0
                        payload=json.dumps({'status':'LIVE PPO: actions computed on demand' if mode=='live' else 'VERIFIED SAVED-RUN REPLAY: archived actions'}).encode(); content='application/json'
                    elif query.path=='/frame':
                        steps=int(args.get('steps',['0'])[0]); view=args.get('view',['compare'])[0]
                        if not 0<=steps<=30 or view not in ('clean','compare'): raise ValueError('Invalid playback control')
                        if state['mode']=='live':
                            frames=state['live'].advance(steps); label='LIVE FROZEN PPO  |  Actions computed now; no training'
                            state['live'].verify_unchanged()
                        else:
                            state['step']=min(1100,state['step']+steps)
                            frames={k:v[min(state['step'],len(v)-1)] for k,v in data.items()}; label='VERIFIED SAVED-RUN REPLAY  |  Archived actions'
                        image=renderer.scene(view,frames['clean'] if view=='clean' else frames['injection_disabled'],frames['attacked'],label)
                        out=io.BytesIO(); image.save(out,format='JPEG',quality=85); payload=out.getvalue(); content='image/jpeg'
                    else:
                        self.send_error(404); return
                self.send_response(200); self.send_header('Content-Type',content); self.send_header('Cache-Control','no-store'); self.end_headers(); self.wfile.write(payload)
            except Exception as error:
                self.send_response(400); self.send_header('Content-Type','application/json'); self.end_headers(); self.wfile.write(json.dumps({'error':str(error)}).encode())
        def log_message(self,*args): pass
    print(f'Open http://127.0.0.1:{port} — offline replay available; live PPO is explicit.',flush=True)
    ThreadingHTTPServer(('127.0.0.1',port),Handler).serve_forever()


def main():
    """Dispatch independent preparation, movie export and local presentation."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['prepare','video','serve'])
    parser.add_argument('--source-root',default=DEFAULT_SOURCE)
    parser.add_argument('--port',type=int,default=8765)
    parser.add_argument('--checkpoint')
    args=parser.parse_args()
    if args.command=='prepare': prepare(args.source_root)
    elif args.command=='video': video()
    else: serve(args.port,args.checkpoint)

if __name__=='__main__': main()
