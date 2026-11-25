import * as THREE from '../vendor/three.module.js';
import { OrbitControls } from '../vendor/OrbitControls.js';

const clamp = THREE.MathUtils.clamp;
const resolve = (path, base = import.meta.url) => new URL(path, base).href;
async function read(url, type) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(response.status + ' loading ' + url);
  return response[type]();
}

// Left endpoint of a sampled interval, including exact interior timestamps.
function interval(times, t, result = [0,0,0]) {
  let left = 0, right = times.length - 1;
  while (right - left > 1) {
    const middle = (left + right) >> 1;
    if (times[middle] <= t) left = middle; else right = middle;
  }
  const span = times[right] - times[left];
  result[0]=left; result[1]=right; result[2]=span ? clamp((t-times[left])/span,0,1) : 0;
  return result;
}

function recordedPose(rows, bracket, position, rotation) {
  const [a, b, f] = bracket;
  position.fromArray(rows[a]).lerp(_position.fromArray(rows[b]), f);
  rotation.fromArray(rows[a], 3).slerp(_rotation.fromArray(rows[b], 3), f);
}
const _position = new THREE.Vector3(), _rotation = new THREE.Quaternion();

const linearChannel=Float32Array.from({length:256},(_,i)=>new THREE.Color().setRGB(i/255,0,0,THREE.SRGBColorSpace).r);

function buildMesh(s, bytes, material) {
  const xyz = new Uint16Array(bytes, s.xyz, s.count * 3);
  const rgb = new Uint8Array(bytes, s.rgb, xyz.length);
  const positions = new Float32Array(xyz.length), colors = new Float32Array(xyz.length);
  for (let i = 0; i < xyz.length; i += 3) {
    for (let k=0;k<3;k++) {
      positions[i+k]=s.lo[k]+xyz[i+k]/65535*s.span[k]; colors[i+k]=linearChannel[rgb[i+k]];
    }
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  geo.setIndex(new THREE.BufferAttribute(new Uint16Array(bytes, s.faces, s.indices), 1));
  if (s.normals !== undefined) {
    geo.setAttribute('normal', new THREE.BufferAttribute(new Int8Array(bytes,s.normals,s.count*3),3,true));
  } else {
    geo.computeVertexNormals();
  }
  return new THREE.Mesh(geo,material);
}

function makeWorld(root, data, bytes, execution) {
  const canvas = root.querySelector('canvas');
  const renderer = new THREE.WebGLRenderer({canvas, antialias:true, alpha:false});
  renderer.setPixelRatio(Math.min(devicePixelRatio || 1, 1.7));
  renderer.setClearColor('#101d28');
  const world = new THREE.Scene();
  const camera = new THREE.OrthographicCamera(-1,1,1,-1,.03,9);
  camera.up.set(0,0,1);
  const controls = new OrbitControls(camera,canvas);
  controls.enablePan = false; controls.minZoom = .55; controls.maxZoom = 4;
  controls.maxPolarAngle = Math.PI * .59;
  const poseTimes = execution?.times || data.times;
  const material=new THREE.MeshLambertMaterial({vertexColors:true, emissive:0x101a20, side:THREE.DoubleSide});
  const moving=[];
  data.solids.forEach(s => {
    const mesh = buildMesh(s,bytes,material), poses = execution ? execution.actors[s.actor] : s.poses;
    if (poses && poses.length !== poseTimes.length) throw new Error('Invalid recorded poses for actor ' + s.actor);
    const initial=poses?.[0] || s.poses?.[0];
    if (!initial) throw new Error('Missing static pose for actor ' + s.actor);
    mesh.position.fromArray(initial);mesh.quaternion.fromArray(initial,3);
    mesh.matrixAutoUpdate=false;mesh.updateMatrix();
    if (poses?.some(row=>row.some((value,i)=>value!==initial[i]))) moving.push({mesh,poses});
    world.add(mesh);
  });
  world.add(new THREE.HemisphereLight(0xfff8eb,0xa9becd,1.85));
  const light = new THREE.DirectionalLight(0xfff6dc,1.0);
  light.position.set(.5,-.6,1.8); world.add(light);
  const table = new THREE.Mesh(new THREE.PlaneGeometry(1.03,.88),new THREE.MeshBasicMaterial({color:'#344551',side:THREE.DoubleSide}));
  if (!data.solids.some(s=>s.actor===6)) { table.position.set(0,0,data.table-.0015); world.add(table); }
  let dirty = 0;
  const redraw = () => {
    if (!dirty) dirty = requestAnimationFrame(() => {dirty = 0; renderer.render(world,camera);});
  };
  controls.addEventListener('change',redraw);
  function zoom(factor) {
    camera.zoom = clamp(camera.zoom*factor,controls.minZoom,controls.maxZoom); camera.updateProjectionMatrix(); redraw();
  }
  let framing=data;
  function reset(full=false) {
    framing=full && data.overview ? data.overview : data;
    controls.target.fromArray(framing.target);
    camera.position.fromArray(framing.direction).normalize().multiplyScalar(1.9).add(controls.target);
    camera.zoom=1; resize(); controls.update(); redraw();
  }
  function resize() {
    const w=canvas.clientWidth, h=canvas.clientHeight;
    if (!w || !h) return;
    const span=Math.max(framing.span,.66*h/w), aspect=w/h;
    camera.top=span/2; camera.bottom=-span/2; camera.left=-span*aspect/2; camera.right=span*aspect/2;
    camera.updateProjectionMatrix(); renderer.setSize(w,h,false); redraw();
  }
  canvas.addEventListener('keydown',event => {
    const offsets = {ArrowLeft:-.11, ArrowRight:.11, ArrowUp:.095, ArrowDown:-.095};
    if (event.key in offsets) {
      event.preventDefault();
      const v = camera.position.clone().sub(controls.target);
      if (event.key==='ArrowLeft' || event.key==='ArrowRight') v.applyAxisAngle(camera.up,offsets[event.key]);
      else {
        const angle = Math.asin(clamp(v.z/v.length(),-1,1));
        v.applyAxisAngle(new THREE.Vector3().crossVectors(v,camera.up).normalize(),clamp(angle+offsets[event.key],-.25,1.42)-angle);
      }
      camera.position.copy(controls.target).add(v); controls.update(); redraw();
    } else if (['+','=','-','0'].includes(event.key)) {
      event.preventDefault();
      if (event.key==='0') reset(); else zoom(event.key==='-' ? 1/1.18 : 1.18);
    }
  });
  new ResizeObserver(resize).observe(canvas);
  reset(); resize();
  const poseBracket=[0,0,0];let previousTime=NaN;
  return {world,reset,zoom,redraw,render() {
    if (dirty) {cancelAnimationFrame(dirty);dirty=0;}
    renderer.render(world,camera);
  },pose(t) {
    if (t!==previousTime) {
      interval(poseTimes,t,poseBracket);
      for (const {mesh,poses} of moving) {recordedPose(poses,poseBracket,mesh.position,mesh.quaternion);mesh.updateMatrix();}
      previousTime=t;
    }
    return poseBracket[0];
  }};
}

function referencePath(query, index, data, bytes, chapter, end, execution) {
  const available = Math.min(end,chapter.start+data.times.at(-1));
  const point = new THREE.Vector3(), position = new THREE.Vector3(), rotation = new THREE.Quaternion();
  let times, sample; const bracket=[0,0,0];
  if (execution && query.local && chapter.reference !== 'field') {
    const rows = execution.actors[query.actor];
    if (!rows) throw new Error('Missing reference samples for actor ' + query.actor);
    times = execution.times.filter(t => t > chapter.start && t < available);
    sample = t => {
      recordedPose(rows,interval(execution.times,t,bracket),position,rotation);
      return point.fromArray(query.local).applyQuaternion(rotation).add(position);
    };
  } else {
    const length = data.times.length;
    const measured = new Float32Array(bytes,data.measured+index*length*12,length*3);
    times = data.times.map(t => chapter.start+t).filter(t => t > chapter.start && t < available);
    sample = t => {
      const [a,b,f] = interval(data.times,t-chapter.start,bracket);
      return point.fromArray(measured,a*3).lerp(position.fromArray(measured,b*3),f);
    };
  }
  const stamps = [chapter.start,...times,available];
  const path = new Float32Array(stamps.length*3);
  stamps.forEach((t,i) => sample(t).toArray(path,i*3));
  return {stamps,path,sample};
}

function makeReferenceTrail(record, marker, material) {
  const {stamps,path,sample}=record;
  const geo=new THREE.BufferGeometry();
  // Keep the measured knots intact when scrubbing replaces a partial end segment.
  const positions=new THREE.BufferAttribute(path.slice(),3).setUsage(THREE.DynamicDrawUsage);
  geo.setAttribute('position',positions);
  const line=new THREE.Line(geo,material);
  line.computeLineDistances();
  const distances=geo.getAttribute('lineDistance').setUsage(THREE.DynamicDrawUsage);
  const measuredDistances=distances.array.slice();
  geo.setDrawRange(0,0);
  line.renderOrder=4;
  const bracket=[0,0,0], lastKnot=new THREE.Vector3();
  let partialIndex=-1;
  function update(t, enabled) {
    if (!enabled) {line.visible=marker.visible=false;return;}
    const [a,b,f]=interval(stamps,t,bracket);
    const headIndex=f>0 && f<1 ? b : -1;
    if (partialIndex>=0 && partialIndex!==headIndex) {
      positions.setXYZ(partialIndex,...path.subarray(3*partialIndex,3*partialIndex+3));
      distances.setX(partialIndex,measuredDistances[partialIndex]);
      positions.needsUpdate=distances.needsUpdate=true;
    }
    partialIndex=headIndex;
    marker.position.copy(sample(t));
    const last=f===0 ? a : b;
    let length=measuredDistances[last];
    if (headIndex>=0) {
      // A rotating actor's surface follows its interpolated rigid pose,
      // including between two recorded snapshots.
      const tip=marker.position;
      positions.setXYZ(b,tip.x,tip.y,tip.z);
      length=measuredDistances[a]+lastKnot.fromArray(path,3*a).distanceTo(tip);
      distances.setX(b,length);
      positions.needsUpdate=distances.needsUpdate=true;
    }
    // Sub-pixel settling of stationary simulator objects has no visible trail.
    const moved=length>0.0001;
    geo.setDrawRange(0,moved ? last+1 : 0);
    line.visible=marker.visible=moved;
  }
  return {line,marker,update};
}

// Each instance is an original query and draw. Signed 16-bit offsets stay in
// their packed buffer; the playback clock only changes the interpolation uniform.
function forecastMaterial(points, unit) {
  return new THREE.ShaderMaterial({
    transparent:true,depthWrite:false,depthTest:false,
    uniforms:{unit:{value:unit},fraction:{value:0},alpha:{value:1},
      arm:{value:new THREE.Color('#57ddd8')},object:{value:new THREE.Color('#ffb960')}},
    vertexShader:`
      attribute vec3 origin, flowA, flowB;
      attribute float isObject;
      uniform float unit, fraction;
      uniform vec3 arm, object;
      varying vec3 ink;
      void main() {
        ink=mix(arm,object,isObject);
        vec3 p=origin+unit*mix(flowA*position.y,flowB,${points?'fraction':'position.x'});
        gl_Position=projectionMatrix*modelViewMatrix*vec4(p,1.0);
        gl_PointSize=1.0;
      }`,
    fragmentShader:`
      uniform float alpha; varying vec3 ink;
      void main() {
        gl_FragColor=vec4(ink,alpha);
        #include <tonemapping_fragment>
        #include <colorspace_fragment>
      }`
  });
}

function makeField(stage, bundle, chapter, end, execution) {
  const {data,bytes} = bundle;
  const n=data.count, knots=data.times.length, segments=knots-1;
  const source=new Float32Array(bytes,data.sources,n*3);
  const delta=new Int16Array(bytes,data.delta,data.draws*n*segments*3);
  const actors=new Uint8Array(bytes,data.actor,n);
  const last=Math.min(end-chapter.start,data.times.at(-1));
  const times=[...data.times.filter(t=>t<last),last];
  const group=new THREE.Group();
  stage.world.add(group);
  const sparse=data.queries.map(q=>q.index);
  const objectIDs=data.objectActors && new Set(data.objectActors);
  const classes=Uint8Array.from(actors,id=>Number(objectIDs ? objectIDs.has(id) : id>=68));
  const pointMaterial=forecastMaterial(true,data.unit), lineMaterial=forecastMaterial(false,data.unit);
  const forecast=new THREE.Group();group.add(forecast);
  const lines=[],particles=[];
  const bracket=[0,0,0];
  const spanEnds=times.slice(1).map((t,k)=>clamp((t-data.times[k])/(data.times[k+1]-data.times[k]),0,1));
  const markerGeometry=new THREE.SphereGeometry(.003,10,7);
  const markerMaterial=new THREE.MeshBasicMaterial({color:'#ff99ce',depthTest:false,depthWrite:false});
  const referenceMaterial=new THREE.LineDashedMaterial({color:'#ff90c5',dashSize:.006,gapSize:.004,depthTest:false,depthWrite:false});
  const refs=data.queries.map((q,i)=>{
    const record=referencePath(q,i,data,bytes,chapter,chapter.end,execution);
    const marker=new THREE.Mesh(markerGeometry,markerMaterial);
    const trail=makeReferenceTrail(record,marker,referenceMaterial);
    marker.renderOrder=5; group.add(trail.line,marker);
    return trail;
  });
  let mode=null,queryCount=0,activeSegment=-1;
  function clearForecast() {
    forecast.clear();
    for(const obj of lines) obj.geometry.dispose();
    for(const obj of particles) obj.geometry.dispose();
    lines.length=particles.length=0;activeSegment=-1;
  }
  function select(state) {
    clearForecast();mode=state.mode;
    const dense=mode==='dense';
    queryCount=dense?n:sparse.length;
    const drawCount=dense?1:data.draws, instances=queryCount*drawCount, stride=segments*3;
    let origins, kinds, offsets;
    if (dense) {
      origins=source;kinds=classes;offsets=delta.subarray(0,n*stride);
    } else {
      origins=new Float32Array(instances*3);kinds=new Uint8Array(instances);offsets=new Int16Array(instances*stride);
      for(let d=0;d<drawCount;d++) for(let j=0;j<queryCount;j++) {
        const id=sparse[j], to=d*queryCount+j, from=(d*n+id)*stride;
        origins.set(source.subarray(id*3,id*3+3),to*3);kinds[to]=classes[id];
        offsets.set(delta.subarray(from,from+stride),to*stride);
      }
    }
    const origin=new THREE.InstancedBufferAttribute(origins,3), kind=new THREE.InstancedBufferAttribute(kinds,1);
    const packed=new THREE.InstancedInterleavedBuffer(offsets,stride);
    const knots=Array.from({length:segments},(_,k)=>new THREE.InterleavedBufferAttribute(packed,3,3*k));
    function geometry(vertices,k) {
      const g=new THREE.InstancedBufferGeometry();
      g.setAttribute('position',new THREE.Float32BufferAttribute(vertices,3));
      g.setAttribute('origin',origin);g.setAttribute('isObject',kind);
      g.setAttribute('flowA',knots[Math.max(0,k-1)]);g.setAttribute('flowB',knots[k]);
      g.instanceCount=instances;return g;
    }
    for(let k=0;k<spanEnds.length;k++) {
      const hasStart=k===0?0:1;
      const l=new THREE.LineSegments(geometry([0,hasStart,0,spanEnds[k],hasStart,0],k),lineMaterial);
      const p=new THREE.Points(geometry([0,hasStart,0],k),pointMaterial);
      l.frustumCulled=p.frustumCulled=false;l.renderOrder=2;p.renderOrder=3;p.visible=false;
      lines.push(l);particles.push(p);forecast.add(l,p);
    }
    lineMaterial.uniforms.alpha.value=dense?.027:drawCount>1?.65:.97;
    pointMaterial.uniforms.alpha.value=dense?.72:1;
  }
  function update(state) {
    const t=state.time-chapter.start;
    group.visible=t>=-.000001 && t<=last+.000001;
    if (!group.visible) return 0;
    if (mode!==state.mode) select(state);
    forecast.visible=state.forecast;
    if (state.forecast && particles.length) {
      interval(data.times,t,bracket);
      const segment=Math.min(bracket[0],particles.length-1);
      if (activeSegment!==segment) {
        if (activeSegment>=0) particles[activeSegment].visible=false;
        particles[segment].visible=true;activeSegment=segment;
      }
      pointMaterial.uniforms.fraction.value=bracket[0]===segment?bracket[2]:1;
    }
    for(const ref of refs) ref.update(state.time,state.executed);
    return queryCount;
  }
  function dispose() {
    stage.world.remove(group);
    clearForecast();for(const ref of refs) ref.line.geometry.dispose();
    markerGeometry.dispose();markerMaterial.dispose();referenceMaterial.dispose();pointMaterial.dispose();lineMaterial.dispose();
  }
  return {update,dispose};
}

async function openRollout(root) {
  const json = url=>read(url,'json'), binary=url=>read(url,'arrayBuffer');
  if (!root.dataset.rollout) {
    const [data,bytes]=await Promise.all([json(resolve('field.json')),binary(resolve('field.bin'))]);
    const chapter={start:0,end:data.times.at(-1),sourceFrame:data.sourceFrame};
    return {chapters:[chapter],geometry:{data,bytes},execution:null,loadChapter:async()=>({data,bytes,images:[]})};
  }
  const url=resolve(root.dataset.rollout);
  const manifest=await json(url), chapters=manifest.chapters;
  if (!chapters?.length || chapters.some((c,i)=>
      !Number.isFinite(c.start)||!Number.isFinite(c.end)||c.end<=c.start||
      (i>0 && Math.abs(chapters[i-1].end-c.start)>.001))) throw new Error('The chapter clock is discontinuous');
  const spec=manifest.geometry;
  const geometryAndMotion=Promise.all([
    json(resolve(spec.field,url)),binary(resolve(spec.binary,url)),
    typeof manifest.execution==='string' ? json(resolve(manifest.execution,url)) : manifest.execution
  ]);
  const cache=new Map();
  function readCards(record) {
    return Promise.all(['rgb','depth','segmentation'].map(async key=>{
      const image=new Image(); image.src=resolve(record[key],url); await image.decode();
      return [key,image];
    }));
  }
  function loadChapter(i) {
    if (cache.has(i)) return cache.get(i).promise;
    const c=chapters[i];
    const images=readCards(c);
    const entry={};
    entry.promise=Promise.all([c.field?json(resolve(c.field,url)):null,c.field?binary(resolve(c.binary,url)):null,images])
      .then(([data,bytes,images])=>{entry.bundle={data,bytes,images};return entry.bundle;});
    cache.set(i,entry);
    entry.promise.catch(()=>{if (cache.get(i)===entry) cache.delete(i);});
    for (const key of cache.keys()) if (Math.abs(key-i)>2) cache.delete(key);
    return entry.promise;
  }
  const [[data,bytes,execution]]=await Promise.all([geometryAndMotion,loadChapter(0)]);
  if (!execution?.times?.length) throw new Error('The rollout needs execution timestamps');
  if (execution.times[0]>chapters[0].start+.001 || execution.times.at(-1)<chapters.at(-1).end-.001)
    throw new Error('The recorded execution does not cover the chapter clock');
  let finalCards;
  const loadFinal=manifest.outcome?.rgb ? () => {
    if (!finalCards) finalCards=readCards(manifest.outcome).catch(error=>{finalCards=null;throw error;});
    return finalCards;
  } : null;
  return {geometry:{data,bytes},execution,chapters,loadChapter,readyChapter:i=>cache.get(i)?.bundle,outcome:manifest.outcome,loadFinal};
}

export async function mountLab(root) {
  const find=s=>root.querySelector(s);
  const findAll=s=>[...root.querySelectorAll(s)];
  const play=find('[data-play]'), seek=find('[data-time]');
  const clock=find('[data-clock]'), note=find('[data-mode-note]'), status=find('#lab-status');
  const selector=find('[data-chapter-select]'), overview=find('[data-overview]');
  const action=find('[data-action]'), modeButtons=findAll('button[data-mode]'), layerButtons=findAll('[data-layer]');
  const state={mode:'dense',time:0,forecast:true,executed:true};
  let playing=false, request=0, origin=0, current=-1, pending=-1, ticket=0, field=null, active=null;
  function stop() {
    playing=false; cancelAnimationFrame(request); request=0;
    play.textContent='Play'; play.setAttribute('aria-label','Play execution');
  }
  try {
    const {chapters,geometry,execution,loadChapter,readyChapter,outcome,loadFinal}=await openRollout(root);
    const start=chapters[0].start, end=chapters.at(-1).end;
    const starts=chapters.map(c=>c.start);
    const stage=makeWorld(root,geometry.data,geometry.bytes,execution);
    if (overview) overview.hidden=!geometry.data.overview;
    const result=find('[data-outcome]');
    if (result && outcome) {
      result.textContent=outcome.label+' · Frame '+outcome.sourceFrame;
      result.dataset.success=String(outcome.success);
    }
    seek.min=start;seek.max=end;
    if (selector) {
      selector.replaceChildren(...chapters.map((c,i)=>new Option(c.label || ('Frame '+c.sourceFrame),String(i))));
      if (outcome) selector.add(new Option('Final state','end'));
      selector.closest('label').hidden=chapters.length<2 && !outcome;
    }
    function findChapter(t) {
      if (t>=starts.at(-1)) return chapters.length-1;
      return interval(starts,t)[0];
    }
    const shown={};const actionBracket=[0,0,0];let lastClock=-Infinity;
    function update(animation=false) {
      stage.pose(state.time);
      const n=field?.update(state) || 0;
      const finished=Boolean(outcome && state.time>=end-1e-7);
      if (shown.n!==n || shown.active!==active || shown.mode!==state.mode || shown.finished!==finished) {
        if (shown.n!==n) root.dataset.queries=n;
        const densityNote=!n ? 'No forecast at this time.' :
          state.mode==='sparse' ? 'Points sampled from the dense flow.' : '';
        note.textContent=finished && loadFinal && n ? 'Forecast from frame '+chapters[current].sourceFrame+'.' : densityNote;
        note.hidden=!note.textContent;
        if(shown.mode!==state.mode) {
          root.dataset.mode=state.mode;
          for(const b of modeButtons)b.setAttribute('aria-pressed',String(b.dataset.mode===state.mode));
        }
        if (result) result.hidden=!finished;
        if (selector && current>=0) selector.value=finished?'end':String(current);
        Object.assign(shown,{n,active,mode:state.mode,finished});
      }
      if(shown.forecast!==state.forecast || shown.executed!==state.executed) {
        for(const b of layerButtons)b.setAttribute('aria-pressed',String(state[b.dataset.layer]));
        shown.forecast=state.forecast;shown.executed=state.executed;
      }
      const now=performance.now();
      if (!animation || now-lastClock>=50 || state.time>=end) {
        lastClock=now;root.dataset.time=state.time.toFixed(3);seek.value=state.time;
        clock.textContent=state.time.toFixed(2)+' s / '+end.toFixed(2)+' s';
        if (action && execution && outcome) {
          const i=finished?execution.times.length-1:interval(execution.times,state.time+1e-7,actionBracket)[0];
          if(shown.action!==i) {action.textContent='Action '+i+' / '+outcome.sourceFrame;shown.action=i;}
        }
      }
      if(animation) stage.render();else stage.redraw();
    }
    function resume() {
      if (!playing) return;
      origin=performance.now()-1000*state.time;
      cancelAnimationFrame(request); request=requestAnimationFrame(step);
    }
    function step(now) {
      if (!playing) return;
      const t=clamp((now-origin)/1000,state.time,end);
      if (t>=end && loadFinal) {stop();go(end);return;}
      if (current+1<starts.length && t>=starts[current+1]) {go(t,true);return;}
      state.time=t; update(true);
      if (t>=end) stop(); else request=requestAnimationFrame(step);
    }
    async function go(wanted,followingClock=false) {
      const t=clamp(wanted,start,end), index=findChapter(t), stamp=++ticket;
      const finalMoment=Boolean(loadFinal && t>=end-1e-7);
      if (current!==index || finalMoment!==(root.dataset.cards==='final')) {
        pending=index;root.dataset.pending=index;
        cancelAnimationFrame(request);request=0;
        try {
          let bundle=readyChapter?.(index),finalImages;
          if (!bundle || finalMoment) {
            followingClock=false;
            status.textContent='Loading observation…';status.hidden=false;
            [bundle,finalImages]=await Promise.all([loadChapter(index),finalMoment?loadFinal():null]);
          }
          if (stamp!==ticket) return;
          const c=chapters[index];
          if (current!==index) {
            const next=bundle.data?makeField(stage,bundle,c,end,execution):null;
            field?.dispose();field=next;active=bundle.data;
          }
          for (const [key,image] of finalImages || bundle.images) {
            const card=find('[data-observation="'+key+'"]');
            if (card) card.src=image.src;
          }
          const caption=find('[data-observation-frame]');
          if (caption) caption.textContent=finalMoment?'Final frame '+outcome.sourceFrame:'Input frame '+c.sourceFrame;
          root.dataset.cards=finalMoment?'final':'source';
          if (selector) selector.value=index;
          current=index;root.dataset.chapter=index;root.dataset.sourceFrame=c.sourceFrame;
          if (index+1<chapters.length) loadChapter(index+1).catch(()=>{});
          else if (loadFinal && !finalMoment) loadFinal().catch(()=>{});
        } catch(error) {
          if (stamp!==ticket) return;
          pending=-1;delete root.dataset.pending;stop();
          console.error('RoboTwin chapter:',error);
          if (current<0) throw error;
          seek.value=state.time;if(selector)selector.value=current;
          status.textContent='Could not load this observation. Select it again to retry.';status.hidden=false;
          return;
        }
      }
      pending=-1;delete root.dataset.pending;
      status.hidden=true;state.time=t;update(followingClock);
      if (followingClock && playing) request=requestAnimationFrame(step);
      else resume();
    }
    seek.addEventListener('input',()=>{stop();go(end-seek.valueAsNumber<Number(seek.step)-1e-8?end:seek.valueAsNumber);});
    selector?.addEventListener('change',()=>{stop();go(selector.value==='end'?end:starts[Number(selector.value)]);});
    play.addEventListener('click',()=>{
      if (playing) {stop();update();return;}
      playing=true;play.textContent='Pause';play.setAttribute('aria-label','Pause execution');
      if (state.time>=end-.0001) go(start); else if (pending<0) resume();
    });
    modeButtons.forEach(b=>b.addEventListener('click',()=>{state.mode=b.dataset.mode;update();}));
    layerButtons.forEach(b=>b.addEventListener('click',()=>{const layer=b.dataset.layer;state[layer]=!state[layer];update();}));
    find('[data-zoom-in]').addEventListener('click',()=>stage.zoom(1.2));
    find('[data-zoom-out]').addEventListener('click',()=>stage.zoom(1/1.2));
    find('[data-reset]').addEventListener('click',()=>stage.reset());
    overview?.addEventListener('click',()=>stage.reset(true));
    const canvas=find('canvas');
    canvas.addEventListener('webglcontextlost',event=>{event.preventDefault();stop();root.dataset.ready='unavailable';status.hidden=false;status.textContent='3D rendering paused. Showing the recorded scene preview.';});
    canvas.addEventListener('webglcontextrestored',()=>{root.dataset.ready='true';status.hidden=true;update();});
    document.addEventListener('visibilitychange',()=>{if(document.hidden)stop();});
    if ('IntersectionObserver' in window) new IntersectionObserver(([e])=>{if(!e.isIntersecting)stop();}).observe(root);
    await go(start);root.dataset.ready='true';
  } catch(error) {
    stop();root.dataset.ready='unavailable';status.hidden=false;
    status.textContent='Showing the preview. Reload to retry interactive 3D.';
    console.error('RoboTwin 3D viewer:',error);
  }
}
