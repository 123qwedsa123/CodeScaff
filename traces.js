function projectWorld(camera, [x,y,z=0]) {
  return camera.map(([a,b,c,d]) => a*x+b*y+c*z+d);
}

function training(data, floor, colors) {
  const steps = Object.entries(data.steps);
  const slider = document.querySelector('#step');
  const button = document.querySelector('#advance');
  const panels = document.querySelectorAll('.maps figure');
  const starts = data.starts.map(point => projectWorld(data.cams[0],point));
  const rate = bits => [...bits].filter(bit => bit === '1').length / bits.length;
  slider.max = steps.length-1;
  function paint(panel,bits) {
    const figure = panels[panel];
    figure.querySelector('output').value = (100*rate(bits)).toFixed(1)+'%';
    const canvas = figure.querySelector('canvas');
    const size = canvas.width = canvas.height = floor.width;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(floor,0,0);
    for (const success of [false,true]) {
      ctx.fillStyle = success ? colors[panel] : '#88959e';
      ctx.strokeStyle = '#10212a';
      ctx.lineWidth = 2;
      starts.forEach(([x,y],i) => {
        if ((bits[i] === '1') !== success) return;
        ctx.beginPath();
        ctx.arc(x*size,y*size,success ? 9 : 6,0,2*Math.PI);
        ctx.fill();
        ctx.stroke();
      });
    }
  }
  const curve = document.querySelector('#curve');
  const y = bits => 6 + 135*(1-rate(bits));
  const points = steps.map(([iteration,bits]) => [
    10+980*(iteration-steps[0][0])/(steps.at(-1)[0]-steps[0][0]), y(bits)
  ]);
  const baseline = y(data.program);
  curve.innerHTML = `<path d="M10 ${baseline}H990" stroke="#ffab61" stroke-width="3"/>
    <polyline points="${points.join(' ')}" fill="none" stroke="#55e7cf" stroke-width="4"/>
    <circle r="6" fill="white"/>`;
  function show() {
    curve.lastElementChild.setAttribute('transform','translate('+points[slider.value]+')');
    const [iteration,bits] = steps[slider.value];
    document.querySelector('#iteration').value = 'Iteration '+Number(iteration).toLocaleString('en-US');
    paint(1,bits);
  }
  let timer;
  function pause() {
    clearInterval(timer);
    timer = null;
    button.textContent = 'Play';
  }
  button.onclick = () => {
    if (timer) return pause();
    if (slider.value === slider.max) slider.value = 0;
    show();
    button.textContent = 'Pause';
    timer = setInterval(() => {
      slider.stepUp();
      show();
      if (slider.value === slider.max) pause();
    },850);
  };
  slider.oninput = () => { pause(); show(); };
  paint(0,data.program);
  slider.value = slider.max;
  show();
  if (!matchMedia('(prefers-reduced-motion: reduce)').matches) {
    const observer = new IntersectionObserver(entries => {
      if (!entries.some(entry => entry.isIntersecting)) return;
      observer.disconnect();
      if (!timer && slider.value === slider.max) button.click();
    },{threshold:.45});
    observer.observe(document.querySelector('.maps'));
  }
}

async function explore() {
  const response = await fetch('paths.json');
  if (!response.ok) throw new Error('Trajectory download failed');
  const runs = await response.json();
  const canvas = document.querySelector('#traces');
  const ctx = canvas.getContext('2d');
  const body = document.querySelector('#body');
  const subset = document.querySelector('#subset');
  const layout = document.querySelector('#layout');
  const single = document.querySelector('#single');
  const start = single.querySelector('input');
  const time = document.querySelector('#time');
  const play = document.querySelector('#play');
  const colors = ['#ffab61', '#55e7cf'];
  const data = await (await fetch('training.json')).json();
  const [floor,reach] = await Promise.all(['floor','reach'].map(async name => {
    const image = new Image();
    image.src = name+'.webp';
    await image.decode();
    return image;
  }));
  training(data,floor,colors);
  let scene = true;
  const names = ['Program', 'RL teacher'];
  const initialYaw = -0.65;
  const initialPitch = 0.55;
  let yaw = initialYaw;
  let pitch = initialPitch;
  let paths = [];
  let radius = 1;
  let zoom = 1;
  let animation = null;

  function outcomeAt(i) {
    const program = runs[0][i].won;
    const teacher = runs[1][i].won;
    if (program && teacher) return 'both';
    if (teacher) return 'gained';
    return program ? 'lost' : 'neither';
  }

  // Reuse the task gallery’s native video playback. One file keeps both trials in sync.
  const motion = document.querySelector('#motion');
  const version = new URL(motion.src).search;
  const picker = document.querySelector('#replay-start');
  const labels = document.querySelectorAll('#pair .legend strong');
  const count = runs[0].length;
  picker.replaceChildren(...runs[0].map((_,i) => new Option((i+1)+' / '+count,i+1)));
  function showPair(number,playPair) {
    picker.value = number;
    start.value = number;
    labels.forEach((label,method) => {
      const run = runs[method][number-1];
      label.textContent = names[method]+' · '+(run.won?'Success':'Failure')+' · '+run.seconds+' s';
    });
    const src = 'https://raw.githubusercontent.com/123qwedsa123/CodeScaff/media/replays/'+number+'.mp4'+version;
    if (motion.getAttribute('src') !== src) motion.src = src;
    if (playPair) {
      motion.currentTime = 0;
      motion.play().catch(() => {});
    }
  }
  showPair(start.value,false);
  picker.onchange = () => {
    showPair(picker.value,true);
    if (subset.value === 'single') selectPaths();
  };

  function chooseStarts(group) {
    subset.value = group;
    pause();
    time.value = time.max;
    selectPaths();
    if (group === 'single') {
      showPair(start.value,true);
      document.querySelector('#pair').scrollIntoView({block:'start'});
      return;
    }
    canvas.scrollIntoView({block:'center'});
    play.click();
  }

  const map = document.querySelector('#map');
  const extent = Math.max(...runs[0].flatMap(run => run.start.map(Math.abs))) * 1.1;
  runs[0].forEach((run,i) => {
    const dot = document.createElement('button');
    dot.dataset.group = outcomeAt(i);
    dot.style.left = (50 + 50 * run.start[0] / extent) + '%';
    dot.style.top = (50 - 50 * run.start[1] / extent) + '%';
    const result = {both:'both succeed',gained:'RL only',lost:'program only',neither:'neither succeeds'};
    dot.title = 'Start ' + (i+1) + ' · ' + result[dot.dataset.group];
    dot.setAttribute('aria-label',dot.title);
    dot.onclick = () => {
      start.value = i+1;
      chooseStarts('single');
    };
    map.append(dot);
  });
  document.querySelectorAll('.outcomes button').forEach(button => {
    button.onclick = () => chooseStarts(button.dataset.group);
  });
  document.querySelector('#all').onclick = () => chooseStarts('all');

  function selectPaths() {
    single.hidden = subset.value !== 'single';
    single.querySelector('output').value = start.value;
    const indices = {hands:[2,3], bar:[0], pin:[1]}[body.value];
    paths = [];
    radius = 0;
    for (let i = 0; i < runs[0].length; i++) {
      const outcome = outcomeAt(i);
      const selected = subset.value === 'single' ? i === Number(start.value)-1 :
        subset.value === 'all' || subset.value === outcome;
      map.children[i+1].classList.toggle('dim',!selected);
      if (!selected) continue;
      runs.forEach((group, method) => {
        for (const index of indices) {
          const points = group[i].points.map(frame => frame[index]);
          for (const point of points) radius = Math.max(radius, Math.hypot(...point));
          const offset = data.offsets[method][i];
          const world = points.map(point => projectWorld(data.cams[1],
            point.map((value,k) => (value+offset[k])/1000)));
          paths.push({method, points, world});
        }
      });
    }
    // Keep both panels at the same magnification and leave room for the labels.
    const extent = paths.reduce((limit,path) => path.world.reduce(
      (r,[x,y]) => Math.max(r,Math.abs(x-.5),Math.abs(y-.5)),limit),0);
    zoom = single.hidden ? 1 : Math.min(1.65,.35/extent);
    draw();
  }

  function draw() {
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    const ratio = window.devicePixelRatio || 1;
    if (canvas.width !== Math.round(width * ratio) || canvas.height !== Math.round(height * ratio)) {
      canvas.width = Math.round(width * ratio);
      canvas.height = Math.round(height * ratio);
    }
    ctx.setTransform(ratio,0,0,ratio,0,0);
    ctx.clearRect(0,0,width,height);
    const split = layout.value === 'split';
    const stacked = split && width < 620;
    canvas.classList.toggle('stacked',stacked);
    if (canvas.clientHeight !== height) return draw();
    const w = split && !stacked ? width / 2 : width;
    const h = stacked ? height / 2 : height;
    const scale = Math.min(w * .46, h * .49) / Math.max(radius, 100);
    const fraction = Number(time.value) / Number(time.max);
    document.querySelector('#percent').value = Math.round(fraction * 100) + '%';
    const c = Math.cos(yaw), s = Math.sin(yaw);
    const tilt = Math.sin(pitch), up = Math.cos(pitch);
    function project([x,y,z]) {
      return [(x*c-y*s)*scale, ((x*s+y*c)*tilt-z*up)*scale];
    }
    for (let panel=0; panel<(split ? 2 : 1); panel++) {
      ctx.save();
      ctx.translate(stacked ? 0 : panel*w, stacked ? panel*h : 0);
      ctx.beginPath();
      ctx.rect(0,0,w,h);
      ctx.clip();
      const size = Math.min(w,h) * zoom;
      if (scene) {
        ctx.drawImage(reach,(w-size)/2,(h-size)/2,size,size);
        ctx.fillStyle = '#10212abd';
        ctx.fillRect(0,0,w,single.hidden || split ? 36 : 58);
      }
      ctx.font = '600 15px system-ui';
      ctx.fillStyle = split ? colors[panel] : '#fff';
      if (single.hidden) ctx.fillText(split ? names[panel] : 'Both policies',18,26);
      if (!single.hidden) {
        names.forEach((name,method) => {
          if (split && method !== panel) return;
          const run = runs[method][Number(start.value)-1];
          ctx.fillStyle = colors[method];
          ctx.fillText(name+' · '+(run.won?'success':'failure')+' · '+run.seconds+' s',18,26+(split?0:method*21));
        });
      }
      if (!scene) {
        const spacing = radius > 800 ? 250 : 100;
        ctx.font = '12px system-ui';
        ctx.fillStyle = '#bdced5';
        ctx.fillText('Grid '+spacing/10+' cm',18,h-14);
        ctx.translate(w/2,h*.55);
        ctx.strokeStyle = '#304352';
        ctx.lineWidth = 1;
        ctx.beginPath();
        const extent = Math.ceil(radius*.75/spacing)*spacing;
        for (let t=-extent;t<=extent;t+=spacing) {
          ctx.moveTo(...project([t,-extent,0]));
          ctx.lineTo(...project([t,extent,0]));
          ctx.moveTo(...project([-extent,t,0]));
          ctx.lineTo(...project([extent,t,0]));
        }
        ctx.stroke();
      }
      ctx.lineJoin = 'round';
      for (const {method,points,world} of paths) {
        if (split && method !== panel) continue;
        const pixel = j => scene
          ? [(w-size)/2+size*world[j][0],(h-size)/2+size*world[j][1]]
          : project(points[j]);
        const last = Math.round(fraction*(points.length-1));
        ctx.strokeStyle = ctx.fillStyle = colors[method];
        ctx.globalAlpha = paths.length > 20 ? .29 : .95;
        ctx.lineWidth = paths.length > 20 ? 1.35 : 2.8;
        ctx.beginPath();
        for (let j=0;j<=last;j++) ctx.lineTo(...pixel(j));
        ctx.stroke();
        ctx.globalAlpha = paths.length > 20 ? .62 : 1;
        ctx.beginPath();
        ctx.arc(...pixel(last),paths.length > 20 ? 2 : 5,0,2*Math.PI);
        ctx.fill();
      }
      ctx.restore();
    }
  }
  function pause() {
    cancelAnimationFrame(animation);
    animation = null;
    play.textContent = 'Play';
  }
  play.onclick = () => {
    if (animation !== null) return pause();
    if (time.value === time.max) time.value = 0;
    const duration = 9000;
    const begin = performance.now() - duration * time.value / time.max;
    play.textContent = 'Pause';
    function tick(now) {
      time.value = time.max * (now-begin) / duration;
      draw();
      if (time.value === time.max) pause();
      else animation = requestAnimationFrame(tick);
    }
    animation = requestAnimationFrame(tick);
  };
  time.oninput = () => { pause(); draw(); };
  for (const control of [body,subset,start]) control.oninput = selectPaths;
  start.onchange = () => showPair(start.value,false);
  layout.onchange = draw;
  document.querySelector('#reset').onclick = () => {
    scene = true;
    yaw = initialYaw;
    pitch = initialPitch;
    draw();
  };
  function rotate(dx,dy) {
    scene = false;
    yaw += dx;
    pitch = Math.max(-Math.PI/2,Math.min(Math.PI/2,pitch+dy));
    draw();
  }
  canvas.onpointerdown = event => canvas.setPointerCapture(event.pointerId);
  canvas.onpointermove = event => {
    if (canvas.hasPointerCapture(event.pointerId)) rotate(event.movementX*.01,event.movementY*.01);
  };
  canvas.onkeydown = event => {
    const direction = {ArrowLeft:[-.1,0],ArrowRight:[.1,0],ArrowUp:[0,.1],ArrowDown:[0,-.1]}[event.key];
    if (direction) { event.preventDefault(); rotate(...direction); }
  };
  selectPaths();
  new ResizeObserver(draw).observe(canvas);
  if (!matchMedia('(prefers-reduced-motion: reduce)').matches) {
    const observer = new IntersectionObserver(entries => {
      if (!entries.some(entry => entry.isIntersecting)) return;
      observer.disconnect();
      if (animation === null && time.value === time.max) play.click();
    }, {threshold:0.35});
    observer.observe(canvas);
  }
}
explore().catch(error => {
  document.querySelector('#trace-note').textContent = 'Could not display trajectories. Reload to retry.';
  console.error(error);
});
