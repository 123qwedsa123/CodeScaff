// Reuse the site's task names, pressed-button controls and visibility-driven playback (views.js).
(() => {
  const root = document.querySelector('#rollouts');
  const wall = root.querySelector('.trial-wall');
  const preview = root.querySelector('.trial-preview');
  const player = preview.querySelector('video');
  const switches = root.querySelectorAll('button[data-camera]');
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  const tasks = ['ring','plug','insertion','crate_flip','hook','carry','drawer','knob','microwave','stow'];
  let active, pinned = false, timer;
  // Keep the original replay available while the release video loads or stalls.
  let pending, hd;
  function resetHD() {
    clearTimeout(pending);
    preview.classList.remove('show-hd');
    if (!hd) return;
    const old = hd;
    hd = null;
    old.onloadedmetadata = old.onplaying = old.onwaiting = old.onerror = null;
    old.pause();
    old.removeAttribute('src');
    old.load();
    old.remove();
  }
  function loadHD(cell) {
    if (active !== cell) return;
    const video = document.createElement('video');
    hd = video;
    video.className = 'hd-replay';
    video.loop = video.muted = video.playsInline = true;
    video.onloadedmetadata = () => {
      if (hd !== video) return;
      video.currentTime = player.currentTime % video.duration;
      video.play().catch(() => { if (hd === video) resetHD(); });
    };
    video.onplaying = () => {
      if (hd !== video) return;
      preview.classList.add('show-hd');
      player.pause();
    };
    video.onwaiting = () => {
      if (hd !== video || !preview.classList.contains('show-hd')) return;
      player.currentTime = video.currentTime;
      player.play().catch(() => {});
      preview.classList.remove('show-hd');
    };
    video.onerror = () => {
      if (hd !== video) return;
      if (Number.isFinite(video.currentTime) && player.paused) player.currentTime = video.currentTime;
      resetHD();
      player.play().catch(() => {});
    };
    player.parentElement.append(video);
    video.src = cell.dataset.hd;
  }
  const visible = new IntersectionObserver(entries => {
    for (const {target, isIntersecting} of entries) {
      if (isIntersecting && !reduced.matches) {
        if (!target.hasAttribute('src')) target.src = target.dataset.src;
        target.play().catch(() => {});
      } else target.pause();
    }
  });
  function hide() {
    resetHD();
    clearTimeout(timer);
    active?.classList.remove('active');
    active = null;
    pinned = false;
    preview.hidden = true;
    player.pause();
  }
  function place() {
    if (!active) return;
    const box = root.getBoundingClientRect(), cell = active.getBoundingClientRect();
    const width = preview.offsetWidth, height = preview.offsetHeight;
    const left = cell.left + cell.width / 2 < innerWidth / 2 ? box.width - width : 0;
    const top = Math.max(root.querySelector('.wall-tools').getBoundingClientRect().bottom + 6,
      Math.min(cell.top - height / 2, innerHeight - height - 8));
    preview.style.left = left + 'px';
    preview.style.top = (top - box.top) + 'px';
  }
  function show(cell, lock) {
    clearTimeout(timer);
    pinned = lock;
    if (active !== cell) {
      resetHD();
      pending = setTimeout(() => loadHD(cell), 300);
      active?.classList.remove('active');
      active = cell;
      cell.classList.add('active');
      preview.querySelector('strong').textContent = cell.getAttribute('aria-label');
      player.src = cell.dataset.src;
      preview.hidden = false;
      player.play().catch(() => {});
    }
    place();
  }
  for (const button of switches) button.onclick = () => {
    root.dataset.camera = button.dataset.camera;
    switches.forEach(b => b.setAttribute('aria-pressed', String(b === button)));
    // Both views share a video frame, so changing the crop never reloads or seeks.
  };
  for (const task of tasks) {
    const slug = task === 'insertion' ? 'insert' : task;
    const name = document.querySelector('[data-task="' + slug + '"]').textContent.split('(')[0].trim();
    const group = document.createElement('article');
    group.innerHTML = '<h3></h3><div class="trial-crop"><video muted loop playsinline preload="none" aria-hidden="true"></video><div class="trial-cells"></div></div>';
    group.querySelector('h3').textContent = name;
    const video = group.querySelector('video'), cells = group.querySelector('.trial-cells');
    const base = 'rollouts/' + task + '/';
    video.poster = base + 'grid.webp';
    video.dataset.src = 'https://raw.githubusercontent.com/123qwedsa123/CodeScaff/media/' + base + 'grid.mp4?v=realtime';
    for (let i = 0; i < 64; i++) {
      const cell = document.createElement('button');
      cell.setAttribute('aria-label', name + ' · ' + (i + 1) + ' / 64');
      cell.dataset.src = 'https://raw.githubusercontent.com/123qwedsa123/CodeScaff/media/' + base + i + '.mp4?v=realtime';
      cell.dataset.hd = 'https://github.com/123qwedsa123/CodeScaff/releases/download/rollouts-native-hd-v1/' + task + '-' + i + '.mp4';
      cell.tabIndex = i === 0 ? 0 : -1;
      cell.onpointerenter = e => {
        if (e.pointerType !== 'mouse' || pinned) return;
        clearTimeout(timer);
        timer = setTimeout(() => show(cell, false), 85);
      };
      cell.onpointerleave = () => clearTimeout(timer);
      cell.onclick = () => active === cell && pinned ? hide() : show(cell, true);
      cell.onkeydown = e => {
        const delta = {ArrowUp:-8,ArrowDown:8,ArrowLeft:-1,ArrowRight:1}[e.key];
        if (!delta) return;
        e.preventDefault();
        const next = cells.children[i + delta];
        if (next) { cell.tabIndex = -1; next.tabIndex = 0; next.focus(); show(next,true); }
      };
      cells.append(cell);
    }
    wall.append(group);
    visible.observe(video);
  }
  wall.onpointerleave = e => { if (!pinned && e.pointerType === 'mouse') hide(); };
  preview.querySelector('button').onclick = hide;
  player.onerror = () => { if (active) preview.querySelector('strong').textContent = 'Replay unavailable. Try again.'; };
  document.addEventListener('pointerdown', e => { if (!root.contains(e.target)) hide(); });
  document.addEventListener('keydown', e => { if (e.key === 'Escape') hide(); });
  addEventListener('resize', place);
  addEventListener('scroll', () => {
    if (!active) return;
    const r = root.getBoundingClientRect();
    if (r.bottom < 0 || r.top > innerHeight) hide(); else place();
  }, {passive:true});
})();
