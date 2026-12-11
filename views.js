const comparison = document.querySelector('.compare');
const slider = comparison.querySelector('input');
slider.addEventListener('input', () => {
  comparison.style.setProperty('--split', slider.value + '%');
});

const views = [
  ['Table', 'table-real', 'table-sim'],
  ['Conveyor', 'rail-real', 'rail-sim'],
  ['Desk', 'desk-real', 'desk-sim'],
  ['Doorway', 'door-real', 'door-sim']
];
const gallery = document.querySelector('#views');
for (const [label, real, sim] of views) {
  const button = document.createElement('button');
  const thumbnail = new Image();
  thumbnail.src = real + '.webp';
  thumbnail.alt = '';
  button.append(thumbnail, label);
  button.setAttribute('aria-pressed', gallery.children.length === 0);
  button.addEventListener('click', () => {
    for (const option of gallery.children) {
      option.setAttribute('aria-pressed', option === button);
    }
    for (const [id, file] of [['real', real], ['sim', sim]]) {
      const image = document.getElementById(id);
      image.src = file + '.webp';
      image.alt = label + (id === 'real' ? ' photograph' : ' simulation');
    }
  });
  gallery.append(button);
}

if (!window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
  const observer = new IntersectionObserver(entries => {
    for (const entry of entries) {
      if (entry.isIntersecting) {
        entry.target.play().catch(() => {});
        observer.unobserve(entry.target);
      }
    }
  }, { threshold: 0.5 });
  document.querySelectorAll('video').forEach(video => observer.observe(video));
}

function choose(button) {
  for (const option of button.parentElement.children) {
    option.setAttribute('aria-pressed', option === button);
  }
}

for (const button of document.querySelectorAll('[data-start]')) {
  button.onclick = () => {
    choose(button);
    const index = Number(button.dataset.start);
    document.querySelectorAll('.trajectory figure').forEach((frame, i) => {
      frame.classList.toggle('past', i < index);
      frame.classList.toggle('restart', i === index);
    });
    document.querySelector('.track').style.marginLeft = index * 25 + '%';
  };
}
document.querySelector('[data-start="2"]').click();

for (const button of document.querySelectorAll('[data-copy]')) {
  button.onclick = () => {
    choose(button);
    const imitate = button.dataset.copy === 'yes';
    document.querySelector('#gate').textContent = imitate ? '→' : '×';
    document.querySelector('#loss').textContent = imitate ? 'Imitation loss on' : 'Imitation loss off';
  };
}

const prefix = document.querySelector('#prefix');
document.querySelector('.hint input').onchange = event => {
  prefix.hidden = !event.target.checked;
};

// A single video keeps the two views together through seeks and fullscreen.
const rollout = document.querySelector('#rollout');
const videoBase = new URL('.', rollout.src);
const mediaVersion = new URL(rollout.src).search;
for (const button of document.querySelectorAll('[data-task]')) {
  button.onclick = () => {
    const task = button.dataset.task;
    if (button.getAttribute('aria-pressed') === 'true') {
      rollout.currentTime = 0;
    } else {
      choose(button);
      rollout.poster = 'teacher-demos/' + task + '-poster.webp' + mediaVersion;
      rollout.src = new URL(task + '.mp4' + mediaVersion, videoBase).href;
      rollout.setAttribute('aria-label', button.innerText.replace(/\n/g,' '));
    }
    rollout.play().catch(() => {}); // Native controls remain available.
    if (rollout.getBoundingClientRect().top < 0) rollout.scrollIntoView({block:'start'});
  };
}
