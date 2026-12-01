(() => {
  const stage = document.getElementById('opening-stage');
  if (!stage) return;
  const opening = stage.closest('.opening');
  const light = stage.querySelector('.opening-light');
  const dark = stage.querySelector('.opening-dark');
  const language = document.getElementById('opening-language');
  const examples = stage.querySelectorAll('.opening-example');
  let position;
  let activePointer = null;

  function setExample(value) {
    for (const select of examples) {
      select.value = value;
      const option = select.selectedOptions[0];
      const figure = select.closest('figure');
      const image = figure.querySelector('img');
      image.alt = option.dataset.alt;
      image.src = option.dataset.src;
      figure.querySelector('.forecast').textContent = option.dataset.count;
    }
  }

  for (const select of examples) {
    select.addEventListener('change', () => setExample(select.value));
    select.hidden = false;
    select.disabled = dark.contains(select);
    select.closest('figcaption').querySelector('.opening-case').hidden = true;
  }

  function draw() {
    opening.toggleAttribute('data-reveal', Boolean(position));
    if (position) {
      opening.style.setProperty('--opening-x', position.x * 100 + '%');
      opening.style.setProperty('--opening-y', position.y * 100 + '%');
    }
  }

  function moveTo(x, y) {
    position = {x: Math.max(0, Math.min(1, x)), y: Math.max(0, Math.min(1, y))};
    draw();
  }

  function follow(event) {
    const bounds = stage.getBoundingClientRect();
    moveTo((event.clientX - bounds.left) / bounds.width, (event.clientY - bounds.top) / bounds.height);
  }

  stage.addEventListener('pointerdown', event => {
    if (event.target.closest('select')) return;
    if (!event.isPrimary || event.button !== 0 || opening.dataset.language === 'zh') return;
    activePointer = event.pointerId;
    stage.setPointerCapture(event.pointerId);
    follow(event);
  });
  stage.addEventListener('pointermove', event => {
    if (event.target.closest('select')) {
      position = null;
      draw();
      return;
    }
    if (opening.dataset.language === 'zh' || !event.isPrimary) return;
    if (event.pointerType === 'mouse' || activePointer === event.pointerId) follow(event);
  });
  const release = event => {
    if (event.pointerId === activePointer) activePointer = null;
  };
  stage.addEventListener('pointerup', release);
  stage.addEventListener('pointercancel', release);
  stage.addEventListener('lostpointercapture', release);
  stage.addEventListener('pointerleave', event => {
    if (event.pointerType === 'mouse' && activePointer === null) {
      position = null;
      draw();
    }
  });
  stage.addEventListener('blur', () => {
    position = null;
    draw();
  });

  const directions = {ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1]};
  stage.addEventListener('keydown', event => {
    if (event.target.closest('select')) return;
    if (opening.dataset.language === 'zh') return;
    if (event.key === 'Home') {
      event.preventDefault();
      position = null;
      draw();
      return;
    }
    const dir = directions[event.key];
    if (!dir) return;
    event.preventDefault();
    const {x, y} = position || {x: .5, y: .5};
    moveTo(x + dir[0] * .05, y + dir[1] * .08);
  });

  language.addEventListener('click', () => {
    const chinese = opening.dataset.language === 'en';
    opening.dataset.language = chinese ? 'zh' : 'en';
    language.setAttribute('aria-pressed', String(chinese));
    language.setAttribute('aria-label', chinese ? '切换至英文圆窗模式' : 'Show the full Chinese translation');
    light.setAttribute('aria-hidden', String(chinese));
    dark.setAttribute('aria-hidden', String(!chinese));
    for (const select of examples) select.disabled = chinese !== dark.contains(select);
    position = null;
    draw();
  });

  language.hidden = false;
  draw();
})();
