(() => {
  const stage = document.getElementById('opening-stage');
  if (!stage) return;
  const opening = stage.closest('.opening');
  const light = stage.querySelector('.opening-light');
  const dark = stage.querySelector('.opening-dark');
  const question = light.querySelector('.opening-question');
  const artwork = light.querySelector('.opening-art');
  const handle = stage.querySelector('.opening-handle');
  const language = document.getElementById('opening-language');
  let position;
  let activePointer = null;

  function draw() {
    const bounds = stage.getBoundingClientRect();
    let x, y;
    if (position) {
      x = position.x * bounds.width;
      y = position.y * bounds.height;
    } else if (window.matchMedia('(max-width: 520px)').matches) {
      const art = artwork.getBoundingClientRect();
      x = art.left - bounds.left + art.width * .46;
      y = art.top - bounds.top + art.height * .46;
    } else {
      x = question.getBoundingClientRect().left - bounds.left - handle.offsetWidth * .265;
      y = bounds.height * .59;
    }
    opening.style.setProperty('--opening-x', x + 'px');
    opening.style.setProperty('--opening-y', y + 'px');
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
    if (!event.isPrimary || event.button !== 0 || opening.dataset.language === 'zh') return;
    activePointer = event.pointerId;
    stage.setPointerCapture(event.pointerId);
    follow(event);
  });
  stage.addEventListener('pointermove', event => {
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

  const directions = {ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1]};
  stage.addEventListener('keydown', event => {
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
    const bounds = stage.getBoundingClientRect();
    const x = parseFloat(opening.style.getPropertyValue('--opening-x')) / bounds.width;
    const y = parseFloat(opening.style.getPropertyValue('--opening-y')) / bounds.height;
    moveTo(x + dir[0] * .05, y + dir[1] * .08);
  });

  language.addEventListener('click', () => {
    const chinese = opening.dataset.language === 'en';
    opening.dataset.language = chinese ? 'zh' : 'en';
    language.setAttribute('aria-pressed', String(chinese));
    language.setAttribute('aria-label', chinese ? '切换至英文圆窗模式' : 'Show the full Chinese translation');
    light.setAttribute('aria-hidden', String(chinese));
    dark.setAttribute('aria-hidden', String(!chinese));
    position = null;
    draw();
  });

  opening.dataset.active = '';
  language.hidden = false;
  draw();
  if ('ResizeObserver' in window) new ResizeObserver(draw).observe(stage);
  else window.addEventListener('resize', draw);
})();
