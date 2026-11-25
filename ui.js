/* Local, dependency-free presentation controls. Scientific text is owned by HTML. */
(() => {
  'use strict';
  const $ = (id) => document.getElementById(id);
  const clamp = (value, min, max) => Math.min(max, Math.max(min, value));
  const reduced = window.matchMedia('(prefers-reduced-motion: reduce)');
  const dialogs = [$('film-dialog'), $('figure-dialog')].filter(Boolean);
  const returnFocus = new WeakMap();
  const anyDialogOpen = () => dialogs.some((dialog) => dialog.open);

  // Load the 3D scene when the viewer approaches the viewport.
  const lab = $('motion-lab');
  if (lab) {
    const loadLab = () => import('./robotwin-lab/view.js?v=trail-15')
      .then(module => module.mountLab(lab))
      .catch(() => { $('lab-status').textContent = 'The demonstration could not load. Reload to try again.'; });
    if ('IntersectionObserver' in window) {
      const observer = new IntersectionObserver(entries => {
        if (entries.some(entry => entry.isIntersecting)) {
          observer.disconnect();
          loadLab();
        }
      }, {rootMargin: '500px'});
      observer.observe(lab);
    } else {
      loadLab();
    }
  }

  // Playback intent persists when the hero leaves the screen or a dialog opens.
  const hero = $('hero-video'), heroToggle = $('hero-toggle');
  const filmDialog = $('film-dialog'), film = $('dialog-film');
  if (window.matchMedia('(max-width: 700px)').matches) {
    const openFilm = document.querySelector('[data-open-film]');
    const mobileSource = hero?.querySelector('source[media]');
    if (openFilm && mobileSource) openFilm.href = mobileSource.src;
    if (hero?.dataset.mobilePoster) hero.poster = hero.dataset.mobilePoster;
  }
  let heroVisible = true, userPaused = false, explicitlyPlaying = false;
  let heroFailed = false, playPending = false;
  const heroAllowed = () => hero && !heroFailed && heroVisible && !document.hidden &&
    !anyDialogOpen() && !userPaused && (!reduced.matches || explicitlyPlaying);
  const filmModes = {
    dense: 'stack-bowls-dense-flow',
    sparse: 'stack-bowls-sparse-flow'
  };
  const mobileFilm = window.matchMedia('(max-width: 700px)');
  let filmDensity = 'dense', filmSamples = 1, modalWantsPlay = false;
  let deferredHeroTime = null;
  const pendingPosition = new WeakMap();
  const positionOf = video => (video === hero ? deferredHeroTime : null) ?? pendingPosition.get(video) ?? video.currentTime;
  function selectedFilmStem() {
    const name = filmSamples === 100 ? 'stack-bowls-full-sequence' : filmModes[filmDensity];
    return './media/' + name + (mobileFilm.matches ? '-mobile' : '');
  }
  function filmURL(stem) { return stem + '.mp4?v=rgb-17'; }
  function seekFilm(video, time) {
    if (video.readyState < HTMLMediaElement.HAVE_METADATA) pendingPosition.set(video, time);
    else {
      pendingPosition.delete(video);
      const target = Math.min(time, video.duration);
      if (Math.abs(video.currentTime - target) > .01) video.currentTime = target;
    }
  }
  function selectFilmSource(video, at) {
    if (video === hero) deferredHeroTime = null;
    const stem = selectedFilmStem();
    const url = new URL(filmURL(stem), document.baseURI).href;
    video.poster = stem + '.jpg?v=rgb-17';
    video.preload = 'auto';
    if ((video.getAttribute('src') ? video.src : video.currentSrc) === url) {
      seekFilm(video, at);
    } else {
      pendingPosition.set(video, at);
      // Assigning src starts a single media load. A second load() aborts it.
      video.src = url;
    }
  }
  for (const video of [hero, film]) {
    video?.addEventListener('loadedmetadata', () => {
      if (pendingPosition.has(video)) seekFilm(video, pendingPosition.get(video));
      if (video === film && filmDialog.open && modalWantsPlay) film.play().catch(() => {});
      if (video === hero) syncHero();
    });
  }
  function switchFilm(mode, samples = 1, changeSize = false) {
    if (!hero || !film || !filmModes[mode] || (!changeSize && mode === filmDensity && samples === filmSamples)) return;
    const active = filmDialog.open ? film : hero;
    const at = positionOf(active);
    modalWantsPlay = filmDialog.open && (!active.paused || (pendingPosition.has(active) && modalWantsPlay));
    filmDensity = mode;
    filmSamples = mode === 'dense' ? 1 : samples;
    const stem = selectedFilmStem();
    document.querySelectorAll('[data-film-density]').forEach(b => b.setAttribute('aria-pressed',String(b.dataset.filmDensity === mode)));
    document.querySelectorAll('[data-film-samples]').forEach(select => {
      select.closest('label').hidden = mode !== 'sparse';
      select.value = String(filmSamples);
    });
    $('film-mode-note').hidden = mode !== 'sparse';
    document.querySelector('[data-open-film]').href = filmURL(stem);
    hero.closest('figure').dataset.density = mode;
    heroFailed = false;
    $('hero-error').hidden = true;
    active.pause();
    if (changeSize && active === hero && !heroVisible) {
      deferredHeroTime = at;
      hero.poster = stem + '.jpg?v=rgb-17';
      hero.preload = 'none';
    } else selectFilmSource(active, at);
    updateHeroButton();
  }
  document.querySelectorAll('[data-film-density]').forEach(b => b.addEventListener('click', () => { if (b.dataset.filmDensity !== filmDensity) switchFilm(b.dataset.filmDensity); }));
  document.querySelectorAll('[data-film-samples]').forEach(select => select.addEventListener('change', () => switchFilm('sparse', Number(select.value))));
  mobileFilm.addEventListener('change', () => switchFilm(filmDensity, filmSamples, true));
  function updateHeroButton() {
    if (!hero || !heroToggle) return;
    const playing = !hero.paused && !hero.ended;
    const label = heroToggle.querySelector('.toggle-label, [data-label]');
    const symbol = heroToggle.querySelector('.toggle-symbol');
    if (label) label.textContent = playing ? 'Pause' : 'Play';
    else if (!heroToggle.querySelector('svg')) heroToggle.textContent = playing ? 'Pause' : 'Play';
    if (symbol) symbol.textContent = playing ? 'Ⅱ' : '▶';
    heroToggle.setAttribute('aria-label', playing ? 'Pause video' : 'Play video');
    heroToggle.dataset.playing = String(playing);
    heroToggle.disabled = heroFailed;
  }
  function syncHero() {
    if (!hero) return;
    if (deferredHeroTime !== null && heroVisible && !document.hidden && !anyDialogOpen()) {
      selectFilmSource(hero, deferredHeroTime);
    }
    if (!heroAllowed()) hero.pause();
    else if (hero.paused && !playPending) {
      playPending = true;
      Promise.resolve(hero.play()).catch(() => {}).finally(() => {
        playPending = false;
        if (!heroAllowed()) hero.pause();
        updateHeroButton();
      });
    }
    updateHeroButton();
  }
  if (hero) {
    const rect = hero.getBoundingClientRect();
    heroVisible = rect.height > 0 && rect.bottom > 0 && rect.top < window.innerHeight;
    hero.addEventListener('play', () => {
      if (!heroAllowed()) hero.pause();
      updateHeroButton();
    });
    hero.addEventListener('pause', updateHeroButton);
    hero.addEventListener('ended', () => {
      userPaused = true;
      updateHeroButton();
    });
    const showError = () => {
      heroFailed = true;
      if ($('hero-error')) $('hero-error').hidden = false;
      updateHeroButton();
    };
    hero.addEventListener('error', showError);
    hero.querySelector('source:last-of-type')?.addEventListener('error', showError);
    heroToggle?.addEventListener('click', () => {
      userPaused = !hero.paused;
      explicitlyPlaying = !userPaused;
      syncHero();
    });
    if ('IntersectionObserver' in window) {
      if (!navigator.connection?.saveData) {
        const prepare = new IntersectionObserver(([entry]) => {
          if (!entry.isIntersecting) return;
          if (hero.preload === 'none') hero.preload = 'metadata';
          prepare.disconnect();
        }, {rootMargin:'220px 0px'});
        prepare.observe(hero);
      }
      new IntersectionObserver(([entry]) => {
        heroVisible = entry.isIntersecting;
        syncHero();
      }, {threshold: 0.1}).observe(hero);
    }
    document.addEventListener('visibilitychange', syncHero);
    syncHero();
  }

  function updateModalState() {
    document.body.classList.toggle('modal-open', anyDialogOpen());
    syncHero();
  }
  function openDialog(dialog, trigger) {
    if (!dialog || typeof dialog.showModal !== 'function') return false;
    if (!dialog.open) {
      returnFocus.set(dialog, trigger || document.activeElement);
      dialog.showModal();
    }
    updateModalState();
    return true;
  }
  function wireDialog(dialog, closeButton, onClose) {
    if (!dialog) return;
    closeButton?.addEventListener('click', () => dialog.close());
    let startedOutside = false;
    const outside = (event) => {
      const box = dialog.getBoundingClientRect();
      return event.clientX < box.left || event.clientX > box.right ||
        event.clientY < box.top || event.clientY > box.bottom;
    };
    dialog.addEventListener('pointerdown', (event) => {
      startedOutside = event.target === dialog && outside(event);
    });
    dialog.addEventListener('click', (event) => {
      if (event.target === dialog && startedOutside && outside(event)) dialog.close();
      startedOutside = false;
    });
    dialog.addEventListener('close', () => {
      onClose?.();
      updateModalState();
      const target = returnFocus.get(dialog);
      requestAnimationFrame(() => {
        if (!anyDialogOpen() && target?.isConnected) target.focus({preventScroll: true});
      });
    });
  }
  wireDialog(filmDialog, $('close-film'), () => {
    if (film && hero) {
      if (film.ended) userPaused = true;
      selectFilmSource(hero, positionOf(film));
    }
    modalWantsPlay = false;
    film?.pause();
    if (film) film.preload = 'none';
  });
  document.querySelectorAll('[data-open-film]').forEach((trigger) => {
    trigger.addEventListener('click', (event) => {
      if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
      const wasPlaying = hero && (!hero.paused || (pendingPosition.has(hero) && heroAllowed()));
      if (openDialog(filmDialog, trigger)) {
        event.preventDefault();
        if (film && hero) {
          modalWantsPlay = wasPlaying;
          selectFilmSource(film, positionOf(hero));
          if (wasPlaying) film.play().catch(() => {});
        }
      }
    });
  });

  // Native dialog retains Escape and focus trapping; this adds actual image zoom.
  const figureDialog = $('figure-dialog'), figureImage = $('dialog-image');
  const viewport = $('image-viewport');
  let resetFigure = () => {};
  wireDialog(figureDialog, $('close-figure'), () => resetFigure());
  if (figureDialog && figureImage && viewport) {
    const state = {scale: 1, x: 0, y: 0, width: 1, height: 1, ready: false};
    let detailRegion = null;
    let fittedWidth = 0, fittedHeight = 0;
    const pointers = new Map();
    let pinch = null, moved = false, wasPinching = false, lastTap = null, lastTouchTime = -Infinity;
    const zoomIn = $('figure-zoom-in'), zoomOut = $('figure-zoom-out'), zoomOutput = $('figure-zoom');
    const message = document.createElement('p');
    message.className = 'figure-load-message';
    message.hidden = true;
    message.setAttribute('role', 'status');
    viewport.appendChild(message);
    viewport.tabIndex = 0;
    viewport.style.touchAction = 'none';
    viewport.style.overflow = 'hidden';
    if (getComputedStyle(viewport).position === 'static') viewport.style.position = 'relative';
    if (!viewport.hasAttribute('aria-label')) viewport.setAttribute('aria-label',
      'Figure viewer. Use plus and minus to zoom, arrow keys to pan, and zero to fit.');
    figureImage.draggable = false;
    Object.assign(figureImage.style, {position: 'absolute', left: '50%', top: '50%',
      maxWidth: 'none', maxHeight: 'none', transformOrigin: 'center', userSelect: 'none', pointerEvents: 'none'});
    function renderImage() {
      const maxX = Math.max(0, (state.width * state.scale - viewport.clientWidth) / 2 + 20);
      const maxY = Math.max(0, (state.height * state.scale - viewport.clientHeight) / 2 + 20);
      state.x = clamp(state.x, -maxX, maxX);
      state.y = clamp(state.y, -maxY, maxY);
      figureImage.style.width = `${state.width}px`;
      figureImage.style.height = `${state.height}px`;
      figureImage.style.transform = `translate(-50%, -50%) translate(${state.x}px, ${state.y}px) scale(${state.scale})`;
      viewport.style.cursor = state.scale > 1 ? (pointers.size ? 'grabbing' : 'grab') : 'zoom-in';
      if (zoomOutput) zoomOutput.textContent = `${Math.round(state.scale * 100)}%`;
      if (zoomIn) zoomIn.disabled = !state.ready || state.scale >= 8 - 0.001;
      if (zoomOut) zoomOut.disabled = !state.ready || state.scale <= 1 + 0.001;
    }
    function fitImage() {
      if (!figureDialog.open || !figureImage.naturalWidth || !figureImage.naturalHeight) return;
      fittedWidth = viewport.clientWidth;
      fittedHeight = viewport.clientHeight;
      const width = Math.max(1, fittedWidth - 40), height = Math.max(1, fittedHeight - 40);
      const ratio = Math.min(1, width / figureImage.naturalWidth, height / figureImage.naturalHeight);
      state.width = figureImage.naturalWidth * ratio;
      state.height = figureImage.naturalHeight * ratio;
      state.scale = 1; state.x = 0; state.y = 0; state.ready = true;
      if (detailRegion) {
        // Each coordinate is a fraction of the original figure, independent of screen size.
        const [left, top, regionWidth, regionHeight] = detailRegion;
        state.scale = clamp(Math.min(width / (regionWidth * state.width),
          height / (regionHeight * state.height)), 1, 8);
        state.x = (0.5 - left - regionWidth / 2) * state.width * state.scale;
        state.y = (0.5 - top - regionHeight / 2) * state.height * state.scale;
      }
      figureImage.style.visibility = 'visible';
      viewport.setAttribute('aria-busy', 'false');
      message.hidden = true;
      renderImage();
    }
    function showWholeFigure() {
      detailRegion = null;
      fitImage();
    }
    function localPoint(clientX, clientY) {
      const box = viewport.getBoundingClientRect();
      return {x: clientX - box.left - box.width / 2, y: clientY - box.top - box.height / 2};
    }
    function zoomTo(scale, clientX, clientY) {
      if (!state.ready) return;
      const next = clamp(scale, 1, 8), ratio = next / state.scale;
      const point = Number.isFinite(clientX) ? localPoint(clientX, clientY) : {x: 0, y: 0};
      state.x = point.x - (point.x - state.x) * ratio;
      state.y = point.y - (point.y - state.y) * ratio;
      state.scale = next;
      renderImage();
    }
    function startPinch() {
      const [a, b] = Array.from(pointers.values());
      const center = localPoint((a.x + b.x) / 2, (a.y + b.y) / 2);
      pinch = {distance: Math.max(1, Math.hypot(a.x - b.x, a.y - b.y)),
        scale: state.scale, x: state.x, y: state.y, center};
      wasPinching = true; moved = true; lastTap = null;
    }
    resetFigure = () => {
      pointers.clear(); pinch = null; lastTap = null;
      state.scale = 1; state.x = 0; state.y = 0;
      renderImage();
    };
    function fitNewImage() {
      if (!state.ready && figureImage.complete) fitImage();
    }
    figureImage.addEventListener('load', fitNewImage);
    figureImage.addEventListener('error', () => {
      state.ready = false;
      figureImage.style.visibility = 'hidden';
      viewport.setAttribute('aria-busy', 'false');
      message.textContent = 'The image could not be loaded. Open the original PDF below.';
      message.hidden = false;
      renderImage();
    });
    document.querySelectorAll('[data-figure]').forEach((trigger) => {
      trigger.addEventListener('click', (event) => {
        if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey || event.button > 0) return;
        if (!openDialog(figureDialog, trigger)) return;
        event.preventDefault();
        resetFigure(); state.ready = false;
        detailRegion = trigger.dataset.region?.split(' ').map(Number) || null;
        figureImage.style.visibility = 'hidden';
        viewport.setAttribute('aria-busy', 'true');
        message.hidden = true;
        figureImage.alt = trigger.querySelector('img')?.alt || trigger.dataset.title || '';
        if ($('dialog-caption')) $('dialog-caption').textContent = trigger.dataset.title || trigger.dataset.caption || '';
        if ($('dialog-pdf')) $('dialog-pdf').href = trigger.href;
        figureImage.src = trigger.dataset.figure;
        renderImage();
        viewport.focus({preventScroll: true});
        requestAnimationFrame(fitNewImage);
      });
    });
    zoomIn?.addEventListener('click', () => zoomTo(state.scale * 1.25));
    zoomOut?.addEventListener('click', () => zoomTo(state.scale / 1.25));
    $('figure-fit')?.addEventListener('click', showWholeFigure);
    viewport.addEventListener('wheel', (event) => {
      event.preventDefault();
      const unit = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? viewport.clientHeight : 1;
      zoomTo(state.scale * Math.exp(-event.deltaY * unit * 0.0015), event.clientX, event.clientY);
    }, {passive: false});
    viewport.addEventListener('dblclick', (event) => {
      event.preventDefault();
      // Some browsers emit a compatibility dblclick after the touch double-tap.
      if (event.sourceCapabilities?.firesTouchEvents || performance.now() - lastTouchTime < 600) return;
      zoomTo(state.scale > 1 ? 1 : 2.5, event.clientX, event.clientY);
    });
    viewport.addEventListener('keydown', (event) => {
      const amount = event.shiftKey ? 100 : 40;
      const actions = {
        '+': () => zoomTo(state.scale * 1.25), '=': () => zoomTo(state.scale * 1.25),
        '-': () => zoomTo(state.scale / 1.25), '_': () => zoomTo(state.scale / 1.25),
        '0': showWholeFigure, 'Home': showWholeFigure,
        'ArrowLeft': () => { state.x += amount; renderImage(); },
        'ArrowRight': () => { state.x -= amount; renderImage(); },
        'ArrowUp': () => { state.y += amount; renderImage(); },
        'ArrowDown': () => { state.y -= amount; renderImage(); }
      };
      if (actions[event.key]) { event.preventDefault(); actions[event.key](); }
    });
    viewport.addEventListener('pointerdown', (event) => {
      if (!state.ready || (event.pointerType === 'mouse' && event.button !== 0)) return;
      event.preventDefault();
      if (event.pointerType !== 'mouse') lastTouchTime = performance.now();
      viewport.focus({preventScroll: true});
      pointers.set(event.pointerId, {x: event.clientX, y: event.clientY,
        startX: event.clientX, startY: event.clientY, type: event.pointerType});
      if (pointers.size === 1) { moved = false; wasPinching = false; }
      if (pointers.size === 2) startPinch();
      try { viewport.setPointerCapture(event.pointerId); } catch (_) { /* Pointer may have ended. */ }
      renderImage();
    });
    viewport.addEventListener('pointermove', (event) => {
      const previous = pointers.get(event.pointerId);
      if (!previous) return;
      const dx = event.clientX - previous.x, dy = event.clientY - previous.y;
      pointers.set(event.pointerId, {...previous, x: event.clientX, y: event.clientY});
      if (Math.hypot(event.clientX - previous.startX, event.clientY - previous.startY) > 8) moved = true;
      if (pointers.size >= 2 && pinch) {
        const [a, b] = Array.from(pointers.values());
        const next = clamp(pinch.scale * Math.hypot(a.x - b.x, a.y - b.y) / pinch.distance, 1, 8);
        const ratio = next / pinch.scale;
        const center = localPoint((a.x + b.x) / 2, (a.y + b.y) / 2);
        state.x = center.x - (pinch.center.x - pinch.x) * ratio;
        state.y = center.y - (pinch.center.y - pinch.y) * ratio;
        state.scale = next;
      } else if (pointers.size === 1 && state.scale > 1) {
        state.x += dx; state.y += dy;
      }
      renderImage();
    });
    const endPointer = (event) => {
      const pointer = pointers.get(event.pointerId);
      if (!pointer) return;
      const tap = event.type === 'pointerup' && pointer.type !== 'mouse' && !moved && !wasPinching;
      pointers.delete(event.pointerId);
      if (tap) {
        const now = performance.now();
        if (lastTap && now - lastTap.time < 320 && Math.hypot(event.clientX - lastTap.x, event.clientY - lastTap.y) < 30) {
          zoomTo(state.scale > 1 ? 1 : 2.5, event.clientX, event.clientY);
          lastTap = null;
        } else lastTap = {time: now, x: event.clientX, y: event.clientY};
      }
      if (pointers.size < 2) pinch = null;
      if (pointers.size >= 2) startPinch();
      renderImage();
    };
    ['pointerup', 'pointercancel', 'lostpointercapture'].forEach((type) => viewport.addEventListener(type, endPointer));
    if ('ResizeObserver' in window) new ResizeObserver(() => {
      if (figureDialog.open && state.ready &&
          (viewport.clientWidth !== fittedWidth || viewport.clientHeight !== fittedHeight)) fitImage();
    }).observe(viewport);
    else window.addEventListener('resize', fitImage);
  }

  function installTabs(id, onActivate) {
    const list = $(id);
    if (!list) return null;
    const tabs = Array.from(list.querySelectorAll('[role="tab"][aria-controls]'))
      .filter((tab) => $(tab.getAttribute('aria-controls')));
    if (!tabs.length) return null;
    list.setAttribute('role', 'tablist');
    function activate(selected, focus = false) {
      tabs.forEach((tab) => {
        const active = tab === selected;
        tab.setAttribute('aria-selected', String(active));
        tab.tabIndex = active ? 0 : -1;
        tab.classList.toggle('is-active', active);
        $(tab.getAttribute('aria-controls')).hidden = !active;
      });
      if (focus) selected.focus({preventScroll: true});
      onActivate?.(selected);
    }
    tabs.forEach((tab, index) => {
      tab.addEventListener('click', (event) => { event.preventDefault(); activate(tab); });
      tab.addEventListener('keydown', (event) => {
        const vertical = list.getAttribute('aria-orientation') === 'vertical';
        let next = null;
        if (event.key === (vertical ? 'ArrowDown' : 'ArrowRight')) next = (index + 1) % tabs.length;
        if (event.key === (vertical ? 'ArrowUp' : 'ArrowLeft')) next = (index + tabs.length - 1) % tabs.length;
        if (event.key === 'Home') next = 0;
        if (event.key === 'End') next = tabs.length - 1;
        if (event.key === ' ' || event.key === 'Enter') next = index;
        if (next !== null) { event.preventDefault(); activate(tabs[next], true); }
      });
    });
    activate(tabs.find((tab) => tab.getAttribute('aria-selected') === 'true') || tabs[0]);
    return {tabs, activate};
  }
  const resultTabs = installTabs('results-tabs');

  // Only elements initially below the fold are animated; HTML is visible without JS.
  let revealObserver = null;
  const pendingReveals = new Set();
  const showAllReveals = () => {
    revealObserver?.disconnect();
    pendingReveals.forEach((element) => {
      element.classList.remove('reveal-pending');
      element.classList.add('reveal-visible');
    });
    pendingReveals.clear();
  };
  if (!reduced.matches && 'IntersectionObserver' in window) {
    revealObserver = new IntersectionObserver((entries) => entries.forEach((entry) => {
      if (!entry.isIntersecting) return;
      entry.target.classList.add('reveal-visible');
      pendingReveals.delete(entry.target);
      revealObserver.unobserve(entry.target);
    }), {threshold: 0.05, rootMargin: '0px 0px -30px 0px'});
    document.querySelectorAll('[data-reveal]').forEach((element) => {
      if (element.closest('.hero, header, dialog') || element.getBoundingClientRect().top < window.innerHeight) return;
      element.classList.add('reveal-pending');
      pendingReveals.add(element);
      revealObserver.observe(element);
    });
    window.addEventListener('beforeprint', showAllReveals);
  }
  const onMotionPreference = () => {
    if (reduced.matches) { explicitlyPlaying = false; showAllReveals(); }
    syncHero();
  };
  if (reduced.addEventListener) reduced.addEventListener('change', onMotionPreference);
  else reduced.addListener(onMotionPreference);

  function selectHashTarget(hash, scroll = false) {
    let id;
    try { id = decodeURIComponent(hash.replace(/^#/, '')); } catch (_) { return; }
    const target = $(id);
    if (!target) return;
    if (resultTabs) {
      const tab = resultTabs.tabs.find((candidate) => {
        const panel = $(candidate.getAttribute('aria-controls'));
        return panel === target || panel.contains(target);
      });
      if (tab) resultTabs.activate(tab);
    }
    for (let element = target; element; element = element.parentElement) {
      if (pendingReveals.has(element)) {
        element.classList.add('reveal-visible');
        pendingReveals.delete(element);
        revealObserver?.unobserve(element);
      }
    }
    if (scroll) requestAnimationFrame(() => target.scrollIntoView({block: 'start', behavior: 'auto'}));
  }
  document.addEventListener('click', (event) => {
    if (event.defaultPrevented || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey || event.button > 0) return;
    const link = event.target.closest?.('a[href]');
    if (!link || !link.hash || link.origin !== location.origin || link.pathname !== location.pathname) return;
    selectHashTarget(link.hash);
  });
  window.addEventListener('hashchange', () => selectHashTarget(location.hash, true));
  if (location.hash) selectHashTarget(location.hash, true);

  const contentsToggle = $('contents-toggle'), navigation = $('section-navigation');
  if (contentsToggle && navigation) {
    const mobileNav = matchMedia('(max-width: 820px)');
    const closeContents = () => contentsToggle.setAttribute('aria-expanded', 'false');
    contentsToggle.hidden = false;
    contentsToggle.addEventListener('click', () => {
      contentsToggle.setAttribute('aria-expanded', String(contentsToggle.getAttribute('aria-expanded') !== 'true'));
    });
    navigation.addEventListener('click', (event) => {
      const link = event.target.closest('a[href^="#"]');
      if (!link || contentsToggle.getAttribute('aria-expanded') !== 'true') return;
      closeContents();
      const heading = $(link.hash.slice(1))?.querySelector('h2');
      if (heading) {
        heading.tabIndex = -1;
        heading.focus({preventScroll: true});
      }
    });
    document.addEventListener('pointerdown', (event) => {
      if (!contentsToggle.contains(event.target) && !navigation.contains(event.target)) closeContents();
    });
    document.addEventListener('keydown', (event) => {
      if (event.key === 'Escape' && contentsToggle.getAttribute('aria-expanded') === 'true') {
        closeContents();
        contentsToggle.focus();
      }
    });
    mobileNav.addEventListener('change', closeContents);
  }

  const navTargets = Array.from(document.querySelectorAll('.site-header nav a[href^="#"]'))
    .map((link) => ({link, target: $(link.hash.slice(1))})).filter(({target}) => target);
  if (navTargets.length) {
    let queued = false;
    const updateNavigation = () => {
      queued = false;
      let active = null;
      navTargets.forEach((item) => {
        if (item.target.getBoundingClientRect().top <= window.innerHeight * 0.38) active = item;
      });
      if (window.scrollY + window.innerHeight >= document.documentElement.scrollHeight - 2) {
        active = navTargets[navTargets.length - 1];
      }
      navTargets.forEach((item) => {
        if (item === active) item.link.setAttribute('aria-current', 'location');
        else item.link.removeAttribute('aria-current');
      });
    };
    window.addEventListener('scroll', () => {
      if (!queued) { queued = true; requestAnimationFrame(updateNavigation); }
    }, {passive: true});
    updateNavigation();
  }
})();
