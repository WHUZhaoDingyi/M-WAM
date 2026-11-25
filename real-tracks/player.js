(() => {
  const player = document.querySelector('.real-tracks-film');
  if (!player) return;
  const controls = player.querySelector('[role="group"]');
  const buttons = controls.querySelectorAll('button');
  const note = player.querySelector('.tracks-note');
  const sparseNote = 'Up to 8 visible points sampled from the dense tracks.';
  let active = player.querySelector('video:not([hidden])');
  let selection = 0;
  if ('IntersectionObserver' in window) {
    new IntersectionObserver(([entry]) => {
      if (!entry.isIntersecting) active.pause();
    }).observe(player);
  }
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) active.pause();
  });

  function loadMetadata(video) {
    if (video.readyState >= HTMLMediaElement.HAVE_METADATA) return Promise.resolve();
    return new Promise((resolve, reject) => {
      const listeners = new AbortController();
      video.addEventListener('loadedmetadata', () => {
        listeners.abort();
        resolve();
      }, {signal: listeners.signal});
      video.addEventListener('error', () => {
        listeners.abort();
        reject(video.error);
      }, {signal: listeners.signal});
      video.preload = 'metadata';
      if (video.networkState !== HTMLMediaElement.NETWORK_LOADING) video.load();
    });
  }

  controls.hidden = false;
  for (const button of buttons) button.addEventListener('click', async () => {
    const request = ++selection;
    const mode = button.dataset.tracksMode;
    const next = player.querySelector('[data-tracks-view="' + mode + '"]');
    if (active === next) {
      note.textContent = mode === 'sparse' ? sparseNote : '';
      return;
    }
    try {
      await loadMetadata(next);
      if (request !== selection) return;
      const resume = !active.paused && !active.ended;
      next.currentTime = Math.min(active.currentTime, next.duration);
      next.playbackRate = active.playbackRate;
      next.muted = active.muted;
      next.volume = active.volume;
      active.pause();
      active.hidden = true;
      active = next;
      active.hidden = false;
      for (const item of buttons) item.setAttribute('aria-pressed', String(item === button));
      note.textContent = mode === 'sparse' ? sparseNote : '';
      if (resume) await active.play();
    } catch {
      if (request === selection) note.textContent = 'Playback was interrupted. Choose a view and press play to retry.';
    }
  });
})();
