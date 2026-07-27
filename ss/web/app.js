'use strict';

const $ = (id) => document.getElementById(id);

const el = {
  search: $('search'), clear: $('clear'), grid: $('grid'), empty: $('empty'),
  sentinel: $('sentinel'), banner: $('banner'), bannerMsg: $('banner-msg'),
  bannerCount: $('banner-count'), barFill: $('bar-fill'), parsebar: $('parsebar'),
  note: $('note'), peopleBtn: $('people-btn'), panel: $('people-panel'),
  panelClose: $('people-close'), scrim: $('scrim'), clusterList: $('cluster-list'),
  namedList: $('named-list'), namedSection: $('named-section'),
  lightbox: $('lightbox'), lbImg: $('lb-img'), lbCaption: $('lb-caption'),
};

const PAGE = 120;

const state = {
  mode: 'browse',      // browse | search
  query: '',
  dismissed: [],       // person names the user rejected for this query
  photos: [],          // what is currently rendered, in order
  offset: 0,
  total: 0,
  loading: false,
  exhausted: false,
  indexing: false,
  lightboxAt: -1,
};

// ---------------------------------------------------------------- utilities

const debounce = (fn, ms) => {
  let t;
  return (...args) => { clearTimeout(t); t = setTimeout(() => fn(...args), ms); };
};

async function getJSON(url, options) {
  const res = await fetch(url, options);
  if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
  return res.json();
}

const basename = (p) => (p || '').split('/').pop();

// -------------------------------------------------------------------- grid

function cellFor(photo) {
  const cell = document.createElement('div');
  cell.className = 'cell';
  cell.tabIndex = 0;

  const img = document.createElement('img');
  img.loading = 'lazy';
  img.decoding = 'async';
  img.alt = basename(photo.relpath);
  img.src = `/thumb/${photo.id}`;
  img.addEventListener('load', () => img.classList.add('loaded'));
  // A thumbnail can be missing if indexing was interrupted mid-photo.
  img.addEventListener('error', () => { cell.style.display = 'none'; });
  cell.appendChild(img);

  if (photo.matched && photo.matched.length) {
    const badge = document.createElement('div');
    badge.className = 'badge';
    for (const which of photo.matched) {
      const tag = document.createElement('span');
      tag.textContent = which;
      badge.appendChild(tag);
    }
    cell.appendChild(badge);
  }

  const open = () => openLightbox(state.photos.indexOf(photo));
  cell.addEventListener('click', open);
  cell.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); open(); }
  });
  return cell;
}

function appendPhotos(photos) {
  const frag = document.createDocumentFragment();
  for (const photo of photos) {
    state.photos.push(photo);
    frag.appendChild(cellFor(photo));
  }
  el.grid.appendChild(frag);
}

function resetGrid() {
  el.grid.innerHTML = '';
  state.photos = [];
  state.offset = 0;
  state.exhausted = false;
}

function showEmpty(title, body) {
  el.empty.hidden = false;
  el.empty.innerHTML = '';
  const h = document.createElement('h2');
  h.textContent = title;
  const p = document.createElement('p');
  p.textContent = body;
  el.empty.append(h, p);
}

// ------------------------------------------------------------------ browse

async function loadMore() {
  if (state.loading || state.exhausted || state.mode !== 'browse') return;
  state.loading = true;
  try {
    const data = await getJSON(`/api/photos?offset=${state.offset}&limit=${PAGE}`);
    state.total = data.total;
    if (!data.photos.length) {
      state.exhausted = true;
      if (!state.photos.length && !state.indexing) {
        showEmpty('No photos yet', 'Nothing in this folder has been indexed.');
      }
      return;
    }
    el.empty.hidden = true;
    appendPhotos(data.photos);
    state.offset += data.photos.length;
    if (state.photos.length >= data.total) state.exhausted = true;
  } catch (err) {
    console.error('load failed', err);
  } finally {
    state.loading = false;
  }
}

// ------------------------------------------------------------------ search

function renderParse(parsed, engaged) {
  el.parsebar.innerHTML = '';
  if (!parsed || (!parsed.people.length && !parsed.scene && !parsed.dismissed.length)) {
    el.parsebar.hidden = true;
    return;
  }
  el.parsebar.hidden = false;

  const label = document.createElement('span');
  label.textContent = 'Searching for';
  el.parsebar.appendChild(label);

  for (const person of parsed.people) {
    const chip = document.createElement('span');
    chip.className = 'chip';
    chip.append(document.createTextNode(`\u{1F464} ${person}`));

    // Lets the user correct a name collision ("Rose" in "rose garden") instead
    // of the parser silently guessing which reading was meant.
    const x = document.createElement('button');
    x.textContent = '×';
    x.title = `Do not treat "${person}" as a name`;
    x.addEventListener('click', () => {
      state.dismissed.push(person);
      runSearch(state.query, true);
    });
    chip.appendChild(x);
    el.parsebar.appendChild(chip);
  }

  if (parsed.scene) {
    const chip = document.createElement('span');
    chip.className = 'chip scene';
    chip.textContent = `\u{1F3DE} ${parsed.scene}`;
    el.parsebar.appendChild(chip);
  }

  for (const name of parsed.dismissed) {
    const chip = document.createElement('span');
    chip.className = 'chip scene';
    chip.style.opacity = '.65';
    chip.append(document.createTextNode(`${name} (as text)`));
    const undo = document.createElement('button');
    undo.textContent = '↺';
    undo.title = `Treat "${name}" as a name again`;
    undo.addEventListener('click', () => {
      state.dismissed = state.dismissed.filter(
        (d) => d.toLowerCase() !== name.toLowerCase());
      runSearch(state.query, true);
    });
    chip.appendChild(undo);
    el.parsebar.appendChild(chip);
  }

  if (engaged && engaged.length > 1) {
    const fused = document.createElement('span');
    fused.textContent = '· fused by rank';
    el.parsebar.appendChild(fused);
  }
}

async function runSearch(text, keepDismissed) {
  state.query = text;
  if (!keepDismissed) state.dismissed = [];

  if (!text.trim()) {
    state.mode = 'browse';
    el.parsebar.hidden = true;
    el.note.hidden = true;
    el.empty.hidden = true;
    resetGrid();
    loadMore();
    return;
  }

  state.mode = 'search';
  try {
    const params = new URLSearchParams({ q: text, k: '120' });
    if (state.dismissed.length) params.set('dismiss', state.dismissed.join(','));
    const data = await getJSON(`/api/search?${params}`);

    // A slower earlier request must not overwrite a newer query's results.
    if (state.query !== text) return;

    renderParse(data.parsed, data.engaged);
    el.note.hidden = !data.note;
    if (data.note) el.note.textContent = data.note;

    resetGrid();
    if (!data.results.length) {
      showEmpty('No matches', `Nothing matched “${text}”.`);
    } else {
      el.empty.hidden = true;
      appendPhotos(data.results);
    }
    state.exhausted = true;
  } catch (err) {
    console.error('search failed', err);
    showEmpty('Search failed', String(err));
  }
}

const searchSoon = debounce((v) => runSearch(v), 220);

el.search.addEventListener('input', (e) => {
  const v = e.target.value;
  el.clear.hidden = !v;
  searchSoon(v);
});

el.clear.addEventListener('click', () => {
  el.search.value = '';
  el.clear.hidden = true;
  runSearch('');
  el.search.focus();
});

// ------------------------------------------------------------------ status

function renderStatus(s) {
  const busy = s.state === 'scanning' || s.state === 'indexing' || s.state === 'clustering';
  const wasIndexing = state.indexing;
  state.indexing = busy;

  if (!busy && s.state !== 'error') {
    // Leave the final summary up briefly so a fast index is not invisible.
    if (wasIndexing) {
      el.bannerMsg.textContent = s.message || 'Ready';
      el.bannerCount.textContent = '';
      el.barFill.classList.remove('indeterminate');
      el.barFill.style.width = '100%';
      setTimeout(() => { el.banner.hidden = true; }, 2600);
    } else {
      el.banner.hidden = true;
    }
    return;
  }

  el.banner.hidden = false;
  el.bannerMsg.textContent = s.message || 'Working…';

  if (s.state === 'indexing' && s.total > 0) {
    el.barFill.classList.remove('indeterminate');
    el.barFill.style.width = `${Math.round((s.done / s.total) * 100)}%`;
    const eta = s.eta != null && s.eta > 2 ? ` · ~${formatEta(s.eta)} left` : '';
    el.bannerCount.textContent = `${s.done} / ${s.total}${eta}`;
  } else {
    el.barFill.classList.add('indeterminate');
    el.barFill.style.width = '';
    el.bannerCount.textContent = s.state === 'error' ? '' : '…';
  }

  if (s.state === 'error') {
    el.barFill.classList.remove('indeterminate');
    el.bannerMsg.textContent = s.message || 'Indexing failed';
  }
}

function formatEta(seconds) {
  if (seconds < 60) return `${Math.round(seconds)}s`;
  const m = Math.floor(seconds / 60);
  return m < 60 ? `${m}m` : `${Math.floor(m / 60)}h ${m % 60}m`;
}

async function pollStatus() {
  try {
    const s = await getJSON('/api/status');
    const wasBusy = state.indexing;
    renderStatus(s);

    // While indexing, keep pulling in newly encoded photos so the grid fills
    // as work completes rather than staying empty until the very end.
    if (state.mode === 'browse') {
      const grew = s.photo_count > state.photos.length;
      if ((state.indexing && grew) || (wasBusy && !state.indexing)) {
        resetGrid();
        await loadMore();
      }
    }
    if (wasBusy && !state.indexing) refreshPeople();
  } catch (err) {
    console.error('status failed', err);
  }
  setTimeout(pollStatus, state.indexing ? 1000 : 5000);
}

// ------------------------------------------------------------------ people

async function refreshPeople() {
  try {
    const [{ people }, { clusters }] = await Promise.all([
      getJSON('/api/people'),
      getJSON('/api/clusters/unnamed'),
    ]);
    renderNamed(people);
    renderClusters(clusters);
  } catch (err) {
    console.error('people failed', err);
  }
}

function renderNamed(people) {
  el.namedSection.hidden = !people.length;
  el.namedList.innerHTML = '';
  for (const person of people) {
    const pill = document.createElement('button');
    pill.className = 'person-pill';
    const b = document.createElement('b');
    b.textContent = person.name;
    const count = document.createElement('span');
    count.textContent = `${person.photo_count}`;
    pill.append(b, count);
    pill.addEventListener('click', () => {
      el.search.value = person.name;
      el.clear.hidden = false;
      closePanel();
      runSearch(person.name);
    });
    el.namedList.appendChild(pill);
  }
}

function renderClusters(clusters) {
  el.clusterList.innerHTML = '';
  if (!clusters.length) {
    const p = document.createElement('p');
    p.className = 'hint';
    p.textContent = state.indexing
      ? 'Still grouping faces…'
      : 'No unnamed groups. Everyone recurring has a name.';
    el.clusterList.appendChild(p);
    return;
  }

  for (const cluster of clusters) {
    const box = document.createElement('div');
    box.className = 'cluster';

    const faces = document.createElement('div');
    faces.className = 'faces';
    for (const face of cluster.faces) {
      const img = document.createElement('img');
      img.loading = 'lazy';
      img.src = `/face/${face.id}`;
      img.alt = '';
      faces.appendChild(img);
    }

    const meta = document.createElement('div');
    meta.className = 'cluster-meta';
    meta.textContent =
      `${cluster.face_count} face${cluster.face_count === 1 ? '' : 's'} ` +
      `across ${cluster.photo_count} photo${cluster.photo_count === 1 ? '' : 's'}`;

    const row = document.createElement('div');
    row.className = 'name-row';
    const input = document.createElement('input');
    input.placeholder = 'Who is this?';
    input.autocomplete = 'off';
    const save = document.createElement('button');
    save.textContent = 'Save';
    save.disabled = true;

    input.addEventListener('input', () => { save.disabled = !input.value.trim(); });
    input.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && input.value.trim()) submit();
    });
    save.addEventListener('click', submit);

    async function submit() {
      const name = input.value.trim();
      if (!name) return;
      save.disabled = true;
      save.textContent = 'Saving…';
      try {
        await getJSON(`/api/clusters/${cluster.cluster_id}/name`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ name }),
        });
        await refreshPeople();
      } catch (err) {
        console.error('naming failed', err);
        save.textContent = 'Failed';
        save.disabled = false;
      }
    }

    row.append(input, save);
    box.append(faces, meta, row);
    el.clusterList.appendChild(box);
  }
}

function openPanel() {
  el.panel.hidden = false;
  el.scrim.hidden = false;
  refreshPeople();
}
function closePanel() {
  el.panel.hidden = true;
  el.scrim.hidden = true;
}

el.peopleBtn.addEventListener('click', openPanel);
el.panelClose.addEventListener('click', closePanel);
el.scrim.addEventListener('click', closePanel);

// ---------------------------------------------------------------- lightbox

function openLightbox(index) {
  if (index < 0 || index >= state.photos.length) return;
  state.lightboxAt = index;
  const photo = state.photos[index];
  el.lbImg.src = `/full/${photo.id}`;
  el.lbImg.alt = basename(photo.relpath);
  el.lbCaption.textContent = photo.relpath;
  el.lightbox.hidden = false;
}

function closeLightbox() {
  el.lightbox.hidden = true;
  el.lbImg.src = '';
  state.lightboxAt = -1;
}

function step(delta) {
  const next = state.lightboxAt + delta;
  if (next >= 0 && next < state.photos.length) openLightbox(next);
}

el.lightbox.querySelector('.lb-close').addEventListener('click', closeLightbox);
el.lightbox.querySelector('.lb-prev').addEventListener('click', (e) => {
  e.stopPropagation(); step(-1);
});
el.lightbox.querySelector('.lb-next').addEventListener('click', (e) => {
  e.stopPropagation(); step(1);
});
el.lightbox.addEventListener('click', (e) => {
  if (e.target === el.lightbox) closeLightbox();
});

document.addEventListener('keydown', (e) => {
  if (!el.lightbox.hidden) {
    if (e.key === 'Escape') closeLightbox();
    if (e.key === 'ArrowLeft') step(-1);
    if (e.key === 'ArrowRight') step(1);
    return;
  }
  if (e.key === 'Escape' && !el.panel.hidden) closePanel();
  // "/" focuses search, the way it does everywhere else.
  if (e.key === '/' && document.activeElement !== el.search) {
    e.preventDefault();
    el.search.focus();
  }
});

// ------------------------------------------------------------------- start

new IntersectionObserver((entries) => {
  if (entries.some((entry) => entry.isIntersecting)) loadMore();
}, { rootMargin: '600px' }).observe(el.sentinel);

loadMore();
pollStatus();
