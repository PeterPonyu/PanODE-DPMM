/* The drawing of PanODE-DPMM: the prior behind the groups, a Dirichlet process, played out cell by cell.
   With i cells inside, the next one opens a group with the chance a / (a + i), a being the concentration; otherwise it follows
   one of the earlier cells, picked with equal chance, into its group. So a group of n cells draws it with the chance n / (a + i):
   the Chinese restaurant process. The cells are made up; the places of the groups are drawn at random. */
(() => {
  const box = document.getElementById('drawing'), plane = box?.querySelector('.plane'); if (!plane) return;
  const $ = (s) => box.querySelector(s), NS = 'http://www.w3.org/2000/svg', MOST = 300, still = matchMedia('(prefers-reduced-motion: reduce)');
  const make = (tag, to, a = {}) => { const e = document.createElementNS(NS, tag); for (const k in a) e.setAttribute(k, a[k]); to.append(e); return e; };
  const clouds = make('g', plane, { class: 'clouds' }), dots = make('g', plane), names = make('g', plane, { class: 'names' });
  let W = 0, H = 0, U = 0, n = 80, alpha = 1, seed = 243, r, u, v, gx, gy, slot, places, cells = [], groups = new Map(), queue = 0, timer;

  function random(a) { return () => { a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
  const normal = () => { let x; do x = Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(6.2832 * r()); while (Math.abs(x) > 2.1); return x; };
  function shuffle() {                                                // new chances for every cell to come
    r = random(seed); u = []; v = []; gx = []; gy = []; slot = new Map(); for (let i = 0; i < MOST; i++) { u.push(r()); v.push(r()); gx.push(normal()); gy.push(normal()); }
    lay();
  }
  function lay() {                                                    // places for the groups: each as far as possible from those before, the first ones wider
    const s = random(seed + 90), A = W / H; U = Math.min(H, .78 * Math.sqrt(W * H)); places = [];
    for (let k = 0; k < 64; k++) {
      const wide = U / H * Math.max(.034, .105 / (1 + .16 * k)), sx = wide * (.8 + .5 * s()), sy = wide * (.75 + .4 * s()), mx = (2.3 * sx + .03) / A, my = 2.3 * sy + .035;
      let best, far = -9; for (let c = 0; c < 80; c++) { const x = mx + (1 - 2 * mx) * s(), y = my + (1 - 2 * my) * s(); let d = k ? 9 : -Math.hypot((x - .28) * A, y - .45); for (const p of places) d = Math.min(d, Math.hypot((x - p.x) * A, y - p.y) - 2.1 * (p.sx + p.sy) / 2); if (d > far) { far = d; best = { x, y, sx, sy }; } }
      places.push(best);
    }
  }
  const place = (founder) => { if (!slot.has(founder)) { const used = new Set(slot.values()); let k = 0; while (used.has(k)) k++; slot.set(founder, k); } return slot.get(founder) % 64; };

  function seats() {                                                  // the group of every cell, named by the cell that opened it
    const g = []; for (let i = 0; i < n; i++) g.push(u[i] < alpha / (alpha + i) ? i : g[Math.floor(v[i] * i)]); return g;
  }
  const show = (p) => (100 * p).toFixed(1) + ' %';

  function draw(arriving) {
    const g = seats(), size = new Map(); for (const f of g) size.set(f, (size.get(f) || 0) + 1);
    const R = W > 560 ? 5.2 : 4.4;
    for (let i = 0; i < n; i++) {
      const k = place(g[i]), p = places[k], x = p.x * W + gx[i] * p.sx * H, y = p.y * H + gy[i] * p.sy * H; let c = cells[i];
      if (!c) { c = cells[i] = make('circle', dots, { r: R, class: 'cell k' + k % 12 }); if (arriving) { c.style.transform = `translate(${W / 2}px,${H + 12}px)`; c.getBoundingClientRect(); } }
      c.style.transform = `translate(${x.toFixed(1)}px,${y.toFixed(1)}px)`; c.setAttribute('class', 'cell k' + k % 12); c.dataset.group = g[i];
    }
    while (cells.length > n) cells.pop().remove();
    for (const [f, e] of groups) if (!size.has(f)) { e.cloud.remove(); e.name.remove(); groups.delete(f); }
    for (const [f, m] of size) {
      const k = place(f), p = places[k]; let e = groups.get(f);
      if (!e) { e = { cloud: make('g', clouds), name: make('text', names) }; make('ellipse', e.cloud); make('ellipse', e.cloud); groups.set(f, e); e.cloud.dataset.group = e.name.dataset.group = f; }
      e.cloud.setAttribute('class', 'k' + k % 12);                    // one and two standard deviations, as the contours of a map
      [2.3, 1.15].forEach((q, j) => { const l = e.cloud.children[j]; l.setAttribute('cx', p.x * W); l.setAttribute('cy', p.y * H); l.setAttribute('rx', q * p.sx * H + 4); l.setAttribute('ry', q * p.sy * H + 4); });
      e.name.setAttribute('x', p.x * W); e.name.setAttribute('y', p.y * H - 2.3 * p.sy * H + 1); e.name.textContent = m;
    }
    // the next cell: one part per group, in proportion to its size, and one part for a new group
    const order = [...size].sort((a, b) => b[1] - a[1]), open = alpha / (n + alpha);
    $('.bar').replaceChildren(...order.map(([f, m]) => { const s = document.createElement('span'); s.className = 'k' + place(f) % 12; s.style.flexGrow = m; s.dataset.group = f; const w = m / (n + alpha) * W; if (w > 30) s.textContent = m; return s; }), Object.assign(document.createElement('span'), { className: 'new' }));
    $('.bar .new').style.flexGrow = alpha;
    $('[data-groups]').textContent = size.size; $('[data-word]').textContent = size.size === 1 ? 'group' : 'groups'; $('[data-cells]').textContent = n;
    $('[data-join]').textContent = show(1 - open); $('[data-open]').textContent = show(open);
    $('[data-add]').disabled = n >= MOST; grow(g);
  }

  // groups against cells: this run, and the average of many runs, which is the sum of a / (a + i)
  function grow(g) {
    const c = $('.growth'), w = c.clientWidth || 320, h = c.clientHeight || 120, L = 26, B = 20, last = Math.max(100, n), run = [0]; let k = 0, mean = 0; const avg = [0];
    for (let i = 0; i < last; i++) { if (i < n) { if (g[i] === i) k++; run.push(k); } mean += alpha / (alpha + i); avg.push(mean); }
    const top = Math.max(k, mean) * 1.12, X = (i) => L + (w - L - 6) * i / last, Y = (q) => h - B - (h - B - 8) * q / top, tick = top > 24 ? 10 : top > 11 ? 5 : top > 5 ? 2 : 1;
    c.setAttribute('viewBox', `0 0 ${w} ${h}`); let s = '';
    for (let q = tick; q < top; q += tick) s += `<path class="grid" d="M${L} ${Y(q).toFixed(1)}H${w - 6}"/><text x="${L - 7}" y="${(Y(q) + 4.5).toFixed(1)}" text-anchor="end">${q}</text>`;
    s += `<path class="axis" d="M${L} ${h - B}H${w - 6}"/><text x="${L}" y="${h - 3}" text-anchor="middle">0</text><text x="${w - 6}" y="${h - 3}" text-anchor="end">${last} cells</text>`;
    s += `<path class="mean" d="M${avg.map((q, i) => `${X(i).toFixed(1)} ${Y(q).toFixed(1)}`).join('L')}"/><path class="run" d="M${L} ${Y(0)}${run.map((q, i) => i ? `H${X(i).toFixed(1)}V${Y(q).toFixed(1)}` : '').join('')}"/><circle class="now" cx="${X(n)}" cy="${Y(k)}" r="4.5"/>`;
    c.innerHTML = s;
  }

  function add(m) {
    if (still.matches) { n = Math.min(MOST, n + m); return draw(); }
    queue = Math.min(queue + m, MOST - n); if (timer) return;
    const one = () => { if (queue <= 0) { timer = 0; return; } queue--; n++; draw(true); timer = setTimeout(one, Math.max(16, 95 - queue)); }; one();
  }
  const slider = $('#alpha'), read = () => { alpha = 10 ** +slider.value; const s = alpha < .995 ? alpha.toFixed(2) : alpha.toFixed(1); $('output').textContent = s; slider.setAttribute('aria-valuetext', s); };
  slider.addEventListener('input', () => { read(); draw(); });
  box.addEventListener('click', (e) => { if (e.target.closest('[data-add]')) add(10); if (e.target.closest('[data-new]')) { clearTimeout(timer); timer = queue = 0; seed = Math.random() * 1e9 | 0; n = 20; cells.forEach((c) => c.remove()); cells = []; shuffle(); draw(); add(60); } });
  // pointing at a group or at its part of the bar brings out both
  const mark = (e) => { const f = e.type === 'pointerleave' ? undefined : e.target.closest?.('[data-group]')?.dataset.group; box.classList.toggle('has-pick', f !== undefined); box.querySelectorAll('.pick').forEach((x) => x.classList.remove('pick')); if (f !== undefined) box.querySelectorAll(`[data-group="${f}"]`).forEach((x) => x.classList.add('pick')); };
  box.addEventListener('pointerover', mark); box.addEventListener('pointerleave', mark);
  function size() { const b = plane.getBoundingClientRect(); if (!b.width || (b.width === W && b.height === H)) return; const old = W / H; W = b.width; H = b.height; plane.setAttribute('viewBox', `0 0 ${W} ${H}`); if (!places) shuffle(); else if (Math.abs(old / (W / H) - 1) > .02) lay(); draw(); }
  read(); size(); new ResizeObserver(size).observe(plane); requestAnimationFrame(() => requestAnimationFrame(() => box.classList.add('is-ready')));
})();
