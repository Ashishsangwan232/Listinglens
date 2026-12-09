/* ListingLens interaction layer: reveal + stagger, counters, chart animation, magnetic buttons, tilt,
   sliding nav pill, frosted top bar, page transitions, skeletons, step progress, toasts with undo,
   Ctrl+K command menu, word diff, before/after slider, celebration, and the help assistant.
   Everything checks prefers-reduced-motion and touch devices. */
(() => {
  const RM = matchMedia('(prefers-reduced-motion: reduce)');
  const TOUCH = matchMedia('(hover: none)');
  const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const UI = window.UI = {page: () => document.body.dataset.page || 'audit', pageContext: () => ({}), commands: []};

  /* ---------------- reveal on scroll, staggered */
  const REVEAL = '.card, .kpi, .sugcard, .sitem, .gap, .hl li, .prog, .feature, .stat, .issue, .tile, [data-reveal]';
  const io = 'IntersectionObserver' in window ? new IntersectionObserver(es => {
    es.forEach(e => { if (e.isIntersecting) { e.target.classList.add('in'); io.unobserve(e.target); } });
  }, {rootMargin: '0px 0px -6% 0px', threshold: .06}) : null;
  UI.reveal = (root = document) => {
    if (RM.matches || !io) return;
    const els = [...root.querySelectorAll(REVEAL)].filter(el => !el.classList.contains('rv') && !el.closest('.ask,.cmdk,.no-rv'));
    let i = 0, lastParent = null;
    els.forEach(el => {
      if (el.parentElement !== lastParent) { i = 0; lastParent = el.parentElement; }
      el.style.setProperty('--i', Math.min(i++, 8)); el.classList.add('rv'); io.observe(el);
    });
  };

  /* ---------------- count-up numbers */
  UI.countUp = (el, to, {dur = 900, suffix = ''} = {}) => {
    if (RM.matches || !el) { if (el) el.textContent = to + suffix; return; }
    const from = 0, t0 = performance.now(), dec = String(to).includes('.') ? 1 : 0;
    const step = t => { const p = Math.min(1, (t - t0) / dur), e = 1 - Math.pow(1 - p, 3);
      el.textContent = (from + (to - from) * e).toFixed(dec) + suffix; if (p < 1) requestAnimationFrame(step); };
    requestAnimationFrame(step);
  };
  const animateNumbers = root => {
    root.querySelectorAll('.ring b, .kpi b, [data-count]').forEach(b => {
      if (b.dataset.counted) return; b.dataset.counted = 1;
      const node = [...b.childNodes].find(n => n.nodeType === 3 && /\d/.test(n.textContent));
      if (!node) return;
      const m = node.textContent.match(/^([+-]?)(\d+(?:\.\d+)?)(.*)$/s); if (!m) return;
      const to = parseFloat(m[2]), span = document.createElement('span'); span.className = 'cnt'; node.replaceWith(span);
      const pre = m[1], suf = m[3];
      if (RM.matches) { span.textContent = pre + m[2] + suf; return; }
      const t0 = performance.now(), dec = m[2].includes('.') ? 1 : 0;
      const step = t => { const p = Math.min(1, (t - t0) / 900), e = 1 - Math.pow(1 - p, 3);
        span.textContent = pre + (to * e).toFixed(dec) + suf; if (p < 1) requestAnimationFrame(step); };
      requestAnimationFrame(step);
    });
    // score rings fill from zero
    root.querySelectorAll('.ring svg circle:nth-of-type(2)').forEach(c => {
      if (c.dataset.anim || RM.matches) return; c.dataset.anim = 1;
      const da = c.getAttribute('stroke-dasharray'); if (!da) return;
      const total = parseFloat(da.split(' ')[1]) || 330;
      c.style.strokeDasharray = `0 ${total}`; c.style.transition = 'stroke-dasharray 1100ms cubic-bezier(.22,1,.36,1), stroke 600ms';
      requestAnimationFrame(() => requestAnimationFrame(() => { c.style.strokeDasharray = da; }));
    });
    // bars grow, lines draw
    root.querySelectorAll('.cbar, .hbar, .stackbar, .seg, .bars, .pbar').forEach(b => b.classList.add('anim-bars'));
    root.querySelectorAll('svg polyline, svg path.line').forEach(p => {
      if (p.dataset.anim || RM.matches || !p.getTotalLength) return; p.dataset.anim = 1;
      try { const L = p.getTotalLength(); p.style.setProperty('--len', L); p.classList.add('draw-line'); } catch (e) {}
    });
    root.querySelectorAll('svg.vbars').forEach(s => s.classList.add('anim-vbars'));
  };

  /* ---------------- magnetic buttons + 3D tilt + ripple */
  const bindFx = root => {
    if (TOUCH.matches || RM.matches) return;
    root.querySelectorAll('[data-magnetic]:not([data-fx]), .btn.primary:not([data-fx]), .btn.mark:not([data-fx])').forEach(b => {
      b.dataset.fx = 1; b.dataset.magnetic = '';
      b.addEventListener('pointermove', e => { const r = b.getBoundingClientRect();
        const x = (e.clientX - r.left - r.width / 2) / r.width, y = (e.clientY - r.top - r.height / 2) / r.height;
        b.style.transform = `translate(${x * 6}px, ${y * 4 - 1}px)`; });
      b.addEventListener('pointerleave', () => { b.style.transform = ''; });
    });
    root.querySelectorAll('[data-tilt]:not([data-fx])').forEach(c => {
      c.dataset.fx = 1;
      c.addEventListener('pointermove', e => { const r = c.getBoundingClientRect();
        const x = (e.clientX - r.left) / r.width - .5, y = (e.clientY - r.top) / r.height - .5;
        c.style.transform = `perspective(900px) rotateX(${(-y * 5).toFixed(2)}deg) rotateY(${(x * 6).toFixed(2)}deg) translateY(-3px)`; });
      c.addEventListener('pointerleave', () => { c.style.transform = ''; });
    });
  };
  document.addEventListener('pointerdown', e => {
    const b = e.target.closest('.btn'); if (!b || RM.matches || b.disabled) return;
    const r = b.getBoundingClientRect(), s = document.createElement('span'), d = Math.max(r.width, r.height);
    s.className = 'ripple'; s.style.cssText = `width:${d}px;height:${d}px;left:${e.clientX - r.left - d / 2}px;top:${e.clientY - r.top - d / 2}px`;
    if (getComputedStyle(b).position === 'static') b.style.position = 'relative';
    b.style.overflow = 'hidden'; b.appendChild(s); setTimeout(() => s.remove(), 650);
  });

  /* ---------------- watch for new content */
  const enhance = root => { UI.reveal(root); animateNumbers(root); bindFx(root); };
  let pending = false;
  const mo = new MutationObserver(() => { if (pending) return; pending = true;
    requestAnimationFrame(() => { pending = false; enhance(document); }); });
  document.addEventListener('DOMContentLoaded', () => { enhance(document); mo.observe(document.body, {childList: true, subtree: true}); });

  /* ---------------- sliding nav pill + frosted top bar */
  UI.navPill = () => {
    const nav = document.querySelector('#nav'); if (!nav) return;
    let pill = nav.querySelector('.nav-pill');
    if (!pill) { pill = document.createElement('div'); pill.className = 'nav-pill'; nav.prepend(pill); }
    const cur = nav.querySelector('[aria-current=page]');
    if (!cur) { pill.style.opacity = 0; return; }
    pill.style.opacity = 1; pill.style.height = cur.offsetHeight + 'px'; pill.style.transform = `translateY(${cur.offsetTop}px)`;
  };
  window.addEventListener('resize', () => UI.navPill());
  window.addEventListener('scroll', () => { const t = document.querySelector('.top'); if (t) t.classList.toggle('scrolled', scrollY > 8); }, {passive: true});

  /* ---------------- page transitions */
  UI.transition = fn => {
    if (document.startViewTransition && !RM.matches) return document.startViewTransition(fn);
    const r = fn(); const c = document.querySelector('#content'); if (c && !RM.matches) { c.classList.remove('page-enter'); void c.offsetWidth; c.classList.add('page-enter'); }
    return r;
  };

  /* ---------------- skeletons */
  UI.skeleton = (kind = 'default', msg = '') => {
    const line = w => `<div class="sk line" style="width:${w}%"></div>`;
    const card = (n = 3) => `<div class="skcard">${line(40)}${Array.from({length: n}, (_, i) => line(90 - i * 12)).join('')}</div>`;
    const m = msg ? `<div class="skel-msg"><span class="typing"><i></i><i></i><i></i></span>${esc(msg)}</div>` : '';
    if (kind === 'audit') return `<div class="skel" aria-busy="true">${m}<div class="skcard"><div class="skrow"><div class="sk ring"></div><div style="flex:1;display:grid;gap:10px">${line(30)}${line(60)}${line(45)}</div></div></div>${card(4)}${card(3)}</div>`;
    if (kind === 'cards') return `<div class="skel" aria-busy="true">${m}<div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(200px,1fr));gap:16px">${Array.from({length: 5}, () => `<div class="skcard">${line(50)}<div class="sk" style="height:34px;width:40%"></div></div>`).join('')}</div>${card(4)}</div>`;
    if (kind === 'table') return `<div class="skel" aria-busy="true">${m}<div class="skcard">${Array.from({length: 7}, (_, i) => line(96 - (i % 3) * 8)).join('')}</div></div>`;
    if (kind === 'images') return `<div class="skel" aria-busy="true">${m}<div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:16px">${Array.from({length: 3}, () => `<div class="skcard"><div class="sk" style="aspect-ratio:1"></div>${line(60)}</div>`).join('')}</div></div>`;
    return `<div class="skel" aria-busy="true">${m}${card(3)}</div>`;
  };

  /* ---------------- step progress for slow tasks (server answers once, so steps advance on a time estimate
     and the last step completes when the real answer arrives) */
  UI.progress = (el, steps, {estimate = 8000, title = ''} = {}) => {
    if (!el) return {done() {}, fail() {}};
    const t0 = Date.now();
    el.innerHTML = `<div class="prog" role="status" aria-live="polite">${title ? `<b>${esc(title)}</b>` : ''}<div class="bar"><i></i></div>
      <ol>${steps.map((s, i) => `<li data-i="${i}"><span class="dot"></span>${esc(s)}</li>`).join('')}</ol>
      <div class="meta"><span class="el">0 s</span><span>${estimate >= 4000 ? `usually about ${Math.round(estimate / 1000)} s` : ''}</span></div></div>`;
    const lis = [...el.querySelectorAll('li')], bar = el.querySelector('.bar i'), elx = el.querySelector('.el');
    let cur = -1;
    const set = k => { cur = k; lis.forEach((li, i) => { li.className = i < k ? 'done' : i === k ? 'now' : ''; });
      bar.style.width = Math.min(92, ((k + .5) / steps.length) * 100) + '%'; };
    set(0);
    const tick = setInterval(() => {
      const el2 = (Date.now() - t0) / 1000; if (elx) elx.textContent = `${el2.toFixed(0)} s`;
      const want = Math.min(steps.length - 1, Math.floor((Date.now() - t0) / (estimate / steps.length)));
      if (want > cur) set(want);
    }, 250);
    return {
      done() { clearInterval(tick); lis.forEach(li => li.className = 'done'); bar.style.width = '100%'; },
      fail() { clearInterval(tick); },
      elapsed: () => (Date.now() - t0) / 1000,
    };
  };

  /* ---------------- toasts with icon and undo */
  let tt;
  UI.toast = (msg, {type = 'ok', undo = null, ms = 2600} = {}) => {
    let t = document.getElementById('toast');
    if (!t) { t = document.createElement('div'); t.id = 'toast'; t.className = 'toast'; t.setAttribute('role', 'status'); document.body.appendChild(t); }
    const icon = type === 'error' ? '<svg class="ti" viewBox="0 0 24 24" fill="none" stroke="#FF7A6E" stroke-width="2.4"><path d="M12 7v6M12 17h.01"/><circle cx="12" cy="12" r="10"/></svg>'
      : '<svg class="ti" viewBox="0 0 24 24" fill="none" stroke="#4CC28C" stroke-width="2.6" stroke-linecap="round"><path d="M5 12.5l4.5 4.5L19 7.5"/></svg>';
    t.innerHTML = `${icon}<span>${esc(msg)}</span>${undo ? '<button class="undo" type="button">Undo</button>' : ''}`;
    if (undo) t.querySelector('.undo').onclick = () => { undo(); t.classList.remove('on'); };
    t.classList.add('on'); clearTimeout(tt); tt = setTimeout(() => t.classList.remove('on'), undo ? 5000 : ms);
  };

  /* ---------------- word diff (LCS over words) */
  UI.wordDiff = (a, b, specWords = []) => {
    const A = String(a || '').split(/(\s+)/).filter(x => x.length), B = String(b || '').split(/(\s+)/).filter(x => x.length);
    const n = A.length, m = B.length;
    if (n * m > 160000) return `<del>${esc(a)}</del> <ins>${esc(b)}</ins>`;
    const key = w => w.toLowerCase().replace(/[^\p{L}\p{N}]+/gu, '');
    const dp = Array.from({length: n + 1}, () => new Uint16Array(m + 1));
    for (let i = n - 1; i >= 0; i--) for (let j = m - 1; j >= 0; j--)
      dp[i][j] = key(A[i]) === key(B[j]) ? dp[i + 1][j + 1] + 1 : Math.max(dp[i + 1][j], dp[i][j + 1]);
    const spec = new Set(specWords.map(w => w.toLowerCase()));
    const wrapIns = w => /^\s+$/.test(w) ? w : spec.has(key(w)) ? `<mark class="spec" title="From your specifications: check it's right">${esc(w)}</mark>` : esc(w);
    let i = 0, j = 0, out = '', del = [], ins = [];
    const flush = () => { if (del.length) out += `<del>${esc(del.join(''))}</del>`; if (ins.length) out += `<ins>${ins.map(wrapIns).join('')}</ins>`; del = []; ins = []; };
    while (i < n && j < m) {
      if (key(A[i]) === key(B[j])) { flush(); out += wrapIns(B[j]); i++; j++; }
      else if (dp[i + 1][j] >= dp[i][j + 1]) { if (!/^\s+$/.test(A[i])) del.push(A[i]); else if (del.length) del.push(A[i]); i++; }
      else { ins.push(B[j]); j++; }
    }
    while (i < n) { if (!/^\s+$/.test(A[i]) || del.length) del.push(A[i]); i++; }
    while (j < m) { ins.push(B[j]); j++; }
    flush();
    return `<span class="diff">${out.replace(/(<del>[^<]*?)\s+<\/del>/g, '$1</del> ')}</span>`;
  };

  /* ---------------- text morph (old text -> new text, typed out) */
  UI.morph = (el, text, {speed = 14} = {}) => new Promise(res => {
    if (!el) return res();
    if (RM.matches) { el.textContent = text; return res(); }
    el.classList.add('morph', 'typing-in'); let k = 0; el.textContent = '';
    const step = () => { k = Math.min(text.length, k + Math.max(1, Math.round(text.length / 40))); el.textContent = text.slice(0, k);
      if (k < text.length) setTimeout(step, speed); else { el.classList.remove('typing-in'); res(); } };
    step();
  });

  /* ---------------- before/after slider */
  UI.compare = (before, after, {l = 'Before', r = 'After', start = 50} = {}) =>
    `<div class="ba" style="--x:${start}%"><img src="${before}" alt="${esc(l)}"><img class="after" src="${after}" alt="${esc(r)}"><span class="handle"></span>
     <span class="lbl l">${esc(l)}</span><span class="lbl r">${esc(r)}</span><input type="range" min="0" max="100" value="${start}" aria-label="Compare ${esc(l)} and ${esc(r)}"></div>`;
  document.addEventListener('input', e => { if (e.target.matches('.ba input')) e.target.closest('.ba').style.setProperty('--x', e.target.value + '%'); });

  /* ---------------- celebration */
  UI.celebrate = el => {
    if (RM.matches) return;
    const r = (el || document.body).getBoundingClientRect(), cx = r.left + r.width / 2, cy = r.top + Math.min(r.height / 2, 80);
    const cols = ['#FF5C9A', '#6C63FF', '#4CC28C', '#F0B44C', '#3D6BE0'];
    for (let i = 0; i < 26; i++) {
      const s = document.createElement('i'), a = Math.random() * Math.PI * 2, d = 60 + Math.random() * 120;
      s.className = 'burst'; s.style.cssText = `left:${cx}px;top:${cy}px;background:${cols[i % cols.length]};--dx:${Math.cos(a) * d}px;--dy:${Math.sin(a) * d + 40}px;--r:${Math.random() * 540}deg`;
      document.body.appendChild(s); setTimeout(() => s.remove(), 1200);
    }
  };

  /* ---------------- animated tab pill */
  UI.tabs = (wrap, onPick) => {
    if (!wrap) return; let pill = wrap.querySelector('.tpill');
    if (!pill) { pill = document.createElement('span'); pill.className = 'tpill'; wrap.prepend(pill); }
    const move = () => { const b = wrap.querySelector('[aria-selected=true]'); if (!b) return;
      pill.style.width = b.offsetWidth + 'px'; pill.style.transform = `translateX(${b.offsetLeft - 4}px)`; };
    wrap.querySelectorAll('button').forEach(b => b.addEventListener('click', () => {
      wrap.querySelectorAll('button').forEach(x => x.setAttribute('aria-selected', x === b)); move(); onPick && onPick(b.dataset.tab, b); }));
    requestAnimationFrame(move);
  };

  /* ---------------- command menu: Ctrl+K / Cmd+K */
  UI.openCommand = () => {
    if (document.querySelector('.cmdk-back')) return;
    const items = [...document.querySelectorAll('#nav button')].map(b => ({label: b.textContent.trim(), hint: 'Go to', run: () => b.click()}))
      .concat(UI.commands || []);
    const back = document.createElement('div'); back.className = 'cmdk-back';
    back.innerHTML = `<div class="cmdk" role="dialog" aria-label="Command menu"><input type="text" placeholder="Jump to a page or action…" aria-label="Search">
      <ul role="listbox"></ul><div class="foot"><span>↑↓ to move</span><span>Enter to open</span><span>Esc to close</span></div></div>`;
    document.body.appendChild(back);
    const inp = back.querySelector('input'), ul = back.querySelector('ul'); let sel = 0, shown = [];
    const draw = () => { const q = inp.value.toLowerCase().trim();
      shown = items.filter(i => !q || i.label.toLowerCase().includes(q) || (i.hint || '').toLowerCase().includes(q)).slice(0, 12);
      sel = Math.min(sel, Math.max(0, shown.length - 1));
      ul.innerHTML = shown.map((i, k) => `<li role="option" aria-selected="${k === sel}" data-k="${k}">${esc(i.label)}<small>${esc(i.hint || '')}</small></li>`).join('') || '<li>No matches</li>';
      ul.querySelectorAll('li[data-k]').forEach(li => li.onclick = () => run(+li.dataset.k)); };
    const close = () => back.remove();
    const run = k => { const it = shown[k]; close(); it && it.run(); };
    inp.oninput = () => { sel = 0; draw(); };
    back.addEventListener('keydown', e => { if (e.key === 'Escape') close();
      else if (e.key === 'ArrowDown') { sel = Math.min(shown.length - 1, sel + 1); draw(); e.preventDefault(); }
      else if (e.key === 'ArrowUp') { sel = Math.max(0, sel - 1); draw(); e.preventDefault(); }
      else if (e.key === 'Enter') run(sel); });
    back.addEventListener('click', e => { if (e.target === back) close(); });
    draw(); inp.focus();
  };
  document.addEventListener('keydown', e => { if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') { e.preventDefault(); UI.openCommand(); } });

  /* ---------------- "Check with ListingLens" bookmark: the user's own browser sends the page it's showing */
  /* ---------------- "Send this page" bookmark
     The bookmark runs on the shop's page in the user's own browser (so nothing is blocked), finds the ListingLens
     tab by name without reloading it, and hands the page over: hello -> ready -> page -> ack (with a short message
     that is shown on the shop's page, e.g. "Added as competitor 2"). Repeated clicks keep working, so a seller can
     go from one competitor page to the next and click the bookmark on each. */
  UI.bookmarklet = target => {
    const code = `(()=>{try{const c=document.documentElement.cloneNode(true);c.querySelectorAll('script:not([type="application/ld+json"]),style,svg,noscript,iframe,link,video').forEach(e=>e.remove());`
      + `const h='<!doctype html>'+c.outerHTML.slice(0,5e6),u=location.href,id=Math.random().toString(36).slice(2),T=${JSON.stringify(target)};`
      + `const w=window.open('','listing-checker');if(!w){alert('Please allow pop-ups for this site, then click the bookmark again.');return;}`
      + `let fresh=false;try{fresh=w.location.href==='about:blank'}catch(e){}if(fresh)w.location.href=T;`
      + `const say=(m,bad)=>{const d=document.createElement('div');d.textContent=m;d.style.cssText='position:fixed;z-index:2147483647;right:18px;top:18px;max-width:360px;padding:12px 16px;border-radius:12px;font:600 15px/1.4 system-ui,sans-serif;color:#fff;box-shadow:0 8px 28px rgba(0,0,0,.3);background:'+(bad?'#C0352B':'#1F7A55');document.body.appendChild(d);setTimeout(()=>d.remove(),4500);};`
      + `say('Sending this page to ListingLens…');let sent=false,n=0;`
      + `const f=e=>{if(e.source!==w||!e.data)return;const d=e.data;if(!sent&&(d==='lc-ready'||(d.type==='lc-ready'&&d.id===id))){sent=true;w.postMessage({type:'lc-page',id,url:u,html:h},'*');}`
      + `if(d.type==='lc-ack'&&d.id===id){clearInterval(t);removeEventListener('message',f);say('✓ '+(d.msg||'Sent to ListingLens')+(fresh?'':' Switch to its tab to see it.'));}};addEventListener('message',f);`
      + `const t=setInterval(()=>{if(++n>90){clearInterval(t);removeEventListener('message',f);if(!sent)say('ListingLens didn\\'t answer. Open it, log in, and click the bookmark again.',1);return;}`
      + `if(!sent)try{w.postMessage({type:'lc-hello',id,want:T},'*')}catch(e){}},500);}catch(x){alert('ListingLens could not read this page: '+x.message);}})();`;
    return 'javascript:' + encodeURIComponent(code);
  };
  // Tabs of the app talk to each other: a page that arrives in a freshly opened tab is offered to the other
  // ListingLens tabs first (e.g. the one on Competitor Analysis, which adds it as a competitor).
  const pagesBus = 'BroadcastChannel' in window ? new BroadcastChannel('lc-pages') : null;
  UI.offerPage = (d, ms = 800) => new Promise(res => {
    if (!pagesBus) return res(null);
    const id = d.id || Math.random().toString(36).slice(2);
    const f = e => { if (e.data && e.data.type === 'claimed' && e.data.id === id) { pagesBus.removeEventListener('message', f); res(e.data.msg || 'Sent.'); } };
    pagesBus.addEventListener('message', f);
    pagesBus.postMessage({type: 'offer', id, url: d.url, html: d.html});
    setTimeout(() => { pagesBus.removeEventListener('message', f); res(null); }, ms);
  });
  UI.claimPages = fn => pagesBus && pagesBus.addEventListener('message', e => {
    if (!e.data || e.data.type !== 'offer') return;
    const msg = fn(e.data);
    if (msg) pagesBus.postMessage({type: 'claimed', id: e.data.id, msg});
  });
  UI.openedByBookmark = () => !!window.opener && performance.now() < 30000;
  UI.receivePage = cb => {
    try { if (!window.name) window.name = 'listing-checker'; } catch (x) {}   // so the bookmark finds this tab when it can
    const done = new Set();
    addEventListener('message', e => {
      const d = e.data;
      if (!d || !e.source) return;
      if (d.type === 'lc-hello') {               // a bookmark is looking for us: if it wants another page of the app, go there
        try { const want = new URL(d.want); if (want.pathname !== location.pathname) { location.href = d.want; return; } } catch (x) {}
        e.source.postMessage({type: 'lc-ready', id: d.id}, '*');
      } else if (d.type === 'lc-page' && typeof d.html === 'string') {
        const key = d.id || d.url + d.html.length;
        if (done.has(key)) return;
        done.add(key);
        const src = e.source;
        Promise.resolve().then(() => cb(d)).catch(x => { console.error(x); }).then(msg => {
          try { src.postMessage({type: 'lc-ack', id: d.id, msg: typeof msg === 'string' ? msg : undefined}, '*'); } catch (x) {}
        });
      }
    });
    if (window.opener) { try { window.opener.postMessage('lc-ready', '*'); } catch (e) {} }   // bookmarks saved before this version
  };

  /* ---------------- help assistant */
  const LANG_OPTS = [['auto', 'Auto language'], ['en', 'English'], ['hi', 'हिन्दी'], ['hinglish', 'Hinglish'], ['bn', 'বাংলা'], ['mr', 'मराठी'],
    ['te', 'తెలుగు'], ['ta', 'தமிழ்'], ['gu', 'ગુજરાતી'], ['kn', 'ಕನ್ನಡ'], ['ml', 'മലയാളം'], ['pa', 'ਪੰਜਾਬੀ'], ['or', 'ଓଡ଼ିଆ']];
  const chat = {open: false, history: [], lang: (() => { try { return localStorage.getItem('lc-lang') || 'auto'; } catch (e) { return 'auto'; } })()};
  UI.assistant = ({enabled = true} = {}) => {
    if (!enabled || document.querySelector('.ask-fab')) return;
    const fab = document.createElement('button'); fab.className = 'ask-fab'; fab.type = 'button'; fab.setAttribute('aria-label', 'Ask for help about this page');
    fab.innerHTML = '<svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12a8 8 0 0 1-11.6 7.1L4 20l1-4.6A8 8 0 1 1 21 12z"/><path d="M9.5 9.5a2.5 2.5 0 1 1 3.5 2.3c-.6.3-1 .8-1 1.5V14M12 17h.01"/></svg><span class="badge"></span>';
    document.body.appendChild(fab);
    fab.onclick = () => chat.open ? closeChat() : openChat();
  };
  const closeChat = () => { chat.open = false; document.querySelector('.ask')?.remove(); };
  const openChat = async () => {
    chat.open = true; document.querySelector('.ask-fab .badge')?.remove();
    const p = document.createElement('section'); p.className = 'ask'; p.setAttribute('aria-label', 'Help assistant');
    p.innerHTML = `<header><div><b>Ask about this page</b><small>Simple answers, in your language</small></div>
      <select aria-label="Answer language">${LANG_OPTS.map(([k, l]) => `<option value="${k}" ${k === chat.lang ? 'selected' : ''}>${l}</option>`).join('')}</select>
      <button class="x" type="button" aria-label="Close">×</button></header>
      <div class="log" aria-live="polite"></div><div class="chips"></div>
      <form><input type="text" placeholder="Type a question… (English, हिन्दी, Hinglish…)" aria-label="Your question" autocomplete="off"><button class="btn primary small" type="submit">Ask</button></form>`;
    document.body.appendChild(p);
    const log = p.querySelector('.log'), chips = p.querySelector('.chips'), inp = p.querySelector('input');
    p.querySelector('.x').onclick = closeChat;
    p.querySelector('select').onchange = e => { chat.lang = e.target.value; try { localStorage.setItem('lc-lang', chat.lang); } catch (x) {} };
    const add = (cls, text) => { const d = document.createElement('div'); d.className = 'msg ' + cls; d.textContent = text; log.appendChild(d); log.scrollTop = log.scrollHeight; return d; };
    chat.history.forEach(h => add(h.role === 'user' ? 'me' : 'bot', h.text));
    const setChips = qs => { chips.innerHTML = qs.map(q => `<button type="button">${esc(q)}</button>`).join(''); chips.querySelectorAll('button').forEach(b => b.onclick = () => ask(b.textContent)); };
    try { const r = await fetch('/api/assistant/quick?page=' + encodeURIComponent(UI.page())); setChips((await r.json()).questions || []); } catch (e) {}
    if (!chat.history.length) add('bot', 'Hi! Ask me anything about this page, like “What should I fix first?” or “मेरा स्कोर कम क्यों है?”');
    const ask = async q => {
      q = (q || '').trim(); if (!q || chat.busy) return; chat.busy = true; p.classList.add('busy'); add('me', q); chat.history.push({role: 'user', text: q}); inp.value = '';
      const t = add('bot', ''); t.innerHTML = '<span class="typing"><i></i><i></i><i></i></span>';
      try {
        let ctx = {}; try { ctx = UI.pageContext() || {}; } catch (e) {}
        const r = await fetch('/api/assistant', {method: 'POST', headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({question: q, page: UI.page(), context: ctx, lang: chat.lang, history: chat.history.slice(-6)})});
        const j = await r.json(); if (!r.ok) throw new Error(j.detail || 'The assistant is unavailable.');
        t.textContent = j.answer; chat.history.push({role: 'bot', text: j.answer});
        if (j.note) add('note', j.note);
        if (j.follow_ups?.length) setChips(j.follow_ups);
      } catch (e) { t.textContent = e.message; }
      finally { chat.busy = false; p.classList.remove('busy'); }
      log.scrollTop = log.scrollHeight;
    };
    p.querySelector('form').onsubmit = e => { e.preventDefault(); ask(inp.value); };
    inp.focus();
  };
})();
