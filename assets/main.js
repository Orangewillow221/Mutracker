// μTracker site — section nav, figure lightbox, copy buttons.
(function () {
  "use strict";

  // --- in-page navigation: highlight the section in view ------------------
  var links = Array.prototype.slice.call(
    document.querySelectorAll(".section-nav a[href^='#']")
  );
  if (links.length && "IntersectionObserver" in window) {
    var byId = {};
    links.forEach(function (a) {
      var id = a.getAttribute("href").slice(1);
      (byId[id] = byId[id] || []).push(a);
    });

    var observer = new IntersectionObserver(
      function (entries) {
        entries.forEach(function (entry) {
          if (!entry.isIntersecting) return;
          links.forEach(function (a) { a.classList.remove("is-active"); });
          (byId[entry.target.id] || []).forEach(function (a) {
            a.classList.add("is-active");
          });
        });
      },
      { rootMargin: "-15% 0px -70% 0px" }
    );

    Object.keys(byId).forEach(function (id) {
      var el = document.getElementById(id);
      if (el) observer.observe(el);
    });
  }

  // --- figures: click to zoom (works for <img> and inlined <svg>) --------
  (function () {
    var figs = document.querySelectorAll(".fig");
    if (!figs.length) return;
    var box = document.createElement("div");
    box.className = "lightbox";
    box.hidden = true;
    var inner = document.createElement("div");
    inner.className = "lightbox-inner";
    box.appendChild(inner);
    document.body.appendChild(box);

    function close() {
      box.hidden = true;
      inner.textContent = "";
      document.body.style.overflow = "";
    }
    function open(fig) {
      inner.textContent = "";
      var vec = fig.querySelector(".fig-vec");
      if (!vec) return;
      if (vec.tagName === "IMG") {
        var im = document.createElement("img");
        im.src = vec.currentSrc || vec.src;
        im.alt = vec.alt || "";
        inner.appendChild(im);
      } else {
        var clone = vec.cloneNode(true);
        clone.style.width = "92vw";
        clone.style.maxWidth = "1100px";
        clone.style.height = "auto";
        clone.style.background = "#ffffff";
        inner.appendChild(clone);
      }
      box.hidden = false;
      document.body.style.overflow = "hidden";
    }
    for (var i = 0; i < figs.length; i++) {
      (function (fig) {
        var stage = fig.querySelector(".fig-stage") || fig;
        stage.addEventListener("click", function (e) {
          if (e.target.closest(".fig-vec")) open(fig);
        });
      })(figs[i]);
    }
    box.addEventListener("click", close);
    document.addEventListener("keydown", function (e) {
      if (e.key === "Escape") close();
    });
  })();

  // --- code blocks: copy to clipboard -------------------------------------
  Array.prototype.forEach.call(
    document.querySelectorAll("[data-copy]"),
    function (btn) {
      btn.addEventListener("click", function () {
        var target = document.querySelector(btn.dataset.copy);
        if (!target || !navigator.clipboard) return;
        navigator.clipboard.writeText(target.textContent.trim()).then(
          function () {
            var label = btn.textContent;
            btn.textContent = "Copied";
            setTimeout(function () { btn.textContent = label; }, 1400);
          },
          function () {}
        );
      });
    }
  );
  // --- demo slots: swap in a player when the clip exists -------------------
  Array.prototype.forEach.call(
    document.querySelectorAll(".demo-slot[data-video]"),
    function (fig) {
      var src = fig.getAttribute("data-video");
      if (!src || !window.fetch) return;
      fetch(src, { method: "HEAD" }).then(
        function (res) {
          if (!res.ok) return;
          var frame = fig.querySelector(".demo-frame");
          if (!frame) return;
          var video = document.createElement("video");
          video.controls = true;
          video.muted = true;
          video.loop = true;
          video.playsInline = true;
          video.preload = "metadata";
          var poster = fig.getAttribute("data-poster");
          if (poster) video.poster = poster;
          var source = document.createElement("source");
          source.src = src;
          source.type = "video/mp4";
          video.appendChild(source);
          frame.textContent = "";
          frame.classList.add("has-video");
          frame.appendChild(video);
        },
        function () {}
      );
    }
  );
  // --- hero background clip: play only while visible ----------------------
  (function () {
    var video = document.querySelector(".hero-bg video");
    if (!video) return;

    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
      video.autoplay = false;
      video.pause();
      return;
    }

    if (!("IntersectionObserver" in window)) {
      video.play().catch(function () {});
      return;
    }

    new IntersectionObserver(function (entries) {
      entries.forEach(function (entry) {
        if (entry.isIntersecting) video.play().catch(function () {});
        else video.pause();
      });
    }, { threshold: .15 }).observe(video);
  })();

  // --- demo clips: force (re)play when visible; retry if autoplay is blocked --
  (function () {
    var reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    var videos = document.querySelectorAll(".demo-frame.has-demo video");
    if (!videos.length) return;

    function tryPlay(v) { if (v && v.paused) v.play().catch(function () {}); }

    if (reduce || !("IntersectionObserver" in window)) {
      Array.prototype.forEach.call(videos, tryPlay);
      return;
    }
    var io = new IntersectionObserver(function (entries) {
      entries.forEach(function (entry) {
        if (entry.isIntersecting) tryPlay(entry.target);
      });
    }, { threshold: .1 });
    Array.prototype.forEach.call(videos, function (v) {
      io.observe(v);
      v.addEventListener("loadeddata", function () { tryPlay(v); });
      setTimeout(function () { tryPlay(v); }, 400);
    });
  })();

  // --- scroll progress bar + scrolled nav ---------------------------------
  (function () {
    var bar = document.createElement("div");
    bar.className = "scroll-progress";
    bar.setAttribute("aria-hidden", "true");
    document.body.appendChild(bar);

    var nav = document.querySelector(".nav-main");
    var ticking = false;

    function update() {
      ticking = false;
      var doc = document.documentElement;
      var max = doc.scrollHeight - window.innerHeight;
      var p = max > 0 ? Math.min(1, Math.max(0, window.scrollY / max)) : 0;
      bar.style.transform = "scaleX(" + p + ")";
      if (nav) nav.classList.toggle("is-scrolled", window.scrollY > 6);
    }

    window.addEventListener("scroll", function () {
      if (!ticking) { ticking = true; requestAnimationFrame(update); }
    }, { passive: true });

    update();
  })();

  // --- reveal sections and figures on scroll ------------------------------
  (function () {
    var els = document.querySelectorAll(".section, .fig");
    if (!els.length) return;

    Array.prototype.forEach.call(
      document.querySelectorAll(".fig svg .bar"),
      function (bar, i) { bar.style.transitionDelay = (i * .08) + "s"; }
    );
    Array.prototype.forEach.call(
      document.querySelectorAll(".fig svg .hval"),
      function (val, i) { val.style.transitionDelay = (.55 + i * .08) + "s"; }
    );

    var reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (!("IntersectionObserver" in window) || reduce) {
      Array.prototype.forEach.call(els, function (el) {
        el.classList.add("is-visible");
      });
      return;
    }

    var io = new IntersectionObserver(function (entries) {
      entries.forEach(function (entry) {
        if (!entry.isIntersecting) return;
        entry.target.classList.add("is-visible");
        io.unobserve(entry.target);
      });
    }, { rootMargin: "0px 0px -8% 0px", threshold: .04 });

    Array.prototype.forEach.call(els, function (el) { io.observe(el); });
  })();

  // --- count-up headline metrics when they scroll into view ---------------
  (function () {
    var figs = document.querySelectorAll(".fig");
    var reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

    function showFinal(el) { el.textContent = el.getAttribute("data-count"); }

    function animate(el, target, dec, delay) {
      setTimeout(function () {
        var dur = 1150, t0 = null;
        function frame(ts) {
          if (!t0) t0 = ts;
          var p = Math.min(1, (ts - t0) / dur);
          var eased = 1 - Math.pow(1 - p, 3); // easeOutCubic
          el.textContent = (target * eased).toFixed(dec);
          if (p < 1) requestAnimationFrame(frame);
          else el.textContent = target.toFixed(dec);
        }
        requestAnimationFrame(frame);
      }, delay);
    }

    var counters = document.querySelectorAll("[data-count]");
    if (reduce || !("IntersectionObserver" in window) || !counters.length) {
      Array.prototype.forEach.call(counters, showFinal);
      return;
    }

    var io = new IntersectionObserver(function (entries) {
      entries.forEach(function (entry) {
        if (!entry.isIntersecting) return;
        var vals = entry.target.querySelectorAll("[data-count]");
        Array.prototype.forEach.call(vals, function (el, i) {
          var raw = el.getAttribute("data-count");
          var target = parseFloat(raw);
          if (isNaN(target)) { showFinal(el); return; }
          var dec = (raw.split(".")[1] || "").length;
          // Synced with the .hval fade-in delay: .55s + i*.08s
          animate(el, target, dec, 550 + i * 80);
        });
        io.unobserve(entry.target);
      });
    }, { rootMargin: "0px 0px -8% 0px", threshold: .04 });

    Array.prototype.forEach.call(figs, function (fig) {
      if (fig.querySelector("[data-count]")) io.observe(fig);
    });
  })();

  // --- theme toggle (light / dark) -----------------------------------------
  (function () {
    var btn = document.querySelector(".theme-toggle");
    if (!btn) return;
    var meta = document.getElementById("meta-theme-color");
    function apply(t) {
      if (t === "dark") document.documentElement.setAttribute("data-theme", "dark");
      else document.documentElement.removeAttribute("data-theme");
      if (meta) meta.setAttribute("content", t === "dark" ? "#1b1f27" : "#ffffff");
    }
    btn.addEventListener("click", function () {
      var cur = document.documentElement.getAttribute("data-theme") === "dark" ? "dark" : "light";
      var next = cur === "dark" ? "light" : "dark";
      try { localStorage.setItem("theme", next); } catch (e) {}
      apply(next);
    });
    var mq = window.matchMedia("(prefers-color-scheme: dark)");
    if (mq.addEventListener) {
      mq.addEventListener("change", function (e) {
        try { if (localStorage.getItem("theme")) return; } catch (err) { return; }
        apply(e.matches ? "dark" : "light");
      });
    }
  })();

  // --- back-to-top button with scroll-progress ring -----------------------
  (function () {
    var reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    var btn = document.createElement("button");
    btn.type = "button";
    btn.className = "to-top";
    btn.setAttribute("aria-label", "Back to top");
    btn.innerHTML =
      '<svg viewBox="0 0 40 40" width="40" height="40" aria-hidden="true">' +
        '<circle class="ring-bg" cx="20" cy="20" r="17" fill="none" stroke-width="2.5"/>' +
        '<circle class="ring-fg" cx="20" cy="20" r="17" fill="none" stroke-width="2.5" stroke-linecap="round" transform="rotate(-90 20 20)"/>' +
        '<path class="tt-arrow" d="M20 12.5 L20 27.5 M14 18.5 L20 12.5 L26 18.5" fill="none" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>' +
      '</svg>';
    document.body.appendChild(btn);

    var fg = btn.querySelector(".ring-fg");
    var CIRC = 2 * Math.PI * 17; // ≈106.81
    fg.style.strokeDasharray = CIRC;
    fg.style.strokeDashoffset = CIRC;

    var ticking = false, visible = false;
    function update() {
      ticking = false;
      var max = document.documentElement.scrollHeight - window.innerHeight;
      var p = max > 0 ? Math.min(1, Math.max(0, window.scrollY / max)) : 0;
      fg.style.strokeDashoffset = CIRC * (1 - p);
      var show = p > 0.06;
      if (show !== visible) {
        visible = show;
        btn.classList.toggle("is-visible", show);
      }
    }
    btn.addEventListener("click", function () {
      window.scrollTo({ top: 0, behavior: reduce ? "auto" : "smooth" });
    });
    window.addEventListener("scroll", function () {
      if (!ticking) { ticking = true; requestAnimationFrame(update); }
    }, { passive: true });
    update();
  })();

  // --- interactive vector figures: inline-SVG hydration + panel magnify ---
  // Figures ship as <img> + a JSON spec. Here we fetch the (cached) SVG and
  // inline it for real DOM access. Hovering a sub-panel (a/b/c/d …) magnifies
  // that whole panel in a floating loupe; clicking still opens the full-figure
  // lightbox (handled above). No-JS keeps the <img>.
  (function () {
    "use strict";
    var figs = document.querySelectorAll(".fig");
    if (!figs.length || !window.fetch) return;

    // ---- in-place loupe (one shared overlay for every figure) ------------
    // Each figure's SVG is rasterized once to a cached image (warmed in the
    // background on hydration); hovering a sub-panel draws that panel's
    // region — the image AND any boxes / annotations drawn over it — into a
    // canvas with a single drawImage. One GPU blit stays fast even for figures
    // with tens of thousands of nodes (fig5), and the boxes live in the
    // figure's own coordinate system so they can never misalign. The overlay
    // stays in the DOM at opacity 0 when idle — we never toggle display, so the
    // grow/shrink transition runs cleanly both ways. pointer-events is off so
    // the real image keeps hover state; a short hide delay lets the cursor move
    // between adjacent panels without flicker.
    var loupe = document.createElement("div");
    loupe.className = "fig-loupe";
    loupe.setAttribute("aria-hidden", "true");
    var lcanvas = document.createElement("canvas");
    loupe.appendChild(lcanvas);
    document.body.appendChild(loupe);
    var ctx = lcanvas.getContext("2d");
    var hideTimer = null;
    // bumped on every show/hide; a late raster callback checks it so the loupe
    // can't pop up after the cursor has already left the panel.
    var hoverToken = 0;

    var rasters = new Map();        // srcSvg -> {img,rw,rh} | null (failed) | undefined (building)
    var rasterWaiting = new Map();  // srcSvg -> [cb] while building

    function placeLoupe(r, scale) {
      var cx = r.left + r.width / 2, cy = r.top + r.height / 2;
      var fw = r.width * scale, fh = r.height * scale;
      var m = 12, vw = window.innerWidth, vh = window.innerHeight;
      var left = cx - fw / 2, top = cy - fh / 2;
      if (left < m) left = m;
      if (top < m) top = m;
      if (left + fw > vw - m) left = vw - m - fw;
      if (top + fh > vh - m) top = vh - m - fh;
      return { left: left, top: top, fw: fw, fh: fh };
    }
    // a panel rect (x,y,w,h in the svg's viewBox user units) -> on-screen rect
    function vbToScreen(svg, reg) {
      var sr = svg.getBoundingClientRect();
      var vb = (svg.viewBox && svg.viewBox.baseVal) || null;
      if (vb && vb.width) {
        var sx = sr.width / vb.width, sy = sr.height / vb.height;
        return { left: sr.left + (reg.x - vb.x) * sx,
                 top: sr.top + (reg.y - vb.y) * sy,
                 width: reg.w * sx, height: reg.h * sy };
      }
      return { left: sr.left + reg.x, top: sr.top + reg.y, width: reg.w, height: reg.h };
    }
    // serialize the figure to a standalone SVG image and decode it once.
    function rasterize(svg, cb) {
      if (rasters.has(svg)) {
        var cur = rasters.get(svg);
        if (cur === undefined) { (rasterWaiting.get(svg) || []).push(cb); return; }
        cb(cur); return;
      }
      rasters.set(svg, undefined); // building
      var waiters = [cb];
      rasterWaiting.set(svg, waiters);
      function finish(entry) {
        rasters.set(svg, entry);
        rasterWaiting.delete(svg);
        for (var i = 0; i < waiters.length; i++) waiters[i](entry);
      }
      try {
        var clone = svg.cloneNode(true);
        if (!clone.getAttribute("xmlns")) clone.setAttribute("xmlns", "http://www.w3.org/2000/svg");
        var vb = (svg.viewBox && svg.viewBox.baseVal) || null;
        var cw = svg.clientWidth || (vb && vb.width) || 800;
        var rw = Math.min(2000, Math.round(cw * 2));
        var rh = vb && vb.width ? Math.round(rw * vb.height / vb.width)
                                : Math.round(((svg.clientHeight || cw) * 2));
        clone.setAttribute("width", rw);
        clone.setAttribute("height", rh);
        var str = new XMLSerializer().serializeToString(clone);
        var blob = new Blob([str], { type: "image/svg+xml" });
        var url = URL.createObjectURL(blob);
        var img = new Image();
        img.onload = function () { URL.revokeObjectURL(url); finish({ img: img, rw: rw, rh: rh }); };
        img.onerror = function () { URL.revokeObjectURL(url); finish(null); };
        img.src = url;
      } catch (e) {
        finish(null);
      }
    }
    function drawLoupe(svg, entry, reg, myToken) {
      if (myToken !== hoverToken) return;
      var r = vbToScreen(svg, reg);
      if (r.width < 2 || r.height < 2) return;
      // small panels get more magnification, large panels less; clamp to taste
      var scale = Math.max(1.3, Math.min(620 / Math.max(r.width, r.height), 2.6));
      var p = placeLoupe(r, scale);
      if (hideTimer) { clearTimeout(hideTimer); hideTimer = null; }
      var cw = Math.max(1, Math.round(r.width * scale));
      var ch = Math.max(1, Math.round(r.height * scale));
      lcanvas.width = cw; lcanvas.height = ch;
      lcanvas.style.width = r.width + "px";
      lcanvas.style.height = r.height + "px";
      ctx.clearRect(0, 0, cw, ch);
      if (entry && entry.img) {
        var vb = (svg.viewBox && svg.viewBox.baseVal) || null;
        var vbx = vb ? vb.x : 0, vby = vb ? vb.y : 0;
        var vw = vb ? vb.width : svg.getBoundingClientRect().width;
        var vh = vb ? vb.height : svg.getBoundingClientRect().height;
        var kx = entry.rw / vw, ky = entry.rh / vh;
        try {
          ctx.drawImage(entry.img,
            (reg.x - vbx) * kx, (reg.y - vby) * ky, reg.w * kx, reg.h * ky,
            0, 0, cw, ch);
        } catch (e) { /* tainted canvas — leave blank */ }
      }
      loupe.style.left = p.left + "px";
      loupe.style.top = p.top + "px";
      loupe.style.width = p.fw + "px";
      loupe.style.height = p.fh + "px";
      lcanvas.style.left = ((p.fw - r.width) / 2) + "px";
      lcanvas.style.top = ((p.fh - r.height) / 2) + "px";
      // restart the grow from scale(1) without a visible flash: kill the
      // transition, snap to 1, force one reflow, then re-enable and animate.
      lcanvas.style.transition = "none";
      lcanvas.style.transform = "scale(1)";
      void lcanvas.offsetWidth;
      lcanvas.style.transition = "";
      lcanvas.style.transform = "scale(" + scale + ")";
      loupe.classList.add("is-on");
    }
    function showLoupe(svg, reg) {
      var myToken = ++hoverToken;
      rasterize(svg, function (entry) { drawLoupe(svg, entry, reg, myToken); });
    }
    function hideLoupe() {
      hoverToken++; // invalidate any pending raster callback
      if (hideTimer) clearTimeout(hideTimer);
      hideTimer = setTimeout(function () {
        loupe.classList.remove("is-on"); // fade out + drop shadow
        lcanvas.style.transform = "scale(1)"; // shrink back while fading
      }, 90);
    }

    function namespaceIds(svg, prefix) {
      var idMap = {}, seen = {};
      var withIds = svg.querySelectorAll("[id]");
      for (var i = 0; i < withIds.length; i++) {
        var old = withIds[i].getAttribute("id");
        if (!old) continue;
        if (!seen[old]) { seen[old] = 1; idMap[old] = prefix + old; withIds[i].setAttribute("id", prefix + old); }
        else withIds[i].removeAttribute("id");
      }
      var refAttrs = ["href", "xlink:href", "clip-path", "mask", "fill", "stroke", "filter", "marker-start", "marker-mid", "marker-end"];
      var all = svg.querySelectorAll("*");
      for (var j = 0; j < all.length; j++) {
        var el = all[j];
        for (var a = 0; a < refAttrs.length; a++) {
          var attr = refAttrs[a];
          var v = el.getAttribute(attr);
          if (!v) continue;
          var nv = v.replace(/url\(#([^)]+)\)/g, function (_, id) { return idMap[id] ? "url(#" + idMap[id] + ")" : v; });
          if (nv === v) nv = v.replace(/^#([^#?]+)$/, function (_, id) { return idMap[id] ? "#" + idMap[id] : v; });
          if (nv !== v) el.setAttribute(attr, nv);
        }
      }
    }

    // ---- panel partition (mirrors devdocs/panelcheck.py) ------------------
    // Each sub-panel is labeled with a single letter (a, b, c, d …) whose
    // bbox lives in the figure spec's hotspots. We rebuild the panel grid from
    // those labels: rows are clustered globally by label y (labels in one row
    // share nearly the same y), columns are clustered *per row* by label x
    // (panels in different rows may start at different x — e.g. fig4), and a
    // lone label in its row spans the full figure width.
    function cluster1d(vals, tol) {
      var v = vals.slice().sort(function (a, b) { return a - b; });
      var out = [], cur = [];
      for (var i = 0; i < v.length; i++) {
        if (cur.length && Math.abs(v[i] - cur[cur.length - 1]) <= tol) cur.push(v[i]);
        else { if (cur.length) out.push(cur); cur = [v[i]]; }
      }
      if (cur.length) out.push(cur);
      return out.map(function (c) {
        return c.reduce(function (s, x) { return s + x; }, 0) / c.length;
      });
    }
    function computePanels(spec) {
      var vb = spec.viewBox || [0, 0];
      var W = vb[0], H = vb[1];
      var labs = (spec.hotspots || []).filter(function (h) {
        return /^[a-z]$/.test(h.text || "") && !h.axis && !h.num && (h.h || 0) >= 13;
      });
      var rowC = cluster1d(labs.map(function (l) { return l.y; }), 22);
      var rowB = [0];
      for (var i = 0; i < rowC.length - 1; i++) rowB.push((rowC[i] + rowC[i + 1]) / 2);
      rowB.push(H);
      var rows = rowC.map(function () { return []; });
      for (var k = 0; k < labs.length; k++) {
        var l = labs[k], r = 0;
        for (var i2 = 1; i2 < rowC.length; i2++)
          if (Math.abs(rowC[i2] - l.y) < Math.abs(rowC[r] - l.y)) r = i2;
        rows[r].push(l);
      }
      var rects = [];
      for (var r2 = 0; r2 < rows.length; r2++) {
        var rl = rows[r2].slice().sort(function (a, b) { return a.x - b.x; });
        var colB = [0];
        for (var j = 0; j < rl.length - 1; j++) colB.push((rl[j].x + rl[j + 1].x) / 2);
        colB.push(W);
        for (var m = 0; m < rl.length; m++) {
          rects.push({ label: rl[m].text, x: colB[m], y: rowB[r2],
                       w: colB[m + 1] - colB[m], h: rowB[r2 + 1] - rowB[r2] });
        }
      }
      return rects;
    }
    function panelAt(panels, vx, vy) {
      for (var i = 0; i < panels.length; i++) {
        var p = panels[i];
        if (vx >= p.x && vx <= p.x + p.w && vy >= p.y && vy <= p.y + p.h) return p;
      }
      return null;
    }
    function cursorToVB(svg, e) {
      var sr = svg.getBoundingClientRect();
      var vb = (svg.viewBox && svg.viewBox.baseVal) || null;
      if (vb && vb.width) {
        return { x: (e.clientX - sr.left) * (vb.width / sr.width) + (vb.x || 0),
                 y: (e.clientY - sr.top) * (vb.height / sr.height) + (vb.y || 0) };
      }
      return { x: e.clientX - sr.left, y: e.clientY - sr.top };
    }
    function bindPanels(svg, panels) {
      var current = null;
      svg.addEventListener("mousemove", function (e) {
        var pt = cursorToVB(svg, e);
        var hit = panelAt(panels, pt.x, pt.y);
        if (hit === current) return;        // still inside the same panel
        current = hit;
        if (hit) showLoupe(svg, hit); else hideLoupe();
      });
      svg.addEventListener("mouseleave", function () { current = null; hideLoupe(); });
    }

    function setupInteractions(fig, svg, panels) {
      bindPanels(svg, panels);
      // rasterize the figure in the background so the first hover is instant
      var warm = function () { try { rasterize(svg, function () {}); } catch (e) {} };
      if (window.requestIdleCallback) requestIdleCallback(warm, { timeout: 3000 });
      else setTimeout(warm, 0);
    }

    var seq = 0;
    function hydrate(fig) {
      var img = fig.querySelector(".fig-vec");
      var sc = fig.querySelector('script[data-fig-spec]');
      if (!img || !sc || img.tagName !== "IMG") return;
      var src = img.currentSrc || img.src;
      if (!src) return;
      var panels = [];
      try { panels = computePanels(JSON.parse(sc.textContent)); } catch (e) {}
      fetch(src, { cache: "force-cache" }).then(function (res) {
        if (!res.ok) throw new Error("svg " + res.status);
        return res.text();
      }).then(function (svgText) {
        var wrap = document.createElement("div");
        wrap.innerHTML = svgText;
        var svg = wrap.querySelector("svg");
        if (!svg) return;
        namespaceIds(svg, "mtf" + (++seq) + "__");
        svg.setAttribute("class", "fig-vec");
        svg.setAttribute("aria-label", img.alt || "");
        img.parentNode.replaceChild(svg, img);
        setupInteractions(fig, svg, panels);
      }).catch(function () { /* keep <img> fallback */ });
    }

    if ("IntersectionObserver" in window) {
      var io = new IntersectionObserver(function (entries) {
        for (var i = 0; i < entries.length; i++) {
          if (entries[i].isIntersecting) { hydrate(entries[i].target); io.unobserve(entries[i].target); }
        }
      }, { rootMargin: "300px 0px" });
      for (var f = 0; f < figs.length; f++) {
        if (figs[f].querySelector('script[data-fig-spec]')) io.observe(figs[f]);
      }
    } else {
      for (var g = 0; g < figs.length; g++) {
        if (figs[g].querySelector('script[data-fig-spec]')) hydrate(figs[g]);
      }
    }
  })();
})();
