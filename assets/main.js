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

})();
