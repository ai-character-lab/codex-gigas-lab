/* Codex Gigas Forensic Showcase — vanilla JS, zero external dependencies */
(() => {
  const SVG_NS = "http://www.w3.org/2000/svg";
  const el = (tag, attrs = {}, text = "") => {
    const n = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
    if (text) n.textContent = text;
    return n;
  };

  // Reading progress bar
  const fill = document.getElementById("scrollFill");
  window.addEventListener("scroll", () => {
    const h = document.documentElement.scrollHeight - window.innerHeight;
    fill.style.width = `${h > 0 ? Math.min(100, (window.scrollY / h) * 100) : 0}%`;
  }, { passive: true });

  fetch("data/codex_showcase.json")
    .then((r) => r.json())
    .then((DATA) => {
      initSpine(DATA.spine);
      initCurvature(DATA.curvature);
      initLineup(DATA.calibration);
      initHTR(DATA.htr);
    })
    .catch((err) => {
      console.error("Failed to load codex_showcase.json", err);
    });

            updateUI();
          });
          chapWrap.appendChild(btn);
          return { btn, time: Number(ch.time || 0) };
        });

        const updateUI = () => {
          const cur = audio.currentTime || 0;
          const dur = Number.isFinite(audio.duration) && audio.duration > 0 ? audio.duration : Number(cfg.durationSec || 0);
          timeEl.textContent = `${fmt(cur)} / ${dur > 0 ? fmt(dur) : (cfg.durationLabel || "0:00")}`;
          if (dur > 0) seek.value = String(Math.min(100, (cur / dur) * 100));
          playBtn.textContent = audio.paused ? "\u25B6" : "\u275A\u275A";
          playBtn.setAttribute("aria-label", audio.paused ? "Play essay audio" : "Pause essay audio");
          let activeIdx = -1;
          for (let i = 0; i < chapBtns.length; i++) {
            if (cur >= chapBtns[i].time - 0.1) activeIdx = i;
          }
          chapBtns.forEach((c, idx) => c.btn.classList.toggle("is-active", idx === activeIdx));
        };

        playBtn.addEventListener("click", () => {
          if (audio.paused) audio.play().catch(() => {});
          else audio.pause();
        });
        seek.addEventListener("input", () => {
          const dur = Number.isFinite(audio.duration) && audio.duration > 0 ? audio.duration : Number(cfg.durationSec || 0);
          if (dur > 0) audio.currentTime = (Number(seek.value) / 100) * dur;
          updateUI();
        });
        speedBtn.addEventListener("click", () => {
          speedIdx = (speedIdx + 1) % speeds.length;
          audio.playbackRate = speeds[speedIdx];
          speedBtn.textContent = `${speeds[speedIdx]}\u00D7`;
        });
        ["timeupdate", "loadedmetadata", "play", "pause", "ended"].forEach((ev) => audio.addEventListener(ev, updateUI));
        card.hidden = false;
      })
      .catch(() => {
        // Silently stay hidden when no voiceover track has been published yet
      });
  }

  /* ── 1. True-Color 621-Folio Spine Scrubber ── */
  function initSpine(spine) {
    const canvas = document.getElementById("spineCanvas");
    const stage = document.getElementById("spineStage");
    const marker = document.getElementById("spineMarker");
    const presets = document.querySelectorAll("#spinePresets button");
    const roSwatch = document.getElementById("roSwatch");
    const roLabel = document.getElementById("roLabel");
    const roSection = document.getElementById("roSection");
    const roL = document.getElementById("roL");
    const roZ = document.getElementById("roZ");
    const roAnom = document.getElementById("roAnom");
    const roLink = document.getElementById("roLink");

    const draw = () => {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = Math.max(300, stage.clientWidth);
      const h = 150;
      canvas.width = w * dpr;
      canvas.height = h * dpr;
      const ctx = canvas.getContext("2d");
      ctx.scale(dpr, dpr);
      const barW = w / spine.length;
      for (let i = 0; i < spine.length; i++) {
        const s = spine[i];
        ctx.fillStyle = s.rgb;
        ctx.fillRect(i * barW, 0, Math.ceil(barW + 0.5), h - 22);
        // Subtle darkening bar along bottom edge
        const darkNorm = Math.max(0, Math.min(1, (s.dz + 2) / 7.5));
        ctx.fillStyle = s.dz >= 4.0 ? "#B23028" : "#264B73";
        ctx.globalAlpha = 0.25 + darkNorm * 0.75;
        ctx.fillRect(i * barW, h - 22, Math.ceil(barW + 0.5), 22);
        ctx.globalAlpha = 1;
      }
      // Subtle highlight notch at Devil spread (f. 289v-290r)
      const di = spine.findIndex((p) => p.label === "f. 290r");
      if (di >= 0) {
        ctx.fillStyle = "#F5EFE2";
        ctx.fillRect(di * barW - 1, 0, 2, h - 22);
      }
    };

    const selectIdx = (idx) => {
      const i = Math.max(0, Math.min(spine.length - 1, idx));
      const s = spine[i];
      marker.style.left = `${((i + 0.5) / spine.length) * 100}%`;
      stage.setAttribute("aria-valuenow", String(i + 1));
      roSwatch.style.background = s.rgb;
      roLabel.textContent = s.label;
      roSection.textContent = s.sec_lbl + (s.miss ? " · near missing leaf" : "");
      roL.textContent = s.L.toFixed(1);
      roZ.textContent = `${s.dz >= 0 ? "+" : ""}${s.dz.toFixed(2)} sd`;
      roZ.style.color = s.dz >= 3.5 ? "#B23028" : "inherit";
      roAnom.textContent = s.anom !== null ? `${s.anom >= 0 ? "+" : ""}${s.anom.toFixed(2)} sd` : "illus.";
      roLink.href = s.url;
      presets.forEach((b) => b.classList.toggle("is-active", Math.abs(parseFloat(b.dataset.folio) - s.f) < 0.05));
    };

    let dragging = false;
    const handlePointer = (clientX) => {
      const rect = stage.getBoundingClientRect();
      const frac = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
      selectIdx(Math.floor(frac * spine.length));
    };
    stage.addEventListener("pointerdown", (e) => { dragging = true; stage.setPointerCapture(e.pointerId); handlePointer(e.clientX); });
    stage.addEventListener("pointermove", (e) => { if (dragging || e.pointerType === "mouse") handlePointer(e.clientX); });
    stage.addEventListener("pointerup", () => { dragging = false; });
    stage.addEventListener("keydown", (e) => {
      const cur = Number(stage.getAttribute("aria-valuenow")) - 1;
      if (e.key === "ArrowRight") selectIdx(cur + 5);
      if (e.key === "ArrowLeft") selectIdx(cur - 5);
    });
    presets.forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = parseFloat(btn.dataset.folio);
        const idx = spine.findIndex((p) => p.f >= target);
        if (idx >= 0) selectIdx(idx);
      });
    });

    draw();
    window.addEventListener("resize", draw);
    const devilIdx = spine.findIndex((p) => p.label === "f. 290r");
    selectIdx(devilIdx >= 0 ? devilIdx : 0);
  }

  /* ── 2. Curvature & 4 Writing Campaigns SVG Explorer ── */
  function initCurvature(curv) {
    const wrap = document.getElementById("curvSvgWrap");
    const tip = document.getElementById("curvTip");
    const desc = document.getElementById("curvDesc");
    const tabs = document.querySelectorAll("#curvTabs button");
    const W = 980, H = 320, ML = 56, MR = 24, MT = 28, MB = 42;
    const iw = W - ML - MR, ih = H - MT - MB;
    const xMap = (f) => ML + ((f - 1) / 312) * iw;

    const pathD = (pts, yMap) =>
      pts.map((p, i) => `${i === 0 ? "M" : "L"}${xMap(p.f).toFixed(1)},${yMap(p.v).toFixed(1)}`).join(" ");

    const render = (mode) => {
      wrap.innerHTML = "";
      const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Codex Gigas nib slant and binding curvature chart" });
      const isAsym = mode === "asym";
      const yMin = isAsym ? -8.5 : 80.5;
      const yMax = isAsym ? 3.5 : 91.5;
      const yMap = (v) => MT + ((yMax - v) / (yMax - yMin)) * ih;

      // Campaign shaded bands in 'campaigns' mode
      if (mode === "campaigns") {
        curv.campaigns.forEach((c) => {
          svg.appendChild(el("rect", {
            x: xMap(c.f0), y: MT, width: xMap(c.f1) - xMap(c.f0), height: ih,
            fill: c.col, opacity: "0.10",
          }));
          svg.appendChild(el("text", {
            x: (xMap(c.f0) + xMap(c.f1)) / 2, y: MT + 16,
            "text-anchor": "middle", "font-size": "11", "font-weight": "700", fill: c.col,
          }, c.name.split(" · ")[0]));
          svg.appendChild(el("text", {
            x: (xMap(c.f0) + xMap(c.f1)) / 2, y: MT + 30,
            "text-anchor": "middle", "font-size": "10", fill: "#5D5246",
          }, c.range));
        });
      }

      // Grid lines
      const ticks = isAsym ? [-6, -3, 0, 3] : [82, 84, 86, 88, 90];
      ticks.forEach((t) => {
        const y = yMap(t);
        svg.appendChild(el("line", { x1: ML, y1: y, x2: W - MR, y2: y, stroke: t === 0 ? "#1E1A16" : "#DFD5C3", "stroke-width": t === 0 ? "1.1" : "1", opacity: t === 0 ? "0.45" : "1" }));
        svg.appendChild(el("text", { x: ML - 10, y: y + 4, "text-anchor": "end", "font-size": "11", fill: "#5D5246" }, `${t}°`));
      });

      // X ticks
      [1, 50, 118, 155, 201, 253, 290, 312].forEach((f) => {
        const x = xMap(f);
        const special = f === 118 || f === 253 || f === 290;
        svg.appendChild(el("line", {
          x1: x, y1: MT, x2: x, y2: MT + ih,
          stroke: f === 290 ? "#B23028" : "#8A7D6D",
          "stroke-dasharray": f === 155 ? "2,4" : "3,4",
          opacity: special ? "0.45" : "0.22",
        }));
        svg.appendChild(el("text", { x, y: H - 14, "text-anchor": "middle", "font-size": "10.5", fill: f === 290 ? "#B23028" : "#5D5246", "font-weight": special ? "700" : "400" }, `f.${f}`));
      });

      if (mode === "columns") {
        desc.textContent = "Both text columns (blue & red) jump ~5° in lockstep right at major book boundaries—not a smooth aging curve or a curved book shadow.";
        svg.appendChild(el("path", { d: pathD(curv.left_col, yMap), fill: "none", stroke: "#264B73", "stroke-width": "2.4" }));
        svg.appendChild(el("path", { d: pathD(curv.right_col, yMap), fill: "none", stroke: "#B23028", "stroke-width": "2.4" }));
      } else if (mode === "campaigns") {
        desc.textContent = "Four discrete slant plateaus line up with major textual divisions (Old Testament, Josephus/Isidore/Medical, New Testament, Cosmas/Calendar).";
        svg.appendChild(el("path", { d: pathD(curv.mean_slant, yMap), fill: "none", stroke: "#1E1A16", "stroke-width": "2.8" }));
      } else {
        desc.textContent = "If a thick 75 kg binding bent the page, Right minus Left slant would mirror systematically around mid-codex (f. 155). Overall ρ = -0.048 (p = 0.257).";
        svg.appendChild(el("path", { d: pathD(curv.recto_asym, yMap), fill: "none", stroke: "#B8862D", "stroke-width": "2.3" }));
        svg.appendChild(el("path", { d: pathD(curv.verso_asym, yMap), fill: "none", stroke: "#2E6F5E", "stroke-width": "2.3" }));
      }

      // Interactive hover crosshair
      const hoverLine = el("line", { x1: 0, y1: MT, x2: 0, y2: MT + ih, stroke: "#1E1A16", "stroke-width": "1", opacity: "0" });
      const overlay = el("rect", { x: ML, y: MT, width: iw, height: ih, fill: "transparent", style: "cursor:crosshair" });
      const primary = mode === "columns" ? curv.left_col : mode === "campaigns" ? curv.mean_slant : curv.recto_asym;
      const secondary = mode === "columns" ? curv.right_col : mode === "asym" ? curv.verso_asym : null;

      const nearest = (arr, fTarget) => arr.reduce((best, p) => Math.abs(p.f - fTarget) < Math.abs(best.f - fTarget) ? p : best, arr[0]);

      overlay.addEventListener("pointermove", (e) => {
        const rect = svg.getBoundingClientRect();
        const svgX = ((e.clientX - rect.left) / rect.width) * W;
        const f = Math.max(1, Math.min(312, 1 + ((svgX - ML) / iw) * 312));
        hoverLine.setAttribute("x1", xMap(f)); hoverLine.setAttribute("x2", xMap(f)); hoverLine.setAttribute("opacity", "0.55");
        const p1 = nearest(primary, f);
        const p2 = secondary ? nearest(secondary, f) : null;
        tip.hidden = false;
        tip.style.left = `${Math.min(window.innerWidth - 230, e.clientX + 14)}px`;
        tip.style.top = `${Math.max(12, e.clientY - 64)}px`;
        tip.innerHTML = mode === "columns"
          ? `<strong>~f. ${Math.round(f)}</strong><br>Left col: ${p1.v.toFixed(1)}°<br>Right col: ${p2.v.toFixed(1)}°`
          : mode === "campaigns"
          ? `<strong>~f. ${Math.round(f)}</strong><br>Mean nib slant: ${p1.v.toFixed(1)}°`
          : `<strong>~f. ${Math.round(f)}</strong><br>Recto (R−L): ${p1.v.toFixed(2)}°<br>Verso (R−L): ${p2.v.toFixed(2)}°`;
      });
      overlay.addEventListener("pointerleave", () => { hoverLine.setAttribute("opacity", "0"); tip.hidden = true; });
      svg.appendChild(hoverLine);
      svg.appendChild(overlay);
      wrap.appendChild(svg);
    };

    tabs.forEach((btn) => btn.addEventListener("click", () => {
      tabs.forEach((b) => { b.classList.toggle("is-active", b === btn); b.setAttribute("aria-selected", String(b === btn)); });
      render(btn.dataset.mode);
    }));
    render("columns");
  }

  /* ── 3. Blind Scribe Lineup + ROC + Histogram ── */
  function initLineup(cal) {
    const tabs = document.querySelectorAll("#lineupTabs button");
    const explain = document.getElementById("lineupExplain");
    const modeText = {
      rgb: "Raw RGB (AUC = 0.929): DINOv2 easily sees parchment tint, studio lighting, and red rubrics—not just handwriting.",
      broken_bin: "Broken Binary Trap (inflated AUC = 0.993*): Sauvola k=0.22 erased delicate sepia strokes on Herman & St. Gallen while framing Engelberg in white. We caught this visually and threw it out.",
      norm_gray: "Honest Mode 3 (AUC = 0.853): Full-bleed, rubric-masked, scale-matched normalized grayscale. Parchment colour, lighting, rubrics, and font zoom are all gone.",
    };
    const modeAucMap = {
      rgb: cal.modes.mode1_rgb.per_manuscript_roc_auc,
      broken_bin: { engelberg_bke0003: 0.995, stgallen_csg0076: 0.985, bodmer_28: 0.998 },
      norm_gray: cal.modes.mode3_scale_matched_gray.per_manuscript_roc_auc,
    };

    tabs.forEach((btn) => btn.addEventListener("click", () => {
      const m = btn.dataset.mode;
      tabs.forEach((b) => { b.classList.toggle("is-active", b === btn); b.setAttribute("aria-selected", String(b === btn)); });
      document.querySelectorAll("#lineupGrid img").forEach((img) => {
        img.src = `assets/lineup_${img.dataset.scribe}_${m}.webp`;
      });
      explain.textContent = modeText[m];
      document.querySelectorAll("#lineupGrid [data-auc]").forEach((em) => {
        em.textContent = modeAucMap[m][em.dataset.auc].toFixed(3);
      });
    }));

    // Histogram SVG (Mode 3)
    const hWrap = document.getElementById("histSvgWrap");
    const HW = 560, HH = 230, ML = 42, MR = 16, MT = 18, MB = 34;
    const iw = HW - ML - MR, ih = HH - MT - MB;
    const maxC = Math.max(...cal.mode3_hist.map((b) => b.c));
    const xH = (d) => ML + (Math.min(0.68, d) / 0.68) * iw;
    const yH = (c) => MT + ((maxC - c) / maxC) * ih;
    const hSvg = el("svg", { viewBox: `0 0 ${HW} ${HH}` });
    cal.mode3_hist.forEach((b) => {
      hSvg.appendChild(el("rect", {
        x: xH(b.x0) + 1, y: yH(b.c), width: Math.max(2, xH(b.x1) - xH(b.x0) - 2),
        height: MT + ih - yH(b.c), fill: "#3B6998", opacity: "0.78", rx: "2",
      }));
    });
    const msCols = { engelberg_bke0003: "#E56A5C", stgallen_csg0076: "#E2B969", bodmer_28: "#59B899" };
    cal.external_points.forEach((p, idx) => {
      const yOff = p.ms === "engelberg_bke0003" ? 18 : p.ms === "stgallen_csg0076" ? 34 : 50;
      hSvg.appendChild(el("circle", {
        cx: xH(p.d), cy: MT + ih - yOff, r: "4.6", fill: msCols[p.ms], stroke: "#0E0D0B", "stroke-width": "1",
      }));
    });
    const thr = cal.modes.mode3_scale_matched_gray.threshold_95pct_sensitivity;
    hSvg.appendChild(el("line", { x1: xH(thr), y1: MT, x2: xH(thr), y2: MT + ih, stroke: "#E56A5C", "stroke-width": "2", "stroke-dasharray": "4,3" }));
    hSvg.appendChild(el("text", { x: xH(thr) + 6, y: MT + 12, "font-size": "10", fill: "#E56A5C", "font-weight": "700" }, `95% sens (${thr.toFixed(3)})`));
    [0, 0.2, 0.4, 0.6].forEach((t) => hSvg.appendChild(el("text", { x: xH(t), y: HH - 10, "text-anchor": "middle", "font-size": "10", fill: "#B4A997" }, t.toFixed(1))));
    hWrap.appendChild(hSvg);

    // ROC SVG (Mode 3 honest curve)
    const rWrap = document.getElementById("rocSvgWrap");
    const RW = 400, RH = 230, rML = 40, rMR = 16, rMT = 18, rMB = 34;
    const riw = RW - rML - rMR, rih = RH - rMT - rMB;
    const rx = (v) => rML + v * riw, ry = (v) => rMT + (1 - v) * rih;
    const rSvg = el("svg", { viewBox: `0 0 ${RW} ${RH}` });
    rSvg.appendChild(el("line", { x1: rx(0), y1: ry(0), x2: rx(1), y2: ry(1), stroke: "#5D5246", "stroke-dasharray": "3,4" }));
    const rd = cal.roc_mode3.map((p, i) => `${i === 0 ? "M" : "L"}${rx(p.x).toFixed(1)},${ry(p.y).toFixed(1)}`).join(" ");
    rSvg.appendChild(el("path", { d: rd, fill: "none", stroke: "#E56A5C", "stroke-width": "2.8" }));
    rSvg.appendChild(el("text", { x: rx(0.62), y: ry(0.28), "font-size": "12", fill: "#F3EDE0", "font-weight": "700" }, "AUC = 0.853"));
    rSvg.appendChild(el("text", { x: rx(0.62), y: ry(0.16), "font-size": "10", fill: "#B4A997" }, "Scale-matched gray"));
    [0, 0.5, 1].forEach((t) => {
      rSvg.appendChild(el("text", { x: rx(t), y: RH - 10, "text-anchor": "middle", "font-size": "10", fill: "#B4A997" }, t.toFixed(1)));
      rSvg.appendChild(el("text", { x: rML - 8, y: ry(t) + 3, "text-anchor": "end", "font-size": "10", fill: "#B4A997" }, t.toFixed(1)));
    });
    rWrap.appendChild(rSvg);
  }

  /* ── 4. Local HTR Stepper ── */
  function initHTR(htr) {
    const tabs = document.querySelectorAll("#htrTabs button");
    const img = document.getElementById("htrImg");
    const title = document.getElementById("htrTitle");
    const badge = document.getElementById("htrBadge");
    const conf = document.getElementById("htrConf");
    const sim = document.getElementById("htrSim");
    const quote = document.getElementById("htrQuote");
    const explain = document.getElementById("htrExplain");
    const box = document.querySelector(".htr-output-box");

    const show = (i) => {
      const s = htr.steps[i];
      img.src = s.img;
      title.textContent = s.title;
      badge.textContent = s.badge;
      conf.textContent = s.conf;
      sim.textContent = s.sim;
      quote.textContent = s.output;
      explain.textContent = s.explain;
      box.classList.toggle("is-broken", i === 0);
      tabs.forEach((b, bi) => { b.classList.toggle("is-active", bi === i); b.setAttribute("aria-selected", String(bi === i)); });
    };
    tabs.forEach((b) => b.addEventListener("click", () => show(Number(b.dataset.step))));
    show(1);

    const tbody = document.getElementById("verseRows");
    htr.verse_matches.forEach((v) => {
      const tr = document.createElement("tr");
      tr.innerHTML = `<td><strong>${v.label}</strong></td><td>${v.book}</td><td>${v.verse} <span style="color:#5d5246;font-size:0.8em">· ${v.note}</span></td><td><strong>${v.sim.toFixed(1)}%</strong></td>`;
      tbody.appendChild(tr);
    });
  }
})();
