(function () {
  "use strict";

  const DATA = window.SPEC2TRACK_DATA || {};
  const escapeHtml = (str) =>
    String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");

  const fmtNum = (val, digits = 2) => {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return "&mdash;";
    return Number(val).toFixed(digits);
  };

  const fmtInt = (val) => {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return "&mdash;";
    return Math.round(Number(val)).toLocaleString("en-US");
  };

  /* ----------------------------------------------------------------------
   * 1. Scroll Progress Bar & Active Section Nav Highlight
   * -------------------------------------------------------------------- */
  function initNavSpy() {
    const progressEl = document.getElementById("nav-progress");
    const links = Array.from(document.querySelectorAll("#nav-links .nav-link"));
    const sections = links
      .map((a) => document.querySelector(a.getAttribute("href")))
      .filter(Boolean);

    const updateProgress = () => {
      const doc = document.documentElement;
      const maxScroll = Math.max(1, doc.scrollHeight - window.innerHeight);
      const pct = Math.min(100, Math.max(0, (window.scrollY / maxScroll) * 100));
      if (progressEl) progressEl.style.width = pct.toFixed(1) + "%";
    };
    window.addEventListener("scroll", updateProgress, { passive: true });
    updateProgress();

    if ("IntersectionObserver" in window && sections.length) {
      const io = new IntersectionObserver(
        (entries) => {
          entries.forEach((entry) => {
            if (entry.isIntersecting) {
              const id = "#" + entry.target.id;
              links.forEach((l) => l.classList.toggle("is-active", l.getAttribute("href") === id));
            }
          });
        },
        { rootMargin: "-25% 0px -65% 0px", threshold: 0.01 }
      );
      sections.forEach((sec) => io.observe(sec));
    }
  }

  /* ----------------------------------------------------------------------
   * 2. Lightbox Modal & Reference Popover
   * -------------------------------------------------------------------- */
  let openLightbox = () => {};

  function initLightbox() {
    const modal = document.getElementById("lightbox-modal");
    const imgEl = document.getElementById("lightbox-img");
    const capEl = document.getElementById("lightbox-cap");
    const closeBtn = document.getElementById("lightbox-close");
    if (!modal || !imgEl) return;

    const close = () => {
      modal.classList.remove("is-open");
      modal.setAttribute("aria-hidden", "true");
      imgEl.removeAttribute("src");
    };

    openLightbox = (src, caption) => {
      imgEl.src = src;
      imgEl.alt = caption || "Enlarged figure";
      capEl.textContent = caption || "Figure Preview";
      modal.classList.add("is-open");
      modal.setAttribute("aria-hidden", "false");
    };

    document.addEventListener("click", (e) => {
      const trigger = e.target.closest("[data-lightbox]");
      if (trigger) {
        const src = trigger.getAttribute("data-lightbox-src") || trigger.getAttribute("src");
        const cap = trigger.getAttribute("data-lightbox") || trigger.getAttribute("alt") || "Figure";
        if (src) openLightbox(src, cap);
      }
    });

    closeBtn.addEventListener("click", close);
    modal.addEventListener("click", (e) => {
      if (e.target === modal) close();
    });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && modal.classList.contains("is-open")) close();
    });
  }

  function initPopover() {
    const pop = document.getElementById("ref-hover-popover");
    const titleEl = document.getElementById("popover-title");
    const bodyEl = document.getElementById("popover-body");
    const closeBtn = document.getElementById("popover-close");
    if (!pop) return;

    let pinned = false;
    let hideTimer = null;

    const positionPopover = (anchor) => {
      const rect = anchor.getBoundingClientRect();
      const vw = window.innerWidth;
      const vh = window.innerHeight;
      const popW = Math.min(440, vw - 24);
      let left = Math.min(Math.max(12, rect.left), vw - popW - 12);
      let top = rect.bottom + 8;
      if (top + 320 > vh && rect.top > 340) {
        top = Math.max(12, rect.top - 330);
      }
      pop.style.left = left + "px";
      pop.style.top = top + "px";
    };

    const showForChip = (chip, lockPin) => {
      const aid = chip.getAttribute("data-assay");
      const kind = chip.getAttribute("data-ref-kind");
      const assay = (DATA.assays || []).find((a) => a.id === aid);
      if (!assay) return;

      if (kind === "spec") {
        titleEl.textContent = assay.spec_path;
        bodyEl.innerHTML = `<pre class="popover-pre">${escapeHtml(assay.spec_excerpt)}</pre>`;
      } else {
        titleEl.textContent = `${assay.name} — Calibration Overlay`;
        bodyEl.innerHTML = `<img class="popover-img" src="${escapeHtml(assay.cal_image)}" alt="${escapeHtml(assay.name)} calibration" />`;
      }
      positionPopover(chip);
      pop.classList.add("is-open");
      pop.setAttribute("aria-hidden", "false");
      if (lockPin) pinned = true;
    };

    const close = () => {
      pinned = false;
      pop.classList.remove("is-open");
      pop.setAttribute("aria-hidden", "true");
    };

    document.addEventListener("mouseover", (e) => {
      const chip = e.target.closest(".tag-chip-ref");
      if (chip && !pinned) {
        clearTimeout(hideTimer);
        showForChip(chip, false);
      }
    });

    document.addEventListener("mouseout", (e) => {
      const chip = e.target.closest(".tag-chip-ref");
      if (chip && !pinned) {
        hideTimer = setTimeout(() => {
          if (!pop.matches(":hover")) close();
        }, 160);
      }
    });

    pop.addEventListener("mouseenter", () => clearTimeout(hideTimer));
    pop.addEventListener("mouseleave", () => {
      if (!pinned) close();
    });

    document.addEventListener("click", (e) => {
      const chip = e.target.closest(".tag-chip-ref");
      if (chip) {
        e.preventDefault();
        showForChip(chip, true);
        return;
      }
      if (pinned && !pop.contains(e.target)) {
        close();
      }
    });

    closeBtn.addEventListener("click", close);
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && pop.classList.contains("is-open")) close();
    });
  }

  /* ----------------------------------------------------------------------
   * 3. Synchronized Raw <-> Tracked Canvas Wipe Sliders + Video IO Manager
   * -------------------------------------------------------------------- */
  const videoObserver =
    "IntersectionObserver" in window
      ? new IntersectionObserver(
          (entries) => {
            entries.forEach((entry) => {
              const v = entry.target;
              if (entry.isIntersecting) {
                const p = v.play();
                if (p && typeof p.catch === "function") p.catch(() => {});
              } else {
                v.pause();
              }
            });
          },
          { rootMargin: "140px 0px", threshold: 0.05 }
        )
      : null;

  function speciesClass(species) {
    const s = String(species || "").toLowerCase();
    if (s.includes("dunnart")) return "species-dunnart";
    if (s.includes("zebra")) return "species-zebrafish";
    return "species-mouse";
  }

  function initWipeSliders() {
    const grid = document.getElementById("wipe-grid");
    if (!grid) return;
    const pairs = DATA.pair_wipes || [];

    grid.innerHTML = pairs
      .map(
        (p) => `
      <article class="wipe-card">
        <div class="wipe-card-head">
          <span class="wipe-card-title">${escapeHtml(p.title)}</span>
          <span class="species-badge ${speciesClass(p.species)}">${escapeHtml(p.species)}</span>
        </div>
        <div class="split-compare" data-wipe-id="${escapeHtml(p.id)}" tabindex="0" role="slider" aria-label="Raw versus tracked wipe slider for ${escapeHtml(p.title)}" aria-valuemin="5" aria-valuemax="95" aria-valuenow="50" style="aspect-ratio:${p.panel_w} / ${p.panel_h};">
          <canvas class="split-canvas" width="${p.panel_w}" height="${p.panel_h}"></canvas>
          <video class="split-source-video" src="${escapeHtml(p.pair_video)}" poster="${escapeHtml(p.pair_poster)}" autoplay loop muted playsinline preload="metadata"></video>
          <div class="split-divider" style="left:50%;"></div>
          <div class="split-knob" style="left:50%;">&harr;</div>
          <span class="split-badge-left">Raw Input</span>
          <span class="split-badge-right">Spec2Track</span>
        </div>
        <div class="wipe-card-foot">
          <span class="wipe-mech-tag">${escapeHtml(p.badge)}</span>
          <div>${escapeHtml(p.caption)}</div>
        </div>
      </article>`
      )
      .join("");

    const cards = Array.from(grid.querySelectorAll(".split-compare"));
    const states = cards.map((box) => {
      const canvas = box.querySelector(".split-canvas");
      const ctx = canvas.getContext("2d");
      const video = box.querySelector(".split-source-video");
      const divider = box.querySelector(".split-divider");
      const knob = box.querySelector(".split-knob");
      const posterImg = new Image();
      posterImg.src = video.getAttribute("poster") || "";

      const state = {
        box,
        canvas,
        ctx,
        video,
        divider,
        knob,
        posterImg,
        ratio: 0.5,
        visible: true,
        dragging: false,
      };

      const setRatio = (r) => {
        state.ratio = Math.min(0.95, Math.max(0.05, r));
        const pct = (state.ratio * 100).toFixed(2) + "%";
        divider.style.left = pct;
        knob.style.left = pct;
        box.setAttribute("aria-valuenow", Math.round(state.ratio * 100));
      };

      const updateFromClientX = (clientX) => {
        const rect = box.getBoundingClientRect();
        if (rect.width > 0) setRatio((clientX - rect.left) / rect.width);
      };

      box.addEventListener("pointerdown", (e) => {
        state.dragging = true;
        if (box.setPointerCapture) box.setPointerCapture(e.pointerId);
        updateFromClientX(e.clientX);
      });
      box.addEventListener("pointermove", (e) => {
        if (state.dragging) updateFromClientX(e.clientX);
      });
      box.addEventListener("pointerup", () => {
        state.dragging = false;
      });
      box.addEventListener("pointercancel", () => {
        state.dragging = false;
      });
      box.addEventListener("keydown", (e) => {
        if (e.key === "ArrowLeft") {
          e.preventDefault();
          setRatio(state.ratio - 0.05);
        } else if (e.key === "ArrowRight") {
          e.preventDefault();
          setRatio(state.ratio + 0.05);
        }
      });

      if (videoObserver) videoObserver.observe(video);
      return state;
    });

    if ("IntersectionObserver" in window) {
      const boxIo = new IntersectionObserver(
        (entries) => {
          entries.forEach((entry) => {
            const st = states.find((s) => s.box === entry.target);
            if (st) st.visible = entry.isIntersecting;
          });
        },
        { rootMargin: "120px 0px" }
      );
      states.forEach((s) => boxIo.observe(s.box));
    }

    const drawLoop = () => {
      states.forEach((st) => {
        if (!st.visible) return;
        const w = st.canvas.width;
        const h = st.canvas.height;
        const splitX = Math.round(st.ratio * w);

        let src = null;
        let halfW = 0;
        let fullH = 0;
        if (st.video.readyState >= 2 && st.video.videoWidth > 0) {
          src = st.video;
          halfW = st.video.videoWidth / 2;
          fullH = st.video.videoHeight;
        } else if (st.posterImg.complete && st.posterImg.naturalWidth > 0) {
          src = st.posterImg;
          halfW = st.posterImg.naturalWidth / 2;
          fullH = st.posterImg.naturalHeight;
        }

        if (src && halfW > 0) {
          try {
            // Left: Raw (0 .. halfW)
            if (splitX > 0) {
              const srcLeftW = halfW * st.ratio;
              st.ctx.drawImage(src, 0, 0, srcLeftW, fullH, 0, 0, splitX, h);
            }
            // Right: Tracked (halfW .. 2*halfW)
            if (w - splitX > 0) {
              const srcRightX = halfW + halfW * st.ratio;
              const srcRightW = halfW * (1 - st.ratio);
              st.ctx.drawImage(src, srcRightX, 0, srcRightW, fullH, splitX, 0, w - splitX, h);
            }
          } catch (_err) {
            // Ignore transient frame decode race
          }
        }
      });
      requestAnimationFrame(drawLoop);
    };
    requestAnimationFrame(drawLoop);
  }

  /* ----------------------------------------------------------------------
   * 4. 10-Assay Gallery & Species Filtering
   * -------------------------------------------------------------------- */
  function initAssayGallery() {
    const grid = document.getElementById("assay-grid");
    const filterGroup = document.getElementById("species-filters");
    if (!grid) return;

    const assays = DATA.assays || [];
    grid.innerHTML = assays
      .map(
        (a) => `
      <article class="archive-item" data-species-key="${escapeHtml(a.species_key)}">
        <div class="archive-item-head">
          <div>
            <h4><span class="assay-num">#${String(a.num).padStart(2, "0")}</span>${escapeHtml(a.name)}</h4>
            <p class="assay-rig">${escapeHtml(a.rig)}</p>
          </div>
          <span class="species-badge ${speciesClass(a.species)}">${escapeHtml(a.species)}</span>
        </div>

        <div class="chip-row">
          <button type="button" class="tag-chip-ref" data-assay="${escapeHtml(a.id)}" data-ref-kind="spec">@spec.md</button>
          <button type="button" class="tag-chip-ref" data-assay="${escapeHtml(a.id)}" data-ref-kind="cal">@cal_overlay</button>
          <span class="metric-chip">${escapeHtml(a.highlight_metric)}</span>
        </div>

        <div class="assay-media-wrap">
          <video class="gallery-video" src="${escapeHtml(a.video)}" poster="${escapeHtml(a.poster)}" autoplay loop muted playsinline preload="metadata" aria-label="${escapeHtml(a.name)} tracked video"></video>
        </div>

        <div class="assay-bottom-grid">
          <ul class="mech-list">
            ${(a.mechanisms || []).map((m) => `<li>${escapeHtml(m)}</li>`).join("")}
          </ul>
          <button type="button" class="cal-thumb-btn" data-lightbox="${escapeHtml(a.name)} — Self-Calibrated Arena Overlay" data-lightbox-src="${escapeHtml(a.cal_image)}">
            <img src="${escapeHtml(a.cal_image)}" alt="${escapeHtml(a.name)} calibration overlay" loading="lazy" />
            <span class="cal-thumb-label">cal_overlay (zoom)</span>
          </button>
        </div>
      </article>`
      )
      .join("");

    if (videoObserver) {
      grid.querySelectorAll(".gallery-video").forEach((v) => videoObserver.observe(v));
    }

    if (filterGroup) {
      filterGroup.addEventListener("click", (e) => {
        const btn = e.target.closest(".filter-pill");
        if (!btn) return;
        const key = btn.getAttribute("data-species");
        filterGroup.querySelectorAll(".filter-pill").forEach((b) => b.classList.toggle("is-active", b === btn));
        grid.querySelectorAll(".archive-item").forEach((card) => {
          const match = key === "all" || card.getAttribute("data-species-key") === key;
          card.style.display = match ? "" : "none";
          const vid = card.querySelector("video");
          if (!match && vid) vid.pause();
        });
      });
    }
  }

  /* ----------------------------------------------------------------------
   * 5. Interactive 7-Stage Pipeline Inspector
   * -------------------------------------------------------------------- */
  function initPipelineInspector() {
    const assayPills = document.getElementById("pipeline-assay-pills");
    const modePills = document.getElementById("pipeline-mode-pills");
    const framePills = document.getElementById("pipeline-frame-pills");
    const rail = document.getElementById("stage-rail");
    const viewer = document.getElementById("stage-viewer");
    const prevBtn = document.getElementById("stage-prev-btn");
    const nextBtn = document.getElementById("stage-next-btn");
    if (!assayPills || !rail || !viewer) return;

    const bundles = DATA.stage_bundles || {};
    const assayIds = Object.keys(bundles);
    if (!assayIds.length) return;

    const state = {
      assayId: assayIds[0],
      frameKey: bundles[assayIds[0]].frames[0],
      stageIdx: 0,
      mode: "single",
    };

    const getStageImg = (stage, fkey) => {
      if (stage.scope === "session") return stage.image || "";
      return (stage.images && (stage.images[fkey] || Object.values(stage.images)[0])) || "";
    };

    const renderAssayPills = () => {
      assayPills.innerHTML = assayIds
        .map(
          (id) => `<button type="button" class="filter-pill ${id === state.assayId ? "is-active" : ""}" data-p-assay="${escapeHtml(id)}">${escapeHtml(bundles[id].title)}</button>`
        )
        .join("");
    };

    const renderFramePills = () => {
      const b = bundles[state.assayId];
      framePills.innerHTML =
        `<span style="font-size:12px;color:var(--ink-3);font-weight:600;margin-right:4px;align-self:center;">Sampled Frame:</span>` +
        b.frames
          .map(
            (fk) => `<button type="button" class="filter-pill ${fk === state.frameKey ? "is-active" : ""}" data-p-frame="${escapeHtml(fk)}">Frame ${escapeHtml(fk)}</button>`
          )
          .join("");
    };

    const renderRailAndViewer = () => {
      const b = bundles[state.assayId];
      const stages = b.stages || [];
      if (state.stageIdx >= stages.length) state.stageIdx = 0;
      const cur = stages[state.stageIdx];

      rail.innerHTML = stages
        .map(
          (s, i) => `
        <button type="button" class="stage-step-btn ${i === state.stageIdx ? "is-active" : ""}" data-stage-idx="${i}" role="tab" aria-selected="${i === state.stageIdx}">
          <span class="stage-num">${i + 1}</span>
          <div>
            <div class="stage-step-title">${escapeHtml(s.title)}</div>
            <div class="stage-step-scope">${escapeHtml(s.scope === "session" ? "Session-wide" : "Frame " + state.frameKey)}</div>
          </div>
        </button>`
        )
        .join("");

      prevBtn.disabled = state.stageIdx === 0;
      nextBtn.disabled = state.stageIdx >= stages.length - 1;

      const rawMetrics =
        cur.scope === "session"
          ? cur.metrics || {}
          : (cur.metrics && (cur.metrics[state.frameKey] || {})) || {};
      const metricPillsHtml = Object.entries(rawMetrics)
        .map(([k, v]) => `<span class="kv-pill">${escapeHtml(k)}: <strong>${escapeHtml(v === null ? "null" : Array.isArray(v) ? v.join(", ") : v)}</strong></span>`)
        .join("");

      let bodyHtml = "";
      if (state.mode === "single") {
        const src = getStageImg(cur, state.frameKey);
        bodyHtml = `<img class="stage-single-img" src="${escapeHtml(src)}" alt="${escapeHtml(cur.title)}" data-lightbox="${escapeHtml(b.title)} &middot; Stage ${state.stageIdx + 1}: ${escapeHtml(cur.title)}" />`;
      } else if (state.mode === "compare") {
        const prevStage = stages[Math.max(0, state.stageIdx - 1)];
        const pSrc = getStageImg(prevStage, state.frameKey);
        const cSrc = getStageImg(cur, state.frameKey);
        bodyHtml = `
          <div class="stage-compare-grid">
            <figure class="stage-compare-pane" style="margin:0;">
              <figcaption>Stage ${Math.max(1, state.stageIdx)}: ${escapeHtml(prevStage.title)}</figcaption>
              <img src="${escapeHtml(pSrc)}" alt="${escapeHtml(prevStage.title)}" data-lightbox="${escapeHtml(b.title)} &middot; ${escapeHtml(prevStage.title)}" />
            </figure>
            <figure class="stage-compare-pane" style="margin:0;">
              <figcaption>Stage ${state.stageIdx + 1}: ${escapeHtml(cur.title)}</figcaption>
              <img src="${escapeHtml(cSrc)}" alt="${escapeHtml(cur.title)}" data-lightbox="${escapeHtml(b.title)} &middot; ${escapeHtml(cur.title)}" />
            </figure>
          </div>`;
      } else {
        bodyHtml = `
          <div class="stage-all-grid">
            ${stages
              .map((s, i) => {
                const sSrc = getStageImg(s, state.frameKey);
                return `
                  <button type="button" class="stage-grid-card ${i === state.stageIdx ? "is-active" : ""}" data-grid-idx="${i}">
                    <img src="${escapeHtml(sSrc)}" alt="${escapeHtml(s.title)}" loading="lazy" />
                    <div class="stage-grid-card-cap">${i + 1}. ${escapeHtml(s.title)}</div>
                  </button>`;
              })
              .join("")}
          </div>`;
      }

      viewer.innerHTML = `
        <div class="stage-viewer-head">
          <div>
            <h3>Stage ${state.stageIdx + 1} of ${stages.length}: ${escapeHtml(cur.title)}</h3>
            <p class="stage-viewer-desc">${escapeHtml(cur.description)}</p>
          </div>
          <span class="species-badge ${speciesClass(b.species)}">${escapeHtml(b.species)}</span>
        </div>
        ${metricPillsHtml ? `<div class="stage-metrics-row">${metricPillsHtml}</div>` : ""}
        ${bodyHtml}
      `;
    };

    const renderAll = () => {
      renderAssayPills();
      renderFramePills();
      renderRailAndViewer();
    };

    assayPills.addEventListener("click", (e) => {
      const btn = e.target.closest("[data-p-assay]");
      if (!btn) return;
      state.assayId = btn.getAttribute("data-p-assay");
      state.frameKey = bundles[state.assayId].frames[0];
      state.stageIdx = 0;
      renderAll();
    });

    framePills.addEventListener("click", (e) => {
      const btn = e.target.closest("[data-p-frame]");
      if (!btn) return;
      state.frameKey = btn.getAttribute("data-p-frame");
      renderAll();
    });

    modePills.addEventListener("click", (e) => {
      const btn = e.target.closest("[data-mode]");
      if (!btn) return;
      state.mode = btn.getAttribute("data-mode");
      modePills.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("is-active", b === btn));
      renderRailAndViewer();
    });

    rail.addEventListener("click", (e) => {
      const btn = e.target.closest("[data-stage-idx]");
      if (!btn) return;
      state.stageIdx = Number(btn.getAttribute("data-stage-idx"));
      renderRailAndViewer();
    });

    viewer.addEventListener("click", (e) => {
      const gbtn = e.target.closest("[data-grid-idx]");
      if (gbtn) {
        state.stageIdx = Number(gbtn.getAttribute("data-grid-idx"));
        state.mode = "single";
        modePills.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("is-active", b.getAttribute("data-mode") === "single"));
        renderRailAndViewer();
      }
    });

    prevBtn.addEventListener("click", () => {
      if (state.stageIdx > 0) {
        state.stageIdx -= 1;
        renderRailAndViewer();
      }
    });
    nextBtn.addEventListener("click", () => {
      const len = (bundles[state.assayId].stages || []).length;
      if (state.stageIdx < len - 1) {
        state.stageIdx += 1;
        renderRailAndViewer();
      }
    });

    renderAll();
  }

  /* ----------------------------------------------------------------------
   * 6. Validation Tabs & Academic Tables
   * -------------------------------------------------------------------- */
  function initValidationSection() {
    const tabBar = document.getElementById("validation-tabs");
    const panels = {
      rater: document.getElementById("val-panel-rater"),
      plausibility: document.getElementById("val-panel-plausibility"),
      foundation: document.getElementById("val-panel-foundation"),
    };

    const t3Body = document.getElementById("tier3-tbody");
    if (t3Body) {
      const nameMap = { predation: "Predation", looming: "Looming", pupil: "Pupil", pooled: "Pooled Total" };
      t3Body.innerHTML = (DATA.tier3_multirater || [])
        .map(
          (r) => `
        <tr${r.assay === "pooled" ? ' style="font-weight:700;background:#f8fafc;"' : ""}>
          <td>${escapeHtml(nameMap[r.assay] || r.assay)}</td>
          <td class="num">${fmtInt(r.n_pairs)}</td>
          <td class="num win-cell">${fmtInt(r.maj_spec_wins)}</td>
          <td class="num">${fmtInt(r.maj_dlc_wins)}</td>
          <td class="num win-cell">${fmtNum(r.maj_win_pct, 1)}%</td>
          <td class="num">[${fmtNum(r.maj_ci95_lo, 1)}–${fmtNum(r.maj_ci95_hi, 1)}%]</td>
          <td class="num">${fmtNum(r.rater1_win_pct, 1)} / ${fmtNum(r.rater2_win_pct, 1)} / ${fmtNum(r.rater3_win_pct, 1)}</td>
          <td class="num">${fmtNum(r.r2_r3_agreed_win_pct, 1)}%</td>
        </tr>`
        )
        .join("");
    }

    const t2Body = document.getElementById("tier2-tbody");
    if (t2Body) {
      const assayMap = { predation: "Predation", looming: "Looming", open_field: "Open Field", h_box: "H-Box", pupil: "Pupil" };
      t2Body.innerHTML = (DATA.tier2_multirater || [])
        .map(
          (r) => `
        <tr>
          <td>${escapeHtml(assayMap[r.assay] || r.assay)}</td>
          <td>${escapeHtml(String(r.landmark || "").replace(/_/g, " "))}</td>
          <td class="num">${escapeHtml(r.unit)}</td>
          <td class="num win-cell">${fmtNum(r.spec2track_cov_pct, 1)}%</td>
          <td class="num">${fmtNum(r.spec2track_med_vs_con, 2)}</td>
          <td class="num">${fmtNum(r.spec2track_rmse_vs_con, 2)}</td>
          <td class="num">${fmtNum(r.dlc_cov_pct, 1)}%</td>
          <td class="num">${fmtNum(r.dlc_med_vs_con, 2)}</td>
          <td class="num">${fmtNum(r.dlc_rmse_vs_con, 2)}</td>
          <td class="num">${fmtNum(r.noise_r2_r3_med, 2)}</td>
        </tr>`
        )
        .join("");
    }

    const ppBody = document.getElementById("plausibility-tbody");
    if (ppBody) {
      ppBody.innerHTML = (DATA.physical_plausibility || [])
        .map((r) => {
          const isComb = r.assay === "ALL_COMBINED";
          const isSpec = r.method === "Spec2Track";
          return `
            <tr${isComb ? ' style="background:#f8fafc;font-weight:600;"' : ""}>
              <td>${escapeHtml(r.assay === "ALL_COMBINED" ? "ALL 46 SESSIONS" : r.assay)}</td>
              <td class="${isSpec ? "win-cell" : ""}">${escapeHtml(r.method)}</td>
              <td class="num">${fmtInt(r.n_total)}</td>
              <td class="num ${isSpec ? "win-cell" : ""}">${fmtNum(r.missing_pct, 2)}%</td>
              <td class="num">${fmtInt(r.out_gt_1p5cm_n)}</td>
              <td class="num">${fmtInt(r.jumps_gt_10cm_n)}</td>
              <td class="num ${isSpec ? "win-cell" : ""}">${fmtNum(r.viol_frames_pct, 4)}%</td>
            </tr>`;
        })
        .join("");
    }

    if (tabBar) {
      tabBar.addEventListener("click", (e) => {
        const btn = e.target.closest("[data-val-tab]");
        if (!btn) return;
        const target = btn.getAttribute("data-val-tab");
        tabBar.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("is-active", b === btn));
        Object.entries(panels).forEach(([k, el]) => {
          if (el) el.hidden = k !== target;
        });
      });
    }
  }

  /* ----------------------------------------------------------------------
   * 7. Interactive Capability Completeness Matrix
   * -------------------------------------------------------------------- */
  function initCapabilityMatrix() {
    const tbody = document.getElementById("matrix-tbody");
    const inspector = document.getElementById("matrix-inspector");
    if (!tbody || !inspector) return;

    const rows = DATA.capability_matrix || [];
    const methodOrder = ["Spec2Track", "Custom DLC / SLEAP", "SuperAnimal-TopViewMouse", "Meta SAM 2.1 (1-click)"];
    let selected = { assayId: "predation_dunnart", method: "Spec2Track" };

    const scoreClass = (n) => (n >= 5 ? "score-5" : n >= 2 ? "score-2" : n === 1 ? "score-1" : "score-0");

    const renderInspector = () => {
      const row = rows.find((r) => r.assay_id === selected.assayId) || rows[0];
      const m = row && row.methods[selected.method];
      if (!row || !m) return;

      const checks = [
        ["All Assay Targets Detected", m.det],
        ["Anatomical Landmarks / Angles", m.anat],
        ["Native 3D Cal, Bounds & Sync", m.cal],
        ["Zero Per-Video Clicks", m.zero_click],
        ["Offline 1-Core CPU Determinism", m.cpu_det],
      ];

      inspector.innerHTML = `
        <h3>${escapeHtml(m.method)}</h3>
        <div class="inspector-sub">${escapeHtml(row.assay_label)} &middot; Score <strong>${m.n_full}/5 Full</strong></div>
        <div class="cap-badge-list">
          ${checks
            .map(
              ([lbl, status]) => `
            <div class="cap-row">
              <span>${escapeHtml(lbl)}</span>
              <span class="cap-status st-${escapeHtml(status)}">${escapeHtml(status)}</span>
            </div>`
            )
            .join("")}
        </div>
        <div class="inspector-meta">
          <div><strong>Manual training labels:</strong> ${escapeHtml(m.manual_labels)}</div>
          <div><strong>Per-video prompting:</strong> ${escapeHtml(m.per_video_clicks)}</div>
          <div><strong>Runtime hardware:</strong> ${escapeHtml(m.runtime_hardware)}</div>
        </div>
        <div class="inspector-note"><strong>Verified evidence:</strong> ${escapeHtml(m.evidence_note)}</div>
      `;
    };

    const renderTable = () => {
      tbody.innerHTML = rows
        .map(
          (row) => `
        <tr>
          <td><strong>${escapeHtml(row.assay_label)}</strong></td>
          ${methodOrder
            .map((meth) => {
              const cell = row.methods[meth];
              const isSel = selected.assayId === row.assay_id && selected.method === meth;
              const label = meth === "Custom DLC / SLEAP" && cell.n_full === 0 ? "0/5* (Trained)" : `${cell.n_full}/5`;
              return `
                <td>
                  <button type="button" class="matrix-cell-btn ${scoreClass(cell.n_full)} ${isSel ? "is-selected" : ""}" data-m-assay="${escapeHtml(row.assay_id)}" data-m-method="${escapeHtml(meth)}">
                    ${escapeHtml(label)}
                  </button>
                </td>`;
            })
            .join("")}
        </tr>`
        )
        .join("");
    };

    tbody.addEventListener("click", (e) => {
      const btn = e.target.closest(".matrix-cell-btn");
      if (!btn) return;
      selected = {
        assayId: btn.getAttribute("data-m-assay"),
        method: btn.getAttribute("data-m-method"),
      };
      renderTable();
      renderInspector();
    });

    renderTable();
    renderInspector();
  }

  /* ----------------------------------------------------------------------
   * 7b. Interactive Two-Layer Prompt Architecture Explorer
   * -------------------------------------------------------------------- */
  function initPromptArchitecture() {
    const pillsEl = document.getElementById("prompt-sec-pills");
    const detailEl = document.getElementById("prompt-sec-detail");
    if (!pillsEl || !detailEl) return;

    const sections = [
      {
        num: 1,
        short: "1. Readout",
        title: "Section 1 · Biological Readout & Accuracy Priorities",
        stage: "Constrains S7 Readouts & QC",
        desc: "Defines exact downstream biological metrics (doorway occupancy, eye constriction, slow-phase OKR gain, escape latency, predation bearing) and specifies which transitions or spatial boundaries must survive tracking error.",
        excerpt: "- Assay: [Species, prep & task]\n- Primary metrics: [e.g., conjugate_eye_angle_deg = 0.5*(L+R); zone_pct]\n- Where accuracy matters: [corridor doors, capture contact, corneal arcs]",
        payoff: "Keeps synthesis anchored to biological validity rather than chasing average pixel RMSE that fails at narrow doorways or brief strike instants."
      },
      {
        num: 2,
        short: "2. Recordings & Seals",
        title: "Section 2 · Recordings, Raw-Input Rules & Held-Out Split",
        stage: "Constrains S1 I/O & Auto-Adaptation",
        desc: "Lists 1–4 representative development clips, enforces strict raw-input filters (e.g., .avi only, ignore companion .mp4 or *DLC* overlays), documents cross-session rig variations, and seals held-out test videos.",
        excerpt: "- Raw-input exclusion: [Read raw .avi only; skip *_tracked.*, *DLC*]\n- Must auto-adapt: [2x magnification shifts (IOD), camera crops, brightness drift]\n- Held-out videos: [Sealed paths — untouched until frozen]",
        payoff: "Prevents circular tuning on baked-in tracker overlays or leaked validation sessions and forces scale invariance on Turn 0."
      },
      {
        num: 3,
        short: "3. Target Anatomy",
        title: "Section 3 · Target Anatomy, Landmarks & Kinematics",
        stage: "Constrains S5 Anatomy & Polarity",
        desc: "Describes anatomical/optical polarity cues, body/organ scale, and kinematic bounds in plain language without naming computer-vision algorithms.",
        excerpt: "- Landmarks: [Torso center + nose | Dual iris chords + 9-pt tail midline]\n- Optical cues: [Dark medial RPE arc vs transparent lateral cornea; pale ears + tapered fat tail]\n- Kinematics: [Max speed/step, smooth pursuit + <=45 deg saccades]",
        payoff: "Two sentences describing dark RPE vs. transparent cornea eliminated ~30 deg OKR bias without a single labeled frame; pale ears + tail cues resolved dunnart 360-deg heading."
      },
      {
        num: 4,
        short: "4. Optics & Axes",
        title: "Section 4 · Camera Optics, Calibration & Coordinate Conventions",
        stage: "Constrains S2 3D Calibration & Signs",
        desc: "Supplies metric arena dimensions, target plane height Z, movable landmarks, spatial origin (+X, +Y, +Z), angular zero reference (+CCW/-CW), and dorsal left/right eye handedness.",
        excerpt: "- Dimensions: [e.g., 45x38 cm floor, 35 cm walls; target plane Z = 1.5 cm]\n- Viewpoint: [Overhead wide-angle distortion | Tilted checkerboard RGB]\n- Convention: [Origin bottom-left, +Y up, 0 deg = +X, +CCW, anatom. L/R eye]",
        payoff: "Stating axis orientation and anatomical handedness eliminated persistent +Y inversions (20.6 cm dunnart nose error and 25.3 mm / 0% handedness zebrafish errors under minimal prompts)."
      },
      {
        num: 5,
        short: "5. Distractors",
        title: "Section 5 · Illumination, Epochs & Known Distractors",
        stage: "Constrains S3 BG & S4 Masking",
        desc: "Catalogs base illumination, protocol switches (Light ON/OFF, flow onset, sync flashes), and visual artifacts the tracker must explicitly exclude ('Do NOT Track').",
        excerpt: "- Epochs/sync: [Light blocks | t=10 s flow onset | Mirror looming flash]\n- Do NOT track: [Perspex wall reflections, IR corneal glints, rolling-shutter half-flashes, woven-mesh meniscus stripes, agarose bubbles]",
        payoff: "Guided automatic floor-bound and corneal-glint rejection—driving 42/42 Looming Tier 3 wins and boosting Pupil coverage from 34.7% (DLC) to 93.9%."
      },
      {
        num: 6,
        short: "6. State Machine",
        title: "Section 6 · Edge-Case State Machine (NaN vs. Inferred)",
        stage: "Constrains S6 Viterbi & NaN Gates",
        desc: "Maps every visibility regime to an explicit tracking_state and coordinate policy so unmeasurable events emit NaN while brief occlusions are bridged coherently.",
        excerpt: "| Event               | State               | Coordinate Policy         |\n| Blink / Sync flash  | blink / flash       | NaN (no interpolation)    |\n| Absent / Outside    | not_present         | NaN (suppress overlay)    |\n| Capture / Shelter   | occluded / occ_pred | Predator head / DP bridge |",
        payoff: "Eliminated the 41.6% pre-introduction H-Box phantom rate and blocked fabricated measurements across eyelid blinks, flashes, and struggles."
      },
      {
        num: 7,
        short: "7. Outputs & QC",
        title: "Section 7 · Assay Outputs & Acceptance Tolerances",
        stage: "Constrains S7 CSV, Video & QA",
        desc: "Specifies domain CSV column names with physical units, multi-panel verification movie layout (--video-stride for >60 fps), and objective self-QC acceptance gates.",
        excerpt: "- Domain CSV: [x_cm, y_cm, zone | left_eye_rel_deg, tail_tip_angle_deg]\n- Movie layout: [Full frame + stabilized 2x zoom HUD, --video-stride 5]\n- QC gates: [Cal RMSE < 1.5 px, 0 OOB frames, 100% handedness invariant]",
        payoff: "Ensured uniform schema compatibility across review_tracked_video.py, edit_tracked_video.py (--from-csv), and automated regression checks."
      }
    ];

    let activeNum = 3; // Highlight optical cues / anatomy insight by default

    const render = () => {
      pillsEl.innerHTML = sections
        .map(
          (s) =>
            `<button type="button" class="prompt-sec-pill ${s.num === activeNum ? "is-active" : ""}" data-sec-num="${s.num}" role="tab" aria-selected="${s.num === activeNum}">${escapeHtml(s.short)}</button>`
        )
        .join("");

      const cur = sections.find((s) => s.num === activeNum) || sections[0];
      detailEl.innerHTML = `
        <div class="prompt-sec-head">
          <h4 class="prompt-sec-title">${escapeHtml(cur.title)}</h4>
          <span class="prompt-stage-tag">${escapeHtml(cur.stage)}</span>
        </div>
        <p class="prompt-sec-desc">${escapeHtml(cur.desc)}</p>
        <pre class="prompt-excerpt-pre">${escapeHtml(cur.excerpt)}</pre>
        <div class="prompt-payoff"><strong>Empirical payoff:</strong> ${escapeHtml(cur.payoff)}</div>
      `;
    };

    pillsEl.addEventListener("click", (e) => {
      const btn = e.target.closest("[data-sec-num]");
      if (!btn) return;
      activeNum = Number(btn.getAttribute("data-sec-num"));
      render();
    });

    render();
  }

  /* ----------------------------------------------------------------------
   * 8. Prompt Ablation & 5-MLLM Convergence Explorer
   * -------------------------------------------------------------------- */
  function initAblationExplorer() {
    const modePills = document.getElementById("ablation-mode-pills");
    const assayPills = document.getElementById("ablation-assay-pills");
    const wrap = document.getElementById("ablation-table-wrap");
    if (!wrap) return;

    const abRows = DATA.ablation_summary || [];
    const cmRows = DATA.cross_mllm_final || [];
    const conv = (DATA.convergence_summary && DATA.convergence_summary.cross_model_convergence) || [];
    const state = { mode: "arms", assay: "h_box" };

    const getAblationMetrics = (r) => {
      if (r.assay === "h_box") {
        return {
          p1: `Unseen Med: ${fmtNum(r.hbox_t2_unseen20_med_cm, 2)} cm`,
          p2: `Zone Acc: ${fmtNum(r.hbox_unseen_zone_acc_pct, 1)}% &middot; Occ Bias: ${fmtNum(r.hbox_unseen_max_occ_bias_pp, 2)} pp`,
        };
      }
      if (r.assay === "predation_dunnart") {
        return {
          p1: `Nose: ${fmtNum(r.dunnart_t2_nose_med_cm, 2)} cm / Cricket: ${fmtNum(r.dunnart_t2_cricket_med_cm, 2)} cm`,
          p2: `Rel Heading Err: ${fmtNum(r.dunnart_rel_hdg_raw_deg, 1)}&deg; &middot; Dist MAE: ${fmtNum(r.dunnart_nose_dist_mae_cm, 2)} cm`,
        };
      }
      return {
        p1: `Head Med: ${fmtNum(r.rheo_head_med_mm, 4)} mm &middot; Handedness: ${fmtNum(r.eye_handedness_pct, 0)}%`,
        p2: `Flow-ON &lt;0.5 mm: ${fmtNum(r.rheo_flow_on_lt0p5mm_raw_pct, 1)}% &middot; Rel Flow: ${fmtNum(r.rheo_rel_flow_med_deg, 1)}&deg;`,
      };
    };

    const getCrossMllmMetrics = (r) => {
      if (r.assay === "h_box") {
        return {
          m1: `${fmtNum(r.hbox_t2_unseen20_med_cm, 2)} cm`,
          m2: `${fmtNum(r.hbox_zone_acc_unseen_pct, 1)}% zone acc`,
          h1: "Unseen Med",
          h2: "Unseen Zone",
        };
      }
      if (r.assay === "predation_dunnart") {
        return {
          m1: `${fmtNum(r.dunnart_t2_nose_med_cm, 2)} / ${fmtNum(r.dunnart_t2_cricket_med_cm, 2)} cm`,
          m2: `${fmtNum(r.dunnart_rel_hdg_med_deg, 1)}&deg; rel hdg`,
          h1: "Nose / Cricket Med",
          h2: "Bearing Err",
        };
      }
      return {
        m1: `${fmtNum(r.rheo_head_med_mm, 4)} mm (${fmtNum(r.rheo_handedness_min_pct, 0)}%)`,
        m2: `${fmtNum(r.rheo_flow_on_lt0p5mm_pct, 1)}% &lt;0.5 mm`,
        h1: "Head Med (Hand)",
        h2: "Flow-ON Acc",
      };
    };

    const render = () => {
      if (state.mode === "arms") {
        const sub = abRows.filter((r) => r.assay === state.assay);
        wrap.innerHTML = `
          <div class="table-scroll">
            <table class="data-table">
              <thead>
                <tr>
                  <th>Prompt Arm &amp; Turn</th>
                  <th class="num">LOC</th>
                  <th class="num">Ecosystem Score</th>
                  <th class="num">CPU Speed (fps)</th>
                  <th class="num">OOB / Teleports</th>
                  <th>Primary Spatial Endpoint</th>
                  <th>Downstream Bio Endpoint</th>
                </tr>
              </thead>
              <tbody>
                ${sub
                  .map((r) => {
                    const m = getAblationMetrics(r);
                    const isStr = r.arm === "structured_v2";
                    return `
                      <tr${isStr && r.turn === 1 ? ' style="background:#f0f5ff;"' : ""}>
                        <td><strong>${escapeHtml(r.arm === "minimal" ? "Minimal Prompt" : "Structured v2")}</strong> &middot; Turn ${r.turn}</td>
                        <td class="num">${fmtInt(r.script_lines)}</td>
                        <td class="num ${r.ecosystem_score_of_6 === 6 ? "win-cell" : ""}">${r.ecosystem_score_of_6}/6</td>
                        <td class="num">${fmtNum(r.cpu_fps, 1)}</td>
                        <td class="num">${fmtInt(r.oob_frames)} / ${fmtInt(r.teleports)}</td>
                        <td>${m.p1}</td>
                        <td>${m.p2}</td>
                      </tr>`;
                  })
                  .join("")}
              </tbody>
            </table>
          </div>
          <p style="margin:10px 0 0;font-size:12.8px;color:var(--ink-3);">Minimal prompts without explicit axis polarity and ecosystem requirements introduced persistent <code>+Y</code> inversion bugs in Dunnart Predation (20.6 cm nose error) and Zebrafish Rheotaxis (25.3 mm head error, 0% eye handedness) even after self-debugging Turn 1, whereas structured protocols resolved geometry on Turn 0.</p>
        `;
      } else {
        const sub = cmRows.filter((r) => r.assay === state.assay);
        const hdr = sub[0] ? getCrossMllmMetrics(sub[0]) : { h1: "Metric 1", h2: "Metric 2" };
        const convRow = conv.find((c) => c.scope === state.assay && c.turn_stage === "final" && c.op_subset === "all_ops");
        wrap.innerHTML = `
          <div class="table-scroll">
            <table class="data-table">
              <thead>
                <tr>
                  <th>Model</th>
                  <th>Final Turn</th>
                  <th class="num">Sessions OK</th>
                  <th class="num">CPU Speed</th>
                  <th class="num">OOB / Tele</th>
                  <th>${hdr.h1}</th>
                  <th>${hdr.h2}</th>
                </tr>
              </thead>
              <tbody>
                ${sub
                  .map((r) => {
                    const m = getCrossMllmMetrics(r);
                    return `
                      <tr>
                        <td><strong>${escapeHtml(r.short_label)}</strong> <span style="color:var(--ink-3);font-size:11.5px;">(${escapeHtml(r.vendor)})</span></td>
                        <td>T${r.turn}</td>
                        <td class="num">${escapeHtml(r.sessions_ok)}</td>
                        <td class="num">${fmtNum(r.cpu_fps, 1)} fps</td>
                        <td class="num">${fmtInt(r.oob_total)} / ${fmtInt(r.teleports_total)}</td>
                        <td class="win-cell">${m.m1}</td>
                        <td>${m.m2}</td>
                      </tr>`;
                  })
                  .join("")}
              </tbody>
            </table>
          </div>
          ${convRow ? `<p style="margin:10px 0 0;font-size:12.8px;color:var(--ink-3);">Cross-model architectural convergence on <strong>${escapeHtml(state.assay)}</strong>: mean pairwise operation Jaccard = <strong>${fmtNum(convRow.mean_pairwise_jaccard, 3)}</strong>, Gwet&rsquo;s AC1 = <strong>${fmtNum(convRow.gwet_ac1, 3)}</strong>, while raw function/variable lexical symbol overlap is only <strong>${fmtNum(convRow.mean_lexical_symbol_jaccard, 3)}</strong> (same algorithmic choices, independent variable implementations).</p>` : ""}
        `;
      }
    };

    modePills.addEventListener("click", (e) => {
      const btn = e.target.closest("[data-ab-mode]");
      if (!btn) return;
      state.mode = btn.getAttribute("data-ab-mode");
      modePills.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("is-active", b === btn));
      render();
    });

    assayPills.addEventListener("click", (e) => {
      const btn = e.target.closest("[data-ab-assay]");
      if (!btn) return;
      state.assay = btn.getAttribute("data-ab-assay");
      assayPills.querySelectorAll(".filter-pill").forEach((b) => b.classList.toggle("is-active", b === btn));
      render();
    });

    render();
  }

  /* ----------------------------------------------------------------------
   * 9. Cohort Runtime Cost Comparator & Clipboard Copy
   * -------------------------------------------------------------------- */
  function initCostComparator() {
    const presets = document.getElementById("cost-presets");
    const input = document.getElementById("cost-mins-input");
    const grid = document.getElementById("cost-grid");
    if (!input || !grid) return;

    const money = (v) =>
      new Intl.NumberFormat("en-US", { style: "currency", currency: "USD", maximumFractionDigits: 2 }).format(v);

    const fmtDur = (sec) => {
      if (sec < 90) return `~${Math.round(sec)} s`;
      const minsVal = sec / 60.0;
      if (minsVal < 90) return `~${minsVal.toFixed(1)} min`;
      return `~${(minsVal / 60.0).toFixed(1)} hr`;
    };

    const renderCost = (minsRaw) => {
      const mins = Math.max(1, Number(minsRaw) || 60);
      const frames30 = mins * 60 * 30;
      const specParitySec = frames30 / 113.11;
      const specMedSec = frames30 / 76.78;
      const samMpsSec = frames30 / 2.25;
      const samCpuSec = frames30 / 1.08;
      const samB300Sec = frames30 / 24.43;
      const supMpsSec = frames30 / 1.37;
      const supB300Sec = frames30 / 61.0;
      const omniUsd = mins * 9.64;
      const seedLo = mins * 40.82;
      const seedHi = mins * 58.06;

      grid.innerHTML = `
        <div class="cost-card highlight">
          <div class="cost-card-title">Spec2Track (1-Core M4 Max CPU &middot; Benchmarked)</div>
          <div class="cost-card-val">$0.00 &middot; ${fmtDur(specParitySec)}</div>
          <div class="cost-card-note">Same-machine steady-state <strong>113.1 fps</strong> (${fmtDur(specMedSec)} at 76.8 fps 10-assay median). Zero labels, zero clicks, 10/10 SHA-256 identical.</div>
        </div>
        <div class="cost-card">
          <div class="cost-card-title">Meta SAM 2.1 (sam2.1-hiera-base-plus &middot; Benchmarked)</div>
          <div class="cost-card-val">${fmtDur(samMpsSec)} <span style="font-size:0.82rem;font-weight:500;color:var(--ink-3);">M4 MPS (2.25 fps)</span></div>
          <div class="cost-card-note">${fmtDur(samCpuSec)} on M4 CPU (1.08 fps) or ${fmtDur(samB300Sec)} on NVIDIA B300 GPU (24.4 fps). $0 API on owned GPU; requires frame-0 clicks/target, silhouette-only.</div>
        </div>
        <div class="cost-card">
          <div class="cost-card-title">SuperAnimal-TopViewMouse (Benchmarked)</div>
          <div class="cost-card-val">${fmtDur(supMpsSec)} <span style="font-size:0.82rem;font-weight:500;color:var(--ink-3);">M4 MPS (1.37 fps)</span></div>
          <div class="cost-card-note">${fmtDur(supB300Sec)} on NVIDIA B300 GPU (61.0 fps); 1.30 fps on M4 CPU. $0 API on owned GPU; fixed top-view mouse ontology (0% prey; IR &amp; red-LED collapse).</div>
        </div>
        <div class="cost-card">
          <div class="cost-card-title">Generative Video Models (Hochlehnert et al., 2026 API Ref.)</div>
          <div class="cost-card-val" style="color:var(--ink);">${money(omniUsd)} – ${money(seedHi)}</div>
          <div class="cost-card-note">Published cloud inference rates: Omni 1.1 @ $9.64/min (${money(omniUsd)}) to Seedance 2.5 @ $40.82–$58.06/min (${money(seedLo)}–${money(seedHi)}); 2–10 s clip limit, pixel output only.</div>
        </div>
      `;
    };

    if (presets) {
      presets.addEventListener("click", (e) => {
        const btn = e.target.closest("[data-mins]");
        if (!btn) return;
        const m = Number(btn.getAttribute("data-mins"));
        input.value = m;
        presets.querySelectorAll(".filter-pill").forEach((b) => b.classList.toggle("is-active", b === btn));
        renderCost(m);
      });
    }

    input.addEventListener("input", () => {
      if (presets) presets.querySelectorAll(".filter-pill").forEach((b) => b.classList.remove("is-active"));
      renderCost(input.value);
    });

    renderCost(input.value || 60);
  }

  function initCopyButtons() {
    document.querySelectorAll("[data-copy-target]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = document.getElementById(btn.getAttribute("data-copy-target"));
        if (!target) return;
        const text = target.textContent || "";
        const orig = btn.textContent;
        const markDone = () => {
          btn.textContent = "Copied!";
          btn.classList.add("copied");
          setTimeout(() => {
            btn.textContent = orig;
            btn.classList.remove("copied");
          }, 1800);
        };

        if (navigator.clipboard && navigator.clipboard.writeText) {
          navigator.clipboard.writeText(text).then(markDone).catch(() => fallbackCopy(text, markDone));
        } else {
          fallbackCopy(text, markDone);
        }
      });
    });
  }

  function fallbackCopy(text, cb) {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    try {
      document.execCommand("copy");
    } catch (_e) {}
    document.body.removeChild(ta);
    cb();
  }

  /* Boot */
  document.addEventListener("DOMContentLoaded", () => {
    initNavSpy();
    initLightbox();
    initPopover();
    initWipeSliders();
    initAssayGallery();
    initPipelineInspector();
    initValidationSection();
    initCapabilityMatrix();
    initPromptArchitecture();
    initAblationExplorer();
    initCostComparator();
    initCopyButtons();
  });
})();
