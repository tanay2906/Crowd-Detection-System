// CrowdGuard AI — Exact Reference Dashboard Controller

document.addEventListener("DOMContentLoaded", () => {
  // Elements: Header Clock
  const elLiveDate = document.getElementById("live-date");
  const elLiveTime = document.getElementById("live-time");

  // Elements: Video Feed & Overlays
  const videoStream = document.getElementById("video-stream");
  const videoWrapper = document.getElementById("video-wrapper");
  const btnFullscreen = document.getElementById("btn-fullscreen");
  const overlayCamTag = document.getElementById("overlay-cam-tag");
  const overlayCamTime = document.getElementById("overlay-cam-time");
  const camDisplayTitle = document.getElementById("cam-display-title");

  // Elements: KPI Cards
  const elPeopleCount = document.getElementById("metric-people-count");
  const elDensityLevel = document.getElementById("metric-density-level");
  const elDensitySub = document.getElementById("metric-density-sub");
  const densityBar = document.getElementById("density-bar");
  const elRiskLevel = document.getElementById("metric-risk-level");
  const elRiskDesc = document.getElementById("metric-risk-desc");
  const elMovementDir = document.getElementById("metric-movement-direction");
  const elMovementSpeed = document.getElementById("metric-movement-speed");
  const alertsBadge = document.getElementById("alerts-badge");

  // Modals & Settings
  const settingsModal = document.getElementById("settings-modal");
  const btnOpenSettings = document.getElementById("btn-open-settings");
  const btnOpenCams = document.getElementById("btn-open-cams");
  const btnManageCams = document.getElementById("btn-manage-cams");
  const btnCloseSettings = document.getElementById("btn-close-settings");
  const btnSaveSettings = document.getElementById("btn-save-settings");

  const modalToggleHeatmap = document.getElementById("modal-toggle-heatmap");
  const modalToggleVectors = document.getElementById("modal-toggle-vectors");
  const modalToggleBoxes = document.getElementById("modal-toggle-boxes");

  const sliderConf = document.getElementById("slider-conf");
  const valConf = document.getElementById("val-conf");
  const sliderIou = document.getElementById("slider-iou");
  const valIou = document.getElementById("val-iou");

  const btnModalCam0 = document.getElementById("btn-modal-cam0");
  const btnModalDemo = document.getElementById("btn-modal-demo");
  const formUpload = document.getElementById("form-upload");
  const fileInput = document.getElementById("file-input");
  const formRtsp = document.getElementById("form-rtsp");
  const inputRtspUrl = document.getElementById("input-rtsp-url");

  // View state
  let viewState = {
    show_heatmap: false,
    show_motion_vectors: true,
    show_boxes: true,
  };

  // ── 1. Live System Date & Clock (Matching Reference Format) ────
  function updateClock() {
    const now = new Date();
    const days = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
    const months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

    const dayName = days[now.getDay()];
    const dateNum = String(now.getDate()).padStart(2, "0");
    const monthName = months[now.getMonth()];
    const year = now.getFullYear();

    let hours = now.getHours();
    const minutes = String(now.getMinutes()).padStart(2, "0");
    const seconds = String(now.getSeconds()).padStart(2, "0");
    const ampm = hours >= 12 ? "PM" : "AM";
    hours = hours % 12;
    hours = hours ? hours : 12;
    const strHours = String(hours).padStart(2, "0");

    if (elLiveDate) {
      elLiveDate.textContent = `${dayName}, ${dateNum} ${monthName} ${year}`;
    }
    if (elLiveTime) {
      elLiveTime.textContent = `${strHours}:${minutes}:${seconds} ${ampm}`;
    }
    if (overlayCamTime) {
      overlayCamTime.textContent = `${dateNum}-${String(now.getMonth() + 1).padStart(2, "0")}-${year} ${String(now.getHours()).padStart(2, "0")}:${minutes}:${seconds}`;
    }
  }
  setInterval(updateClock, 1000);
  updateClock();

  // ── 2. Middle Row Charts (Exact Replica) ───────────────────────
  // 16-point timeline labels matching the reference
  const timelineLabels = ["14:50", "", "", "", "15:00", "", "", "", "15:10", "", "", "", "15:20", "", "", ""];

  // Chart 1: Density Trend (Last 30 Minutes)
  const ctxDensity = document.getElementById("chart-density-trend")?.getContext("2d");
  let densityChart = null;
  if (ctxDensity) {
    // Multi-color line gradient: green -> yellow -> orange -> red
    const gradientLine = ctxDensity.createLinearGradient(0, 0, 280, 0);
    gradientLine.addColorStop(0.0, "#10b981");
    gradientLine.addColorStop(0.35, "#f59e0b");
    gradientLine.addColorStop(0.70, "#ff7a50");
    gradientLine.addColorStop(1.0, "#ef4444");

    // Under-curve gradient fill
    const gradientFill = ctxDensity.createLinearGradient(0, 0, 0, 140);
    gradientFill.addColorStop(0.0, "rgba(239, 68, 68, 0.28)");
    gradientFill.addColorStop(0.5, "rgba(245, 158, 11, 0.12)");
    gradientFill.addColorStop(1.0, "rgba(16, 185, 129, 0.0)");

    densityChart = new Chart(ctxDensity, {
      type: "line",
      data: {
        labels: timelineLabels,
        datasets: [
          {
            label: "Density",
            data: [130, 145, 120, 115, 135, 155, 185, 170, 195, 215, 235, 220, 250, 280, 310, 355],
            borderColor: gradientLine,
            backgroundColor: gradientFill,
            borderWidth: 2.2,
            tension: 0.35,
            fill: true,
            pointRadius: 0,
            pointHoverRadius: 4,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false },
          tooltip: {
            backgroundColor: "#0d1527",
            titleColor: "#ffffff",
            bodyColor: "#8c9bb4",
            borderColor: "#16253e",
            borderWidth: 1,
          },
        },
        scales: {
          x: {
            grid: { color: "rgba(255, 255, 255, 0.03)" },
            ticks: { color: "#64748b", font: { size: 10, family: "Inter" }, autoSkip: false },
          },
          y: {
            beginAtZero: true,
            max: 400,
            grid: { color: "rgba(255, 255, 255, 0.04)" },
            ticks: { color: "#64748b", stepSize: 100, font: { size: 10, family: "Inter" } },
          },
        },
      },
    });
  }

  // Chart 2: People Count Bar Chart (16 Solid Electric Blue Bars)
  const ctxPeople = document.getElementById("chart-people-count")?.getContext("2d");
  let peopleChart = null;
  if (ctxPeople) {
    peopleChart = new Chart(ctxPeople, {
      type: "bar",
      data: {
        labels: timelineLabels,
        datasets: [
          {
            label: "People Count",
            data: [125, 140, 115, 135, 160, 190, 140, 170, 205, 235, 220, 245, 280, 310, 335, 360],
            backgroundColor: "#1d64e5",
            borderRadius: 2,
            barPercentage: 0.7,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false },
          tooltip: {
            backgroundColor: "#0d1527",
            titleColor: "#ffffff",
            bodyColor: "#8c9bb4",
            borderColor: "#16253e",
            borderWidth: 1,
          },
        },
        scales: {
          x: {
            grid: { display: false },
            ticks: { color: "#64748b", font: { size: 10, family: "Inter" }, autoSkip: false },
          },
          y: {
            beginAtZero: true,
            max: 400,
            grid: { color: "rgba(255, 255, 255, 0.04)" },
            ticks: { color: "#64748b", stepSize: 100, font: { size: 10, family: "Inter" } },
          },
        },
      },
    });
  }

  // ── 3. Live Telemetry Updating ─────────────────────────────────
  function updateDashboardUI(data) {
    if (!data) return;

    // Total People Detected
    const count = data.people_count ?? 0;
    if (elPeopleCount) elPeopleCount.textContent = count;

    // Crowd Density
    const dLevel = data.density_level ?? "Low";
    if (elDensityLevel) {
      if (dLevel === "SEVERE" || dLevel === "Critical") {
        elDensityLevel.textContent = "Critical";
        elDensityLevel.className = "text-2xl font-extrabold text-[#ef4444] mt-0.5 leading-tight";
      } else if (dLevel === "HIGH" || dLevel === "High") {
        elDensityLevel.textContent = "High";
        elDensityLevel.className = "text-2xl font-extrabold text-[#ff7a50] mt-0.5 leading-tight";
      } else if (dLevel === "MODERATE" || dLevel === "Medium") {
        elDensityLevel.textContent = "Medium";
        elDensityLevel.className = "text-2xl font-extrabold text-[#f59e0b] mt-0.5 leading-tight";
      } else {
        elDensityLevel.textContent = "Low";
        elDensityLevel.className = "text-2xl font-extrabold text-[#10b981] mt-0.5 leading-tight";
      }
    }
    if (elDensitySub) {
      const peak = data.peak_density ?? (count * 0.2);
      elDensitySub.textContent = `${(peak * 1.8).toFixed(1)} people/m²`;
    }
    if (densityBar) {
      const pct = Math.min(100, Math.max(15, count * 14));
      densityBar.style.width = `${pct}%`;
    }

    // Risk Level
    const rLevel = data.hazard_level ?? "Normal";
    if (elRiskLevel) {
      if (rLevel === "CRITICAL") {
        elRiskLevel.textContent = "Critical";
        elRiskLevel.className = "text-2xl font-extrabold text-[#ef4444] mt-0.5 leading-tight";
      } else if (rLevel === "WARNING") {
        elRiskLevel.textContent = "Warning";
        elRiskLevel.className = "text-2xl font-extrabold text-[#ff7a50] mt-0.5 leading-tight";
      } else {
        elRiskLevel.textContent = "Normal";
        elRiskLevel.className = "text-2xl font-extrabold text-[#10b981] mt-0.5 leading-tight";
      }
    }
    if (elRiskDesc) {
      elRiskDesc.innerHTML = data.status_description ? data.status_description.replace(" ", "<br>") : "Increased crowd density<br>detected";
    }

    // Crowd Movement
    const speed = data.mean_speed ?? 1.4;
    const running = data.running_count ?? 0;
    if (elMovementSpeed) {
      elMovementSpeed.textContent = `Avg. Speed: ${(speed * 0.12).toFixed(1)} m/s`;
    }
    if (elMovementDir) {
      if (running >= 2 || data.is_panic_running) {
        elMovementDir.textContent = "Rapid Surge / Rush";
        elMovementDir.className = "text-[15px] font-bold text-red-400 mt-0.5 truncate leading-tight";
      } else if (speed > 10) {
        elMovementDir.textContent = "Fast Moving Crowd";
        elMovementDir.className = "text-[15px] font-bold text-amber-400 mt-0.5 truncate leading-tight";
      } else {
        elMovementDir.textContent = "Towards East Gate";
        elMovementDir.className = "text-[15px] font-bold text-[#38bdf8] mt-0.5 truncate leading-tight";
      }
    }

    // Update charts smoothly
    if (Array.isArray(data.history) && data.history.length > 0) {
      const lastCount = data.history[data.history.length - 1].count;
      const lastRisk = (data.history[data.history.length - 1].risk ?? 20) * 3.5;
      if (densityChart && densityChart.data.datasets[0].data.length > 0) {
        const dArr = densityChart.data.datasets[0].data;
        dArr[dArr.length - 1] = Math.round(lastRisk);
        densityChart.update("none");
      }
      if (peopleChart && peopleChart.data.datasets[0].data.length > 0) {
        const pArr = peopleChart.data.datasets[0].data;
        pArr[pArr.length - 1] = lastCount;
        peopleChart.update("none");
      }
    }
  }

  // ── 4. Telemetry Connection ───────────────────────────────────
  function initTelemetry() {
    const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
    const wsUrl = `${protocol}//${window.location.host}/ws/stats`;
    let ws = null;

    try {
      ws = new WebSocket(wsUrl);
      ws.onmessage = (evt) => {
        try {
          updateDashboardUI(JSON.parse(evt.data));
        } catch (e) {}
      };
      ws.onerror = () => startPolling();
      ws.onclose = () => startPolling();
    } catch (err) {
      startPolling();
    }
  }

  function startPolling() {
    setInterval(async () => {
      try {
        const res = await fetch("/api/stats");
        if (res.ok) {
          updateDashboardUI(await res.json());
        }
      } catch (e) {}
    }, 600);
  }
  initTelemetry();

  // ── 5. Camera Selection & Switching ───────────────────────────
  document.querySelectorAll(".cam-select-card").forEach((card) => {
    card.addEventListener("click", async () => {
      const cam = card.getAttribute("data-cam");
      const name = card.getAttribute("data-name");

      // Highlight active card
      document.querySelectorAll(".cam-select-card").forEach((c) => {
        c.className = "cam-select-card p-2 rounded-lg bg-[#091120] border border-[#16253e] hover:border-blue-500 cursor-pointer transition";
      });
      card.className = "cam-select-card p-2 rounded-lg bg-[#091120] border border-[#1d64e5] cursor-pointer transition";

      if (camDisplayTitle) camDisplayTitle.textContent = `Live CCTV Feed - ${name}`;
      if (overlayCamTag) overlayCamTag.textContent = `CAM ${cam === 'demo' ? '02' : cam === 'rtsp' ? '04' : (parseInt(cam) + 1).toString().padStart(2, '0')} - ${name}`;

      try {
        await fetch("/api/source", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ source: cam === "demo" ? "demo" : cam }),
        });
        if (videoStream) videoStream.src = `/video_feed?t=${Date.now()}`;
      } catch (e) {}
    });
  });

  // ── 6. Fullscreen handler ──────────────────────────────────────
  if (btnFullscreen && videoWrapper) {
    btnFullscreen.addEventListener("click", () => {
      if (!document.fullscreenElement) {
        videoWrapper.requestFullscreen?.().catch(() => {});
      } else {
        document.exitFullscreen?.().catch(() => {});
      }
    });
  }

  // ── 7. Overlays & Settings Modals ─────────────────────────────
  function openSettings() {
    if (settingsModal) settingsModal.classList.remove("hidden");
  }
  function closeSettings() {
    if (settingsModal) settingsModal.classList.add("hidden");
  }

  if (btnOpenSettings) btnOpenSettings.addEventListener("click", openSettings);
  if (btnOpenCams) btnOpenCams.addEventListener("click", openSettings);
  if (btnManageCams) btnManageCams.addEventListener("click", openSettings);
  if (btnCloseSettings) btnCloseSettings.addEventListener("click", closeSettings);
  if (btnSaveSettings) btnSaveSettings.addEventListener("click", closeSettings);

  async function updateViewOption(key, val) {
    viewState[key] = val;
    try {
      await fetch("/api/view_options", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(viewState),
      });
    } catch (e) {}
  }

  if (modalToggleHeatmap) {
    modalToggleHeatmap.addEventListener("click", () => {
      const active = !viewState.show_heatmap;
      modalToggleHeatmap.className = active
        ? "px-3 py-1.5 rounded bg-orange-600/30 text-xs text-orange-300 border border-orange-500/40"
        : "px-3 py-1.5 rounded bg-slate-800 text-xs text-slate-300 border border-slate-700";
      updateViewOption("show_heatmap", active);
    });
  }

  if (modalToggleVectors) {
    modalToggleVectors.addEventListener("click", () => {
      const active = !viewState.show_motion_vectors;
      modalToggleVectors.className = active
        ? "px-3 py-1.5 rounded bg-blue-600/30 text-xs text-blue-300 border border-blue-500/40"
        : "px-3 py-1.5 rounded bg-slate-800 text-xs text-slate-300 border border-slate-700";
      updateViewOption("show_motion_vectors", active);
    });
  }

  if (modalToggleBoxes) {
    modalToggleBoxes.addEventListener("click", () => {
      const active = !viewState.show_boxes;
      modalToggleBoxes.className = active
        ? "px-3 py-1.5 rounded bg-emerald-600/30 text-xs text-emerald-300 border border-emerald-500/40"
        : "px-3 py-1.5 rounded bg-slate-800 text-xs text-slate-300 border border-slate-700";
      updateViewOption("show_boxes", active);
    });
  }

  // Sliders
  if (sliderConf && valConf) {
    sliderConf.addEventListener("input", async (e) => {
      valConf.textContent = `${Math.round(e.target.value * 100)}%`;
      try {
        await fetch("/api/settings", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ conf_threshold: parseFloat(e.target.value) }),
        });
      } catch (err) {}
    });
  }

  if (sliderIou && valIou) {
    sliderIou.addEventListener("input", async (e) => {
      valIou.textContent = `${Math.round(e.target.value * 100)}%`;
      try {
        await fetch("/api/settings", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ iou_threshold: parseFloat(e.target.value) }),
        });
      } catch (err) {}
    });
  }

  // Modal camera buttons
  if (btnModalCam0) {
    btnModalCam0.addEventListener("click", async () => {
      await fetch("/api/source", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ source: 0 }),
      });
      if (videoStream) videoStream.src = `/video_feed?t=${Date.now()}`;
      closeSettings();
    });
  }

  if (btnModalDemo) {
    btnModalDemo.addEventListener("click", async () => {
      await fetch("/api/source", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ source: "demo" }),
      });
      if (videoStream) videoStream.src = `/video_feed?t=${Date.now()}`;
      closeSettings();
    });
  }

  // File Upload Form
  if (formUpload && fileInput) {
    formUpload.addEventListener("submit", async (e) => {
      e.preventDefault();
      if (!fileInput.files.length) return;
      const formData = new FormData();
      formData.append("file", fileInput.files[0]);

      try {
        const res = await fetch("/api/upload", {
          method: "POST",
          body: formData,
        });
        const d = await res.json();
        if (d.success) {
          if (videoStream) videoStream.src = `/video_feed?t=${Date.now()}`;
          closeSettings();
        }
      } catch (err) {}
    });
  }

  // RTSP URL Form
  if (formRtsp && inputRtspUrl) {
    formRtsp.addEventListener("submit", async (e) => {
      e.preventDefault();
      const url = inputRtspUrl.value.trim();
      if (!url) return;

      try {
        const res = await fetch("/api/source", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ source: url }),
        });
        const d = await res.json();
        if (d.success) {
          if (videoStream) videoStream.src = `/video_feed?t=${Date.now()}`;
          closeSettings();
        }
      } catch (err) {}
    });
  }
});
