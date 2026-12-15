let trendChartInstance = null;
let lastChartHistory = null;
let lastChartFeatures = null;

const MAX_TREND_DAYS = 30;

function getChartThemePalette() {
  const isDark =
    document.documentElement.getAttribute("data-theme") === "dark" ||
    document.documentElement.classList.contains("dark");
  return isDark
    ? {
        text: "#F4F7F5",
        muted: "#B8CEC3",
        grid: "rgba(184, 206, 195, 0.16)",
        hollowFill: "#111E18",
        jitter: "#469A76",
        jitterFill: "rgba(70, 154, 118, 0.16)",
        shimmer: "#E08250",
        shimmerFill: "rgba(224, 130, 80, 0.16)",
      }
    : {
        text: "#112B20",
        muted: "#334155",
        grid: "#E7DFD1",
        hollowFill: "#FBF8F3",
        jitter: "#2D6A4F",
        jitterFill: "rgba(45, 106, 79, 0.12)",
        shimmer: "#C86D3B",
        shimmerFill: "rgba(200, 109, 59, 0.12)",
      };
}

function buildDaySeries(historyArray) {
  const labels = Array.from({ length: MAX_TREND_DAYS }, (_, i) => `Day ${i + 1}`);
  const jitterByDay = new Array(MAX_TREND_DAYS).fill(null);
  const shimmerByDay = new Array(MAX_TREND_DAYS).fill(null);
  const recordedFlags = new Array(MAX_TREND_DAYS).fill(false);

  const entries = Array.isArray(historyArray) ? historyArray.slice(-MAX_TREND_DAYS) : [];
  let nextSequentialDay = 1;
  let lastActiveIndex = -1;

  for (const item of entries) {
    if (!item || typeof item !== "object") continue;

    let dayNum = Number(item.day);
    if (!Number.isInteger(dayNum) || dayNum < 1 || dayNum > MAX_TREND_DAYS) {
      while (nextSequentialDay <= MAX_TREND_DAYS && recordedFlags[nextSequentialDay - 1]) {
        nextSequentialDay++;
      }
      if (nextSequentialDay > MAX_TREND_DAYS) break;
      dayNum = nextSequentialDay++;
    }

    const idx = dayNum - 1;
    const jitterVal = Number(item.jitter_pct);
    const shimmerVal = Number(item.shimmer_pct);

    jitterByDay[idx] = Number.isFinite(jitterVal) ? jitterVal : null;
    shimmerByDay[idx] = Number.isFinite(shimmerVal) ? shimmerVal : null;
    recordedFlags[idx] = true;
    lastActiveIndex = idx;
  }

  return {
    labels,
    jitterData: jitterByDay,
    shimmerData: shimmerByDay,
    recordedFlags,
    lastActiveIndex,
  };
}

window.renderTrendChart = function (historyArray, currentFeatures) {
  lastChartHistory = historyArray;
  lastChartFeatures = currentFeatures;

  const canvas = document.getElementById("trendChart");
  if (!canvas || typeof Chart === "undefined") {
    console.warn("Chart.js or #trendChart not available; skipping chart.");
    return;
  }

  const ctx = canvas.getContext("2d");
  const palette = getChartThemePalette();
  const { labels, jitterData, shimmerData, recordedFlags, lastActiveIndex } =
    buildDaySeries(historyArray);

  if (trendChartInstance) {
    trendChartInstance.destroy();
  }

  Chart.defaults.font.family = "'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif";
  Chart.defaults.color = palette.muted;

  const makeDataset = (label, data, color, fill) => ({
    label,
    data,
    borderColor: color,
    backgroundColor: fill,
    borderWidth: 3,
    tension: 0.3,
    spanGaps: true,
    pointRadius: (c) => {
      if (c.raw === null || c.raw === undefined) return 0;
      return c.dataIndex === lastActiveIndex ? 6.5 : 3.5;
    },
    pointHoverRadius: 7,
    pointBorderWidth: 2,
    pointBorderColor: color,
    pointBackgroundColor: (c) =>
      c.dataIndex === lastActiveIndex ? palette.hollowFill : color,
  });

  trendChartInstance = new Chart(ctx, {
    type: "line",
    data: {
      labels,
      datasets: [
        makeDataset("Jitter (%)", jitterData, palette.jitter, palette.jitterFill),
        makeDataset("Shimmer (%)", shimmerData, palette.shimmer, palette.shimmerFill),
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: "index", intersect: false },
      plugins: {
        title: {
          display: true,
          text: "Your 30-day voice trend (Day 1 – Day 30)",
          font: { size: 16, weight: "600" },
          color: palette.text,
        },
        legend: {
          position: "bottom",
          labels: {
            color: palette.text,
            usePointStyle: true,
            boxWidth: 8,
            padding: 16,
          },
        },
      },
      scales: {
        x: {
          grid: { display: false },
          ticks: {
            color: palette.muted,
            maxTicksLimit: 10,
          },
        },
        y: {
          beginAtZero: true,
          grid: { color: palette.grid },
          ticks: { color: palette.muted },
          title: { display: true, text: "%", color: palette.muted },
        },
      },
    },
  });
};

const themeObserver = new MutationObserver(() => {
  if (trendChartInstance) {
    window.renderTrendChart(lastChartHistory, lastChartFeatures);
  }
});
themeObserver.observe(document.documentElement, {
  attributes: true,
  attributeFilter: ["data-theme", "class"],
});