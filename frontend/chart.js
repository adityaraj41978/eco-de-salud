let trendChartInstance = null;

window.renderTrendChart = function (history = []) {
  const canvas = document.getElementById("trendChart");
  if (!canvas || typeof Chart === "undefined") return;

  const recent = Array.isArray(history) ? history.slice(-30) : [];
  const labels = recent.map((item, idx) => item.date || `Day ${idx + 1}`);
  const severityData = recent.map((item) => Number(item.severity_score ?? 0));
  const jitterData = recent.map((item) => Number(item.jitter_pct ?? 0));
  const shimmerData = recent.map((item) => Number(item.shimmer_pct ?? 0));

  if (trendChartInstance) {
    trendChartInstance.destroy();
    trendChartInstance = null;
  }

  const isDark = document.documentElement.classList.contains("dark");
  const gridColor = isDark ? "rgba(255,255,255,0.1)" : "rgba(0,0,0,0.08)";
  const textColor = isDark ? "#a3bcb0" : "#4b6356";

  trendChartInstance = new Chart(canvas.getContext("2d"), {
    type: "line",
    data: {
      labels,
      datasets: [
        {
          label: "Strain Severity (0-100)",
          data: severityData,
          borderColor: "#c86d3b",
          backgroundColor: "rgba(200, 109, 59, 0.15)",
          tension: 0.3,
          fill: true,
        },
        {
          label: "Jitter (%)",
          data: jitterData,
          borderColor: "#2d6a4f",
          backgroundColor: "transparent",
          tension: 0.3,
        },
        {
          label: "Shimmer (%)",
          data: shimmerData,
          borderColor: "#3b6e8c",
          backgroundColor: "transparent",
          tension: 0.3,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: {
          labels: { color: textColor },
        },
      },
      scales: {
        x: {
          ticks: { color: textColor },
          grid: { color: gridColor },
        },
        y: {
          beginAtZero: true,
          ticks: { color: textColor },
          grid: { color: gridColor },
        },
      },
    },
  });
};