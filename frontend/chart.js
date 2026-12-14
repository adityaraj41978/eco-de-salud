let trendChartInstance = null;

window.renderTrendChart = function (historyArray, currentFeatures) {
  const ctx = document.getElementById("trendChart").getContext("2d");

  const labels = [...historyArray.map((h) => h.day), "Today"];
  const jitterData = [...historyArray.map((h) => h.jitter_pct), currentFeatures.jitter_pct];
  const shimmerData = [...historyArray.map((h) => h.shimmer_pct), currentFeatures.shimmer_pct];

  if (trendChartInstance) {
    trendChartInstance.destroy();
  }

  trendChartInstance = new Chart(ctx, {
    type: "line",
    data: {
      labels,
      datasets: [
        {
          label: "Jitter (%)",
          data: jitterData,
          borderColor: "#0F766E",
          backgroundColor: "rgba(15, 118, 110, 0.1)",
          tension: 0.3,
        },
        {
          label: "Shimmer (%)",
          data: shimmerData,
          borderColor: "#D97706",
          backgroundColor: "rgba(217, 119, 6, 0.1)",
          tension: 0.3,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
    },
  });
};