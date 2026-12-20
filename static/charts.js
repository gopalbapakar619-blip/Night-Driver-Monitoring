/* ==========================================================================
   static/charts.js — 6 Real-Time Chart.js Graphs (Rolling 60s Window)
   Updates strictly from actual webcam measurements returned by /api/status.
   ========================================================================== */

(function (global) {
  'use strict';

  const COLORS = {
    cyan: '#dc2626',
    blue: '#b91c1c',
    safe: '#059669',
    caution: '#d97706',
    danger: '#dc2626',
    grid: 'rgba(15, 23, 42, 0.08)',
    tick: '#475569',
  };

  // Custom lightweight plugin to draw labeled horizontal threshold lines
  const thresholdLinesPlugin = {
    id: 'thresholdLines',
    afterDatasetsDraw(chart) {
      const lines = chart.config.options.plugins?.thresholdLines?.lines;
      if (!lines || !lines.length) return;
      const { ctx, chartArea, scales } = chart;
      if (!chartArea || !scales.y) return;

      ctx.save();
      lines.forEach((line) => {
        if (typeof line.value !== 'number' || Number.isNaN(line.value)) return;
        const yPos = scales.y.getPixelForValue(line.value);
        if (yPos < chartArea.top || yPos > chartArea.bottom) return;

        ctx.beginPath();
        ctx.setLineDash([5, 5]);
        ctx.lineWidth = 1.25;
        ctx.strokeStyle = line.color || COLORS.caution;
        ctx.moveTo(chartArea.left, yPos);
        ctx.lineTo(chartArea.right, yPos);
        ctx.stroke();

        if (line.label) {
          ctx.setLineDash([]);
          ctx.font = '600 10px "SF Mono", ui-monospace, Menlo, monospace';
          ctx.fillStyle = line.color || COLORS.caution;
          ctx.textAlign = 'right';
          ctx.fillText(line.label, chartArea.right - 4, Math.max(chartArea.top + 10, yPos - 4));
        }
      });
      ctx.restore();
    },
  };

  const CHART_META = {
    ear: {
      title: '1. Eye Aspect Ratio (EAR) — Rolling 60s',
      yTitle: 'EAR',
      min: 0,
      max: 0.45,
      color: COLORS.safe,
      fill: 'rgba(5, 150, 105, 0.11)',
      extract: (s) => s.ear,
      thresholds: (cfg) => [
        { value: cfg.ear_threshold, color: COLORS.danger, label: `Closed ${cfg.ear_threshold.toFixed(2)}` },
      ],
    },
    mar: {
      title: '2. Mouth Aspect Ratio (MAR) — Rolling 60s',
      yTitle: 'MAR',
      min: 0,
      max: 1.0,
      color: COLORS.blue,
      fill: 'rgba(185, 28, 28, 0.09)',
      extract: (s) => s.mar,
      thresholds: (cfg) => [
        { value: cfg.mar_threshold, color: COLORS.caution, label: `Yawn ${cfg.mar_threshold.toFixed(2)}` },
      ],
    },
    bpm: {
      title: '3. Blink Frequency (Blinks / Min) — Rolling 60s',
      yTitle: 'BPM',
      min: 0,
      suggestedMax: 35,
      color: COLORS.cyan,
      fill: 'rgba(220, 38, 38, 0.09)',
      extract: (s) => s.blinks_per_min,
      thresholds: () => [
        { value: 28, color: COLORS.caution, label: 'High 28/m' },
      ],
    },
    yawns: {
      title: '4. Yawn Count (Cumulative) — Rolling 60s',
      yTitle: 'Count',
      min: 0,
      suggestedMax: 5,
      stepped: true,
      color: COLORS.caution,
      fill: 'rgba(217, 119, 6, 0.12)',
      extract: (s) => s.total_yawns,
      thresholds: (cfg) => [
        { value: cfg.yawn_alert_count, color: COLORS.danger, label: `Alert ${cfg.yawn_alert_count}` },
      ],
    },
    closure: {
      title: '5. Eye Closure Duration (ms) — Rolling 60s',
      yTitle: 'ms',
      min: 0,
      suggestedMax: 3500,
      color: COLORS.danger,
      fill: 'rgba(220, 38, 38, 0.12)',
      extract: (s) => s.closure_ms,
      thresholds: (cfg) => [
        { value: cfg.yellow_warning_ms, color: COLORS.caution, label: `Warn ${(cfg.yellow_warning_ms / 1000).toFixed(1)}s` },
        { value: cfg.red_warning_ms, color: COLORS.danger, label: `Alarm ${(cfg.red_warning_ms / 1000).toFixed(1)}s` },
      ],
    },
    fatigue: {
      title: '6. Estimated Fatigue Score (0–100) — Rolling 60s',
      yTitle: 'Score',
      min: 0,
      max: 100,
      color: COLORS.cyan,
      fill: 'rgba(220, 38, 38, 0.11)',
      extract: (s) => s.fatigue_score,
      thresholds: () => [
        { value: 30, color: COLORS.safe, label: 'Mild 30' },
        { value: 60, color: COLORS.caution, label: 'Drowsy 60' },
        { value: 80, color: COLORS.danger, label: 'Critical 80' },
      ],
    },
  };

  class LiveChartsManager {
    constructor() {
      this.charts = {};
      this.expandedChart = null;
      this.expandedKey = null;
      this.lastHistory = [];
      this.lastConfig = null;
      this._initCharts();
    }

    _buildConfig(key, isExpanded = false) {
      const meta = CHART_META[key];
      return {
        type: 'line',
        data: {
          labels: [],
          datasets: [
            {
              label: meta.yTitle,
              data: [],
              borderColor: meta.color,
              backgroundColor: meta.fill,
              borderWidth: isExpanded ? 2.4 : 1.8,
              pointRadius: 0,
              pointHoverRadius: 4,
              tension: meta.stepped ? 0 : 0.22,
              stepped: meta.stepped ? 'before' : false,
              fill: true,
              spanGaps: false,
            },
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          animation: { duration: 180, easing: 'linear' },
          interaction: { mode: 'index', intersect: false },
          plugins: {
            legend: { display: false },
            tooltip: {
              backgroundColor: 'rgba(255, 255, 255, 0.96)',
              titleColor: '#0f172a',
              bodyColor: '#b91c1c',
              borderColor: 'rgba(220, 38, 38, 0.32)',
              borderWidth: 1,
              titleFont: { family: '"SF Mono", ui-monospace, Menlo, monospace', size: 11 },
              bodyFont: { family: '"SF Mono", ui-monospace, Menlo, monospace', size: 12 },
            },
            thresholdLines: { lines: [] },
          },
          scales: {
            x: {
              title: {
                display: isExpanded,
                text: 'Timestamp (HH:MM:SS)',
                color: COLORS.tick,
                font: { size: 11 },
              },
              ticks: {
                color: COLORS.tick,
                maxTicksLimit: isExpanded ? 12 : 5,
                font: { family: '"JetBrains Mono", monospace', size: 10 },
              },
              grid: { color: COLORS.grid },
            },
            y: {
              title: {
                display: isExpanded,
                text: meta.yTitle,
                color: COLORS.tick,
                font: { size: 11 },
              },
              min: meta.min,
              max: meta.max,
              suggestedMax: meta.suggestedMax,
              ticks: {
                color: COLORS.tick,
                maxTicksLimit: isExpanded ? 8 : 5,
                font: { family: '"JetBrains Mono", monospace', size: 10 },
              },
              grid: { color: COLORS.grid },
            },
          },
        },
        plugins: [thresholdLinesPlugin],
      };
    }

    _initCharts() {
      if (typeof Chart === 'undefined') {
        console.warn('Chart.js not loaded yet.');
        return;
      }
      const canvasIds = {
        ear: 'chartEar',
        mar: 'chartMar',
        bpm: 'chartBpm',
        yawns: 'chartYawns',
        closure: 'chartClosure',
        fatigue: 'chartFatigue',
      };

      Object.entries(canvasIds).forEach(([key, id]) => {
        const el = document.getElementById(id);
        if (el) {
          this.charts[key] = new Chart(el.getContext('2d'), this._buildConfig(key, false));
        }
      });
    }

    _applyDynamicColor(key, chart, latestVal, cfg) {
      const ds = chart.data.datasets[0];
      if (!ds || latestVal === null || latestVal === undefined) return;
      if (key === 'ear') {
        const c = latestVal < cfg.ear_threshold ? COLORS.danger : (latestVal < cfg.ear_threshold + 0.04 ? COLORS.caution : COLORS.safe);
        ds.borderColor = c;
        ds.backgroundColor = c === COLORS.danger ? 'rgba(239,68,68,0.16)' : c === COLORS.caution ? 'rgba(245,158,11,0.14)' : 'rgba(16,185,129,0.12)';
      } else if (key === 'mar') {
        const c = latestVal >= cfg.mar_threshold ? COLORS.caution : COLORS.blue;
        ds.borderColor = c;
        ds.backgroundColor = c === COLORS.caution ? 'rgba(245,158,11,0.18)' : 'rgba(59,130,246,0.12)';
      } else if (key === 'fatigue') {
        const c = latestVal > 80 ? COLORS.danger : latestVal > 60 ? '#f97316' : latestVal > 30 ? COLORS.caution : COLORS.safe;
        ds.borderColor = c;
        ds.backgroundColor = latestVal > 60 ? 'rgba(239,68,68,0.16)' : latestVal > 30 ? 'rgba(245,158,11,0.14)' : 'rgba(16,185,129,0.12)';
      }
    }

    update(history, config) {
      if (!Array.isArray(history) || !config) return;
      this.lastHistory = history;
      this.lastConfig = config;

      const labels = history.map((s) => s.timestamp);
      Object.entries(this.charts).forEach(([key, chart]) => {
        const meta = CHART_META[key];
        const values = history.map((s) => meta.extract(s));
        chart.data.labels = labels;
        chart.data.datasets[0].data = values;
        chart.options.plugins.thresholdLines.lines = meta.thresholds(config);
        this._applyDynamicColor(key, chart, values.length ? values[values.length - 1] : null, config);
        chart.update('none');
      });

      if (this.expandedChart && this.expandedKey) {
        const meta = CHART_META[this.expandedKey];
        const values = history.map((s) => meta.extract(s));
        this.expandedChart.data.labels = labels;
        this.expandedChart.data.datasets[0].data = values;
        this.expandedChart.options.plugins.thresholdLines.lines = meta.thresholds(config);
        this._applyDynamicColor(this.expandedKey, this.expandedChart, values.length ? values[values.length - 1] : null, config);
        this.expandedChart.update('none');
      }
    }

    openExpanded(key) {
      const meta = CHART_META[key];
      if (!meta || typeof Chart === 'undefined') return;
      const modal = document.getElementById('chartModal');
      const titleEl = document.getElementById('chartModalTitle');
      const canvas = document.getElementById('chartExpanded');
      if (!modal || !canvas) return;

      titleEl.textContent = meta.title;
      modal.classList.add('open');

      if (this.expandedChart) {
        this.expandedChart.destroy();
        this.expandedChart = null;
      }
      this.expandedKey = key;
      this.expandedChart = new Chart(canvas.getContext('2d'), this._buildConfig(key, true));
      if (this.lastConfig) {
        this.update(this.lastHistory, this.lastConfig);
      }
    }

    closeExpanded() {
      const modal = document.getElementById('chartModal');
      if (modal) modal.classList.remove('open');
      if (this.expandedChart) {
        this.expandedChart.destroy();
        this.expandedChart = null;
      }
      this.expandedKey = null;
    }
  }

  global.LiveChartsManager = LiveChartsManager;
})(window);
