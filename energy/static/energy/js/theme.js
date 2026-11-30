// Thème commun des graphiques : les couleurs viennent des variables CSS de base.css,
// une seule source de vérité pour les pages et les graphiques.
window.EnergyTheme = (function () {
  const css = getComputedStyle(document.documentElement);
  const v = (name) => css.getPropertyValue(name).trim();

  const ENERGIES = ['consommation', 'nucleaire', 'eolien', 'solaire', 'hydraulique', 'gaz', 'bioenergies', 'fioul', 'charbon'];
  const energy = Object.fromEntries(ENERGIES.map(k => [k, v('--e-' + k)]));

  // #rrggbb -> rgba(r, g, b, a) pour les zones remplies (fourchettes, aires empilées)
  function alpha(hex, a) {
    const n = parseInt(hex.replace('#', ''), 16);
    return `rgba(${(n >> 16) & 255}, ${(n >> 8) & 255}, ${n & 255}, ${a})`;
  }

  const colors = {
    text: v('--text'), text2: v('--text-2'), text3: v('--text-3'), grid: v('--line-soft'), line: v('--line'),
    panel: v('--panel-raised'), accent: v('--accent'), measured: v('--measured'), ai: v('--ai'),
    ok: v('--ok'), bad: v('--bad'),
  };

  function applyChartDefaults() {
    if (!window.Chart) return;
    const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    Chart.defaults.color = colors.text3;
    Chart.defaults.borderColor = colors.grid;
    Chart.defaults.font.family = v('--font');
    Chart.defaults.font.size = 11;
    Chart.defaults.maintainAspectRatio = false;
    Chart.defaults.animation = reduce ? false : { duration: 300 };
    Chart.defaults.elements.point.radius = 0;
    Chart.defaults.elements.point.hoverRadius = 4;
    Chart.defaults.elements.line.borderWidth = 1.8;
    Chart.defaults.plugins.legend.position = 'top';
    Chart.defaults.plugins.legend.align = 'end';
    Object.assign(Chart.defaults.plugins.legend.labels, {
      boxWidth: 10, boxHeight: 10, padding: 14, color: colors.text2, useBorderRadius: true, borderRadius: 2,
    });
    Object.assign(Chart.defaults.plugins.tooltip, {
      backgroundColor: colors.panel, borderColor: colors.line, borderWidth: 1, titleColor: colors.text,
      bodyColor: colors.text2, padding: 10, cornerRadius: 5, boxPadding: 4, usePointStyle: true,
      titleFont: { weight: '600' }, bodyFont: { family: v('--mono'), size: 11.5 },
    });
  }

  // Axes : graduations en chasse fixe, quadrillage discret, pas de bordure d'axe.
  function axis(extra = {}) {
    return {
      grid: { color: colors.grid, drawTicks: false },
      border: { display: false },
      ticks: { padding: 8, font: { family: v('--mono'), size: 10.5 }, maxRotation: 0, autoSkipPadding: 18 },
      ...extra,
    };
  }

  const fmt = (x, d = 0) => Number(x).toLocaleString('fr-FR', { minimumFractionDigits: d, maximumFractionDigits: d });

  applyChartDefaults();
  return { colors, energy, alpha, axis, fmt };
})();
