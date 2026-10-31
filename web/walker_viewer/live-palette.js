// One semantic palette for the chart, controls, and optional pose view.
export const palette = {
  light: {
    background: '#f3f5f7', surface: '#ffffff', text: '#18232f', muted: '#546170',
    grid: '#d7dfe7', measured: '#1765b0', model_raw: '#a34c00',
    model_target: '#62305d', published: '#007e77', sampled: '#101820',
    warning: '#945100', danger: '#ac293e',
  },
  dark: {
    background: '#111820', surface: '#1a242f', text: '#eef2f6', muted: '#b0bdca',
    grid: '#384754', measured: '#78b9ff', model_raw: '#ffb86b',
    model_target: '#cf6da0', published: '#58d6c8', sampled: '#ffffff',
    warning: '#ffc17a', danger: '#ff98a8',
  },
};
export const series = {
  measured: {label: '实测反馈', dash: [], key: 'measured'},
  model_raw: {label: '模型原始', dash: [8, 4], key: 'model_raw'},
  model_target: {label: '接受后目标', dash: [3, 3], key: 'model_target'},
  published: {label: '已发布参考', dash: [10, 3, 2, 3], key: 'published'},
  sampled: {label: '采样参考（非发布）', dash: [2, 5], key: 'sampled'},
};
export function installPalette(root, theme) {
  for (const [key, value] of Object.entries(palette[theme])) root.style.setProperty(`--${key.replaceAll('_', '-')}`, value);
  root.dataset.theme = theme;
}
