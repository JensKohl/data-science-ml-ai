import { defineMermaidSetup } from '@slidev/types';

export default defineMermaidSetup(() => ({
  theme: 'base',
  themeVariables: {
    darkMode: true,
    background: '#141414',
    fontFamily: 'DM Sans, system-ui, sans-serif',
    fontSize: '15px',
    primaryColor: '#1b2c38',
    primaryTextColor: '#f5f8fa',
    primaryBorderColor: '#4a9ec2',
    secondaryColor: '#22272c',
    secondaryTextColor: '#e8eef2',
    secondaryBorderColor: '#6db3d0',
    tertiaryColor: '#1f2b2e',
    tertiaryTextColor: '#f5f5f5',
    tertiaryBorderColor: '#5fa89b',
    lineColor: '#6db3d0',
    clusterBkg: 'rgba(21, 96, 130, 0.14)',
    clusterBorder: '#4a9ec2',
    edgeLabelBackground: 'transparent',
  },
  flowchart: {
    curve: 'basis',
    padding: 14,
    nodeSpacing: 28,
    rankSpacing: 36,
    htmlLabels: true,
    useMaxWidth: true,
  },
}));
