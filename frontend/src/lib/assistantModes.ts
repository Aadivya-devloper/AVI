
export type AssistantMode =
  | 'core'
  | 'research'
  | 'soft-build'
  | 'hard-build'
  | 'study'
  | 'chemistry'
  | 'biology'
  | 'physics'
  | 'mathematics';

export interface ModeConfig {
  id: AssistantMode;
  name: string;
  subtitle: string;
  accent: string;
  glow: string;
  animation: string;
  icon: string;
}

export const ASSISTANT_MODES: Record<AssistantMode, ModeConfig> = {
  core: {
    id: 'core',
    name: 'Core',
    subtitle: 'Central intelligence',
    accent: '#38BDF8',
    glow: 'rgba(56,189,248,.28)',
    animation: 'core-pulse',
    icon: 'cpu',
  },
  research: {
    id: 'research',
    name: 'Research',
    subtitle: 'Knowledge and discovery',
    accent: '#A78BFA',
    glow: 'rgba(167,139,250,.28)',
    animation: 'knowledge-flow',
    icon: 'search',
  },
  'soft-build': {
    id: 'soft-build',
    name: 'Soft Build',
    subtitle: 'Software engineering',
    accent: '#34D399',
    glow: 'rgba(52,211,153,.28)',
    animation: 'code-flow',
    icon: 'code',
  },
  'hard-build': {
    id: 'hard-build',
    name: 'Hard Build',
    subtitle: 'Hardware and engineering',
    accent: '#FB923C',
    glow: 'rgba(251,146,60,.28)',
    animation: 'blueprint-grid',
    icon: 'boxes',
  },
  study: {
    id: 'study',
    name: 'Study',
    subtitle: 'Learning and preparation',
    accent: '#2DD4BF',
    glow: 'rgba(45,212,191,.28)',
    animation: 'focus-wave',
    icon: 'graduation-cap',
  },
  chemistry: {
    id: 'chemistry',
    name: 'Chemistry',
    subtitle: 'Molecules and reactions',
    accent: '#FBBF24',
    glow: 'rgba(251,191,36,.28)',
    animation: 'molecule-orbit',
    icon: 'flask-conical',
  },
  biology: {
    id: 'biology',
    name: 'Biology',
    subtitle: 'Life sciences',
    accent: '#4ADE80',
    glow: 'rgba(74,222,128,.28)',
    animation: 'cell-pulse',
    icon: 'dna',
  },
  physics: {
    id: 'physics',
    name: 'Physics',
    subtitle: 'Physical systems',
    accent: '#818CF8',
    glow: 'rgba(129,140,248,.28)',
    animation: 'wave-field',
    icon: 'atom',
  },
  mathematics: {
    id: 'mathematics',
    name: 'Mathematics',
    subtitle: 'Logic and computation',
    accent: '#C084FC',
    glow: 'rgba(192,132,252,.28)',
    animation: 'equation-flow',
    icon: 'sigma',
  },
};

export const DEFAULT_MODE: AssistantMode = 'core';
