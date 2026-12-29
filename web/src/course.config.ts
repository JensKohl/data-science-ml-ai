export type Lang = 'de' | 'en';

/**
 * Default site language for root `/` (Option 1 rollout):
 * - During EN rollout: 'de' (live German stays untouched at `/`, EN lives at `/en/`).
 * - On Switchover Day: flip to 'en' (move DE to `/de/` with redirect stubs + `/` -> `/en/`).
 */
export const DEFAULT_LANG: Lang = 'de';

export interface ActMeta {
  id: number;
  label: string;
  title: string;
  subtitle: string;
}

export interface GiscusConfig {
  /** Auf true setzen, sobald GitHub Discussions aktiviert und repoId / categoryId eingetragen sind. */
  enabled: boolean;
  /** Auf true setzen, sobald GitHub Discussions im Repository aktiviert sind (verhindert 404-Links vor dem Public-Switch). */
  discussionsEnabled: boolean;
  repo: string;
  repoId: string;
  chapterCategory: string;
  chapterCategoryId: string;
  wallCategory: string;
  wallCategoryId: string;
  lang: string;
}

export interface CourseMeta {
  title: string;
  shortTitle: string;
  subtitle: string;
  author: string;
  semester: string;
  language: Lang;
  repoOwner: string;
  repoName: string;
  defaultBranch: string;
  repoUrl: string;
  siteUrl: string;
  licenseContent: string;
  licenseCode: string;
}

export const COURSE: CourseMeta = {
  title: 'Einführung in Machine Learning',
  shortTitle: 'Machine Learning',
  subtitle:
    'Ein offener, interdisziplinärer Kurs in 13 Vorlesungen von Data Science und klassischem Machine Learning über Deep Learning und XAI bis zu Transformern, Agentic AI und Reinforcement Learning.',
  author: 'Dr. Jens Kohl',
  semester: 'WS 26/27',
  language: 'de',
  repoOwner: 'JensKohl',
  repoName: 'data-science-ml-ai',
  defaultBranch: 'main',
  repoUrl: 'https://github.com/JensKohl/data-science-ml-ai',
  siteUrl: 'https://jenskohl.github.io/data-science-ml-ai/',
  licenseContent: 'CC BY-SA 4.0',
  licenseCode: 'GPL-3.0-or-later',
};

export const COURSE_EN: CourseMeta = {
  ...COURSE,
  title: 'Introduction to Machine Learning',
  shortTitle: 'Machine Learning',
  subtitle:
    'An open, interdisciplinary 13-week course spanning data science and classical machine learning through deep learning and XAI to transformers, agentic AI, and reinforcement learning.',
  semester: 'Fall 26/27',
  language: 'en',
};

export function getCourse(lang: Lang = 'de'): CourseMeta {
  return lang === 'en' ? COURSE_EN : COURSE;
}

/** Canonical DE <-> EN chapter slug registry (keyed by frontmatter `id`). */
export const CHAPTER_SLUGS: Record<string, { de: string; en: string }> = {
  '01': { de: '01-einfuehrung-und-uebersicht', en: '01-introduction-and-overview' },
  '02': { de: '02-grundlagen-data-science', en: '02-data-science-fundamentals' },
  '03': { de: '03-unueberwachtes-lernen', en: '03-unsupervised-learning' },
  '04': { de: '04-ueberwachtes-lernen-regression', en: '04-supervised-learning-regression' },
  '05': { de: '05-ueberwachtes-lernen-klassifikation', en: '05-supervised-learning-classification' },
  '06': { de: '06-modell-evaluation', en: '06-model-evaluation' },
  '07': { de: '07-neuronale-netze', en: '07-neural-networks' },
  '08': { de: '08-computer-vision-cnn', en: '08-computer-vision-cnn' },
  '09': { de: '09-explainable-ai-fairness', en: '09-explainable-ai-fairness' },
  '10': { de: '10-sequenzen-transformer-llm', en: '10-sequences-transformers-llms' },
  '11': { de: '11-generative-ai-praxis', en: '11-generative-ai-in-practice' },
  '12': { de: '12-agentic-ai', en: '12-agentic-ai' },
  '13': { de: '13-reinforcement-learning', en: '13-reinforcement-learning' },
  '★': { de: 'kurs-abschluss', en: 'course-wrap-up' },
  A: { de: 'anhang-a-python-marimo', en: 'appendix-a-python-marimo' },
  B: { de: 'anhang-b-mathematik', en: 'appendix-b-mathematics' },
  C: { de: 'anhang-c-zeitreihen', en: 'appendix-c-time-series' },
  D: { de: 'anhang-d-projektarbeit', en: 'appendix-d-term-project' },
  E1: { de: 'anhang-e1-titanic-end-to-end', en: 'appendix-e1-titanic-end-to-end' },
  E2: { de: 'anhang-e2-productionalizing-agents', en: 'appendix-e2-productionalizing-agents' },
  F: { de: 'anhang-f-forschungsfronten', en: 'appendix-f-research-frontiers' },
};

/** Canonical English titles for all 21 chapters (used in EN sidebar, homepage & slide roadmap during incremental rollout). */
export const CHAPTER_TITLES_EN: Record<string, string> = {
  '01': 'Introduction & Overview',
  '02': 'Data Science Fundamentals',
  '03': 'Unsupervised Learning',
  '04': 'Supervised Learning I: Regression',
  '05': 'Supervised Learning II: Classification',
  '06': 'Model Evaluation & Common Pitfalls',
  '07': 'Neural Networks & Deep Learning Fundamentals',
  '08': 'Computer Vision: CNNs, Data Augmentation & Transfer Learning',
  '09': 'Explainable AI (XAI), Bias, Fairness & AI Regulation',
  '10': 'Sequential Data, Transformers & How LLMs Are Built',
  '11': 'Generative AI for Text and Images',
  '12': 'Agentic AI',
  '13': 'Reinforcement Learning',
  '★': 'Course Wrap-Up',
  A: 'Programming & Development Environment',
  B: 'Mathematical Toolkit',
  C: 'Time Series & Forecasting',
  D: 'Term Project & Capstone',
  E1: 'Case Study E1: Classical ML End-to-End (Titanic)',
  E2: 'Case Study E2: Productionalizing Agents End-to-End',
  F: 'Research Frontiers',
};

/**
 * Zentrale Giscus-Konfiguration (https://giscus.app/de).
 *
 * So schalten Sie Giscus in 2 Minuten scharf (ohne weiteren Code zu ändern):
 * 1. In den GitHub-Repository-Einstellungen „Discussions“ aktivieren und die
 *    Giscus GitHub App installieren.
 * 2. Auf https://giscus.app/de `JensKohl/data-science-ml-ai` eintragen und die
 *    generierten IDs `repoId`, `chapterCategoryId` sowie `wallCategoryId` unten einsetzen.
 * 3. `enabled: true` setzen und neu bauen. Solange die IDs leer sind, rendert das
 *    Webbook automatisch saubere Fallback-Links auf GitHub Discussions & Issues.
 */
export const GISCUS: GiscusConfig = {
  enabled: false,
  discussionsEnabled: false,
  repo: `${COURSE.repoOwner}/${COURSE.repoName}`,
  repoId: '',
  chapterCategory: 'Kapitel-Feedback',
  chapterCategoryId: '',
  wallCategory: 'Wall of Good',
  wallCategoryId: '',
  lang: 'de',
};

export function isGiscusReady(categoryId: string): boolean {
  return Boolean(GISCUS.enabled && GISCUS.repoId.trim() && categoryId.trim());
}

export function buildGitHubEditUrl(repoRelativePath: string): string {
  const clean = repoRelativePath.replace(/^\/+/, '');
  return `${COURSE.repoUrl}/edit/${COURSE.defaultBranch}/${clean}`;
}

export function buildGitHubIssueUrl(opts: {
  title: string;
  body: string;
  labels?: string;
}): string {
  const params = new URLSearchParams({
    title: opts.title,
    body: opts.body,
  });
  if (opts.labels) params.set('labels', opts.labels);
  return `${COURSE.repoUrl}/issues/new?${params.toString()}`;
}

export const ACTS: ActMeta[] = [
  {
    id: 1,
    label: 'Teil I',
    title: 'Grundlagen: Daten & Muster',
    subtitle: 'Vom menschlichen Entdecken in Daten zu ersten datengetriebenen Lernalgorithmen',
  },
  {
    id: 2,
    label: 'Teil II',
    title: 'Klassisches Machine Learning',
    subtitle: 'Wie Modelle aus Fehlern lernen, tabellarische Daten meistern und kritisch evaluiert werden',
  },
  {
    id: 3,
    label: 'Teil III',
    title: 'Deep Learning & Verantwortung',
    subtitle: 'Neuronale Netze, Computer Vision mit PyTorch sowie Erklärbarkeit, Fairness und Regulierung',
  },
  {
    id: 4,
    label: 'Teil IV',
    title: 'GenAI, Agenten & Reinforcement Learning',
    subtitle: 'Transformer, Prompting, Grounding, Diffusion, autonome Agenten und Lernen durch Belohnung',
  },
  {
    id: 5,
    label: 'Abschluß & Anhang',
    title: 'Gesamtbild, Werkzeugkästen, Fallbeispiele & Ausblick',
    subtitle: 'Großer Kurs-Abschluß (VL 01–13), Entwicklungsumgebung, Mathematik, Zeitreihen, Projektarbeit, End-to-End-Fallbeispiele & Zukunftsthemen',
  },
];

export const ACTS_EN: ActMeta[] = [
  {
    id: 1,
    label: 'Part I',
    title: 'Foundations: Data & Patterns',
    subtitle: 'From human exploratory discovery in data to your first data-driven learning algorithms',
  },
  {
    id: 2,
    label: 'Part II',
    title: 'Classical Machine Learning',
    subtitle: 'How models learn from errors, master tabular data, and undergo rigorous evaluation',
  },
  {
    id: 3,
    label: 'Part III',
    title: 'Deep Learning & Responsibility',
    subtitle: 'Neural networks, computer vision with PyTorch, and explainability, fairness, and regulation',
  },
  {
    id: 4,
    label: 'Part IV',
    title: 'GenAI, Agents & Reinforcement Learning',
    subtitle: 'Transformers, prompting, grounding, diffusion, autonomous agents, and learning from reward',
  },
  {
    id: 5,
    label: 'Wrap-Up & Appendices',
    title: 'Big Picture, Toolkits, Case Studies & Frontiers',
    subtitle: 'Course Wrap-Up (Lectures 01–13), Python environment, math toolkit, time series, term project, end-to-end case studies, and research frontiers',
  },
];

export function getActs(lang: Lang = 'de'): ActMeta[] {
  return lang === 'en' ? ACTS_EN : ACTS;
}

export function getActMeta(actId: number, lang: Lang = 'de'): ActMeta {
  const acts = getActs(lang);
  return acts.find((a) => a.id === actId) ?? acts[0];
}
