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

export const COURSE = {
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
  enabled: true,
  discussionsEnabled: true,
  repo: `${COURSE.repoOwner}/${COURSE.repoName}`,
  repoId: 'R_kgDOWRmVXA',
  chapterCategory: 'Kapitel-Feedback',
  chapterCategoryId: 'DIC_kwDOWRmVXM4DOmaA',
  wallCategory: 'Wall of Good',
  wallCategoryId: 'DIC_kwDOWRmVXM4DOmaB',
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

export function getActMeta(actId: number): ActMeta {
  return ACTS.find((a) => a.id === actId) ?? ACTS[0];
}
