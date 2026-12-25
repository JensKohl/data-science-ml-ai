export interface ActMeta {
  id: number;
  label: string;
  title: string;
  subtitle: string;
}

export const COURSE = {
  title: 'Einführung in Machine Learning',
  shortTitle: 'Machine Learning',
  subtitle:
    'Ein offener, interdisziplinärer 13-Wochen-Kurs von Data Science und klassischem Machine Learning über Deep Learning und XAI bis zu LLMs, Agentic AI und Reinforcement Learning.',
  author: 'Dr. Jens Kohl',
  semester: 'WS 26/27',
  language: 'de',
  repoUrl: 'https://github.com/JensKohl/data-science-ml-ai',
};

export const ACTS: ActMeta[] = [
  {
    id: 1,
    label: 'Part I',
    title: 'Grundlagen: Daten & Muster',
    subtitle: 'Vom menschlichen Entdecken in Daten zu ersten selbstlernenden Algorithmen',
  },
  {
    id: 2,
    label: 'Part II',
    title: 'Klassisches Machine Learning',
    subtitle: 'Wie Modelle aus Fehlern lernen, tabellarische Daten meistern und ehrlich evaluiert werden',
  },
  {
    id: 3,
    label: 'Part III',
    title: 'Deep Learning & Verantwortung',
    subtitle: 'Neuronale Netze, Computer Vision mit PyTorch sowie Erklärbarkeit, Fairness und Regulierung',
  },
  {
    id: 4,
    label: 'Part IV',
    title: 'GenAI, Agenten & Reinforcement Learning',
    subtitle: 'Transformer, Prompting, RAG, Diffusion, autonome Agenten und Lernen durch Belohnung',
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
