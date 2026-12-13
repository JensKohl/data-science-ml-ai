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
  repoUrl: 'https://github.com/JensKohl/Lecture_Machine_Learning',
};

export const ACTS: ActMeta[] = [
  {
    id: 1,
    label: 'Akt I',
    title: 'Grundlagen: Daten & Muster',
    subtitle: 'Vom menschlichen Entdecken in Daten zu ersten selbstlernenden Algorithmen',
  },
  {
    id: 2,
    label: 'Akt II',
    title: 'Klassisches Machine Learning',
    subtitle: 'Wie Modelle aus Fehlern lernen, tabellarische Daten meistern und ehrlich evaluiert werden',
  },
  {
    id: 3,
    label: 'Akt III',
    title: 'Deep Learning & Verantwortung',
    subtitle: 'Neuronale Netze, Computer Vision mit PyTorch sowie Erklärbarkeit, Fairness und Regulierung',
  },
  {
    id: 4,
    label: 'Akt IV',
    title: 'GenAI, Agenten & Reinforcement Learning',
    subtitle: 'Transformer, Prompting, RAG, Diffusion, autonome Agenten und Lernen durch Belohnung',
  },
  {
    id: 5,
    label: 'Anhang',
    title: 'Referenzkapitel, Werkzeugkästen & Projektarbeit',
    subtitle: 'Python, Mathematik (Einführung & Vertiefung), Zeitreihen und Semesterprojekt',
  },
];

export function getActMeta(actId: number): ActMeta {
  return ACTS.find((a) => a.id === actId) ?? ACTS[0];
}
