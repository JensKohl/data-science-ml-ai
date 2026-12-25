/**
 * Zentrale UI-Sprachdatei (Deutsch, höfliches „Sie“, alte deutsche Rechtschreibung).
 *
 * i18n-Vorbereitung: Für eine spätere englische Version (`lectures/en/`) kann
 * neben dieser Datei eine typgleiche `web/src/i18n/en.ts` angelegt und über
 * `getStrings(lang)` geladen werden, ohne Webbook-Komponenten umbauen zu müssen.
 */
export const de = {
  lang: 'de',
  common: {
    openWebbook: 'Open Webbook',
    webbook: 'Webbook',
    slides: 'Folien',
    slidesOpen: 'Folien ↗',
    slidesTitle: '90-Minuten-Vorlesungsfolien im neuen Tab öffnen',
    readyBadge: 'Fertig',
    plannedBadge: 'Geplant',
    glossary: 'Glossar',
    donate: 'Spenden',
    search: 'Suche',
    searchOpen: 'Suche öffnen',
    searchTitle: 'Kurssuche öffnen (⌘K / Strg+K)',
    focus: 'Fokus',
    focusExit: 'Beenden',
    focusTitle: 'Fokusmodus umschalten (Seitenleisten ausblenden)',
    print: 'Drucken / PDF',
    printTitle: 'Kapitel als PDF drucken oder speichern',
    themeToggle: 'Hell-/Dunkelmodus umschalten',
    navToggle: 'Navigation umschalten',
    githubRepo: 'GitHub Repository',
    copy: 'Kopieren',
    copied: 'Kopiert!',
    copyError: 'Fehler',
    backToHome: 'Zur Startseite',
  },
  home: {
    heroSummaryLead: 'In',
    heroSummaryWeeks: '13 Vorlesungen',
    heroSummaryRest:
      'von Data Science und klassischem Machine Learning über Deep Learning und XAI bis zu Transformern, RAG, Agentic AI und Reinforcement Learning.',
    startLecture1: 'Mit Vorlesung 1 starten',
    tableOfContents: 'Inhaltsverzeichnis',
    openGlossary: 'Glossar (DE ↔ EN)',
    openDonate: 'Open Source & Spenden',
    whatToExpect: 'Was Sie erwartet',
    cards: [
      {
        eyebrow: 'Intuition zuerst',
        title: 'Verständlich für alle Fachrichtungen',
        body: 'Gedacht für Studierende aus Wirtschaft, Psychologie, Sozial-, Natur- und Ingenieurwissenschaften. Jedes Kapitel beginnt mit Alltagsrelevanz und klarem Verständnis statt Formelwänden.',
      },
      {
        eyebrow: 'Optionale Vertiefung',
        title: 'Tiefe auf Wunsch zum Aufklappen',
        body: 'Jedes Kapitel enthält klar markierte „Vertiefung (optional)“-Boxen sowie die Anhänge zu Python, Mathematik, Zeitreihen, Fallbeispielen und Zukunftsthemen für alle, die Hintergründe vertiefen möchten.',
      },
      {
        eyebrow: 'Single Source',
        title: 'Webbook & 90-Minuten-Folien aus einer Quelle',
        body: 'Diese Webseite dient als ausführliches Skript ohne Zeitlimit. Die dunklen 90-Minuten-Präsentationsfolien (Slidev) entstehen automatisch aus denselben Markdown-Quelldateien.',
      },
      {
        eyebrow: 'Interaktiv & reproduzierbar',
        title: 'Diagramme, Marimo & Colab-Notebooks',
        body: 'Mit interaktiven Browser-Laboren, reproduzierbaren Beispielprojekten (uv), Fallstudien in Google Colab (PyTorch & scikit-learn) und verifizierten Primärquellen im IEEE-Stil.',
      },
    ],
    charityBox: {
      eyebrow: 'Open Source & Pay It Forward',
      title: 'Kostenlos lernen, Gutes weitergeben',
      deLead:
        'Dieses gesamte Lehrbuch samt Slidev-Folien, Code und Notebooks steht dauerhaft frei und ohne Bezahlschranke unter offener Lizenz (CC BY-SA 4.0 & GPL-3.0-or-later). Falls Ihnen das Webbook oder die Folien im Studium, Beruf oder anderweitig geholfen haben, würde ich mich sehr über eine kleine Spende an eine gemeinnützige Organisation Ihrer freien Wahl freuen.',
      enLead:
        'This entire open textbook, including slides, interactive labs, and notebooks, is free forever with no paywall or tracking. If this webbook or the slides helped you in your studies, at work, or elsewhere, consider making a small donation to a charitable organization of your choice.',
      cta: 'Mehr erfahren & Wall of Good',
    },
    acknowledgements: {
      eyebrow: 'Transparenz, Lizenzen & Dank',
      title: 'Transparenz zur Entstehung & Acknowledgements',
      aiTransparencyHeading: 'Transparenz zur Entstehung',
      aiTransparencyBody1:
        'Struktur, Beispiele, Fallstudien, Umfang und didaktische Progression dieses Kurses beruhen auf eigenen, über mehrere Semester gewachsenen Hochschulunterlagen und Notebooks von Jens Kohl.',
      aiTransparencyBody2:
        'Die ausführliche Ausarbeitung als Single-Source-Webbook, Diagramm-Entwürfe, interaktive Browser-Labore, Code-Beispiele und automatisierte Qualitätschecks entstanden im Tandem mit Google Gemini entlang des vollständig offenen',
      aiTransparencyBody3:
        'Konzeption, Steuerung, Quellen- und Meßwertprüfung, kritisches Review sowie die gesamte fachliche Verantwortung liegen vollständig bei Jens Kohl.',
      designHeading: 'Design, Werkzeuge & Lizenzen',
      thanksHeading: 'Dank an Mitwirkende & Feedback',
      thanksBody:
        'Ein herzlicher Dank gilt allen Studierenden, Kolleginnen und Kollegen sowie Leserinnen und Lesern, die mit kritischem Feedback, Fehlerhinweisen und Pull Requests zur Qualität dieses offenen Lehrbuchs beitragen.',
      thanksNote:
        'Fehler entdeckt oder Verbesserungsvorschlag? Jedes Kapitel bietet unten 1-Klick-Links zum Bearbeiten auf GitHub und zum Melden von Feedback.',
    },
  },
  lecture: {
    chapterPrefix: 'Kapitel',
    leitfrageLabel: 'Leitfrage:',
    deepDiveHintLead: 'Hinweis: Mit',
    deepDiveHintBadge: 'Vertiefung (optional)',
    deepDiveHintTail:
      'markierte Boxen bieten mathematische und technische Details zum Aufklappen.',
    openSlidesLong: 'Präsentationsfolien öffnen (90 Min) ↗',
    onThisPage: 'Auf dieser Seite',
    prevChapter: '← Vorheriges Kapitel',
    nextChapter: 'Nächstes Kapitel →',
    sidebarAria: 'Vorlesungskapitel',
    chapterNavAria: 'Kapitelnavigation',
    resourcesHeading: 'Werkzeuge & Seiten',
  },
  conceptMap: {
    eyebrow: 'Kurs-Konzeptkarte',
    description:
      'Fahren Sie über ein Kapitel oder einen Anhang, um fachliche Verbindungen hervorzuheben, oder klicken Sie direkt hinein.',
    defaultHint: '13 Wochen · 4 Akte · Abschluß & Anhänge',
    ariaLabel: 'Interaktive Konzeptkarte der 13 Vorlesungswochen, des Kurs-Abschlusses und der Anhänge',
    actLabels: {
      1: 'AKT I · GRUNDLAGEN',
      2: 'AKT II · KLASSISCHES ML',
      3: 'AKT III · DEEP LEARNING & VERANTWORTUNG',
      4: 'AKT IV · GENAI, AGENTEN & RL',
      5: 'SYNTHESE & ANHÄNGE',
    },
  },
  search: {
    ariaLabel: 'Kurssuche',
    placeholder: 'Kapitel, Begriffe oder Leitfragen durchsuchen…',
    noResultsPrefix: 'Keine Treffer für „',
    noResultsSuffix: '“.',
  },
  feedback: {
    eyebrow: 'Mitwirken & Feedback',
    title: 'Fehler gefunden oder Ergänzung im Kopf?',
    description:
      'Dieses Lehrbuch lebt von Hinweisen aus Studium, Lehre und Praxis. Korrigieren Sie Tippfehler direkt per Pull Request oder melden Sie unklare Stellen als GitHub Issue.',
    editOnGitHub: 'Seite auf GitHub bearbeiten',
    reportIssue: 'Fehler melden / Feedback geben',
    giscusSummary: 'In-Page-Feedback & Fragen zu diesem Kapitel (Giscus / Diskussion)',
    giscusBadge: 'Optional',
    giscusLoading: 'Diskussionsbereich wird geladen…',
    giscusNotConfiguredTitle: 'Diskussion & Fragen auf GitHub Discussions',
    giscusNotConfiguredBody:
      'Stellen Sie Fragen zu diesem Kapitel, teilen Sie Praxisbeispiele oder diskutieren Sie Verbesserungsideen direkt in unseren GitHub Discussions:',
    openDiscussions: 'GitHub Discussions öffnen ↗',
  },
  glossary: {
    title: 'Glossar (Deutsch ↔ Englisch)',
    subtitle:
      'Alle kanonischen Fachbegriffe des 13-Wochen-Kurses mit englischer Entsprechung, Kurzdefinition und Direktlink in das einführende Kapitel.',
    searchPlaceholder: 'Begriff auf Deutsch, Englisch oder Beschreibung filtern…',
    allChapters: 'Alle Kapitel',
    countSuffix: 'Begriffen angezeigt',
    colGerman: 'Deutsch (kanonisch)',
    colEnglish: 'Englisch',
    colWeek: 'Woche / Anhang',
    colNote: 'Kurzhinweis',
    noMatches: 'Keine Glossareinträge passen zu Ihrem Filter.',
    sourceNote: 'Automatisch erzeugt aus',
  },
  donate: {
    title: 'Open Source & Charity-Spende',
    subtitle: 'Kostenloses Wissen teilen und gemeinsam Gutes bewirken / Free textbook, pay it forward',
    deBadge: 'Deutsch',
    enBadge: 'English',
    wallTitle: 'Wall of Good',
    wallSubtitle:
      'Jeder Eintrag inspiriert andere Leser, ebenfalls Gutes weiterzugeben. Tragen Sie gerne Ihre unterstützte Organisation hier ein (auch anonym oder mit Pseudonym, ohne Betragsangabe).',
    wallSubtitleEn:
      'Every entry here inspires fellow readers to pay it forward too. Feel free to add the organization you supported (anonymously or with a pseudonym, no amount needed).',
    wallAddButton: 'Eintrag auf der Wall of Good hinzufügen (GitHub PR) ↗',
    wallEmpty:
      'Die Wall of Good ist noch ganz frisch! Seien Sie die erste Person, die einen Eintrag per 1-Klick-Pull-Request ergänzt.',
    wallCols: {
      date: 'Datum',
      name: 'Name / Pseudonym',
      org: 'Organisation / Bereich',
      note: 'Kurze Nachricht',
    },
    giscusWallTitle: 'Diskussion & Grüße (Giscus Wall of Good)',
    giscusWallDesc:
      'Alternativ oder ergänzend zur Tabelle können Sie hier direkt mit Ihrem GitHub-Konto einen kurzen Gruß hinterlassen.',
  },
  footer: {
    oerLabel: 'Open Educational Resource',
    dualLicense: 'Inhalte: CC BY-SA 4.0 · Code: GPL-3.0-or-later',
    aiNote:
      'Entstanden auf Basis eigener Hochschulunterlagen im Tandem mit Google Gemini entlang AUTHORING_GUIDE.md; Steuerung, Review & Verantwortung: Jens Kohl.',
    links: {
      glossary: 'Glossar',
      donate: 'Spenden & Wall of Good',
      transparency: 'Transparenz & Dank',
      citation: 'Zitieren (CITATION.cff)',
      licenses: 'Lizenzen',
      github: 'GitHub',
    },
  },
} as const;

export type UIStrings = typeof de;

export function getStrings(_lang: string = 'de'): UIStrings {
  return de;
}
