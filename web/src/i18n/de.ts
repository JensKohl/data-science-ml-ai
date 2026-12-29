import type { UIStrings } from './types';

/**
 * Zentrale UI-Sprachdatei (Deutsch, höfliches „Sie“, alte deutsche Rechtschreibung).
 */
export const de: UIStrings = {
  lang: 'de',
  common: {
    openWebbook: 'Open Webbook',
    webbook: 'Webbook',
    slides: 'Folien',
    slidesOpen: 'Folien ↗',
    slidesTitle: '90-Minuten-Vorlesungsfolien im neuen Tab öffnen',
    readyBadge: 'Fertig',
    plannedBadge: 'Geplant',
    comingSoonBadge: 'In Arbeit',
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
    langSwitchToOtherTitle: 'Zur englischen Version dieser Seite wechseln',
    langSwitchComingSoonTitle: 'Englische Version dieses Kapitels in Arbeit — englische Übersicht öffnen',
    betaBanner: {
      badge: 'Beta · Review läuft',
      title: 'Englische Ausgabe (Beta — fachliches Review läuft)',
      bodyPrefix:
        'Diese vollständige englische Übersetzung befindet sich derzeit im abschließenden fachlichen Review. Maßgebliche Referenz bleibt vorerst die deutsche Ausgabe. Fehler oder Formulierungs-Hinweis entdeckt? Nutzen Sie gerne den',
      feedbackLinkText: '1-Klick-GitHub-Feedback-Link',
      bodySuffixHome: 'am Ende jedes Kapitels.',
      bodySuffixChapter: 'am Ende dieser Seite.',
      homeGermanLink: 'Maßgebliche deutsche Ausgabe öffnen',
      chapterGermanLink: 'Passendes deutsches Kapitel lesen',
    },
  },
  home: {
    heroSummaryLead: 'In',
    heroSummaryWeeks: '13 Vorlesungen',
    heroSummaryRest:
      'von Data Science und klassischem Machine Learning über Deep Learning und XAI bis zu Transformern, Agentic AI und Reinforcement Learning.',
    startLecture1: 'Mit Vorlesung 1 starten',
    tableOfContents: 'Inhaltsverzeichnis',
    openGlossary: 'Glossar (DE ↔ EN)',
    openDonate: 'Open Source & Spenden',
    whatToExpect: 'Was Sie erwartet',
    deSwitchToEnLink: 'English edition (Beta — full translation, human review in progress)',
    enPreviewNotice:
      'Die englische Ausgabe befindet sich als vollständige Beta-Übersetzung im fachlichen Review unter /en/.',
    enSwitchToDeLink: 'Vollständige deutsche Ausgabe öffnen',
    cards: [
      {
        eyebrow: 'Fokus auf Intuition',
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
        body: 'Diese Webseite dient als ausführliches Skript ohne Zeitlimit. Die 90-Minuten-Präsentationsfolien (Slidev) entstehen automatisch aus denselben Markdown-Quelldateien.',
      },
      {
        eyebrow: 'Interaktiv & reproduzierbar',
        title: 'Diagramme, Marimo & Colab-Notebooks',
        body: 'Mit interaktiven Browser-Laboren, reproduzierbaren Beispielprojekten (uv), Fallstudien in Google Colab (PyTorch & scikit-learn) und einem Literaturverzeichnis für Detaillierung.',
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
        'Struktur, Beispiele, Fallstudien, Umfang und didaktische Progression dieses Kurses beruhen auf eigenen, über mehrere Semester gewachsenen Hochschulunterlagen und Notebooks.',
      aiTransparencyBody2:
        'Die ausführliche Ausarbeitung als Single-Source-Webbook, Diagramm-Entwürfe, interaktive Browser-Labore, Code-Beispiele und automatisierte Qualitätschecks entstanden im Tandem mit Google Gemini entlang des vollständig offenen',
      aiTransparencyBody3:
        'Konzeption, Steuerung, Quellen- und Meßwertprüfung, kritisches Review sowie die gesamte fachliche Verantwortung liegen vollständig bei Jens Kohl.',
      designHeading: 'Design, Werkzeuge & Lizenzen',
      designDualLicenseLead: 'Dual-Lizenz:',
      designDualLicenseMid: 'Inhalte unter',
      designDualLicenseTail: '(inkl. Logo- und §-51-UrhG-Hinweisen), Code unter',
      designStructureLead: 'Webbook-Struktur & Concept Map:',
      designStructureMid: 'Inspiriert von',
      designPaletteLead: 'Farbpalette & Designsprache:',
      designPaletteMid: 'Inspiriert von',
      designPaletteBy: 'von AJ',
      designTechLead: 'Technische Basis:',
      designTechBody:
        'Single-Source-Publikation mit Astro, Tailwind CSS, Slidev, Marimo, Mermaid und KaTeX.',
      thanksHeading: 'Dank an Mitwirkende & Feedback',
      thanksBody:
        'Ein herzlicher Dank gilt allen Studierenden, Kolleginnen und Kollegen sowie Leserinnen und Lesern, die mit kritischem Feedback, Fehlerhinweisen und Pull Requests zur Qualität dieses offenen Lehrbuchs beitragen.',
      thanksNote:
        'Fehler entdeckt oder Verbesserungsvorschlag? Jedes Kapitel bietet unten 1-Klick-Links zum Bearbeiten auf GitHub und zum Melden von Feedback.',
    },
  },
  lecture: {
    chapterPrefix: 'Kapitel',
    wrapUpLabel: 'Kurs-Abschluß',
    caseStudyPrefix: 'Fallbeispiel',
    appendixPrefix: 'Anhang',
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
    defaultHint: '13 Vorlesungen · 4 Teile · Abschluß & Anhänge',
    ariaLabel: 'Interaktive Konzeptkarte der 13 Vorlesungen, des Kurs-Abschlusses und der Anhänge',
    actLabels: {
      1: 'TEIL I · GRUNDLAGEN',
      2: 'TEIL II · KLASSISCHES ML',
      3: 'TEIL III · DEEP LEARNING & VERANTWORTUNG',
      4: 'TEIL IV · GENAI, AGENTEN & RL',
      5: 'ANHÄNGE & KURS-ABSCHLUSS',
    },
  },
  search: {
    ariaLabel: 'Kurssuche',
    placeholder: 'Kapitel, Begriffe oder Leitfragen durchsuchen…',
    loading: 'Suche wird geladen…',
    noResultsPrefix: 'Keine Treffer für „',
    noResultsSuffix: '“.',
    glossarySubtitle: 'Durchsuchbares DE ↔ EN Fachbegriffs-Glossar',
    donateSubtitle: 'Wall of Good & Pay It Forward',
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
    issuePrefix: '[Feedback] Kapitel',
    issueChapterLabel: 'Kapitel',
    issueSourceLabel: 'Quelldatei',
    issuePageLabel: 'Seite',
    issueDescHeading: '### Beschreibung (Tippfehler, unklare Stelle oder Verbesserungsvorschlag)',
    issueDescHint: '<!-- Bitte kurz beschreiben, wo der Fehler auftritt oder was verbessert werden kann. -->',
    issueSyncCheckbox: '- [ ] Mit der anderen Sprachfassung (DE ↔ EN) abgeglichen (oder rein sprachspezifisch)',
  },
  glossary: {
    title: 'Glossar (Deutsch ↔ Englisch)',
    subtitle:
      'Alle kanonischen Fachbegriffe des 13-Wochen-Kurses mit englischer Entsprechung, Kurzdefinition und Direktlink in das einführende Kapitel.',
    termsBadge: 'Fachbegriffe · DE ↔ EN',
    searchPlaceholder: 'Begriff auf Deutsch, Englisch oder Beschreibung filtern…',
    allChapters: 'Alle Kapitel',
    allLetters: 'Alle',
    filterByChapterAria: 'Nach Kapitel filtern',
    filterByLetterAria: 'Nach Anfangsbuchstaben filtern',
    lecturePrefix: 'VL',
    appendixPrefix: 'Anhang',
    countSuffix: 'Begriffen angezeigt',
    colGerman: 'Deutsch (kanonisch)',
    colEnglish: 'Englisch',
    colWeek: 'Woche / Anhang',
    colNote: 'Kurzhinweis',
    noMatches: 'Keine Glossareinträge passen zu Ihrem Filter.',
    sourceNote: 'Automatisch erzeugt aus',
    sourceNoteSuffix: '(Single Source of Truth für DE ↔ EN).',
    editOnGitHub: 'Begriff auf GitHub ergänzen ↗',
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
    wallFallbackNote:
      'Teilen Sie Ihren Gruß, Ihre unterstützte Organisation oder Feedback zum Kurs direkt mit Ihrem GitHub-Konto in unseren GitHub Discussions.',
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
};

export type { UIStrings };
export { getStrings } from './index';
