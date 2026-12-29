import type { UIStrings } from './types';

/**
 * Central UI language file (American English, direct "you", matching TRANSLATION_GUIDE.md).
 */
export const en: UIStrings = {
  lang: 'en',
  common: {
    openWebbook: 'Open Webbook',
    webbook: 'Webbook',
    slides: 'Slides',
    slidesOpen: 'Slides ↗',
    slidesTitle: 'Open 90-minute lecture slides in a new tab',
    readyBadge: 'Ready',
    plannedBadge: 'Planned',
    comingSoonBadge: 'Translating',
    glossary: 'Glossary',
    donate: 'Donate',
    search: 'Search',
    searchOpen: 'Open search',
    searchTitle: 'Open course search (⌘K / Ctrl+K)',
    focus: 'Focus',
    focusExit: 'Exit',
    focusTitle: 'Toggle focus mode (hide sidebars)',
    print: 'Print / PDF',
    printTitle: 'Print or save chapter as PDF',
    themeToggle: 'Toggle light/dark mode',
    navToggle: 'Toggle navigation',
    githubRepo: 'GitHub Repository',
    copy: 'Copy',
    copied: 'Copied!',
    copyError: 'Error',
    backToHome: 'Back to Home',
    langSwitchToOtherTitle: 'Switch to the German version of this page',
    langSwitchComingSoonTitle: 'German edition available — switch to German',
    betaBanner: {
      badge: 'Beta · Review in Progress',
      title: 'English Edition (Beta — Human Review in Progress)',
      bodyPrefix:
        'This complete English translation is currently undergoing final review. The German edition remains the authoritative reference for now. Spotted a phrasing issue or error? Please use the',
      feedbackLinkText: '1-click GitHub feedback link',
      bodySuffixHome: 'at the bottom of any chapter.',
      bodySuffixChapter: 'at the bottom of the page.',
      homeGermanLink: 'Open authoritative German edition',
      chapterGermanLink: 'Read matching German chapter',
    },
  },
  home: {
    heroSummaryLead: 'In',
    heroSummaryWeeks: '13 lectures',
    heroSummaryRest:
      'from data science and classical machine learning through deep learning and XAI to transformers, agentic AI, and reinforcement learning.',
    startLecture1: 'Start with Lecture 1',
    tableOfContents: 'Table of Contents',
    openGlossary: 'Glossary (EN ↔ DE)',
    openDonate: 'Open Source & Donate',
    whatToExpect: 'What to Expect',
    deSwitchToEnLink: 'English edition (Beta — full translation, human review in progress)',
    enPreviewNotice:
      'The English edition is currently undergoing final review. All 13 lectures, course wrap-up, and appendices are available below; the German edition remains the authoritative reference for now.',
    enSwitchToDeLink: 'Open authoritative German edition',
    cards: [
      {
        eyebrow: 'Intuition First',
        title: 'Designed for All Backgrounds',
        body: 'Built for students in business, psychology, social sciences, natural sciences, and engineering. Every chapter opens with real-world relevance and clear intuition before introducing formulas.',
      },
      {
        eyebrow: 'Optional Depth',
        title: 'Expandable Technical Deep Dives',
        body: 'Each chapter includes clearly marked "Deep Dive (optional)" boxes alongside appendices on Python, math, time series, end-to-end case studies, and research frontiers for readers who want to go deeper.',
      },
      {
        eyebrow: 'Single Source',
        title: 'Webbook & 90-Minute Slides from One Source',
        body: 'This website serves as a full-length textbook with no time limit. The focused 90-minute presentation decks (Slidev) compile automatically from the exact same Markdown source files.',
      },
      {
        eyebrow: 'Interactive & Reproducible',
        title: 'Diagrams, Marimo Labs & Colab Notebooks',
        body: 'Includes interactive in-browser labs, reproducible example projects (uv), Google Colab case studies (PyTorch & scikit-learn), and a verified IEEE bibliography.',
      },
    ],
    charityBox: {
      eyebrow: 'Open Source & Giving Back',
      title: 'Learn for Free, Pay It Forward',
      deLead:
        'This entire open textbook, including Slidev decks, interactive browser labs, code, and notebooks, is permanently free with no paywall or tracking under open licenses (CC BY-SA 4.0 & GPL-3.0-or-later). If this course helped you in your studies, at work, or elsewhere, consider making a small donation to a charitable organization of your choice.',
      enLead:
        'Dieses gesamte Lehrbuch samt Folien, interaktiven Laboren und Notebooks ist dauerhaft kostenlos und frei zugänglich. Falls es Ihnen geholfen hat, freuen wir uns über eine kleine Spende an eine gemeinnützige Organisation Ihrer Wahl.',
      cta: 'Learn More & Wall of Good',
    },
    acknowledgements: {
      eyebrow: 'Transparency, Licenses & Credits',
      title: 'How This Course Was Created & Acknowledgments',
      aiTransparencyHeading: 'Authoring & AI Transparency',
      aiTransparencyBody1:
        'The structure, examples, case studies, scope, and pedagogical progression of this course build on Jens Kohl’s own university lecture materials and notebooks developed over multiple semesters.',
      aiTransparencyBody2:
        'The full single-source webbook elaboration, diagram drafts, interactive browser labs, code examples, and automated quality checks were created in tandem with Google Gemini following our fully open',
      aiTransparencyBody3:
        'Conception, direction, primary-source and metric verification, critical review, and full academic responsibility rest solely with Jens Kohl.',
      designHeading: 'Design, Tooling & Licenses',
      designDualLicenseLead: 'Dual License:',
      designDualLicenseMid: 'Content under',
      designDualLicenseTail: '(incl. logo & German § 51 UrhG citation notices), code under',
      designStructureLead: 'Webbook Structure & Concept Map:',
      designStructureMid: 'Inspired by',
      designPaletteLead: 'Color Palette & Visual Language:',
      designPaletteMid: 'Inspired by',
      designPaletteBy: 'by AJ',
      designTechLead: 'Technical Stack:',
      designTechBody:
        'Single-source publishing with Astro, Tailwind CSS, Slidev, Marimo, Mermaid, and KaTeX.',
      thanksHeading: 'Thanks to Contributors & Readers',
      thanksBody:
        'A warm thank you to all students, colleagues, and readers who improve this open textbook with critical feedback, bug reports, and pull requests.',
      thanksNote:
        'Spotted an error or have a suggestion? Every chapter includes one-click links at the bottom to edit on GitHub or report an issue.',
    },
  },
  lecture: {
    chapterPrefix: 'Chapter',
    wrapUpLabel: 'Course Wrap-Up',
    caseStudyPrefix: 'Case Study',
    appendixPrefix: 'Appendix',
    leitfrageLabel: 'Guiding Question:',
    deepDiveHintLead: 'Note: Boxes marked',
    deepDiveHintBadge: 'Deep Dive (optional)',
    deepDiveHintTail:
      'expand to show mathematical derivations and implementation details.',
    openSlidesLong: 'Open Presentation Slides (90 Min) ↗',
    onThisPage: 'On This Page',
    prevChapter: '← Previous Chapter',
    nextChapter: 'Next Chapter →',
    sidebarAria: 'Lecture Chapters',
    chapterNavAria: 'Chapter Navigation',
    resourcesHeading: 'Tools & Pages',
  },
  conceptMap: {
    eyebrow: 'Course Concept Map',
    description:
      'Hover over any lecture or appendix to highlight conceptual connections, or click directly to open it.',
    defaultHint: '13 Lectures · 4 Parts · Wrap-Up & Appendices',
    ariaLabel: 'Interactive concept map of the 13 lectures, course wrap-up, and appendices',
    actLabels: {
      1: 'PART I · FOUNDATIONS',
      2: 'PART II · CLASSICAL ML',
      3: 'PART III · DEEP LEARNING & RESPONSIBILITY',
      4: 'PART IV · GENAI, AGENTS & RL',
      5: 'APPENDICES & COURSE WRAP-UP',
    },
  },
  search: {
    ariaLabel: 'Course Search',
    placeholder: 'Search chapters, concepts, or guiding questions…',
    loading: 'Loading search index…',
    noResultsPrefix: 'No matches for “',
    noResultsSuffix: '”.',
    glossarySubtitle: 'Searchable EN ↔ DE technical glossary',
    donateSubtitle: 'Wall of Good & Pay It Forward',
  },
  feedback: {
    eyebrow: 'Contribute & Feedback',
    title: 'Spotted an error or have an improvement in mind?',
    description:
      'This open textbook thrives on feedback from students, educators, and practitioners. Fix typos directly via pull request or report unclear passages as a GitHub issue.',
    editOnGitHub: 'Edit Page on GitHub',
    reportIssue: 'Report Issue / Give Feedback',
    giscusSummary: 'In-Page Feedback & Questions for This Chapter (Giscus / Discussions)',
    giscusBadge: 'Optional',
    giscusLoading: 'Loading discussion thread…',
    giscusNotConfiguredTitle: 'Discussion & Questions on GitHub Discussions',
    giscusNotConfiguredBody:
      'Ask questions about this chapter, share practical examples, or discuss ideas directly in our GitHub Discussions:',
    openDiscussions: 'Open GitHub Discussions ↗',
    issuePrefix: '[Feedback] Chapter',
    issueChapterLabel: 'Chapter',
    issueSourceLabel: 'Source File',
    issuePageLabel: 'Page',
    issueDescHeading: '### Description (typo, unclear explanation, or suggested improvement)',
    issueDescHint: '<!-- Please briefly describe where the issue occurs or what could be improved. -->',
    issueSyncCheckbox: '- [ ] Synced to other language (DE ↔ EN) — or marked language-only',
  },
  glossary: {
    title: 'Glossary (English ↔ German)',
    subtitle:
      'All canonical technical terms of the 13-week course with their German equivalents, concise definitions, and direct links to the introducing chapter.',
    termsBadge: 'Terms · EN ↔ DE',
    searchPlaceholder: 'Filter by English term, German term, or description…',
    allChapters: 'All Chapters',
    allLetters: 'All',
    filterByChapterAria: 'Filter by chapter',
    filterByLetterAria: 'Filter by initial letter',
    lecturePrefix: 'L',
    appendixPrefix: 'Appendix',
    countSuffix: 'terms shown',
    colGerman: 'German (canonical)',
    colEnglish: 'English',
    colWeek: 'Week / Appendix',
    colNote: 'Short Note',
    noMatches: 'No glossary entries match your filter.',
    sourceNote: 'Automatically generated from',
    sourceNoteSuffix: '(Single Source of Truth for EN ↔ DE).',
    editOnGitHub: 'Suggest a Term on GitHub ↗',
  },
  donate: {
    title: 'Open Source & Charity Donation',
    subtitle: 'Free textbook, pay it forward / Kostenloses Wissen teilen und Gutes bewirken',
    deBadge: 'Deutsch',
    enBadge: 'English',
    wallTitle: 'Wall of Good',
    wallSubtitle:
      'Every entry here inspires fellow readers to pay it forward too. Feel free to share the organization you supported (anonymously or with a pseudonym, no amount needed).',
    wallSubtitleEn:
      'Jeder Eintrag inspiriert andere Leser, ebenfalls Gutes weiterzugeben (gerne auch anonym oder mit Pseudonym, ohne Betragsangabe).',
    wallFallbackNote:
      'Share a note, the organization you supported, or course feedback directly with your GitHub account in our GitHub Discussions.',
    wallAddButton: 'Add an Entry to the Wall of Good (GitHub PR) ↗',
    wallEmpty:
      'The Wall of Good is brand new! Be the first person to add an entry via a one-click pull request.',
    wallCols: {
      date: 'Date',
      name: 'Name / Pseudonym',
      org: 'Organization / Cause',
      note: 'Short Note',
    },
    giscusWallTitle: 'Discussion & Notes (Giscus Wall of Good)',
    giscusWallDesc:
      'Alternatively or in addition to the table, feel free to leave a short greeting here with your GitHub account.',
  },
  footer: {
    oerLabel: 'Open Educational Resource',
    dualLicense: 'Content: CC BY-SA 4.0 · Code: GPL-3.0-or-later',
    aiNote:
      'Built from original university lecture materials in tandem with Google Gemini following AUTHORING_GUIDE.md & TRANSLATION_GUIDE.md; direction, review & responsibility: Jens Kohl.',
    links: {
      glossary: 'Glossary',
      donate: 'Donate & Wall of Good',
      transparency: 'Transparency & Credits',
      citation: 'Cite (CITATION.cff)',
      licenses: 'Licenses',
      github: 'GitHub',
    },
  },
};
