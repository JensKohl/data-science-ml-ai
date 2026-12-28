import type { CollectionEntry } from 'astro:content';
import { CHAPTER_SLUGS, DEFAULT_LANG, type Lang } from '../course.config';
import { de } from './de';
import { en } from './en';
import type { UIStrings } from './types';

export type { Lang, UIStrings };

export function getStrings(lang: Lang | string = DEFAULT_LANG): UIStrings {
  return lang === 'en' ? en : de;
}

/**
 * URL prefix per language (Option 1 rollout):
 * - DE stays at '' (root) while translating so zero existing links move.
 * - EN lives under '/en'.
 * On Switchover Day, change DE to '/de' and emit redirect stubs at root.
 */
export function langPrefix(lang: Lang): string {
  return lang === 'en' ? '/en' : '';
}

export function homeUrl(base: string, lang: Lang): string {
  const prefix = langPrefix(lang);
  return `${base}${prefix}/`;
}

export function chapterUrl(base: string, lang: Lang, slug: string): string {
  const prefix = langPrefix(lang);
  return `${base}${prefix}/${slug}/`;
}

export function glossaryUrl(base: string, lang: Lang): string {
  return lang === 'en' ? `${base}/en/glossary/` : `${base}/glossar/`;
}

export function donateUrl(base: string, lang: Lang): string {
  return lang === 'en' ? `${base}/en/donate/` : `${base}/spenden/`;
}

export function slidesUrl(base: string, lang: Lang, slug: string): string {
  return lang === 'en' ? `${base}/en/slides/${slug}/` : `${base}/slides/${slug}/`;
}

export function searchIndexUrl(base: string, lang: Lang): string {
  return lang === 'en' ? `${base}/en/search-index.json` : `${base}/search-index.json`;
}

export type AnyLectureEntry = CollectionEntry<'lectures'> | CollectionEntry<'lecturesEn'>;

export interface AlternateLink {
  href: string;
  targetLang: Lang;
  available: boolean;
}

/**
 * Resolves the exact counterpart URL in the other language.
 * Falls back gracefully to the other language's home page if a chapter is not translated yet.
 */
export function resolveAlternateLink(opts: {
  base: string;
  lang: Lang;
  pageKind: 'home' | 'glossary' | 'donate' | 'chapter';
  chapterId?: string;
  counterpartLectures?: AnyLectureEntry[];
}): AlternateLink {
  const { base, lang, pageKind, chapterId, counterpartLectures = [] } = opts;
  const targetLang: Lang = lang === 'en' ? 'de' : 'en';

  if (pageKind === 'home') {
    return { href: homeUrl(base, targetLang), targetLang, available: true };
  }
  if (pageKind === 'glossary') {
    return { href: glossaryUrl(base, targetLang), targetLang, available: true };
  }
  if (pageKind === 'donate') {
    return { href: donateUrl(base, targetLang), targetLang, available: true };
  }

  if (chapterId) {
    const match = counterpartLectures.find(
      (l) => l.data.id === chapterId && l.data.status === 'ready'
    );
    if (match) {
      return {
        href: chapterUrl(base, targetLang, match.id),
        targetLang,
        available: true,
      };
    }
    // Check if an entry exists even in draft/planned state for DE
    const anyMatch = counterpartLectures.find((l) => l.data.id === chapterId);
    if (anyMatch && targetLang === 'de') {
      return {
        href: chapterUrl(base, targetLang, anyMatch.id),
        targetLang,
        available: true,
      };
    }
    // Not translated yet -> link cleanly to target home
    return {
      href: homeUrl(base, targetLang),
      targetLang,
      available: false,
    };
  }

  return { href: homeUrl(base, targetLang), targetLang, available: true };
}

export function getCanonicalSlug(chapterId: string, lang: Lang): string | undefined {
  return CHAPTER_SLUGS[chapterId]?.[lang];
}
