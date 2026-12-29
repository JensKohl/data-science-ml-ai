import type { APIRoute } from 'astro';
import { getCollection } from 'astro:content';
import { chapterUrl, donateUrl, getStrings, glossaryUrl } from '../i18n';

export const GET: APIRoute = async () => {
  const t = getStrings('de');
  const lectures = (await getCollection('lectures')).sort(
    (a, b) => a.data.order - b.data.order
  );
  const base = import.meta.env.BASE_URL.replace(/\/$/, '');

  const searchIndex = [
    ...lectures.map((l) => {
      const plainBody = (l.body || '')
        .replace(/^:::(slides-only|slide-only)[\s\S]*?^:::\s*$/gm, ' ')
        .replace(/```[\s\S]*?```/g, ' ')
        .replace(/[#*_>`\[\]()]/g, ' ')
        .replace(/\s+/g, ' ')
        .trim();
      return {
        id: l.data.id,
        title: l.data.title,
        subtitle: l.data.subtitle || '',
        leitfrage: l.data.leitfrage,
        href: chapterUrl(base, 'de', l.id),
        body: plainBody,
      };
    }),
    {
      id: 'AZ',
      title: t.glossary.title,
      subtitle: t.search.glossarySubtitle,
      leitfrage: t.glossary.subtitle,
      href: glossaryUrl(base, 'de'),
      body: 'glossar fachbegriffe deutsch englisch lexikon definitionen übersetzung',
    },
    {
      id: '✦',
      title: t.donate.title,
      subtitle: t.search.donateSubtitle,
      leitfrage: t.donate.subtitle,
      href: donateUrl(base, 'de'),
      body: 'spenden charity wall of good open source kostenlos bildung kinderhilfe',
    },
  ];

  return new Response(JSON.stringify(searchIndex), {
    headers: { 'Content-Type': 'application/json; charset=utf-8' },
  });
};
