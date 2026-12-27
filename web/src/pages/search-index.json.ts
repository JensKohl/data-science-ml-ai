import type { APIRoute } from 'astro';
import { getCollection } from 'astro:content';
import { COURSE } from '../course.config';
import { getStrings } from '../i18n/de';

export const GET: APIRoute = async () => {
  const t = getStrings(COURSE.language);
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
        href: `${base}/${l.id}/`,
        body: plainBody,
      };
    }),
    {
      id: 'AZ',
      title: t.glossary.title,
      subtitle: 'Durchsuchbares DE ↔ EN Fachbegriffs-Glossar',
      leitfrage: t.glossary.subtitle,
      href: `${base}/glossar/`,
      body: 'glossar fachbegriffe deutsch englisch lexikon definitionen übersetzung',
    },
    {
      id: '✦',
      title: t.donate.title,
      subtitle: 'Wall of Good & Pay It Forward',
      leitfrage: t.donate.subtitle,
      href: `${base}/spenden/`,
      body: 'spenden charity wall of good open source kostenlos bildung kinderhilfe',
    },
  ];

  return new Response(JSON.stringify(searchIndex), {
    headers: { 'Content-Type': 'application/json; charset=utf-8' },
  });
};
