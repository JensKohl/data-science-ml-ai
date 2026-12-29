import { defineCollection, z } from 'astro:content';
import { glob } from 'astro/loaders';

const lectureSchema = z.object({
  id: z.string(),
  order: z.number(),
  act: z.number(),
  title: z.string(),
  subtitle: z.string().optional(),
  leitfrage: z.string(),
  duration: z.string().default('90 Min'),
  hasSlides: z.boolean().default(true),
  status: z.enum(['ready', 'draft', 'planned']).default('planned'),
});

const lectures = defineCollection({
  loader: glob({
    pattern: '**/*.md',
    base: '../lectures/de',
  }),
  schema: lectureSchema,
});

const lecturesEn = defineCollection({
  loader: glob({
    pattern: '**/*.md',
    base: '../lectures/en',
  }),
  schema: lectureSchema,
});

export const collections = { lectures, lecturesEn };
