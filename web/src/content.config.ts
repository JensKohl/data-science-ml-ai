import { defineCollection, z } from 'astro:content';
import { glob } from 'astro/loaders';

const lectures = defineCollection({
  loader: glob({
    pattern: '**/*.md',
    base: '../lectures/de',
  }),
  schema: z.object({
    id: z.string(),
    order: z.number(),
    act: z.number(),
    title: z.string(),
    subtitle: z.string().optional(),
    leitfrage: z.string(),
    duration: z.string().default('90 Min'),
    hasSlides: z.boolean().default(true),
    status: z.enum(['ready', 'draft', 'planned']).default('planned'),
  }),
});

export const collections = { lectures };
