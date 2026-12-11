import { z } from "zod";

export const BoundsSchema = z.object({
  x: z.number(),
  y: z.number(),
  width: z.number().nonnegative(),
  height: z.number().nonnegative(),
});

export const DesignDocumentSchema = z.object({
  version: z.literal("1.0"),
  canvas: z.object({
    width: z.number().positive(),
    height: z.number().positive(),
    backgroundColor: z.string(),
  }),
  root: z.record(z.unknown()),
});

export type DesignDocument = z.infer<typeof DesignDocumentSchema>;
