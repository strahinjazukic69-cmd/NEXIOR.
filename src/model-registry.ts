export type ModelId = "flash" | "standard" | "ultimate";

export type ModelProfile = {
  id: ModelId;
  label: string;
  ollamaName: string;
  fileName: string;
  description: string;
  contextLength: number;
  maxTokens: number;
};

export type OllamaTag = {
  name?: string;
  model?: string;
};

export const MODEL_PROFILES: readonly ModelProfile[] = [
  {
    id: "flash",
    label: "NEXIOR 0.2 FLASH",
    ollamaName: "nexior_0.2_flash",
    fileName: "NEXIOR_0.2_FLASH.gguf",
    description: "0.8B · quick lightweight tasks",
    contextLength: 2048,
    maxTokens: 512,
  },
  {
    id: "standard",
    label: "NEXIOR-0.2",
    ollamaName: "nexior-0.2",
    fileName: "NEXIOR-0.2.gguf",
    description: "Standard NEXIOR model",
    contextLength: 2048,
    maxTokens: 768,
  },
  {
    id: "ultimate",
    label: "NEXIOR Ultimate",
    ollamaName: "nexior_0.2_ultimate",
    fileName: "NEXIOR_0.2_ULTIMATE.gguf",
    description: "18B or 30B Qwen Coder · model choice pending",
    contextLength: 2048,
    maxTokens: 1024,
  },
] as const;

export const DEFAULT_MODEL_ID: ModelId = "standard";

export function getModelProfile(id: string): ModelProfile {
  return MODEL_PROFILES.find((profile) => profile.id === id) ??
    MODEL_PROFILES.find((profile) => profile.id === DEFAULT_MODEL_ID)!;
}

export function normalizeOllamaName(name: string): string {
  return name.trim().toLowerCase().replace(/:latest$/i, "");
}

export function isModelInstalled(
  profile: Pick<ModelProfile, "ollamaName">,
  models: readonly OllamaTag[],
): boolean {
  const expected = normalizeOllamaName(profile.ollamaName);
  return models.some((model) => {
    const candidates = [model.name, model.model].filter(
      (value): value is string => typeof value === "string" && value.trim().length > 0,
    );
    return candidates.some((candidate) => normalizeOllamaName(candidate) === expected);
  });
}

export function getInstalledModelCount(models: readonly OllamaTag[]): number {
  return MODEL_PROFILES.filter((profile) => isModelInstalled(profile, models)).length;
}
