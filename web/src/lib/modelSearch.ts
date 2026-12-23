import type { ModelConfig } from './types';

export function filterModels<T extends Pick<ModelConfig, 'label' | 'provider'>>(models: T[], query: string): T[] {
  const normalized = query.trim().toLowerCase();
  if (normalized.includes('@')) {
    const exact = models.filter(model => model.label.toLowerCase() === normalized);
    if (exact.length) return exact;
  }

  const terms = normalized.split(/[\s_-]+/).filter(Boolean);
  if (!terms.length) return models;

  return models.filter(({ label, provider }) => {
    const text = `${label} ${provider}`.toLowerCase();
    return terms.every(term => {
      // Match version components in the name, excluding config values such as @low-t1.0.
      if (/^\d+(?:\.\d+)*$/.test(term)) {
        const numbers = label.split('@', 1)[0].match(/\d+(?:\.\d+)*/g);
        return numbers?.some(n => n === term || n.startsWith(term + '.'));
      }
      return text.includes(term);
    });
  });
}
