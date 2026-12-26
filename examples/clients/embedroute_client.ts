/** Minimal zero-dependency TypeScript client for EmbedRoute. */

export interface EmbedRouteOptions {
  baseUrl?: string;
  apiKey?: string;
}

export interface RouteDecision {
  route: string;
  matched: boolean;
  score: number;
  cache_hit: boolean;
  latency_ms: number;
}

export interface RerankResult {
  index: number;
  relevance_score: number;
  document?: { text: string };
}

export class EmbedRouteClient {
  private readonly baseUrl: string;
  private readonly apiKey?: string;

  constructor(opts: EmbedRouteOptions = {}) {
    this.baseUrl = (opts.baseUrl ?? 'http://127.0.0.1:8080').replace(/\/+$/, '');
    this.apiKey = opts.apiKey;
  }

  private async post<T>(path: string, body: unknown): Promise<T> {
    const headers: Record<string, string> = { 'Content-Type': 'application/json' };
    if (this.apiKey) headers.Authorization = `Bearer ${this.apiKey}`;
    const res = await fetch(`${this.baseUrl}${path}`, {
      method: 'POST',
      headers,
      body: JSON.stringify(body),
    });
    if (!res.ok) {
      throw new Error(`EmbedRoute ${path} failed (${res.status}): ${await res.text()}`);
    }
    return (await res.json()) as T;
  }

  async embed(input: string | string[], opts?: { model?: string; dimensions?: number }): Promise<number[][]> {
    const res = await this.post<{ data: Array<{ embedding: number[] }> }>('/v1/embeddings', {
      input,
      ...(opts?.model ? { model: opts.model } : {}),
      ...(opts?.dimensions !== undefined ? { dimensions: opts.dimensions } : {}),
    });
    return res.data.map((d) => d.embedding);
  }

  async embedTei(inputs: string | string[]): Promise<number[][]> {
    return this.post<number[][]>('/embed', { inputs });
  }

  async route(input: string): Promise<RouteDecision> {
    return this.post<RouteDecision>('/v1/route', { input });
  }

  async decide(input: string): Promise<{ name: string | null; score: number; matched: boolean }> {
    return this.post('/v1/decisions', { input });
  }

  async rerank(
    query: string,
    documents: string[],
    opts?: { top_n?: number; strategy?: 'auto' | 'maxsim' },
  ): Promise<RerankResult[]> {
    const res = await this.post<{ results: RerankResult[] }>('/v1/rerank', {
      query,
      documents,
      strategy: opts?.strategy ?? 'auto',
      ...(opts?.top_n !== undefined ? { top_n: opts.top_n } : {}),
    });
    return res.results;
  }

  async rerankTei(query: string, texts: string[]): Promise<Array<{ index: number; score: number }>> {
    return this.post('/rerank', { query, texts });
  }
}
