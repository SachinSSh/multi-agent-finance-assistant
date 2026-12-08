export const API_BASE_URL = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

export interface MarketBriefRequest {
  query: string;
  voice_input?: string;
  portfolio_id?: string;
  preferences?: Record<string, unknown>;
}

export interface MarketBriefResponse {
  text_response: string;
  audio_response?: string;
  confidence: number;
  sources: Array<Record<string, unknown>>;
  metrics: Record<string, unknown>;
  timestamp: string;
}

export async function generateMarketBrief(request: MarketBriefRequest): Promise<MarketBriefResponse> {
  const response = await fetch(`${API_BASE_URL}/api/market-brief`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify(request),
  });
  
  if (!response.ok) {
    throw new Error(`API error: ${response.statusText}`);
  }
  
  return response.json();
}

export async function getAgentsStatus() {
  const response = await fetch(`${API_BASE_URL}/api/health`, {
    method: "GET",
  });
  
  if (!response.ok) {
    throw new Error(`API error: ${response.statusText}`);
  }
  
  return response.json();
}

// ── Connection Management ──

export interface ApiConnection {
  id: string;
  name: string;
  provider: string;
  api_key_masked: string;
  base_url: string | null;
  enabled: boolean;
  status: string;
  metadata: Record<string, unknown>;
  created_at: string;
  updated_at: string;
}

export interface ConnectionCreateRequest {
  name: string;
  provider: string;
  api_key: string;
  base_url?: string;
  metadata?: Record<string, unknown>;
}

export async function getConnections(): Promise<{ connections: ApiConnection[] }> {
  const response = await fetch(`${API_BASE_URL}/api/connections`);
  if (!response.ok) throw new Error(`API error: ${response.statusText}`);
  return response.json();
}

export async function createConnection(data: ConnectionCreateRequest) {
  const response = await fetch(`${API_BASE_URL}/api/connections`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(data),
  });
  if (!response.ok) {
    const err = await response.json().catch(() => ({}));
    throw new Error((err as Record<string, string>).detail || response.statusText);
  }
  return response.json();
}

export async function deleteConnection(connectionId: string) {
  const response = await fetch(`${API_BASE_URL}/api/connections/${connectionId}`, {
    method: "DELETE",
  });
  if (!response.ok) throw new Error(`API error: ${response.statusText}`);
  return response.json();
}

export async function testConnection(connectionId: string) {
  const response = await fetch(`${API_BASE_URL}/api/connections/${connectionId}/test`, {
    method: "POST",
  });
  if (!response.ok) throw new Error(`API error: ${response.statusText}`);
  return response.json();
}
