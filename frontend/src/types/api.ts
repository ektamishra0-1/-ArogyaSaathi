/**
 * TypeScript API contracts for ArogyaSaathi.
 *
 * Mapped 1:1 with Pydantic schemas in backend/app/schemas/
 */

export type SupportedLanguage = "en" | "hi" | "mr";

export type ResponseCategory = "normal" | "emergency" | "abstention" | "fallback";

export interface SourceCitation {
  document_title: string;
  document_id?: string | null;
  section_or_page?: string | null;
  source_url?: string | null;
  excerpt?: string | null;
  is_official_document: boolean;
  is_verified: boolean;
  verification_source?: string | null;
}

export interface EmergencyContactInfo {
  name: string;
  number: string;
  description?: string | null;
  service_type?: string | null;
  is_verified_authority: boolean;
  authority_source?: string | null;
}

export interface HealthcareQueryRequest {
  message: string;
  language: SupportedLanguage;
  correlation_id?: string | null;
}

export interface BaseHealthcareResponse {
  response_text: string;
  category: ResponseCategory;
  language: SupportedLanguage;
  is_emergency: boolean;
  is_grounded: boolean;
  citations: SourceCitation[];
  explanation?: string | null;
  correlation_id?: string | null;
}

export interface NavigationResponse extends BaseHealthcareResponse {
  category: "normal";
  is_emergency: false;
  is_grounded: true;
}

export interface EmergencyResponse extends BaseHealthcareResponse {
  category: "emergency";
  is_emergency: true;
  is_grounded: false;
  emergency_contacts: EmergencyContactInfo[];
}

export interface AbstentionResponse extends BaseHealthcareResponse {
  category: "abstention" | "fallback";
  is_emergency: false;
  is_grounded: false;
  abstention_reason: string;
  suggested_helpline?: string | null;
}

export type ArogyaResponse = NavigationResponse | EmergencyResponse | AbstentionResponse;

export interface HealthStatusResponse {
  status: "healthy" | "degraded" | "unhealthy";
  service: string;
  version: string;
  provider: string;
  environment: string;
  total_documents: number;
  indexed_documents: number;
}

/**
 * Ephemeral message state for active chat session in React memory.
 */
export interface ChatMessage {
  id: string;
  sender: "user" | "bot";
  timestamp: Date;
  text: string;
  language: SupportedLanguage;
  response?: ArogyaResponse;
  isError?: boolean;
  errorDetail?: string;
  audioUrl?: string;
  audioError?: string;
  isGeneratingAudio?: boolean;
}
