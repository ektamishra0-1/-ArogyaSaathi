import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import {
  sendHealthcareQuery,
  fetchHealthStatus,
  APIError,
  transcribeAudio,
  synthesizeSpeech,
} from "../services/api.ts";
import {
  NavigationResponse,
  EmergencyResponse,
  AbstentionResponse,
  HealthStatusResponse,
} from "../types/api.ts";

describe("API Service: sendHealthcareQuery and fetchHealthStatus", () => {
  const originalFetch = globalThis.fetch;

  beforeEach(() => {
    vi.restoreAllMocks();
  });

  afterEach(() => {
    vi.unstubAllGlobals();
    globalThis.fetch = originalFetch;
  });

  it("successfully sends healthcare query and parses navigation response", async () => {
    const mockResponse: NavigationResponse = {
      response_text: "PHCs provide primary preventive and curative healthcare.",
      category: "normal",
      language: "en",
      is_emergency: false,
      is_grounded: true,
      citations: [
        {
          document_title: "Indian Public Health Standards (IPHS) Guidelines",
          section_or_page: "Section 2.1",
          is_official_document: true,
          is_verified: true,
          verification_source: "MoHFW",
        },
      ],
    };

    globalThis.fetch = vi.fn().mockResolvedValue({
      ok: true,
      status: 200,
      json: async () => mockResponse,
    });

    const result = await sendHealthcareQuery({
      message: "What does a PHC do?",
      language: "en",
    });

    expect(result.category).toBe("normal");
    expect(result.response_text).toContain("PHCs provide");
    expect(result.citations).toHaveLength(1);
    expect(result.citations[0].document_title).toBe(
      "Indian Public Health Standards (IPHS) Guidelines"
    );
  });

  it("handles emergency responses correctly", async () => {
    const mockEmergency: EmergencyResponse = {
      response_text:
        "CRITICAL: If someone is experiencing severe chest pain, seek immediate emergency medical care.",
      category: "emergency",
      language: "en",
      is_emergency: true,
      is_grounded: false,
      citations: [],
      emergency_contacts: [
        {
          name: "National Emergency Ambulance",
          number: "108",
          is_verified_authority: true,
          authority_source: "MoHFW Government of India",
        },
      ],
    };

    globalThis.fetch = vi.fn().mockResolvedValue({
      ok: true,
      status: 200,
      json: async () => mockEmergency,
    });

    const result = await sendHealthcareQuery({
      message: "Severe chest pain",
      language: "en",
    });

    expect(result.category).toBe("emergency");
    expect(result.is_emergency).toBe(true);
    expect((result as EmergencyResponse).emergency_contacts[0].number).toBe("108");
  });

  it("handles abstention responses correctly", async () => {
    const mockAbstention: AbstentionResponse = {
      response_text:
        "ArogyaSaathi cannot provide clinical diagnoses or prescription dosages.",
      category: "abstention",
      language: "en",
      is_emergency: false,
      is_grounded: false,
      citations: [],
      abstention_reason:
        "Clinical diagnosis or prescription guidance is outside navigation scope.",
      suggested_helpline: "104",
    };

    globalThis.fetch = vi.fn().mockResolvedValue({
      ok: true,
      status: 200,
      json: async () => mockAbstention,
    });

    const result = await sendHealthcareQuery({
      message: "Prescribe antibiotic for fever",
      language: "en",
    });

    expect(result.category).toBe("abstention");
    expect((result as AbstentionResponse).abstention_reason).toContain(
      "outside navigation scope"
    );
    expect((result as AbstentionResponse).suggested_helpline).toBe("104");
  });

  it("throws APIError on HTTP 500 error", async () => {
    globalThis.fetch = vi.fn().mockResolvedValue({
      ok: false,
      status: 500,
      json: async () => ({
        message: "Internal synthesis pipeline error",
        error_type: "pipeline_error",
      }),
    });

    await expect(
      sendHealthcareQuery({ message: "Test query", language: "en" })
    ).rejects.toThrow(APIError);
  });

  it("handles network failure gracefully", async () => {
    globalThis.fetch = vi.fn().mockRejectedValue(new TypeError("Failed to fetch"));

    await expect(
      sendHealthcareQuery({ message: "Test query", language: "en" })
    ).rejects.toThrow("Unable to reach the ArogyaSaathi server");
  });

  it("fetches health status successfully", async () => {
    const mockHealth: HealthStatusResponse = {
      status: "healthy",
      service: "ArogyaSaathi Healthcare Navigation API",
      version: "0.1.0",
      provider: "mock",
      environment: "production",
      total_documents: 1,
      indexed_documents: 0,
    };

    globalThis.fetch = vi.fn().mockResolvedValue({
      ok: true,
      status: 200,
      json: async () => mockHealth,
    });

    const result = await fetchHealthStatus();
    expect(result.status).toBe("healthy");
    expect(result.provider).toBe("mock");
  });

  it("uploads voice audio and returns transcript and detected language", async () => {
    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      status: 200,
      json: async () => ({ transcript: "नमस्ते", language: "hi", confidence: 0.97 }),
    });
    globalThis.fetch = fetchMock;
    const result = await transcribeAudio(new Blob(["audio"], { type: "audio/webm" }), "unknown", 4);
    expect(result).toEqual({ transcript: "नमस्ते", language: "hi", confidence: 0.97 });
    expect(fetchMock.mock.calls[0][1]?.body).toBeInstanceOf(FormData);
  });

  it("fetches playable synthesized audio", async () => {
    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      status: 200,
      blob: async () => new Blob(["mp3"], { type: "audio/mpeg" }),
    });
    globalThis.fetch = fetchMock;
    vi.stubGlobal("URL", { createObjectURL: vi.fn().mockReturnValue("blob:answer") });
    await expect(synthesizeSpeech("उत्तर", "hi")).resolves.toBe("blob:answer");
    expect(fetchMock.mock.calls[0][0]).toContain("/api/v1/voice/synthesize");
  });
});
