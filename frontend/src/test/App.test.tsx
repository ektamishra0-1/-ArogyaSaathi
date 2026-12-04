import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { App } from "../App.tsx";
import {
  NavigationResponse,
  EmergencyResponse,
  AbstentionResponse,
  HealthStatusResponse,
} from "../types/api.ts";

describe("ArogyaSaathi UI Component and Chat Flow Tests", () => {
  const originalFetch = globalThis.fetch;

  const mockHealthSuccess: HealthStatusResponse = {
    status: "healthy",
    service: "ArogyaSaathi Healthcare Navigation API",
    version: "0.1.0",
    provider: "mock",
    environment: "production",
    total_documents: 1,
    indexed_documents: 0,
  };

  beforeEach(() => {
    vi.restoreAllMocks();
    // Default fetch mock handles health check
    globalThis.fetch = vi.fn().mockImplementation((url: string) => {
      if (url.includes("/api/v1/health")) {
        return Promise.resolve({
          ok: true,
          status: 200,
          json: async () => mockHealthSuccess,
        });
      }
      return Promise.reject(new Error(`Unhandled request URL: ${url}`));
    });

    // Mock scrollIntoView which is missing in jsdom
    window.HTMLElement.prototype.scrollIntoView = vi.fn();
  });

  afterEach(() => {
    vi.unstubAllGlobals();
    globalThis.fetch = originalFetch;
  });

  it("renders welcome screen with title, disclaimer, hotlines, and sample questions", async () => {
    render(<App />);

    expect(screen.getByText("ArogyaSaathi")).toBeInTheDocument();
    expect(
      screen.getByText("Community Healthcare Navigation Assistant")
    ).toBeInTheDocument();
    expect(screen.getByText(/Educational Prototype:/)).toBeInTheDocument();
    expect(screen.getByText(/108/)).toBeInTheDocument();
    expect(screen.getByText(/104/)).toBeInTheDocument();

    expect(screen.getByText("Welcome to ArogyaSaathi")).toBeInTheDocument();
    expect(
      screen.getByText(
        "What health services does a Primary Health Centre (PHC) provide?"
      )
    ).toBeInTheDocument();

    await waitFor(() => {
      expect(screen.getByText("Online")).toBeInTheDocument();
    });
  });

  it("switches language to Hindi and Marathi, updating UI and sample queries", async () => {
    render(<App />);

    // 1. Switch to Hindi
    const hindiBtn = screen.getByRole("radio", { name: "हिन्दी" });
    fireEvent.click(hindiBtn);

    expect(hindiBtn).toHaveClass("active");
    expect(
      screen.getByText("आरोग्यसाथी में आपका स्वागत है")
    ).toBeInTheDocument();
    expect(
      screen.getByText(
        "प्राथमिक स्वास्थ्य केंद्र (PHC) में कौन-कौन सी स्वास्थ्य सेवाएं उपलब्ध हैं?"
      )
    ).toBeInTheDocument();
    expect(
      screen.getByPlaceholderText(
        "स्वास्थ्य केंद्रों, टीकाकरण, या सरकारी योजनाओं के बारे में पूछें..."
      )
    ).toBeInTheDocument();

    // 2. Switch to Marathi
    const marathiBtn = screen.getByRole("radio", { name: "मराठी" });
    fireEvent.click(marathiBtn);

    expect(marathiBtn).toHaveClass("active");
    expect(
      screen.getByText("आरोग्यसाथी मध्ये आपले स्वागत आहे")
    ).toBeInTheDocument();
    expect(
      screen.getByText(
        "प्राथमिक आरोग्य केंद्रामध्ये (PHC) कोणत्या आरोग्य सेवा मिळतात?"
      )
    ).toBeInTheDocument();
    expect(
      screen.getByPlaceholderText(
        "आरोग्य केंद्र, लसीकरण, किंवा शासकीय योजनांबद्दल प्रश्न विचारा..."
      )
    ).toBeInTheDocument();

    // 3. Switch back to English
    const enBtn = screen.getByRole("radio", { name: "English" });
    fireEvent.click(enBtn);

    expect(enBtn).toHaveClass("active");
    expect(screen.getByText("Welcome to ArogyaSaathi")).toBeInTheDocument();
  });

  it("handles successful navigation query with citations display", async () => {
    const mockNavResp: NavigationResponse = {
      response_text:
        "Primary Health Centres (PHCs) act as the first contact point between village community and medical officer.",
      category: "normal",
      language: "en",
      is_emergency: false,
      is_grounded: true,
      citations: [
        {
          document_title: "Indian Public Health Standards Guidelines 2022",
          section_or_page: "Volume 1, Page 12",
          excerpt: "PHC provides 24x7 basic emergency obstetric and newborn care.",
          is_official_document: true,
          is_verified: true,
          verification_source: "MoHFW",
        },
      ],
    };

    globalThis.fetch = vi.fn().mockImplementation((url: string) => {
      if (url.includes("/api/v1/health")) {
        return Promise.resolve({
          ok: true,
          status: 200,
          json: async () => mockHealthSuccess,
        });
      }
      if (url.includes("/api/v1/chat")) {
        return Promise.resolve({
          ok: true,
          status: 200,
          json: async () => mockNavResp,
        });
      }
      return Promise.reject(new Error("Unknown url"));
    });

    render(<App />);

    const sampleQueryCard = screen.getByText(
      "What health services does a Primary Health Centre (PHC) provide?"
    );
    fireEvent.click(sampleQueryCard);

    // Should show user message
    expect(
      screen.getByText(
        "What health services does a Primary Health Centre (PHC) provide?"
      )
    ).toBeInTheDocument();

    // Should display bot response
    await waitFor(() => {
      expect(
        screen.getByText("Verified Healthcare Guidance")
      ).toBeInTheDocument();
      expect(
        screen.getByText(/Primary Health Centres \(PHCs\) act as the first contact point/)
      ).toBeInTheDocument();
    });

    // Expand citations
    const citationsToggle = screen.getByRole("button", {
      name: /Verified Sources & Guidelines \(1\)/,
    });
    expect(citationsToggle).toBeInTheDocument();
    fireEvent.click(citationsToggle);

    expect(
      screen.getByText("Indian Public Health Standards Guidelines 2022")
    ).toBeInTheDocument();
    expect(screen.getByText("Section: Volume 1, Page 12")).toBeInTheDocument();
    expect(screen.getByText("Official Guideline")).toBeInTheDocument();
    expect(
      screen.getByText(/PHC provides 24x7 basic emergency obstetric/)
    ).toBeInTheDocument();
  });

  it("handles emergency query with prominent warning and emergency hotlines", async () => {
    const mockEmergencyResp: EmergencyResponse = {
      response_text:
        "EMERGENCY ADVICE: Severe chest pain requires immediate hospital care. Do not drive yourself.",
      category: "emergency",
      language: "en",
      is_emergency: true,
      is_grounded: false,
      citations: [],
      emergency_contacts: [
        {
          name: "National Emergency Ambulance",
          number: "108",
          description: "Toll-free 24x7 medical emergency transport",
          is_verified_authority: true,
          authority_source: "MoHFW",
        },
      ],
    };

    globalThis.fetch = vi.fn().mockImplementation((url: string) => {
      if (url.includes("/api/v1/health")) {
        return Promise.resolve({
          ok: true,
          status: 200,
          json: async () => mockHealthSuccess,
        });
      }
      if (url.includes("/api/v1/chat")) {
        return Promise.resolve({
          ok: true,
          status: 200,
          json: async () => mockEmergencyResp,
        });
      }
      return Promise.reject(new Error("Unknown url"));
    });

    render(<App />);

    const input = screen.getByLabelText("Message ArogyaSaathi");
    const sendBtn = screen.getByRole("button", { name: "Send message" });

    await userEvent.type(input, "I have severe chest pain");
    expect(sendBtn).not.toBeDisabled();
    fireEvent.click(sendBtn);

    await waitFor(() => {
      expect(
        screen.getByText("Emergency Action Required")
      ).toBeInTheDocument();
      expect(
        screen.getByText(
          /EMERGENCY ADVICE: Severe chest pain requires immediate hospital care/
        )
      ).toBeInTheDocument();
      expect(screen.getByText("National Emergency Ambulance")).toBeInTheDocument();
      expect(
        screen.getByRole("link", {
          name: /Call National Emergency Ambulance at 108/,
        })
      ).toBeInTheDocument();
      expect(screen.getByText("Verified Authority (MoHFW)")).toBeInTheDocument();
    });

    // Zero citations should be present for emergency response
    expect(screen.queryByText(/Verified Sources/)).not.toBeInTheDocument();
  });

  it("handles abstention response safely without fabricating healthcare details", async () => {
    const mockAbstentionResp: AbstentionResponse = {
      response_text:
        "I cannot provide clinical diagnoses or prescription dosages.",
      category: "abstention",
      language: "en",
      is_emergency: false,
      is_grounded: false,
      citations: [],
      abstention_reason:
        "No trusted indexed guidelines are available for this specific query.",
      suggested_helpline: "104",
    };

    globalThis.fetch = vi.fn().mockImplementation((url: string) => {
      if (url.includes("/api/v1/health")) {
        return Promise.resolve({
          ok: true,
          status: 200,
          json: async () => mockHealthSuccess,
        });
      }
      if (url.includes("/api/v1/chat")) {
        return Promise.resolve({
          ok: true,
          status: 200,
          json: async () => mockAbstentionResp,
        });
      }
      return Promise.reject(new Error("Unknown url"));
    });

    render(<App />);

    const input = screen.getByLabelText("Message ArogyaSaathi");
    const sendBtn = screen.getByRole("button", { name: "Send message" });

    await userEvent.type(input, "Can you prescribe antibiotics for my infection?");
    fireEvent.click(sendBtn);

    await waitFor(() => {
      expect(screen.getByText("Guidance Notice")).toBeInTheDocument();
      expect(
        screen.getByText("I cannot provide clinical diagnoses or prescription dosages.")
      ).toBeInTheDocument();
      expect(
        screen.getByText(
          /No trusted indexed guidelines are available for this specific query/
        )
      ).toBeInTheDocument();
      expect(screen.getByRole("link", { name: "104" })).toBeInTheDocument();
    });
  });

  it("displays communication error when server is unreachable", async () => {
    globalThis.fetch = vi.fn().mockImplementation((url: string) => {
      if (url.includes("/api/v1/health")) {
        return Promise.reject(new TypeError("Failed to fetch"));
      }
      if (url.includes("/api/v1/chat")) {
        return Promise.reject(new TypeError("Failed to fetch"));
      }
      return Promise.reject(new Error("Unknown"));
    });

    render(<App />);

    await waitFor(() => {
      expect(screen.getByText("Offline")).toBeInTheDocument();
    });

    const input = screen.getByLabelText("Message ArogyaSaathi");
    const sendBtn = screen.getByRole("button", { name: "Send message" });

    await userEvent.type(input, "Hello");
    fireEvent.click(sendBtn);

    await waitFor(() => {
      expect(screen.getByText("Communication Error")).toBeInTheDocument();
      expect(
        screen.getByText(/Unable to reach the ArogyaSaathi server/)
      ).toBeInTheDocument();
    });
  });

  it("resets conversation when clicking New Chat button", async () => {
    const mockNavResp: NavigationResponse = {
      response_text: "Navigation response content",
      category: "normal",
      language: "en",
      is_emergency: false,
      is_grounded: true,
      citations: [],
    };

    globalThis.fetch = vi.fn().mockImplementation((url: string) => {
      if (url.includes("/api/v1/health")) {
        return Promise.resolve({
          ok: true,
          status: 200,
          json: async () => mockHealthSuccess,
        });
      }
      if (url.includes("/api/v1/chat")) {
        return Promise.resolve({
          ok: true,
          status: 200,
          json: async () => mockNavResp,
        });
      }
      return Promise.reject(new Error("Unknown url"));
    });

    render(<App />);

    const input = screen.getByLabelText("Message ArogyaSaathi");
    await userEvent.type(input, "Test query");
    fireEvent.click(screen.getByRole("button", { name: "Send message" }));

    await waitFor(() => {
      expect(screen.getByText("Navigation response content")).toBeInTheDocument();
    });

    // Click New Chat
    const resetBtn = screen.getByRole("button", { name: "Start a new conversation" });
    fireEvent.click(resetBtn);

    // Welcome screen should reappear and chat message should be cleared
    expect(screen.getByText("Welcome to ArogyaSaathi")).toBeInTheDocument();
    expect(
      screen.queryByText("Navigation response content")
    ).not.toBeInTheDocument();
  });

  it("submits message on Enter and allows Shift+Enter for newline", async () => {
    let capturedBody: string | null = null;
    globalThis.fetch = vi.fn().mockImplementation((url: string, options?: RequestInit) => {
      if (url.includes("/api/v1/health")) {
        return Promise.resolve({
          ok: true,
          status: 200,
          json: async () => mockHealthSuccess,
        });
      }
      if (url.includes("/api/v1/chat")) {
        capturedBody = options?.body as string;
        return Promise.resolve({
          ok: true,
          status: 200,
          json: async () => ({
            response_text: "Mock response",
            category: "normal",
            language: "en",
            is_emergency: false,
            is_grounded: true,
            citations: [],
          }),
        });
      }
      return Promise.reject(new Error("Unknown"));
    });

    render(<App />);

    const textarea = screen.getByLabelText("Message ArogyaSaathi");

    // Type query and press Shift+Enter - should NOT submit
    fireEvent.change(textarea, { target: { value: "Line 1" } });
    fireEvent.keyDown(textarea, { key: "Enter", shiftKey: true });
    expect(capturedBody).toBeNull();

    // Press Enter without Shift - should submit
    fireEvent.keyDown(textarea, { key: "Enter", shiftKey: false });

    await waitFor(() => {
      expect(capturedBody).not.toBeNull();
      const parsed = JSON.parse(capturedBody!);
      expect(parsed.message).toBe("Line 1");
    });
  });

  it("records, transcribes, reviews, sends the existing chat request, and plays answer audio", async () => {
    class MockRecorder {
      static isTypeSupported = () => true;
      mimeType = "audio/webm";
      state: RecordingState = "recording";
      ondataavailable: ((event: BlobEvent) => void) | null = null;
      onstop: (() => void) | null = null;
      start() {}
      stop() {
        this.state = "inactive";
        this.ondataavailable?.({ data: new Blob(["recorded audio"]) } as BlobEvent);
        this.onstop?.();
      }
    }
    vi.stubGlobal("MediaRecorder", MockRecorder);
    vi.stubGlobal("URL", {
      createObjectURL: vi.fn().mockReturnValue("blob:answer"),
      revokeObjectURL: vi.fn(),
    });
    Object.defineProperty(navigator, "mediaDevices", {
      configurable: true,
      value: { getUserMedia: vi.fn().mockResolvedValue({ getTracks: () => [{ stop: vi.fn() }] }) },
    });
    globalThis.fetch = vi.fn().mockImplementation((url: string) => {
      if (url.includes("/api/v1/health")) return Promise.resolve({ ok: true, status: 200, json: async () => mockHealthSuccess });
      if (url.includes("/api/v1/voice/transcribe")) return Promise.resolve({ ok: true, status: 200, json: async () => ({ transcript: "What public health services are available?", language: "en", confidence: 0.99 }) });
      if (url.includes("/api/v1/chat")) return Promise.resolve({ ok: true, status: 200, json: async () => ({ response_text: "Visit your nearest public health facility.", category: "normal", language: "en", is_emergency: false, is_grounded: true, citations: [] }) });
      if (url.includes("/api/v1/voice/synthesize")) return Promise.resolve({ ok: true, status: 200, blob: async () => new Blob(["spoken answer"], { type: "audio/mpeg" }) });
      return Promise.reject(new Error(`Unknown request: ${url}`));
    });

    render(<App />);
    await userEvent.click(screen.getByRole("button", { name: "Start voice recording" }));
    await userEvent.click(await screen.findByRole("button", { name: /Stop recording/ }));
    await screen.findByText("Transcript ready · EN");
    expect(screen.getByLabelText("Message ArogyaSaathi")).toHaveValue("What public health services are available?");
    await userEvent.click(screen.getByRole("button", { name: "Review and send voice transcript" }));
    await screen.findByText("Visit your nearest public health facility.");
    await screen.findByLabelText("Play spoken answer");

    const chatCall = vi.mocked(globalThis.fetch).mock.calls.find(([url]) => String(url).includes("/api/v1/chat"));
    expect(JSON.parse(chatCall?.[1]?.body as string)).toMatchObject({ message: "What public health services are available?", language: "en" });
  });
});
