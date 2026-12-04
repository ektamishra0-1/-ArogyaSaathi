import React from "react";
import {
  ChatMessage,
  EmergencyResponse,
  AbstentionResponse,
  NavigationResponse,
} from "../types/api.ts";
import { CitationsList } from "./CitationsList.tsx";

interface ChatMessageItemProps {
  message: ChatMessage;
  onRetryAudio?: (message: ChatMessage) => void;
}

export const ChatMessageItem: React.FC<ChatMessageItemProps> = ({ message, onRetryAudio }) => {
  const formatTime = (date: Date) => {
    return date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  };

  const audioControls = message.audioUrl || message.audioError || message.isGeneratingAudio ? (
    <div className="answer-audio">
      {message.audioUrl && <audio controls preload="none" src={message.audioUrl} aria-label="Play spoken answer" />}
      {message.isGeneratingAudio && <span role="status">Generating spoken answer…</span>}
      {message.audioError && <span role="status">{message.audioError}</span>}
      {message.audioError && onRetryAudio && <button type="button" onClick={() => onRetryAudio(message)}>Retry audio</button>}
    </div>
  ) : null;

  // 1. User message bubble
  if (message.sender === "user") {
    return (
      <div className="chat-row user" role="listitem">
        <div className="message-bubble user">
          <div className="message-content">{message.text}</div>
          <div className="message-meta-user">
            <span>{formatTime(message.timestamp)}</span>
          </div>
        </div>
      </div>
    );
  }

  // 2. Error message bubble
  if (message.isError) {
    return (
      <div className="chat-row bot" role="listitem">
        <div
          className="message-bubble category-error"
          role="alert"
          aria-live="assertive"
        >
          <div className="category-header emergency">
            <span aria-hidden="true">⚠️</span>
            <span>Communication Error</span>
          </div>
          <div className="message-content" style={{ color: "#991b1b" }}>
            {message.text}
          </div>
          {message.errorDetail && (
            <p
              style={{
                marginTop: "0.5rem",
                fontSize: "0.78rem",
                color: "var(--text-muted)",
              }}
            >
              Details: {message.errorDetail}
            </p>
          )}
        </div>
      </div>
    );
  }

  const response = message.response;
  if (!response) {
    return null;
  }

  // 3. Emergency response bubble
  if (response.category === "emergency") {
    const emergencyResp = response as EmergencyResponse;
    return (
      <div className="chat-row bot" role="listitem">
        <div
          className="message-bubble category-emergency"
          role="alert"
          aria-live="assertive"
        >
          <div className="category-header emergency">
            <span aria-hidden="true">🚨</span>
            <span>Emergency Action Required</span>
          </div>

          <div className="message-content">{emergencyResp.response_text}</div>
          {audioControls}

          {emergencyResp.emergency_contacts &&
            emergencyResp.emergency_contacts.length > 0 && (
              <div
                className="emergency-contacts-container"
                aria-label="Verified emergency hotlines"
              >
                {emergencyResp.emergency_contacts.map((contact, idx) => (
                  <div key={idx} className="contact-card">
                    <div className="contact-info">
                      <span className="contact-name">{contact.name}</span>
                      {contact.description && (
                        <span className="contact-desc">
                          {contact.description}
                        </span>
                      )}
                      {contact.is_verified_authority && (
                        <span
                          style={{
                            fontSize: "0.7rem",
                            color: "var(--color-emergency)",
                            fontWeight: 600,
                          }}
                        >
                          Verified Authority {contact.authority_source ? `(${contact.authority_source})` : ""}
                        </span>
                      )}
                    </div>
                    <a
                      href={`tel:${contact.number}`}
                      className="contact-phone-btn"
                      aria-label={`Call ${contact.name} at ${contact.number}`}
                    >
                      <span aria-hidden="true">📞</span> {contact.number}
                    </a>
                  </div>
                ))}
              </div>
            )}
        </div>
      </div>
    );
  }

  // 4. Abstention response bubble
  if (response.category === "abstention" || response.category === "fallback") {
    const abstentionResp = response as AbstentionResponse;
    return (
      <div className="chat-row bot" role="listitem">
        <div className="message-bubble category-abstention">
          <div className="category-header abstention">
            <span aria-hidden="true">ℹ️</span>
            <span>Guidance Notice</span>
          </div>

          <div className="message-content">{abstentionResp.response_text}</div>
          {audioControls}

          {abstentionResp.abstention_reason && (
            <div
              style={{
                marginTop: "0.75rem",
                padding: "0.5rem 0.75rem",
                background: "#fef3c7",
                borderRadius: "var(--radius-sm)",
                fontSize: "0.78rem",
                color: "var(--color-abstention-text)",
              }}
            >
              <strong>Notice:</strong> {abstentionResp.abstention_reason}
            </div>
          )}

          {abstentionResp.suggested_helpline && (
            <p
              style={{
                marginTop: "0.5rem",
                fontSize: "0.82rem",
                fontWeight: 600,
                color: "var(--text-main)",
              }}
            >
              Suggested Helpline:{" "}
              <a
                href={`tel:${abstentionResp.suggested_helpline}`}
                style={{ color: "var(--color-primary-dark)", textDecoration: "underline" }}
              >
                {abstentionResp.suggested_helpline}
              </a>
            </p>
          )}
        </div>
      </div>
    );
  }

  // 5. Normal navigation response bubble
  const navResp = response as NavigationResponse;
  return (
    <div className="chat-row bot" role="listitem">
      <div className="message-bubble category-normal">
        <div className="category-header normal">
          <span aria-hidden="true">🛡️</span>
          <span>Verified Healthcare Guidance</span>
        </div>

        <div className="message-content">{navResp.response_text}</div>
        {audioControls}

        {navResp.citations && navResp.citations.length > 0 && (
          <CitationsList citations={navResp.citations} />
        )}
      </div>
    </div>
  );
};
