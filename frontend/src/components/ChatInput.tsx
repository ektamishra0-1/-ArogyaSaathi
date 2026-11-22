import React, { useState, useRef, useEffect, KeyboardEvent } from "react";
import { SupportedLanguage } from "../types/api.ts";

interface ChatInputProps {
  onSendMessage: (message: string) => void;
  isLoading: boolean;
  language: SupportedLanguage;
}

const MAX_CHAR_COUNT = 2000;

const PLACEHOLDERS: Record<SupportedLanguage, string> = {
  en: "Ask a question about health facilities, immunization, or government schemes...",
  hi: "स्वास्थ्य केंद्रों, टीकाकरण, या सरकारी योजनाओं के बारे में पूछें...",
  mr: "आरोग्य केंद्र, लसीकरण, किंवा शासकीय योजनांबद्दल प्रश्न विचारा...",
};

export const ChatInput: React.FC<ChatInputProps> = ({
  onSendMessage,
  isLoading,
  language,
}) => {
  const [text, setText] = useState("");
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  // Auto-resize textarea height up to maximum 140px
  useEffect(() => {
    if (textareaRef.current) {
      textareaRef.current.style.height = "auto";
      textareaRef.current.style.height = `${Math.min(
        textareaRef.current.scrollHeight,
        140
      )}px`;
    }
  }, [text]);

  const handleSubmit = (e?: React.FormEvent) => {
    if (e) e.preventDefault();
    const trimmed = text.trim();
    if (!trimmed || isLoading || trimmed.length > MAX_CHAR_COUNT) {
      return;
    }
    onSendMessage(trimmed);
    setText("");
    if (textareaRef.current) {
      textareaRef.current.style.height = "auto";
      textareaRef.current.focus();
    }
  };

  const handleKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleSubmit();
    }
  };

  const isOverLimit = text.length > MAX_CHAR_COUNT;
  const canSubmit = text.trim().length > 0 && !isLoading && !isOverLimit;

  return (
    <footer className="chat-input-wrapper">
      <form onSubmit={handleSubmit} className="chat-input-form" role="search">
        <div className="input-box-container">
          <textarea
            ref={textareaRef}
            className="chat-textarea"
            rows={1}
            value={text}
            onChange={(e) => setText(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder={PLACEHOLDERS[language] || PLACEHOLDERS.en}
            disabled={isLoading}
            aria-label="Message ArogyaSaathi"
            aria-describedby="char-counter keyboard-hint"
          />
          <button
            type="submit"
            className="btn-send"
            disabled={!canSubmit}
            aria-label="Send message"
          >
            <span>Send</span>
            <span aria-hidden="true">➤</span>
          </button>
        </div>

        <div className="input-footer">
          <span id="keyboard-hint" style={{ opacity: 0.8 }}>
            Press <strong>Enter</strong> to send, <strong>Shift + Enter</strong> for new line
          </span>
          <span
            id="char-counter"
            style={{
              color: isOverLimit ? "var(--color-emergency)" : "var(--text-light)",
              fontWeight: isOverLimit ? 700 : 400,
            }}
          >
            {text.length}/{MAX_CHAR_COUNT}
          </span>
        </div>
      </form>
    </footer>
  );
};
