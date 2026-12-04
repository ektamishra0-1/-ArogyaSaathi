import React, { useEffect, useRef } from "react";
import { ChatMessage, SupportedLanguage } from "../types/api.ts";
import { ChatMessageItem } from "./ChatMessageItem.tsx";
import { WelcomeScreen } from "./WelcomeScreen.tsx";

interface ChatMessageListProps {
  messages: ChatMessage[];
  isLoading: boolean;
  language: SupportedLanguage;
  onSelectQuery: (query: string) => void;
  onRetryAudio?: (message: ChatMessage) => void;
}

export const ChatMessageList: React.FC<ChatMessageListProps> = ({
  messages,
  isLoading,
  language,
  onSelectQuery,
  onRetryAudio,
}) => {
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, isLoading]);

  if (messages.length === 0) {
    return (
      <main className="chat-scroll-area">
        <WelcomeScreen language={language} onSelectQuery={onSelectQuery} />
      </main>
    );
  }

  return (
    <main
      className="chat-scroll-area"
      role="log"
      aria-label="Conversation messages"
      aria-live="polite"
    >
      {messages.map((msg) => (
        <ChatMessageItem key={msg.id} message={msg} onRetryAudio={onRetryAudio} />
      ))}

      {isLoading && (
        <div className="chat-row bot" role="status" aria-label="ArogyaSaathi is thinking">
          <div className="loading-row">
            <span style={{ fontWeight: 600 }}>ArogyaSaathi</span>
            <div className="typing-dots" aria-hidden="true">
              <span className="typing-dot" />
              <span className="typing-dot" />
              <span className="typing-dot" />
            </div>
            <span>Finding verified guidance...</span>
          </div>
        </div>
      )}

      <div ref={bottomRef} tabIndex={-1} aria-hidden="true" />
    </main>
  );
};
