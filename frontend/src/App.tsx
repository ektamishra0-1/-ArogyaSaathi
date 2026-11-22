import React, { useState, useEffect, useCallback } from "react";
import {
  ChatMessage,
  SupportedLanguage,
  ArogyaResponse,
} from "./types/api.ts";
import {
  sendHealthcareQuery,
  fetchHealthStatus,
  APIError,
} from "./services/api.ts";
import { Header } from "./components/Header.tsx";
import { DisclaimerBanner } from "./components/DisclaimerBanner.tsx";
import { ChatMessageList } from "./components/ChatMessageList.tsx";
import { ChatInput } from "./components/ChatInput.tsx";

export const App: React.FC = () => {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [language, setLanguage] = useState<SupportedLanguage>("en");
  const [isLoading, setIsLoading] = useState<boolean>(false);
  const [serverStatus, setServerStatus] = useState<
    "healthy" | "degraded" | "offline" | "checking"
  >("checking");

  // Check backend service health on initial mount
  useEffect(() => {
    let isMounted = true;
    async function checkHealth() {
      try {
        const health = await fetchHealthStatus();
        if (isMounted) {
          setServerStatus(health.status === "healthy" ? "healthy" : "degraded");
        }
      } catch {
        if (isMounted) {
          setServerStatus("offline");
        }
      }
    }
    checkHealth();
    return () => {
      isMounted = false;
    };
  }, []);

  const handleSendMessage = useCallback(
    async (text: string) => {
      const userMessageId = `user_${Date.now()}_${Math.random().toString(36).substring(2, 7)}`;
      const userMsg: ChatMessage = {
        id: userMessageId,
        sender: "user",
        timestamp: new Date(),
        text,
        language,
      };

      setMessages((prev) => [...prev, userMsg]);
      setIsLoading(true);

      try {
        const responseData: ArogyaResponse = await sendHealthcareQuery({
          message: text,
          language,
        });

        const botMsg: ChatMessage = {
          id: `bot_${Date.now()}_${Math.random().toString(36).substring(2, 7)}`,
          sender: "bot",
          timestamp: new Date(),
          text: responseData.response_text,
          language: responseData.language,
          response: responseData,
        };

        setMessages((prev) => [...prev, botMsg]);
        setServerStatus("healthy");
      } catch (err: unknown) {
        let errorText = "Unable to process your request at this time.";
        let detailText: string | undefined;

        if (err instanceof APIError) {
          errorText = err.message;
          if (err.statusCode) {
            detailText = `HTTP status ${err.statusCode}`;
          }
          if (err.errorType === "network_error" || err.errorType === "connection_error") {
            setServerStatus("offline");
          }
        } else if (err instanceof Error) {
          errorText = err.message;
        }

        const errorMsg: ChatMessage = {
          id: `err_${Date.now()}_${Math.random().toString(36).substring(2, 7)}`,
          sender: "bot",
          timestamp: new Date(),
          text: errorText,
          language,
          isError: true,
          errorDetail: detailText,
        };

        setMessages((prev) => [...prev, errorMsg]);
      } finally {
        setIsLoading(false);
      }
    },
    [language]
  );

  const handleResetChat = useCallback(() => {
    setMessages([]);
  }, []);

  const handleLanguageChange = useCallback((newLang: SupportedLanguage) => {
    setLanguage(newLang);
  }, []);

  return (
    <div className="app-container">
      <Header
        currentLanguage={language}
        onLanguageChange={handleLanguageChange}
        onResetChat={handleResetChat}
        serverStatus={serverStatus}
      />
      <DisclaimerBanner />
      <ChatMessageList
        messages={messages}
        isLoading={isLoading}
        language={language}
        onSelectQuery={handleSendMessage}
      />
      <ChatInput
        onSendMessage={handleSendMessage}
        isLoading={isLoading}
        language={language}
      />
    </div>
  );
};

export default App;
