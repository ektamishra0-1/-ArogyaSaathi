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
  synthesizeSpeech,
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
    async (text: string, responseLanguage: SupportedLanguage = language, spoken = false) => {
      const userMessageId = `user_${Date.now()}_${Math.random().toString(36).substring(2, 7)}`;
      const userMsg: ChatMessage = {
        id: userMessageId,
        sender: "user",
        timestamp: new Date(),
        text,
        language: responseLanguage,
      };

      setMessages((prev) => [...prev, userMsg]);
      setIsLoading(true);

      try {
        const responseData: ArogyaResponse = await sendHealthcareQuery({
          message: text,
          language: responseLanguage,
        });

        const botMsg: ChatMessage = {
          id: `bot_${Date.now()}_${Math.random().toString(36).substring(2, 7)}`,
          sender: "bot",
          timestamp: new Date(),
          text: responseData.response_text,
          language: responseData.language,
          response: responseData,
          isGeneratingAudio: spoken,
        };

        setMessages((prev) => [...prev, botMsg]);
        if (spoken) {
          try {
            const audioUrl = await synthesizeSpeech(responseData.response_text, responseData.language);
            setMessages((prev) => prev.map((message) => message.id === botMsg.id ? { ...message, audioUrl, isGeneratingAudio: false } : message));
          } catch {
            setMessages((prev) => prev.map((message) => message.id === botMsg.id ? { ...message, isGeneratingAudio: false, audioError: "Spoken audio could not be generated." } : message));
          }
        }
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
          language: responseLanguage,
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
    messages.forEach((message) => { if (message.audioUrl) URL.revokeObjectURL(message.audioUrl); });
    setMessages([]);
  }, [messages]);

  const handleRetryAudio = useCallback(async (message: ChatMessage) => {
    setMessages((prev) => prev.map((item) => item.id === message.id ? { ...item, isGeneratingAudio: true, audioError: undefined } : item));
    try {
      const audioUrl = await synthesizeSpeech(message.text, message.language);
      setMessages((prev) => prev.map((item) => item.id === message.id ? { ...item, audioUrl, audioError: undefined, isGeneratingAudio: false } : item));
    } catch {
      setMessages((prev) => prev.map((item) => item.id === message.id ? { ...item, isGeneratingAudio: false, audioError: "Spoken audio could not be generated." } : item));
    }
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
        onRetryAudio={handleRetryAudio}
      />
      <ChatInput
        onSendMessage={(text) => handleSendMessage(text)}
        onSendVoiceMessage={(text, detectedLanguage) => handleSendMessage(text, detectedLanguage, true)}
        isLoading={isLoading}
        language={language}
      />
    </div>
  );
};

export default App;
