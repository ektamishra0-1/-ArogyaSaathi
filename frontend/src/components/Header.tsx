import React from "react";
import { SupportedLanguage } from "../types/api.ts";

interface HeaderProps {
  currentLanguage: SupportedLanguage;
  onLanguageChange: (lang: SupportedLanguage) => void;
  onResetChat: () => void;
  serverStatus?: "healthy" | "degraded" | "offline" | "checking";
}

export const Header: React.FC<HeaderProps> = ({
  currentLanguage,
  onLanguageChange,
  onResetChat,
  serverStatus = "healthy",
}) => {
  return (
    <header className="app-header" role="banner">
      <div className="brand-section">
        <div className="brand-icon" aria-hidden="true">
          ⚕
        </div>
        <div className="brand-titles">
          <h1>
            ArogyaSaathi
            <span
              className={`status-pill ${serverStatus === "offline" ? "offline" : ""}`}
              title={`Server status: ${serverStatus}`}
              aria-label={`Server status: ${serverStatus}`}
            >
              <span className="status-dot" aria-hidden="true" />
              {serverStatus === "offline" ? "Offline" : "Online"}
            </span>
          </h1>
          <p className="brand-subtitle">
            Community Healthcare Navigation Assistant
          </p>
        </div>
      </div>

      <div className="header-controls">
        <div
          className="language-selector"
          role="radiogroup"
          aria-label="Select conversation language"
        >
          <button
            type="button"
            className={`lang-btn ${currentLanguage === "en" ? "active" : ""}`}
            onClick={() => onLanguageChange("en")}
            aria-checked={currentLanguage === "en"}
            role="radio"
          >
            English
          </button>
          <button
            type="button"
            className={`lang-btn ${currentLanguage === "hi" ? "active" : ""}`}
            onClick={() => onLanguageChange("hi")}
            aria-checked={currentLanguage === "hi"}
            role="radio"
          >
            हिन्दी
          </button>
          <button
            type="button"
            className={`lang-btn ${currentLanguage === "mr" ? "active" : ""}`}
            onClick={() => onLanguageChange("mr")}
            aria-checked={currentLanguage === "mr"}
            role="radio"
          >
            मराठी
          </button>
        </div>

        <button
          type="button"
          className="btn-reset"
          onClick={onResetChat}
          title="Start a new conversation"
          aria-label="Start a new conversation"
        >
          <span aria-hidden="true">↺</span> New Chat
        </button>
      </div>
    </header>
  );
};
