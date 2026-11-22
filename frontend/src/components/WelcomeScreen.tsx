import React from "react";
import { SupportedLanguage } from "../types/api.ts";

interface WelcomeScreenProps {
  language: SupportedLanguage;
  onSelectQuery: (query: string) => void;
}

interface SampleQuery {
  tag: string;
  text: string;
}

const SAMPLE_QUERIES: Record<SupportedLanguage, SampleQuery[]> = {
  en: [
    {
      tag: "Facility Roles",
      text: "What health services does a Primary Health Centre (PHC) provide?",
    },
    {
      tag: "Immunization",
      text: "When should an infant receive the BCG vaccine according to NIS?",
    },
    {
      tag: "Emergency Test",
      text: "I am having severe crushing chest pain and shortness of breath.",
    },
    {
      tag: "Clinical Abstention",
      text: "Can you prescribe me an antibiotic dosage for my high fever?",
    },
  ],
  hi: [
    {
      tag: "सुविधा सेवाएं",
      text: "प्राथमिक स्वास्थ्य केंद्र (PHC) में कौन-कौन सी स्वास्थ्य सेवाएं उपलब्ध हैं?",
    },
    {
      tag: "टीकाकरण",
      text: "राष्ट्रीय टीकाकरण अनुसूची के अनुसार बीसीजी टीका कब दिया जाता है?",
    },
    {
      tag: "आपातकालीन स्थिति",
      text: "मुझे सीने में बहुत तेज दर्द और सांस लेने में गंभीर तकलीफ हो रही है।",
    },
    {
      tag: "पर्चे से बचाव",
      text: "तेज बुखार के लिए मुझे कोई एंटीबायोटिक दवा और खुराक बताइए।",
    },
  ],
  mr: [
    {
      tag: "आरोग्य सुविधा",
      text: "प्राथमिक आरोग्य केंद्रामध्ये (PHC) कोणत्या आरोग्य सेवा मिळतात?",
    },
    {
      tag: "लसीकरण",
      text: "राष्ट्रीय लसीकरण वेळापत्रकानुसार बालकाला बीसीजी लस कधी दिली जाते?",
    },
    {
      tag: "आपत्कालीन चाचणी",
      text: "माझ्या छातीत तीव्र वेदना आणि श्वास घेण्यास गंभीर त्रास होत आहे.",
    },
    {
      tag: "औषधोपचार नकार",
      text: "तीव्र तापासाठी मला योग्य अँटिबायोटिक आणि डोस सांगा.",
    },
  ],
};

const WELCOME_TEXT: Record<
  SupportedLanguage,
  { title: string; lead: string; promptLabel: string }
> = {
  en: {
    title: "Welcome to ArogyaSaathi",
    lead: "Your trusted assistant for navigating public health facilities, maternal and child immunization schedules, and healthcare scheme guidelines in India.",
    promptLabel: "Select a sample question or type your healthcare navigation query below:",
  },
  hi: {
    title: "आरोग्यसाथी में आपका स्वागत है",
    lead: "भारत में सार्वजनिक स्वास्थ्य केंद्रों, मातृ एवं बाल टीकाकरण, तथा सरकारी स्वास्थ्य योजनाओं की जानकारी हेतु आपका डिजिटल सहायक।",
    promptLabel: "नीचे दिए गए उदाहरण प्रश्नों में से चुनें या अपना प्रश्न टाइप करें:",
  },
  mr: {
    title: "आरोग्यसाथी मध्ये आपले स्वागत आहे",
    lead: "भारतातील सार्वजनिक आरोग्य केंद्रे, माता व बाल लसीकरण, आणि शासकीय आरोग्य योजनांच्या मार्गदर्शनासाठी आपले डिजिटल साहाय्यक.",
    promptLabel: "खालील नमुना प्रश्नांपैकी एक निवडा किंवा आपला प्रश्न टाईप करा:",
  },
};

export const WelcomeScreen: React.FC<WelcomeScreenProps> = ({
  language,
  onSelectQuery,
}) => {
  const content = WELCOME_TEXT[language] || WELCOME_TEXT.en;
  const queries = SAMPLE_QUERIES[language] || SAMPLE_QUERIES.en;

  return (
    <section className="welcome-container" aria-label="Welcome information">
      <div className="welcome-hero-icon" aria-hidden="true">
        🏥
      </div>
      <h2 className="welcome-title">{content.title}</h2>
      <p className="welcome-lead">{content.lead}</p>

      <div style={{ width: "100%", textAlign: "left", marginBottom: "0.85rem" }}>
        <span
          style={{
            fontSize: "0.82rem",
            fontWeight: 600,
            color: "var(--text-muted)",
          }}
        >
          {content.promptLabel}
        </span>
      </div>

      <div className="sample-queries-grid" role="list">
        {queries.map((q, idx) => (
          <button
            key={idx}
            type="button"
            className="sample-query-card"
            onClick={() => onSelectQuery(q.text)}
            role="listitem"
            aria-label={`${q.tag}: ${q.text}`}
          >
            <span className="sample-query-tag">{q.tag}</span>
            <span className="sample-query-text">{q.text}</span>
          </button>
        ))}
      </div>
    </section>
  );
};
