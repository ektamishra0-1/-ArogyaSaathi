import React from "react";

export const DisclaimerBanner: React.FC = () => {
  return (
    <aside className="disclaimer-banner" aria-label="Medical prototype disclaimer">
      <div className="disclaimer-text">
        <span className="disclaimer-badge">Prototype</span>
        <span>
          <strong>Educational Prototype:</strong> Guidance only. Does not provide medical diagnoses or prescriptions. For urgent conditions, contact emergency services immediately.
        </span>
      </div>
      <div className="emergency-hotlines-pill" role="status" aria-label="Emergency hotlines">
        <span aria-hidden="true">🚨</span>
        <span>Emergency: <strong>108</strong> / <strong>104</strong></span>
      </div>
    </aside>
  );
};
