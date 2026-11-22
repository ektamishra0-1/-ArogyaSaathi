import React, { useState } from "react";
import { SourceCitation } from "../types/api.ts";

interface CitationsListProps {
  citations: SourceCitation[];
}

export const CitationsList: React.FC<CitationsListProps> = ({ citations }) => {
  const [isExpanded, setIsExpanded] = useState(false);

  if (!citations || citations.length === 0) {
    return null;
  }

  return (
    <div className="citations-section" aria-label="Source citations">
      <button
        type="button"
        className="citations-header-btn"
        onClick={() => setIsExpanded(!isExpanded)}
        aria-expanded={isExpanded}
        aria-controls="citations-list-container"
      >
        <span aria-hidden="true">{isExpanded ? "▾" : "▸"}</span>
        <span>
          Verified Sources & Guidelines ({citations.length})
        </span>
      </button>

      {isExpanded && (
        <div id="citations-list-container" className="citations-list" role="list">
          {citations.map((cite, index) => (
            <div key={index} className="citation-card" role="listitem">
              <div className="citation-title">
                {cite.source_url ? (
                  <a
                    href={cite.source_url}
                    target="_blank"
                    rel="noopener noreferrer"
                    style={{ color: "var(--color-primary-dark)", textDecoration: "underline" }}
                  >
                    {cite.document_title}
                  </a>
                ) : (
                  cite.document_title
                )}
              </div>

              <div className="citation-meta">
                {cite.section_or_page && (
                  <span className="citation-tag">
                    Section: {cite.section_or_page}
                  </span>
                )}
                {cite.is_official_document && (
                  <span className="citation-tag verified">
                    Official Guideline
                  </span>
                )}
                {cite.is_verified && (
                  <span className="citation-tag verified">
                    Verified {cite.verification_source ? `(${cite.verification_source})` : ""}
                  </span>
                )}
              </div>

              {cite.excerpt && (
                <p
                  style={{
                    marginTop: "0.35rem",
                    fontSize: "0.78rem",
                    color: "var(--text-muted)",
                    fontStyle: "italic",
                  }}
                >
                  "{cite.excerpt}"
                </p>
              )}
            </div>
          ))}
        </div>
      )}
    </div>
  );
};
