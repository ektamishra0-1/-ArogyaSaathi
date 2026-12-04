import React, { useState, useRef, useEffect, KeyboardEvent } from "react";
import { SupportedLanguage } from "../types/api.ts";
import { transcribeAudio, APIError } from "../services/api.ts";

interface ChatInputProps {
  onSendMessage: (message: string) => void;
  isLoading: boolean;
  language: SupportedLanguage;
  onSendVoiceMessage: (message: string, language: SupportedLanguage) => void;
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
  onSendVoiceMessage,
}) => {
  const [text, setText] = useState("");
  const [voiceLanguage, setVoiceLanguage] = useState<"auto" | SupportedLanguage>("auto");
  const [recording, setRecording] = useState(false);
  const [transcribing, setTranscribing] = useState(false);
  const [recordingSeconds, setRecordingSeconds] = useState(0);
  const [voiceError, setVoiceError] = useState("");
  const [transcriptLanguage, setTranscriptLanguage] = useState<SupportedLanguage | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const startedAtRef = useRef(0);
  const timerRef = useRef<number | undefined>(undefined);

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

  const stopTracks = () => {
    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;
    window.clearInterval(timerRef.current);
  };

  const stopRecording = () => {
    if (recorderRef.current?.state === "recording") recorderRef.current.stop();
    setRecording(false);
    stopTracks();
  };

  useEffect(() => () => stopTracks(), []);

  const startRecording = async () => {
    setVoiceError("");
    setTranscriptLanguage(null);
    if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === "undefined") {
      setVoiceError("Voice recording is not supported in this browser. You can still type your question.");
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      streamRef.current = stream;
      const mimeType = MediaRecorder.isTypeSupported("audio/webm;codecs=opus") ? "audio/webm;codecs=opus" : "";
      const recorder = new MediaRecorder(stream, mimeType ? { mimeType } : undefined);
      chunksRef.current = [];
      startedAtRef.current = Date.now();
      recorderRef.current = recorder;
      recorder.ondataavailable = (event) => { if (event.data.size) chunksRef.current.push(event.data); };
      recorder.onstop = async () => {
        const duration = Math.min(30, Math.max(1, Math.ceil((Date.now() - startedAtRef.current) / 1000)));
        const blob = new Blob(chunksRef.current, { type: recorder.mimeType || "audio/webm" });
        stopTracks();
        if (!blob.size) { setVoiceError("No audio was recorded. Please try again."); return; }
        setTranscribing(true);
        try {
          const selectedCode = voiceLanguage === "auto" ? "unknown" : ({ en: "en-IN", hi: "hi-IN", mr: "mr-IN" } as const)[voiceLanguage];
          const result = await transcribeAudio(blob, selectedCode, duration);
          setText(result.transcript);
          setTranscriptLanguage(result.language);
          setVoiceLanguage(result.language);
          textareaRef.current?.focus();
        } catch (error) {
          setVoiceError(error instanceof APIError ? error.message : "Transcription failed. Please record again.");
        } finally { setTranscribing(false); }
      };
      recorder.start();
      setRecording(true);
      setRecordingSeconds(0);
      timerRef.current = window.setInterval(() => {
        const elapsed = Math.floor((Date.now() - startedAtRef.current) / 1000);
        setRecordingSeconds(elapsed);
        if (elapsed >= 30) stopRecording();
      }, 250);
    } catch {
      stopTracks();
      setVoiceError("Microphone access was denied or unavailable. Check browser permissions and try again.");
    }
  };

  const submitTranscript = () => {
    const transcript = text.trim();
    if (!transcript || !transcriptLanguage || isLoading || isOverLimit) return;
    onSendVoiceMessage(transcript, transcriptLanguage);
    setText("");
    setTranscriptLanguage(null);
  };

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
          {recording ? (
            <button type="button" className="btn-voice stop" onClick={stopRecording} aria-label="Stop recording">Stop · {recordingSeconds}s</button>
          ) : (
            <button type="button" className="btn-voice" onClick={startRecording} disabled={isLoading || transcribing} aria-label="Start voice recording">🎙 Voice</button>
          )}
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

        <div className="voice-tools">
          <label htmlFor="voice-language">Voice language</label>
          <select id="voice-language" value={voiceLanguage} disabled={recording || transcribing} onChange={(event) => setVoiceLanguage(event.target.value as "auto" | SupportedLanguage)}>
            <option value="auto">Auto detect</option>
            <option value="hi">हिन्दी (Hindi)</option>
            <option value="en">English</option>
            <option value="mr">मराठी (Marathi)</option>
          </select>
          {recording && <span className="recording-status" role="status">Recording · {recordingSeconds}/30 sec</span>}
          {transcribing && <span role="status">Transcribing…</span>}
          {transcriptLanguage && <span role="status">Transcript ready · {transcriptLanguage.toUpperCase()}</span>}
          {transcriptLanguage && <button type="button" className="btn-voice-send" disabled={!canSubmit} onClick={submitTranscript}>Review and send voice transcript</button>}
        </div>
        {voiceError && <div className="voice-error" role="alert">{voiceError} <button type="button" onClick={() => { void startRecording(); }}>Try recording again</button><button type="button" onClick={() => setVoiceError("")}>Dismiss</button></div>}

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
