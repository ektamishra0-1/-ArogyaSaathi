/**
 * API service for communicating with ArogyaSaathi FastAPI backend.
 */

import {
  ArogyaResponse,
  HealthcareQueryRequest,
  HealthStatusResponse,
} from "../types/api.ts";

// Configurable API base URL: defaults to empty string in development to leverage Vite proxy,
// or reads VITE_API_BASE_URL environment variable.
const DEFAULT_API_BASE = import.meta.env.VITE_API_BASE_URL ?? "";

export class APIError extends Error {
  statusCode?: number;
  errorType?: string;

  constructor(message: string, statusCode?: number, errorType?: string) {
    super(message);
    this.name = "APIError";
    this.statusCode = statusCode;
    this.errorType = errorType;
  }
}

/**
 * Send a public healthcare query to the backend navigation pipeline.
 */
export async function sendHealthcareQuery(
  request: HealthcareQueryRequest,
  baseUrl: string = DEFAULT_API_BASE
): Promise<ArogyaResponse> {
  const url = `${baseUrl}/api/v1/chat`;

  try {
    const response = await fetch(url, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify(request),
    });

    if (!response.ok) {
      let errorMsg = `Server returned error (${response.status})`;
      let errorType = "http_error";

      try {
        const errorData = await response.json();
        if (errorData?.message) {
          errorMsg = errorData.message;
        } else if (typeof errorData?.detail === "string") {
          errorMsg = errorData.detail;
        } else if (Array.isArray(errorData?.detail)) {
          errorMsg = "Request validation failed. Please check your query format.";
        }
        if (errorData?.error_type) {
          errorType = errorData.error_type;
        }
      } catch {
        // Fallback to generic status text if body is not JSON
      }

      throw new APIError(errorMsg, response.status, errorType);
    }

    const data: ArogyaResponse = await response.json();
    return data;
  } catch (err: unknown) {
    if (err instanceof APIError) {
      throw err;
    }
    // Handle network or connectivity failures
    const isNetworkError =
      err instanceof TypeError &&
      (err.message.includes("fetch") || err.message.includes("NetworkError"));
    const message = isNetworkError
      ? "Unable to reach the ArogyaSaathi server. Please ensure the backend server is running."
      : (err as Error).message || "An unexpected error occurred while contacting the server.";

    throw new APIError(message, undefined, "network_error");
  }
}

/**
 * Fetch the operational health and index status of the backend service.
 */
export async function fetchHealthStatus(
  baseUrl: string = DEFAULT_API_BASE
): Promise<HealthStatusResponse> {
  const url = `${baseUrl}/api/v1/health`;
  try {
    const response = await fetch(url);
    if (!response.ok) {
      throw new APIError(`Health check failed with status ${response.status}`, response.status);
    }
    const data: HealthStatusResponse = await response.json();
    return data;
  } catch (err: unknown) {
    if (err instanceof APIError) {
      throw err;
    }
    throw new APIError(
      "Backend server is currently offline or unreachable.",
      undefined,
      "connection_error"
    );
  }
}
