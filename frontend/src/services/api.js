const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000/api";

export async function uploadVideo(file, frameInterval = 15) {
  const formData = new FormData();
  formData.append("file", file);

  const response = await fetch(
    `${API_BASE_URL}/ml/detect-video?frame_interval=${frameInterval}`,
    {
      method: "POST",
      body: formData,
    }
  );

  if (!response.ok) {
    let message = "Video processing failed";

    try {
      const data = await response.json();
      message = data.detail || message;
    } catch {
      // Keep fallback message
    }

    throw new Error(message);
  }

  return response.json();
}

export function getVideoUrl(path) {
  if (!path) return null;

  if (/^https?:\/\//i.test(path)) return path;

  const base = API_BASE_URL.replace(/\/+$/, "");
  const origin = base.replace(/\/api$/, "");

  if (path.startsWith("/api/")) {
    return `${origin}${path}`;
  }

  if (path.startsWith("/ml/")) {
    return `${base}${path}`;
  }

  return `${base}/${path.replace(/^\/+/, "")}`;
}