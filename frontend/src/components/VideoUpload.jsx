import { useState } from "react";

export default function VideoUpload({ onUpload, loading }) {
  const [file, setFile] = useState(null);

  function handleSubmit(e) {
    e.preventDefault();
    if (file && !loading) {
      onUpload(file);
    }
  }

  return (
    <div className="upload-card">
      <div className="upload-icon">⇧</div>

      <h2>Upload Wildlife Video</h2>
      <p>Upload a video captured by a thermal or night-vision camera.</p>

      <form onSubmit={handleSubmit}>
        <input
          type="file"
          accept="video/*"
          onChange={(e) => setFile(e.target.files?.[0] || null)}
        />

        {file && (
          <div className="selected-file">
            <span>Selected</span>
            <strong>{file.name}</strong>
            <small>{(file.size / (1024 * 1024)).toFixed(2)} MB</small>
          </div>
        )}

        <button type="submit" disabled={!file || loading}>
          {loading ? "Processing video..." : "Analyze Video"}
        </button>
      </form>

      {loading && (
        <div className="processing-message">
          <div className="spinner" />
          <span>AI is analyzing frames and generating your video...</span>
          <small>Processing time depends on video length and hardware.</small>
        </div>
      )}
    </div>
  );
}