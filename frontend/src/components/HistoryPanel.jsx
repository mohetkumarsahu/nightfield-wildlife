
import { useCallback, useEffect, useState } from "react";

const API_BASE = (
  import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000/api"
).replace(/\/+$/, "");

function formatDuration(seconds = 0) {
  const total = Math.floor(Number(seconds) || 0);
  const hours = Math.floor(total / 3600);
  const minutes = Math.floor((total % 3600) / 60);
  const secs = total % 60;

  if (hours > 0) {
    return `${hours}h ${minutes}m ${secs}s`;
  }

  return `${minutes}m ${secs}s`;
}

function formatDate(dateString) {
  if (!dateString) return "Unknown date";

  const date = new Date(dateString);

  if (Number.isNaN(date.getTime())) return dateString;

  return date.toLocaleString();
}

function getDownloadUrl(record) {
  if (record.download_url) {
    if (record.download_url.startsWith("http")) {
      return record.download_url;
    }

    return `${API_BASE.replace(/\/api$/, "")}${record.download_url}`;
  }

  if (record.output_filename) {
    return `${API_BASE}/ml/videos/${encodeURIComponent(record.output_filename)}`;
  }

  return null;
}

export default function HistoryPanel({ onSelectRecord }) {
  const [records, setRecords] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [offset, setOffset] = useState(0);
  const [hasMore, setHasMore] = useState(false);
  const [selectedVideo, setSelectedVideo] = useState(null);
  const [deletingId, setDeletingId] = useState(null);

  const LIMIT = 10;

  const loadHistory = useCallback(async (currentOffset = 0) => {
    setLoading(true);
    setError("");

    try {
      const response = await fetch(
        `${API_BASE}/ml/history?limit=${LIMIT}&offset=${currentOffset}`
      );

      if (!response.ok) {
        throw new Error(`History request failed (${response.status})`);
      }

      const data = await response.json();
      const items = data.records || [];

      setRecords(items);
      setOffset(currentOffset);
      setHasMore(items.length === LIMIT);
    } catch (err) {
      setError(err.message || "Failed to load analysis history.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadHistory(0);
  }, [loadHistory]);

  async function handleDelete(record) {
    const confirmed = window.confirm(
      `Delete history record #${record.id}?\n\nThis will delete the database record, not the annotated video file.`
    );

    if (!confirmed) return;

    setDeletingId(record.id);
    setError("");

    try {
      const response = await fetch(
        `${API_BASE}/ml/history/${record.id}`,
        { method: "DELETE" }
      );

      if (!response.ok) {
        const data = await response.json().catch(() => ({}));
        throw new Error(data.detail || "Failed to delete history record.");
      }

      await loadHistory(offset);
    } catch (err) {
      setError(err.message || "Delete failed.");
    } finally {
      setDeletingId(null);
    }
  }

  function handleView(record) {
    if (onSelectRecord) {
      onSelectRecord(record);
    } else {
      setSelectedVideo(record);
    }
  }

  return (
    <section className="history-panel">
      <div className="history-header">
        <div>
          <h2>Analysis History</h2>
          <p>Previously processed wildlife videos</p>
        </div>

        <button
          className="history-refresh"
          onClick={() => loadHistory(0)}
          disabled={loading}
        >
          {loading ? "Loading..." : "↻ Refresh"}
        </button>
      </div>

      {error && (
        <div className="history-error">
          {error}
        </div>
      )}

      {loading && records.length === 0 ? (
        <div className="history-state">
          <div className="history-loader" />
          <p>Loading analysis records...</p>
        </div>
      ) : !loading && records.length === 0 ? (
        <div className="history-empty">
          <div className="history-empty-icon">◷</div>
          <h3>No analysis history yet</h3>
          <p>Processed videos will appear here.</p>
        </div>
      ) : (
        <>
          <div className="history-list">
            {records.map((record) => {
              const downloadUrl = getDownloadUrl(record);
              const species = record.species_track_counts || {};

              return (
                <article className="history-card" key={record.id}>
                  <div className="history-card-top">
                    <div className="history-file-icon">▶</div>

                    <div className="history-file-info">
                      <h3 title={record.original_filename}>
                        {record.original_filename || "Unnamed video"}
                      </h3>
                      <span>{formatDate(record.created_at)}</span>
                    </div>

                    <span className={`history-status ${record.status}`}>
                      {record.status || "completed"}
                    </span>
                  </div>

                  <div className="history-stats">
                    <div>
                      <span className="history-stat-value">
                        {record.unique_tracks ?? 0}
                      </span>
                      <span className="history-stat-label">Tracks</span>
                    </div>

                    <div>
                      <span className="history-stat-value">
                        {record.total_detections ?? 0}
                      </span>
                      <span className="history-stat-label">Detections</span>
                    </div>

                    <div>
                      <span className="history-stat-value">
                        {record.processed_frames ?? 0}
                      </span>
                      <span className="history-stat-label">Frames analyzed</span>
                    </div>

                    <div>
                      <span className="history-stat-value">
                        {formatDuration(record.duration_seconds)}
                      </span>
                      <span className="history-stat-label">Duration</span>
                    </div>
                  </div>

                  {Object.keys(species).length > 0 && (
                    <div className="history-species">
                      <span className="history-species-title">Species</span>

                      <div className="history-species-tags">
                        {Object.entries(species).map(([name, count]) => (
                          <span className="species-tag" key={name}>
                            {name} <b>{count}</b>
                          </span>
                        ))}
                      </div>
                    </div>
                  )}

                  <div className="history-actions">
                    <button
                      className="history-view-btn"
                      onClick={() => handleView(record)}
                    >
                      View Analysis
                    </button>

                    {downloadUrl && (
                      <a
                        className="history-download-btn"
                        href={downloadUrl}
                        download={record.output_filename || "nightfield.mp4"}
                        target="_blank"
                        rel="noreferrer"
                      >
                        Download Video
                      </a>
                    )}

                    <button
                      className="history-delete-btn"
                      onClick={() => handleDelete(record)}
                      disabled={deletingId === record.id}
                    >
                      {deletingId === record.id ? "Deleting..." : "Delete"}
                    </button>
                  </div>
                </article>
              );
            })}
          </div>

          <div className="history-pagination">
            <button
              onClick={() => loadHistory(Math.max(0, offset - LIMIT))}
              disabled={loading || offset === 0}
            >
              ← Previous
            </button>

            <span>
              Page {Math.floor(offset / LIMIT) + 1}
            </span>

            <button
              onClick={() => loadHistory(offset + LIMIT)}
              disabled={loading || !hasMore}
            >
              Next →
            </button>
          </div>
        </>
      )}

      {selectedVideo && (
        <div
          className="history-modal-overlay"
          onClick={() => setSelectedVideo(null)}
        >
          <div
            className="history-modal"
            onClick={(event) => event.stopPropagation()}
          >
            <div className="history-modal-header">
              <h3>{selectedVideo.original_filename}</h3>
              <button
                className="history-modal-close"
                onClick={() => setSelectedVideo(null)}
              >
                ✕
              </button>
            </div>

            {getDownloadUrl(selectedVideo) ? (
              <video
                controls
                autoPlay
                className="history-modal-video"
                src={getDownloadUrl(selectedVideo)}
              />
            ) : (
              <p>Annotated video unavailable.</p>
            )}

            <div className="history-modal-details">
              <span>Tracks: {selectedVideo.unique_tracks ?? 0}</span>
              <span>
                Detections: {selectedVideo.total_detections ?? 0}
              </span>
              <span>
                Duration: {formatDuration(selectedVideo.duration_seconds)}
              </span>
            </div>
          </div>
        </div>
      )}
    </section>
  );
}
