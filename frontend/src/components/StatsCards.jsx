export default function StatsCards({ result }) {
  const video = result?.video_info || {};
  const summary = result?.summary || {};
  const species = summary.species_track_counts || {};

  const totalDetections = (result?.frames || []).reduce(
    (total, frame) => total + (frame.detections?.length || 0),
    0
  );

  const cards = [
    {
      label: "Unique Tracks",
      value: summary.unique_tracks ?? 0,
      icon: "◉",
    },
    {
      label: "Frame Detections",
      value: totalDetections,
      icon: "⌖",
    },
    {
      label: "Frames Analyzed",
      value: video.processed_frames ?? 0,
      icon: "▣",
    },
    {
      label: "Video Duration",
      value: `${(video.duration_seconds ?? 0).toFixed(2)} s`,
      icon: "◷",
    },
  ];

  return (
    <>
      <div className="stats-grid">
        {cards.map((card) => (
          <div className="stat-card" key={card.label}>
            <div className="stat-top">
              <span>{card.label}</span>
              <span className="stat-icon">{card.icon}</span>
            </div>
            <strong>{card.value}</strong>
          </div>
        ))}
      </div>

      <div className="species-card">
        <h3>Species Track Summary</h3>

        {Object.keys(species).length === 0 ? (
          <p className="muted">
            No confirmed animal tracks yet. Tracks require multiple frames.
          </p>
        ) : (
          <div className="species-list">
            {Object.entries(species).map(([name, count]) => (
              <div className="species-item" key={name}>
                <span>{name}</span>
                <strong>{count}</strong>
              </div>
            ))}
          </div>
        )}
      </div>
    </>
  );
}