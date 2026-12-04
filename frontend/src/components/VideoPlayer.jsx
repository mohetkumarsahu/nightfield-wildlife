import { getVideoUrl } from "../services/api";

export default function VideoPlayer({ video }) {
  const videoPath = video?.download_url || video?.path;
  const videoUrl = getVideoUrl(videoPath);

  if (!videoUrl) {
    return (
      <div className="video-empty">
        <span>▶</span>
        <p>Annotated video will appear here after processing.</p>
      </div>
    );
  }

  return (
    <div className="video-player-card">
      <div className="video-heading">
        <div>
          <h2>Annotated Output</h2>
          <p>Detection bounding boxes and tracking overlays</p>
        </div>

        <a
          href={videoUrl}
          download={video?.filename || "nightfield-output.mp4"}
          className="download-button"
        >
          ↓ Download
        </a>
      </div>

      <video
        className="video-player"
        src={videoUrl}
        controls
        playsInline
      />

      <div className="video-file-name">
        {video?.filename || "Processed wildlife video"}
      </div>
    </div>
  );
}