
import { useState } from "react";

import VideoUpload from "./components/VideoUpload";
import StatsCards from "./components/StatsCards";
import VideoPlayer from "./components/VideoPlayer";
import HistoryPanel from "./components/HistoryPanel";

import { uploadVideo } from "./services/api";


export default function App() {
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [historyRefreshKey, setHistoryRefreshKey] = useState(0);

  // =========================================
  // VIDEO UPLOAD AND PROCESSING
  // =========================================

  async function handleUpload(file) {
    setLoading(true);
    setError("");
    setResult(null);

    try {
      const data = await uploadVideo(file, 15);

      setResult(data);

      // Refresh history after successful processing
      setHistoryRefreshKey((previous) => previous + 1);

    } catch (err) {
      setError(err.message || "Something went wrong.");
    } finally {
      setLoading(false);
    }
  }

  // =========================================
  // DASHBOARD UI
  // =========================================

  return (
    <div className="app">

      {/* =====================================
          HEADER
      ===================================== */}

      <header className="topbar">

        <div className="brand">

          <div className="brand-logo">N</div>

          <div>
            <h1>NIGHTFIELD</h1>
            <span>THERMAL WILDLIFE WATCH</span>
          </div>

        </div>

        <div className="system-status">
          <span className="status-dot" />
          AI MONITORING SYSTEM
        </div>

      </header>


      {/* =====================================
          MAIN DASHBOARD
      ===================================== */}

      <main className="dashboard">

        {/* HERO SECTION */}

        <section className="hero">

          <div>

            <p className="eyebrow">
              WILDLIFE INTELLIGENCE
            </p>

            <h2>
              Wildlife Detection & Monitoring
            </h2>

            <p>
              Analyze night footage, detect animals, track movement,
              and visualize AI-generated results.
            </p>

          </div>

        </section>


        {/* =====================================
            VIDEO UPLOAD
        ===================================== */}

        <section className="upload-section">

          <VideoUpload
            onUpload={handleUpload}
            loading={loading}
          />

        </section>


        {/* =====================================
            ERROR MESSAGE
        ===================================== */}

        {error && (

          <div className="error-card">

            <strong>Processing failed</strong>

            <p>{error}</p>

          </div>

        )}


        {/* =====================================
            ANALYSIS RESULTS
        ===================================== */}

        {result && (

          <>

            {/* STATS */}

            <section className="results-section">

              <div className="section-heading">

                <div>

                  <p className="eyebrow">
                    ANALYSIS RESULTS
                  </p>

                  <h2>
                    Video Intelligence
                  </h2>

                </div>

                <span className="success-pill">
                  Analysis Complete
                </span>

              </div>

              <StatsCards result={result} />

            </section>


            {/* ANNOTATED VIDEO */}

            <section className="output-section">

              <VideoPlayer
                video={result.annotated_video}
              />

            </section>


            {/* DETECTION DETAILS */}

            <section className="detection-section">

              <h2>Detection Details</h2>

              {(result.frames || []).length === 0 ? (

                <p className="muted">
                  No frame data returned.
                </p>

              ) : (

                <div className="table-wrapper">

                  <table>

                    <thead>

                      <tr>
                        <th>Frame</th>
                        <th>Timestamp</th>
                        <th>Animal Class</th>
                        <th>Confidence</th>
                        <th>Tracks</th>
                      </tr>

                    </thead>

                    <tbody>

                      {result.frames.flatMap((frame) =>

                        (frame.detections || []).map(
                          (detection, index) => (

                            <tr key={`${frame.frame}-${index}`}>

                              <td>{frame.frame}</td>

                              <td>
                                {frame.timestamp_seconds}s
                              </td>

                              <td>
                                {detection.class_name}
                              </td>

                              <td>
                                {(detection.confidence * 100).toFixed(2)}%
                              </td>

                              <td>
                                {frame.tracks?.length || 0}
                              </td>

                            </tr>

                          )
                        )

                      )}

                    </tbody>

                  </table>

                </div>

              )}

            </section>

          </>

        )}


        {/* =====================================
            ANALYSIS HISTORY
        ===================================== */}

        <section className="history-section">

          <div className="section-heading">

            <div>

              <p className="eyebrow">
                STORED ANALYSIS
              </p>

              <h2>
                Wildlife Analysis Archive
              </h2>

            </div>

          </div>

          <HistoryPanel key={historyRefreshKey} />

        </section>

      </main>


      {/* =====================================
          FOOTER
      ===================================== */}

      <footer>

        NIGHTFIELD • THERMAL WILDLIFE MONITORING & INTELLIGENCE

      </footer>

    </div>
  );
}
