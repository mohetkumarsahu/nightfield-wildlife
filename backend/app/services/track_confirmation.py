from collections import defaultdict

class TrackConfirmationManager:
    def __init__(
        self,
        min_hits=3,
        max_age=10,
        confidence_threshold=0.20
    ):
        self.min_hits = min_hits
        self.max_age = max_age
        self.confidence_threshold = confidence_threshold

        self.track_hits = defaultdict(int)
        self.track_age = defaultdict(int)
        self.track_confidence = defaultdict(float)
        self.confirmed_tracks = set()

    def update(self, tracks):
        active_ids = set()
        confirmed = []

        for track in tracks:
            track_id = track.get("track_id")

            if track_id is None:
                continue

            track_id = str(track_id)
            confidence = float(
                track.get("confidence", 0.0)
            )

            active_ids.add(track_id)
            self.track_hits[track_id] += 1
            self.track_age[track_id] = 0

            self.track_confidence[track_id] = max(
                self.track_confidence[track_id],
                confidence
            )

            if (
                self.track_hits[track_id] >= self.min_hits
                and self.track_confidence[track_id]
                >= self.confidence_threshold
            ):
                self.confirmed_tracks.add(track_id)

            track["confirmed"] = (
                track_id in self.confirmed_tracks
            )

            if track["confirmed"]:
                confirmed.append(track)

        for track_id in list(self.track_age.keys()):
            if track_id not in active_ids:
                self.track_age[track_id] += 1

                if self.track_age[track_id] > self.max_age:
                    self.track_hits.pop(track_id, None)
                    self.track_age.pop(track_id, None)
                    self.track_confidence.pop(track_id, None)
                    self.confirmed_tracks.discard(track_id)

        return confirmed

    def reset(self):
        self.track_hits.clear()
        self.track_age.clear()
        self.track_confidence.clear()
        self.confirmed_tracks.clear()
