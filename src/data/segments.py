from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import List, Optional

import pandas as pd


@dataclass
class Segment:
    participant_id: int
    segment_id: int
    start: float
    end: float
    text: str
    split: str
    phq8_score: int
    label: int

    def to_dict(self):
        return asdict(self)


def build_participant_segments(
    transcript: pd.DataFrame,
    participant_id: int,
    split: str,
    phq8_score: int,
    label: int,
    min_segment_sec: float = 5.0,
    max_segments: Optional[int] = None,
) -> List[Segment]:

    if "speaker" not in transcript.columns:
        raise ValueError("Transcript missing speaker column")

    required = {"start_time", "stop_time", "speaker"}
    missing = required - set(transcript.columns)

    if missing:
        raise ValueError(
            f"Transcript missing required columns: {sorted(missing)}"
        )

    rows = transcript.copy()

    rows["speaker_norm"] = (
        rows["speaker"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    rows = rows.sort_values("start_time").reset_index(drop=True)

    participant_names = {
        "participant",
        "patient",
        "subject",
    }

    segments: List[Segment] = []
    segment_id = 0

    pending_start = None
    pending_end = None
    pending_text: List[str] = []

    def add_segment(start: float, end: float, text: str):
        nonlocal segment_id

        if end - start < min_segment_sec:
            return

        segments.append(
            Segment(
                participant_id=participant_id,
                segment_id=segment_id,
                start=float(start),
                end=float(end),
                text=text.strip(),
                split=split,
                phq8_score=phq8_score,
                label=label,
            )
        )

        segment_id += 1

    def flush_pending():
        nonlocal pending_start
        nonlocal pending_end
        nonlocal pending_text

        if pending_start is None or pending_end is None:
            return

        duration = pending_end - pending_start

        if duration >= min_segment_sec:
            current = pending_start

            while current + min_segment_sec <= pending_end:

                seg_end = current + min_segment_sec

                add_segment(
                    current,
                    seg_end,
                    " ".join(pending_text),
                )

                current = seg_end

        pending_start = None
        pending_end = None
        pending_text = []

    for _, row in rows.iterrows():

        speaker = row["speaker_norm"]

        start = float(row["start_time"])
        end = float(row["stop_time"])

        if end <= start:
            continue

        text = str(row.get("value", "") or "").strip()

        # ---------------------------------------------------------
        # Interviewer / Ellie turn
        #
        # This terminates the current participant-response group.
        # ---------------------------------------------------------
        if speaker not in participant_names:
            flush_pending()
            continue

        duration = end - start

        # ---------------------------------------------------------
        # Participant response >= 5 seconds
        #
        # Divide into non-overlapping segments of at least 5 sec.
        # ---------------------------------------------------------
        if duration >= min_segment_sec:

            # Finish any previously accumulated short responses.
            flush_pending()
            add_segment(start, end, text)

            # current = start

            # while current + min_segment_sec <= end:

            #     seg_end = current + min_segment_sec

            #     add_segment(
            #         current,
            #         seg_end,
            #         text,
            #     )

            #     current = seg_end

            #     if (
            #         max_segments is not None
            #         and len(segments) >= max_segments
            #     ):
            #         return segments[:max_segments]

            # Remaining tail shorter than 5 sec is discarded.        
            
        # ---------------------------------------------------------
        # Participant response < 5 seconds
        #
        # Combine contiguous participant responses until >= 5 sec.
        # ---------------------------------------------------------
        else:

            if pending_start is None:

                pending_start = start
                pending_end = end
                pending_text = [text]

            else:

                # Transcript responses are considered contiguous
                # when the next participant response begins at or
                # immediately after the previous response.
                if start >= pending_end:

                    pending_end = end
                    pending_text.append(text)

                else:

                    flush_pending()

                    pending_start = start
                    pending_end = end
                    pending_text = [text]

            if (
                pending_start is not None
                and pending_end is not None
                and pending_end - pending_start >= min_segment_sec
            ):

                flush_pending()

            if (
                max_segments is not None
                and len(segments) >= max_segments
            ):
                return segments[:max_segments]

    # Flush the final participant-response group.
    flush_pending()

    if max_segments is not None:
        return segments[:max_segments]

    return segments