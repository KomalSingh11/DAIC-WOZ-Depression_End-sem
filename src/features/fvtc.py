from __future__ import annotations

import numpy as np


def delayed_correlation_matrix(
    x: np.ndarray,
    y: np.ndarray,
    max_delay: int,
) -> np.ndarray:

    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    n = min(len(x), len(y))

    if n < 2:
        return np.zeros(max_delay + 1, dtype=np.float32)

    x = x[:n]
    y = y[:n]

    result = np.zeros(max_delay + 1, dtype=np.float64)

    for d in range(max_delay + 1):

        if d >= n:
            break

        if d == 0:
            xd = x
            yd = y
        else:
            xd = x[:-d]
            yd = y[d:]

        valid = (xd > 0) & (yd > 0)

        if np.sum(valid) < 2:
            continue

        xd = xd[valid]
        yd = yd[valid]


        num = np.sum(xd * yd)
        den = np.sqrt(
            np.sum(x * x) *
            np.sum(y * y)
        )    

        if den < 1e-8: continue
        result[d] = num / den

        # xd = xd - np.mean(xd)
        # yd = yd - np.mean(yd)

        # sx = np.std(xd)
        # sy = np.std(yd)

        # if sx < 1e-8 or sy < 1e-8:
        #     continue

        # result[d] = np.mean(xd * yd) / (sx * sy)

    return result.astype(np.float32)


def _fvtc_window(
    formants: np.ndarray,
    max_delay: int,
) -> np.ndarray:
    """
    Compute one FVTC matrix.

    Input:
        (T, 3)

    Output:
        (9, max_delay + 1)
    """

    pairs = [
        (0, 0),
        (0, 1),
        (0, 2),
        (1, 0),
        (1, 1),
        (1, 2),
        (2, 0),
        (2, 1),
        (2, 2),
    ]

    features = []

    for i, j in pairs:
        features.append(
            delayed_correlation_matrix(
                formants[:, i],
                formants[:, j],
                max_delay=max_delay,
            )
        )

    return np.stack(features, axis=0).astype(np.float32)


# def fvtc_from_formants(
#     formants: np.ndarray,
#     max_delay: int = 100,
#     window_frames: int = 80,
#     hop_frames: int = 40,
# ) -> np.ndarray:
#     """
#     Construct windowed FVTC-Formants representation.

#     Input:
#         formants: (T, 3)

#     Output:
#         (N_windows, 9, max_delay + 1)

#     Each window produces a 9 x (max_delay + 1)
#     FVTC matrix.
#     """

#     formants = np.asarray(formants, dtype=np.float64)

#     if formants.ndim != 2:
#         raise ValueError(
#             f"formants must have shape (T, 3), got {formants.shape}"
#         )

#     if formants.shape[1] < 3:
#         raise ValueError(
#             "FVTC-Formants requires at least three formants: "
#             "F1, F2 and F3."
#         )

#     if max_delay < 0:
#         raise ValueError("max_delay must be >= 0")

#     if window_frames <= 0:
#         raise ValueError("window_frames must be > 0")

#     if hop_frames <= 0:
#         raise ValueError("hop_frames must be > 0")

#     formants = formants[:, :3]

#     n_frames = formants.shape[0]

#     windows = []

#     if n_frames <= window_frames:
#         padded = np.zeros(
#             (window_frames, 3),
#             dtype=np.float64,
#         )
#         padded[:n_frames] = formants

#         windows.append(
#             _fvtc_window(
#                 padded,
#                 max_delay=max_delay,
#             )
#         )

#     else:
#         for start in range(
#             0,
#             n_frames - window_frames + 1,
#             hop_frames,
#         ):
#             end = start + window_frames

#             window = formants[start:end]

#             windows.append(
#                 _fvtc_window(
#                     window,
#                     max_delay=max_delay,
#                 )
#             )

#         # Include the final partial window if necessary.
#         last_start = (
#             (n_frames - window_frames) // hop_frames
#         ) * hop_frames

#         if last_start + window_frames < n_frames:
#             window = formants[-window_frames:]

#             windows.append(
#                 _fvtc_window(
#                     window,
#                     max_delay=max_delay,
#                 )
#             )

#     if not windows:
#         return np.zeros(
#             (1, 9, max_delay + 1),
#             dtype=np.float32,
#         )

#     return np.stack(windows, axis=0).astype(np.float32)
def fvtc_from_formants(
    formants,
    max_delay=100,
    window_frames=80,
    hop_frames=40,
):
    """
    Compute one FVTC matrix from the complete speech segment.

    Returns:
        (9, max_delay + 1)
    """
    formants = np.asarray(formants, dtype=np.float64)

    if formants.ndim != 2 or formants.shape[1] < 3:
        raise ValueError(
            f"Expected formants with shape (T, 3), got {formants.shape}"
        )

    # Use F1, F2, F3 only.
    formants = formants[:, :3]

    if formants.shape[0] < 2:
        return np.zeros(
            (9, max_delay + 1),
            dtype=np.float32,
        )

    return _fvtc_window(
        formants,
        max_delay=max_delay,
    ).astype(np.float32)

def summarize_fvtc(fvtc: np.ndarray) -> np.ndarray:
    """
    Optional fixed-size summary of an FVTC matrix.
    """

    fvtc = np.asarray(fvtc, dtype=np.float32)

    if fvtc.ndim == 2:
        return np.concatenate(
            [
                fvtc.mean(axis=1),
                fvtc.std(axis=1),
            ]
        ).astype(np.float32)

    return np.concatenate(
        [
            fvtc.mean(axis=0).ravel(),
            fvtc.std(axis=0).ravel(),
        ]
    ).astype(np.float32)