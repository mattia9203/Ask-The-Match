param(
    [int]$NumClips = 2,
    [int]$FrameStride = 50,
    [int]$MaxFrames = 10
)

# Fetches a small SoccerNet-GSR-2024 validation smoke subset via random-access
# HTTP range reads (labels + strided frames only; does NOT download full zips).
ask-the-match dataset fetch-sample `
    --split valid `
    --num-clips $NumClips `
    --frame-stride $FrameStride `
    --max-frames $MaxFrames
