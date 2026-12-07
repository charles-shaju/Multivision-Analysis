param(
    [Parameter(Mandatory = $true)]
    [ValidateSet("Camera_1", "Camera_2", "Camera_3", "Camera_4")]
    [string]$CameraId,

    [Parameter(Mandatory = $true)]
    [string]$ServerHost,

    [Parameter(Mandatory = $true)]
    [string]$WebcamName,

    [int]$Port = 8554,
    [string]$VideoSize = "640x480",
    [int]$FrameRate = 15
)

$ffmpeg = Get-Command ffmpeg -ErrorAction SilentlyContinue
if (-not $ffmpeg) {
    throw "FFmpeg was not found. Install FFmpeg and add ffmpeg.exe to PATH."
}

$streamName = $CameraId.Replace("_", "").ToLowerInvariant()
$streamUrl = "rtsp://${ServerHost}:$Port/$streamName"
$ffmpegArgs = @(
    "-f", "dshow",
    "-video_size", $VideoSize,
    "-framerate", "$FrameRate",
    "-i", "video=$WebcamName",
    "-an",
    "-c:v", "libx264",
    "-preset", "ultrafast",
    "-tune", "zerolatency",
    "-pix_fmt", "yuv420p",
    "-b:v", "1M",
    "-f", "rtsp",
    "-rtsp_transport", "tcp",
    $streamUrl
)

Write-Host "Publishing $CameraId to $streamUrl. Press Ctrl+C to stop."
& $ffmpeg.Source @ffmpegArgs
if ($LASTEXITCODE -ne 0) {
    throw "FFmpeg exited with code $LASTEXITCODE."
}
