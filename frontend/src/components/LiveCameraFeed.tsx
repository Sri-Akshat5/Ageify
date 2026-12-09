import React, { useEffect, useRef, useState } from "react";
import { FaceCanvasOverlay } from "./FaceCanvasOverlay";

interface LiveCameraFeedProps {
  onCaptureFrame?: (imageBase64: string) => void;
  onProbeFrame?: (imageBase64: string) => void;
  boundingBox?: { x: number; y: number; width: number; height: number } | null;
  landmarks?: Array<[number, number, number]>;
  showLandmarks?: boolean;
  qualityPassed?: boolean;
  instruction?: string;
  countdownSec?: number | null;
  streamingFps?: number;
}

export const LiveCameraFeed: React.FC<LiveCameraFeedProps> = ({
  onCaptureFrame,
  onProbeFrame,
  boundingBox,
  landmarks,
  showLandmarks = true,
  qualityPassed = true,
  instruction = "Position your face inside the oval guide",
  countdownSec = null,
  streamingFps = 0,
}) => {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const [devices, setDevices] = useState<MediaDeviceInfo[]>([]);
  const [selectedDeviceId, setSelectedDeviceId] = useState<string>("");
  const [permissionError, setPermissionError] = useState<string | null>(null);

  useEffect(() => {
    let activeStream: MediaStream | null = null;

    async function startCamera() {
      setPermissionError(null);
      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: selectedDeviceId
            ? { deviceId: { exact: selectedDeviceId }, width: 640, height: 480 }
            : { facingMode: "user", width: 640, height: 480 },
          audio: false,
        });
        activeStream = stream;
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
        }
        const allDevices = await navigator.mediaDevices.enumerateDevices();
        setDevices(allDevices.filter((d) => d.kind === "videoinput"));
      } catch (err) {
        setPermissionError(
          err instanceof Error
            ? `Camera access denied or unavailable: ${err.message}`
            : "Camera access denied or unavailable."
        );
      }
    }

    startCamera();
    return () => {
      activeStream?.getTracks().forEach((t) => t.stop());
    };
  }, [selectedDeviceId]);

  useEffect(() => {
    if (!streamingFps || !onCaptureFrame) return;
    const interval = window.setInterval(() => {
      const base64 = grabFrame();
      if (base64) onCaptureFrame(base64);
    }, Math.round(1000 / streamingFps));
    return () => window.clearInterval(interval);
  }, [streamingFps, onCaptureFrame]);

  useEffect(() => {
    if (streamingFps || !onProbeFrame || permissionError) return;
    const interval = window.setInterval(() => {
      const base64 = grabFrame();
      if (base64) onProbeFrame(base64);
    }, 800);
    return () => window.clearInterval(interval);
  }, [streamingFps, onProbeFrame, permissionError]);

  const grabFrame = (): string | null => {
    const video = videoRef.current;
    if (!video || video.readyState < 2) return null;
    const canvas = document.createElement("canvas");
    canvas.width = video.videoWidth || 640;
    canvas.height = video.videoHeight || 480;
    const ctx = canvas.getContext("2d");
    if (!ctx) return null;
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    return canvas.toDataURL("image/jpeg", 0.85);
  };

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2 text-xs font-medium text-slate-600">
          <span
            className={`inline-block h-2 w-2 rounded-full ${
              permissionError ? "bg-red-500" : qualityPassed ? "bg-emerald-500" : "bg-amber-500"
            }`}
          />
          <span>{instruction}</span>
        </div>

        <div className="flex items-center gap-2">
          {countdownSec !== null && (
            <span className="rounded bg-slate-100 px-2 py-0.5 font-mono text-xs font-medium tabular-nums text-slate-700">
              {countdownSec}s
            </span>
          )}
          {devices.length > 1 && (
            <select
              value={selectedDeviceId}
              onChange={(e) => setSelectedDeviceId(e.target.value)}
              className="rounded-md border border-slate-300 bg-white px-2 py-1 text-xs text-slate-700 focus:border-blue-600 focus:outline-none"
            >
              {devices.map((d, i) => (
                <option key={d.deviceId} value={d.deviceId}>
                  {d.label || `Camera ${i + 1}`}
                </option>
              ))}
            </select>
          )}
        </div>
      </div>

      <div className="relative aspect-[4/3] w-full overflow-hidden rounded-xl border border-slate-200 bg-slate-950 shadow-inner">
        {permissionError ? (
          <div className="flex h-full flex-col items-center justify-center p-6 text-center text-sm text-slate-200">
            <p className="font-medium text-red-300">{permissionError}</p>
            <p className="mt-1 text-xs text-slate-400">
              Enable camera permissions or upload a photo instead.
            </p>
          </div>
        ) : (
          <>
            <video
              ref={videoRef}
              autoPlay
              playsInline
              muted
              className="h-full w-full object-cover"
            />
            <FaceCanvasOverlay
              width={640}
              height={480}
              boundingBox={boundingBox}
              landmarks={landmarks}
              showLandmarks={showLandmarks}
              qualityPassed={qualityPassed}
            />
          </>
        )}
      </div>
    </div>
  );
};

