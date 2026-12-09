import React, { useRef, useState } from "react";
import { FaceCanvasOverlay } from "../components/FaceCanvasOverlay";
import { LiveCameraFeed } from "../components/LiveCameraFeed";

const TOTAL_AGE_FRAMES = 5;

const FEEDBACK_LABELS: Record<string, string> = {
  HOLD_STEADY: "Hold steady and look directly at the camera.",
  INCONSISTENT_FRAMES: "Too much movement between frames. Keep still during the 1-second scan.",
  IMPROVE_LIGHTING: "Improve lighting — avoid harsh backlight or very dark rooms.",
  MOVE_CLOSER: "Move closer so your face fills more of the oval guide.",
  MOVE_FARTHER: "Move slightly farther from the camera.",
  KEEP_FACE_INSIDE_FRAME: "Center your full face inside the oval guide.",
  SINGLE_FACE_ONLY: "Only one person should be visible in the frame.",
  LOW_FACE_CONFIDENCE: "Face not clearly visible. Face the camera directly.",
  INSUFFICIENT_QUALITY_FRAMES: "Not enough clear frames captured. Please try again.",
};

interface AgeApiResponse {
  decision?: string;
  estimatedAge?: number | null;
  ageGroup?: string | null;
  confidence?: string;
  framesAccepted?: number;
  minimumAge?: number;
  ageThresholdPassed?: boolean;
  feedback?: string[];
  face?: {
    boundingBox?: { x: number; y: number; width: number; height: number } | null;
    detectionScore?: number;
  };
  error?: string;
}

export const StandaloneCameraPage: React.FC = () => {
  const [minimumAge, setMinimumAge] = useState<string>("");
  const [loading, setLoading] = useState(false);
  const [responseJson, setResponseJson] = useState<AgeApiResponse | null>(null);
  const [boundingBox, setBoundingBox] = useState<{ x: number; y: number; width: number; height: number } | null>(null);
  const collectedFramesRef = useRef<string[]>([]);
  const probingRef = useRef(false);
  const [recordingAge, setRecordingAge] = useState(false);
  const [frameProgress, setFrameProgress] = useState(0);
  const [faceCentered, setFaceCentered] = useState(false);
  const [detectionPaused, setDetectionPaused] = useState(false);
  const [uploadedImage, setUploadedImage] = useState<string | null>(null);
  const [uploadedDims, setUploadedDims] = useState<{ width: number; height: number } | null>(null);

  const isFaceInsideOval = (box: { x: number; y: number; width: number; height: number } | null | undefined) => {
    if (!box) return false;
    const cx = box.x + box.width / 2;
    const cy = box.y + box.height / 2;
    const dx = (cx - 320) / (640 * 0.16);
    const dy = (cy - 240) / (480 * 0.25);
    return dx * dx + dy * dy <= 1.0 && box.width >= 65 && box.height >= 65;
  };

  const handleProbeFrame = async (imageBase64: string) => {
    if (detectionPaused || probingRef.current || recordingAge || loading) return;
    probingRef.current = true;
    try {
      const resp = await fetch("/internal/v1/face/detect", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ imageBase64 }),
      });
      if (!resp.ok) return;
      const det = await resp.json();
      const box = det.faceDetected && det.faceCount === 1 ? det.boundingBox : null;
      setBoundingBox(box);
      setFaceCentered(isFaceInsideOval(box));
    } catch {
      setFaceCentered(false);
    } finally {
      probingRef.current = false;
    }
  };

  const runAgeVerify = async (payload: { imageBase64?: string; framesBase64?: string[] }) => {
    setLoading(true);
    try {
      const body: Record<string, unknown> = { ...payload };
      const parsedMin = minimumAge.trim() ? Number(minimumAge) : null;
      if (parsedMin !== null && !Number.isNaN(parsedMin)) {
        body.minimumAge = parsedMin;
      }
      const resp = await fetch("/api/v1/verify-age", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      const data: AgeApiResponse = await resp.json();
      setResponseJson(data);
      setBoundingBox(data.face?.boundingBox ?? null);
    } catch (err) {
      setResponseJson({ error: String(err) });
    } finally {
      setLoading(false);
    }
  };

  const handleAgeFrame = async (imageBase64: string) => {
    if (!recordingAge) {
      await runAgeVerify({ imageBase64 });
      return;
    }
    collectedFramesRef.current.push(imageBase64);
    const count = collectedFramesRef.current.length;
    setFrameProgress(count);
    if (count >= TOTAL_AGE_FRAMES) {
      setRecordingAge(false);
      const frames = [...collectedFramesRef.current];
      collectedFramesRef.current = [];
      await runAgeVerify({ framesBase64: frames });
    }
  };

  const handleUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result !== "string") return;
      const dataUrl = reader.result;
      setRecordingAge(false);
      setResponseJson(null);
      setBoundingBox(null);
      setUploadedImage(dataUrl);
      const probe = new Image();
      probe.onload = () => {
        setUploadedDims({ width: probe.naturalWidth || 640, height: probe.naturalHeight || 480 });
      };
      probe.src = dataUrl;
      runAgeVerify({ imageBase64: dataUrl });
    };
    reader.readAsDataURL(file);
  };

  const decision = responseJson?.decision;
  const isSuccess = decision === "VERIFIED" || decision === "PASS";
  const isFail = decision === "FAIL" || Boolean(responseJson?.error);

  const bannerClass = !responseJson
    ? "border-slate-200 bg-slate-50 text-slate-700"
    : isSuccess
      ? "border-emerald-200 bg-emerald-50 text-emerald-900"
      : isFail
        ? "border-red-200 bg-red-50 text-red-900"
        : "border-amber-200 bg-amber-50 text-amber-900";

  const badgeClass = isSuccess
    ? "bg-emerald-600 text-white"
    : isFail
      ? "bg-red-600 text-white"
      : "bg-amber-500 text-white";

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-1">
        <h1 className="text-2xl font-semibold tracking-tight text-slate-900">
          Age Verification
        </h1>
        <p className="text-sm text-slate-500">
          Center your face inside the guide for a quick 1-second scan, or upload a photo.
        </p>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="lg:col-span-7 space-y-4 rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 pb-4">
            <div className="flex flex-wrap items-center gap-2 text-xs">
              <span className="font-medium text-slate-600">Minimum Age:</span>
              {["", "13", "18", "21"].map((preset) => (
                <button
                  key={preset || "none"}
                  type="button"
                  onClick={() => setMinimumAge(preset)}
                  className={`rounded-full px-2.5 py-1 font-medium transition ${minimumAge === preset
                    ? "bg-slate-900 text-white"
                    : "bg-slate-100 text-slate-600 hover:bg-slate-200"
                    }`}
                >
                  {preset ? `${preset}+` : "Optional"}
                </button>
              ))}
              <input
                type="number"
                min={1}
                max={99}
                placeholder="Custom"
                value={minimumAge}
                onChange={(e) => setMinimumAge(e.target.value)}
                className="w-16 rounded-lg border border-slate-300 px-2 py-1 font-mono text-xs focus:border-slate-900 focus:outline-none"
              />
            </div>

            <div className="flex items-center gap-2">
              {!uploadedImage && (
                <button
                  type="button"
                  onClick={() => {
                    setDetectionPaused((prev) => {
                      const next = !prev;
                      if (next) {
                        setBoundingBox(null);
                        setFaceCentered(false);
                      }
                      return next;
                    });
                  }}
                  className={`rounded-lg border px-3 py-1.5 text-xs font-medium transition ${
                    detectionPaused
                      ? "border-emerald-300 bg-emerald-50 text-emerald-700 hover:bg-emerald-100"
                      : "border-amber-300 bg-amber-50 text-amber-700 hover:bg-amber-100"
                  }`}
                >
                  {detectionPaused ? "Resume Detection" : "Stop Detection"}
                </button>
              )}
              {uploadedImage && (
                <button
                  type="button"
                  onClick={() => {
                    setUploadedImage(null);
                    setUploadedDims(null);
                    setBoundingBox(null);
                    setResponseJson(null);
                  }}
                  className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
                >
                  Use Live Camera
                </button>
              )}
              <label className="cursor-pointer rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50">
                Upload Photo
                <input type="file" accept="image/jpeg,image/png,image/webp" onChange={handleUpload} className="hidden" />
              </label>
            </div>
          </div>

          {uploadedImage ? (
            <div className="space-y-3">
              <div className="flex items-center gap-2 text-xs font-medium text-slate-600">
                <span className={`inline-block h-2 w-2 rounded-full ${loading ? "animate-pulse bg-blue-500" : isSuccess ? "bg-emerald-500" : "bg-amber-500"}`} />
                <span>{loading ? "Processing uploaded photo..." : "Uploaded photo analyzed"}</span>
              </div>
              <div className="relative w-full overflow-hidden rounded-xl border border-slate-200 bg-slate-950">
                <img src={uploadedImage} alt="Uploaded face" className="block h-auto w-full" />
                {uploadedDims && (
                  <FaceCanvasOverlay
                    width={uploadedDims.width}
                    height={uploadedDims.height}
                    boundingBox={boundingBox}
                    showLandmarks={false}
                    showOval={false}
                  />
                )}
                {loading && (
                  <div className="absolute inset-0 flex flex-col items-center justify-center bg-slate-950/60 text-white backdrop-blur-[1px]">
                    <div className="h-7 w-7 animate-spin rounded-full border-2 border-white border-t-transparent" />
                    <span className="mt-2 text-xs font-medium">Detecting face &amp; estimating age...</span>
                  </div>
                )}
              </div>
            </div>
          ) : (
            <>
              <LiveCameraFeed
                boundingBox={boundingBox}
                showLandmarks={false}
                qualityPassed={!detectionPaused && faceCentered && decision !== "RETRY_REQUIRED"}
                streamingFps={recordingAge ? 5 : 0}
                instruction={
                  detectionPaused
                    ? "Face detection stopped — click Resume Detection to scan"
                    : recordingAge
                    ? `Hold steady — capturing frame ${frameProgress}/${TOTAL_AGE_FRAMES}`
                    : faceCentered
                    ? "Face centered — ready to verify"
                    : "Center your face inside the oval guide"
                }
                onProbeFrame={detectionPaused ? undefined : handleProbeFrame}
                onCaptureFrame={handleAgeFrame}
              />

              {recordingAge && (
                <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-100">
                  <div
                    className="h-full bg-slate-900 transition-all duration-150"
                    style={{ width: `${Math.round((frameProgress / TOTAL_AGE_FRAMES) * 100)}%` }}
                  />
                </div>
              )}

              <button
                type="button"
                disabled={!faceCentered || recordingAge || loading}
                onClick={() => {
                  collectedFramesRef.current = [];
                  setFrameProgress(0);
                  setRecordingAge(true);
                }}
                className="w-full rounded-xl bg-slate-900 px-4 py-2.5 text-sm font-medium text-white shadow-sm transition hover:bg-slate-800 disabled:cursor-not-allowed disabled:bg-slate-300"
              >
                {recordingAge
                  ? `Scanning (${frameProgress}/${TOTAL_AGE_FRAMES} frames)...`
                  : loading
                  ? "Analyzing..."
                  : faceCentered
                  ? "Verify Age"
                  : "Center Face to Enable Scan"}
              </button>
            </>
          )}
        </div>

        <div className="lg:col-span-5 flex flex-col space-y-4 rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
          <div className="flex items-center justify-between border-b border-slate-100 pb-3">
            <h2 className="text-sm font-semibold text-slate-900">Verification Result</h2>
            {decision && (
              <span className={`rounded-full px-2.5 py-0.5 text-xs font-semibold ${badgeClass}`}>
                {decision}
              </span>
            )}
          </div>

          <div className={`rounded-xl border p-4 ${bannerClass}`}>
            {!responseJson ? (
              <p className="text-sm">Run a 5-frame scan or upload a photo to view the verification result.</p>
            ) : responseJson.error ? (
              <p className="text-sm font-medium">Request Error: {responseJson.error}</p>
            ) : decision === "RETRY_REQUIRED" ? (
              <div className="space-y-1.5">
                <p className="text-sm font-semibold">Retry Required</p>
                <ul className="list-disc pl-4 text-xs space-y-1">
                  {(responseJson.feedback ?? ["INSUFFICIENT_QUALITY_FRAMES"]).map((code) => (
                    <li key={code}>{FEEDBACK_LABELS[code] ?? code}</li>
                  ))}
                </ul>
              </div>
            ) : (
              <div className="flex items-baseline justify-between">
                <div>
                  <div className="text-xs font-medium uppercase tracking-wider opacity-75">
                    Estimated Age
                  </div>
                  <div className="mt-1 text-3xl font-bold tabular-nums">
                    {responseJson.estimatedAge != null ? `${responseJson.estimatedAge} yrs` : "—"}
                  </div>
                </div>
                {responseJson.ageGroup && (
                  <span className="rounded-lg bg-white/80 px-3 py-1 text-sm font-semibold shadow-sm">
                    Group: {responseJson.ageGroup}
                  </span>
                )}
              </div>
            )}
          </div>

          <div className="grid grid-cols-2 gap-3 text-xs">
            <div className="rounded-xl border border-slate-200 bg-slate-50 p-3">
              <div className="text-slate-500">Confidence</div>
              <div className="mt-1 font-semibold text-slate-900">
                {responseJson?.confidence ?? "—"}
              </div>
            </div>
            <div className="rounded-xl border border-slate-200 bg-slate-50 p-3">
              <div className="text-slate-500">Frames Accepted</div>
              <div className="mt-1 font-semibold tabular-nums text-slate-900">
                {responseJson?.framesAccepted != null ? `${responseJson.framesAccepted}` : "—"}
              </div>
            </div>
            {responseJson?.minimumAge != null && (
              <div className="col-span-2 flex items-center justify-between rounded-xl border border-slate-200 bg-slate-50 p-3">
                <span className="text-slate-500">Minimum Age ({responseJson.minimumAge}+)</span>
                <span
                  className={`font-semibold ${responseJson.ageThresholdPassed ? "text-emerald-700" : "text-amber-700"
                    }`}
                >
                  {responseJson.ageThresholdPassed ? "Passed" : "Threshold Not Met"}
                </span>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
