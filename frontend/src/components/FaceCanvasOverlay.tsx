import React, { useEffect, useRef } from "react";

interface BoundingBox {
  x: number;
  y: number;
  width: number;
  height: number;
}

interface FaceCanvasOverlayProps {
  width: number;
  height: number;
  boundingBox?: BoundingBox | null;
  landmarks?: Array<[number, number, number]>;
  showLandmarks?: boolean;
  showOval?: boolean;
  qualityPassed?: boolean;
}

export const FaceCanvasOverlay: React.FC<FaceCanvasOverlayProps> = ({
  width,
  height,
  boundingBox,
  landmarks = [],
  showLandmarks = true,
  showOval = true,
  qualityPassed = true,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    ctx.clearRect(0, 0, width, height);

    if (showOval) {
      // Subtle vignette outside the face oval guide
      const cx = width / 2;
      const cy = height / 2;
      const rx = width * 0.21;
      const ry = height * 0.34;

      ctx.save();
      ctx.fillStyle = "rgba(15, 23, 42, 0.38)";
      ctx.beginPath();
      ctx.rect(0, 0, width, height);
      ctx.ellipse(cx, cy, rx, ry, 0, 0, Math.PI * 2);
      ctx.fill("evenodd");

      // Crisp face positioning ring
      ctx.strokeStyle = qualityPassed ? "rgba(16, 185, 129, 0.9)" : "rgba(245, 158, 11, 0.95)";
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.ellipse(cx, cy, rx, ry, 0, 0, Math.PI * 2);
      ctx.stroke();

      // Inner subtle dashed guide
      ctx.strokeStyle = "rgba(255, 255, 255, 0.35)";
      ctx.lineWidth = 1.5;
      ctx.setLineDash([6, 6]);
      ctx.beginPath();
      ctx.ellipse(cx, cy, rx - 6, ry - 6, 0, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    }

    if (boundingBox) {
      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = 2;
      ctx.strokeRect(boundingBox.x, boundingBox.y, boundingBox.width, boundingBox.height);
    }

    if (showLandmarks && landmarks.length > 0 && boundingBox) {
      for (const [nx, ny, vis] of landmarks) {
        if (vis < 0.3) continue;
        const px = boundingBox.x + nx * boundingBox.width;
        const py = boundingBox.y + ny * boundingBox.height;
        ctx.fillStyle = "#34d399";
        ctx.beginPath();
        ctx.arc(px, py, 2.2, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  }, [width, height, boundingBox, landmarks, showLandmarks, qualityPassed]);

  return (
    <canvas
      ref={canvasRef}
      width={width}
      height={height}
      className="pointer-events-none absolute inset-0 h-full w-full"
    />
  );
};

