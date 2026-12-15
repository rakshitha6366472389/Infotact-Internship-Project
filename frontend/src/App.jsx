import React, { useEffect, useRef } from "react";

function App() {
  const canvasRef = useRef(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    const ctx = canvas.getContext("2d");

    // Connect to Python video backend
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.src = "http://127.0.0.1:8080/video";

    let animationId;

    const drawFrame = () => {
      if (img.complete && img.naturalWidth > 0) {
        canvas.width = img.naturalWidth;
        canvas.height = img.naturalHeight;

        ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
      }

      animationId = requestAnimationFrame(drawFrame);
    };

    drawFrame();

    return () => {
      cancelAnimationFrame(animationId);
      img.src = "";
    };
  }, []);

  return (
    <div
      style={{
        background: "#101820",
        minHeight: "100vh",
        color: "white",
        textAlign: "center",
        padding: "30px",
      }}
    >
      <h1>WorldForge</h1>
      <h2>Live Robot Video Streaming</h2>

      <canvas
        ref={canvasRef}
        style={{
          width: "80%",
          maxWidth: "900px",
          border: "2px solid #00c8ff",
          borderRadius: "10px",
        }}
      />
    </div>
  );
}

export default App;
