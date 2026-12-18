
import React, { useEffect, useRef, useState } from "react";

function WorldCanvas() {
  const canvasRef = useRef(null);
  const videoRef = useRef(null);
  const dataChannelRef = useRef(null);

  const [status, setStatus] = useState("Connecting...");
  const [currentAction, setCurrentAction] = useState("IDLE");

  useEffect(() => {
    let pc;
    let animationId;
    let active = true;

    async function startStreaming() {
      try {
        pc = new RTCPeerConnection();

        pc.addTransceiver("video", {
          direction: "recvonly"
        });

        // Create WebRTC DataChannel
        const dataChannel = pc.createDataChannel("actions");

        dataChannelRef.current = dataChannel;

        dataChannel.onopen = () => {
          console.log("Action DataChannel connected!");
          if (active) setStatus("Connected");
        };

        dataChannel.onclose = () => {
          if (active) setStatus("DataChannel closed");
        };

        dataChannel.onerror = (error) => {
          console.error("DataChannel error:", error);
        };

        // Receive video from Python
        pc.ontrack = async (event) => {
          if (!active) return;

          const video = videoRef.current;
          video.srcObject = event.streams[0];

          try {
            await video.play();
          } catch (error) {
            console.error("Video playback error:", error);
          }
        };

        pc.onconnectionstatechange = () => {
          if (active) {
            setStatus(pc.connectionState);
          }
        };

        // Create WebRTC offer
        const offer = await pc.createOffer();

        await pc.setLocalDescription(offer);

        if (pc.iceGatheringState !== "complete") {
          await new Promise((resolve) => {
            const check = () => {
              if (pc.iceGatheringState === "complete") {
                pc.removeEventListener(
                  "icegatheringstatechange",
                  check
                );
                resolve();
              }
            };

            pc.addEventListener(
              "icegatheringstatechange",
              check
            );
          });
        }

        // Send offer to Python backend
        const response = await fetch(
          "http://127.0.0.1:8081/offer",
          {
            method: "POST",
            headers: {
              "Content-Type": "application/json"
            },
            body: JSON.stringify(pc.localDescription)
          }
        );

        if (!response.ok) {
          throw new Error("WebRTC signaling failed");
        }

        const answer = await response.json();

        await pc.setRemoteDescription(answer);

      } catch (error) {
        console.error("Streaming error:", error);

        if (active) {
          setStatus("Connection failed");
        }
      }
    }

    startStreaming();

    // Draw received video on Canvas
    function drawFrame() {
      const canvas = canvasRef.current;
      const video = videoRef.current;

      if (
        canvas &&
        video &&
        video.readyState >= 2
      ) {
        const ctx = canvas.getContext("2d");

        ctx.drawImage(
          video,
          0,
          0,
          canvas.width,
          canvas.height
        );
      }

      animationId = requestAnimationFrame(drawFrame);
    }

    drawFrame();

    // Keyboard action mapping
    const keyActions = {
      w: "MOVE_FORWARD",
      a: "TURN_LEFT",
      s: "MOVE_BACKWARD",
      d: "TURN_RIGHT"
    };

    // Send action through DataChannel
    function sendAction(action) {
      const channel = dataChannelRef.current;

      if (
        !active ||
        !channel ||
        channel.readyState !== "open"
      ) {
        console.log("DataChannel is not ready");
        return;
      }

      channel.send(
        JSON.stringify({
          action: action
        })
      );

      setCurrentAction(action);

      console.log("Sent action:", action);
    }

    function handleKeyDown(event) {
      const key = event.key.toLowerCase();

      if (keyActions[key]) {
        event.preventDefault();

        if (!event.repeat) {
          sendAction(keyActions[key]);
        }
      }
    }

    function handleKeyUp(event) {
      const key = event.key.toLowerCase();

      if (keyActions[key]) {
        sendAction("IDLE");
      }
    }

    window.addEventListener("keydown", handleKeyDown);
    window.addEventListener("keyup", handleKeyUp);

    return () => {
      active = false;

      cancelAnimationFrame(animationId);

      window.removeEventListener(
        "keydown",
        handleKeyDown
      );

      window.removeEventListener(
        "keyup",
        handleKeyUp
      );

      if (pc) {
        pc.close();
      }
    };
  }, []);

  return (
    <div
      style={{
        background: "#101820",
        minHeight: "100vh",
        color: "white",
        textAlign: "center",
        padding: "30px"
      }}
    >
      <h1>WorldForge</h1>

      <h2>WebRTC Robot Sandbox</h2>

      <p>Connection Status: {status}</p>

      <p>Current Robot Action: {currentAction}</p>

      <canvas
        ref={canvasRef}
        width={640}
        height={480}
        style={{
          width: "80%",
          maxWidth: "900px",
          border: "2px solid #00c8ff",
          borderRadius: "10px",
          background: "black"
        }}
      />

      <video
        ref={videoRef}
        autoPlay
        muted
        playsInline
        style={{ display: "none" }}
      />

      <div style={{ marginTop: "20px" }}>
        <h3>Keyboard Controls</h3>
        <p>W - Move Forward</p>
        <p>A - Turn Left</p>
        <p>S - Move Backward</p>
        <p>D - Turn Right</p>
      </div>
    </div>
  );
}

export default WorldCanvas;
