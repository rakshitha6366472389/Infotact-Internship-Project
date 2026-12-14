
import { useState, useEffect } from "react";
import "./App.css";

function App() {
  const [pressedKey, setPressedKey] = useState("None");

  useEffect(() => {
    const handleKeyDown = (event) => {
      const key = event.key.toUpperCase();

      if (["W", "A", "S", "D"].includes(key)) {
        setPressedKey(key);
      }
    };

    window.addEventListener("keydown", handleKeyDown);

    return () => {
      window.removeEventListener("keydown", handleKeyDown);
    };
  }, []);

  return (
    <div className="app">
      <h1>WorldForge - Robot Simulator</h1>
      <p>Press W, A, S, D to control the robot.</p>
      <div className="canvas">🤖</div>
      <h2>Currently Pressed Key: {pressedKey}</h2>
      <p>W - Move Forward</p>
      <p>A - Turn Left</p>
      <p>S - Move Backward</p>
      <p>D - Turn Right</p>
    </div>
  );
}

export default App;

