from aiohttp import web
import cv2
import asyncio
import os

# Homepage route
async def home(request):
    return web.Response(
        text="""
        <!DOCTYPE html>
        <html>
        <head>
            <title>WorldForge</title>
            <style>
                body {
                    background: #101820;
                    color: white;
                    font-family: Arial;
                    text-align: center;
                    padding: 40px;
                }
                img {
                    width: 80%;
                    max-width: 900px;
                    border: 2px solid #00c8ff;
                    border-radius: 10px;
                }
            </style>
        </head>
        <body>
            <h1>WorldForge</h1>
            <h3>AI-Powered Video Processing</h3>
            <p>Robot movement video stream</p>
            <img src="/video" alt="Robot video stream">
        </body>
        </html>
        """,
        content_type="text/html"
    )


# Video streaming route
async def video_stream(request):

    response = web.StreamResponse(
        headers={
            "Content-Type": "multipart/x-mixed-replace; boundary=frame",
            "Access-Control-Allow-Origin": "*"
        }
    )

    await response.prepare(request)

    # Locate video relative to project root
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    video_path = os.path.join(
        base_dir,
        "src",
        "dataset",
        "raw",
        "bair_trajectory_69.mp4"
    )

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        await response.write_eof()
        print(f"Error: Cannot open video: {video_path}")
        return response

    try:
        while True:

            success, frame = cap.read()

            # Restart video when it ends
            if not success:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                await asyncio.sleep(0.05)
                continue

            # Convert frame into JPEG
            success, buffer = cv2.imencode(".jpg", frame)

            if not success:
                continue

            # Send frame to frontend
            await response.write(
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n"
                + buffer.tobytes()
                + b"\r\n"
            )

            await asyncio.sleep(0.05)

    except (ConnectionResetError, asyncio.CancelledError):
        pass

    finally:
        cap.release()

    return response


# Initialize application
app = web.Application()

# Register routes
app.router.add_get("/", home)
app.router.add_get("/video", video_stream)


# Start server
if __name__ == "__main__":
    print("Starting WorldForge server...")
    web.run_app(app, host="127.0.0.1", port=8080)
