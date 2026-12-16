
import asyncio
import os

import cv2
from aiohttp import web
from aiortc import (
    RTCPeerConnection,
    RTCSessionDescription,
    VideoStreamTrack,
)
from av import VideoFrame


BASE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)

VIDEO_PATH = os.path.join(
    BASE_DIR,
    "src",
    "dataset",
    "raw",
    "bair_trajectory_69.mp4"
)

pcs = set()


# Allow React frontend to connect
@web.middleware
async def cors_middleware(request, handler):
    if request.method == "OPTIONS":
        response = web.Response()
    else:
        response = await handler(request)

    response.headers["Access-Control-Allow-Origin"] = (
        "http://localhost:5173"
    )
    response.headers["Access-Control-Allow-Methods"] = (
        "GET, POST, OPTIONS"
    )
    response.headers["Access-Control-Allow-Headers"] = (
        "Content-Type"
    )

    return response


class RobotVideoTrack(VideoStreamTrack):

    def __init__(self):
        super().__init__()

        self.cap = cv2.VideoCapture(VIDEO_PATH)

        if not self.cap.isOpened():
            raise RuntimeError(
                f"Cannot open video: {VIDEO_PATH}"
            )

    async def recv(self):
        pts, time_base = await self.next_timestamp()

        success, frame = self.cap.read()

        if not success:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            success, frame = self.cap.read()

        if not success:
            raise RuntimeError("Could not read video frame")

        video_frame = VideoFrame.from_ndarray(
            frame,
            format="bgr24"
        )

        video_frame.pts = pts
        video_frame.time_base = time_base

        return video_frame

    def stop(self):
        if self.cap.isOpened():
            self.cap.release()

        super().stop()


async def offer(request):

    params = await request.json()

    pc = RTCPeerConnection()
    pcs.add(pc)

    @pc.on("connectionstatechange")
    async def on_connectionstatechange():

        print("Connection state:", pc.connectionState)

        if pc.connectionState in ("failed", "closed"):
            await pc.close()
            pcs.discard(pc)

    try:
        await pc.setRemoteDescription(
            RTCSessionDescription(
                sdp=params["sdp"],
                type=params["type"]
            )
        )

        pc.addTrack(RobotVideoTrack())

        answer = await pc.createAnswer()

        await pc.setLocalDescription(answer)

        return web.json_response({
            "sdp": pc.localDescription.sdp,
            "type": pc.localDescription.type
        })

    except Exception:
        await pc.close()
        pcs.discard(pc)
        raise


async def receive_action(request):

    data = await request.json()

    action = data.get("action", "IDLE")

    print("Robot action received:", action)

    return web.json_response({
        "status": "success",
        "action": action
    })


async def health(request):

    return web.json_response({
        "status": "WorldForge WebRTC backend is running"
    })


async def on_shutdown(app):

    await asyncio.gather(
        *(pc.close() for pc in pcs),
        return_exceptions=True
    )

    pcs.clear()


app = web.Application(middlewares=[cors_middleware])

app.router.add_post("/offer", offer)
app.router.add_post("/action", receive_action)
app.router.add_get("/health", health)

app.on_shutdown.append(on_shutdown)


if __name__ == "__main__":

    print("Starting WorldForge WebRTC backend...")
    print("Video file:", VIDEO_PATH)

    web.run_app(
        app,
        host="127.0.0.1",
        port=8081
    )

