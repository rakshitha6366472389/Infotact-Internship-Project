
import asyncio
import json
import os
import sys

import av
import cv2
import numpy as np

from aiohttp import web
from aiortc import (
    RTCPeerConnection,
    RTCSessionDescription,
    VideoStreamTrack
)

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

sys.path.insert(0, PROJECT_ROOT)

from src.dit.inference import WorldForgeInference
from src.vae.decode_frame import WorldForgeDecoder


pcs = set()

frame_lock = asyncio.Lock()

# Prevent overlapping DiT generation
generation_lock = asyncio.Lock()

ACTION_VECTORS = {
    "MOVE_FORWARD": [0.05, 0.0, 0.0, 0.0],
    "TURN_LEFT": [0.0, -0.05, 0.0, 0.0],
    "MOVE_BACKWARD": [-0.05, 0.0, 0.0, 0.0],
    "TURN_RIGHT": [0.0, 0.05, 0.0, 0.0],
    "IDLE": [0.0, 0.0, 0.0, 0.0]
}


print("\nLoading WorldForge DiT model...")
dit = WorldForgeInference()

print("\nLoading WorldForge VAE decoder...")
decoder = WorldForgeDecoder()

print("\nWorldForge models loaded successfully!")


FRAME_PATH = os.path.join(
    PROJECT_ROOT,
    "src",
    "dataset",
    "processed",
    "test_generated_frame.png"
)

initial_image = cv2.imread(FRAME_PATH)

if initial_image is None:
    initial_image = np.zeros(
        (64, 64, 3),
        dtype=np.uint8
    )

initial_image = cv2.cvtColor(
    initial_image,
    cv2.COLOR_BGR2RGB
)

latest_frame = cv2.resize(
    initial_image,
    (640, 480)
)


async def generate_frame(action):

    global latest_frame

    if action == "IDLE":
        print("Robot is idle. Keeping current frame.")
        return

    action_vector = ACTION_VECTORS.get(action)

    if action_vector is None:
        print("Unknown action:", action)
        return

    async with generation_lock:

        try:
            print("\nGenerating frame for:", action)

            latent = await asyncio.to_thread(
                dit.generate,
                action_vector
            )

            frame = await asyncio.to_thread(
                decoder.decode,
                latent
            )

            frame = cv2.resize(
                frame,
                (640, 480),
                interpolation=cv2.INTER_LINEAR
            )

            async with frame_lock:
                latest_frame = frame

            print("Generated frame updated successfully!")

        except Exception as error:
            print("Frame generation error:", error)


class WorldForgeVideoTrack(VideoStreamTrack):

    async def recv(self):

        pts, time_base = await self.next_timestamp()

        async with frame_lock:
            current_frame = latest_frame.copy()

        video_frame = av.VideoFrame.from_ndarray(
            current_frame,
            format="rgb24"
        )

        video_frame.pts = pts
        video_frame.time_base = time_base

        return video_frame


def receive_action(channel):

    @channel.on("message")
    def on_message(message):

        try:
            data = json.loads(message)

            action = data.get("action", "IDLE")

            print("Received action:", action)

            asyncio.create_task(
                generate_frame(action)
            )

        except Exception as error:
            print("Action message error:", error)


async def offer(request):

    params = await request.json()

    offer_description = RTCSessionDescription(
        sdp=params["sdp"],
        type=params["type"]
    )

    pc = RTCPeerConnection()
    pcs.add(pc)

    print("\nNew WebRTC connection request")

    @pc.on("datachannel")
    def on_datachannel(channel):

        print("DataChannel connected:", channel.label)

        receive_action(channel)

    @pc.on("connectionstatechange")
    async def on_connectionstatechange():

        print("Connection state:", pc.connectionState)

        if pc.connectionState in [
            "failed",
            "closed",
            "disconnected"
        ]:
            await pc.close()
            pcs.discard(pc)

    pc.addTrack(WorldForgeVideoTrack())

    await pc.setRemoteDescription(offer_description)

    answer = await pc.createAnswer()

    await pc.setLocalDescription(answer)

    return web.json_response({
        "sdp": pc.localDescription.sdp,
        "type": pc.localDescription.type
    })


@web.middleware
async def cors_middleware(request, handler):

    if request.method == "OPTIONS":
        response = web.Response()
    else:
        response = await handler(request)

    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Methods"] = "POST, OPTIONS"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"

    return response


async def close_connections(app):

    await asyncio.gather(
        *[pc.close() for pc in pcs]
    )

    pcs.clear()


app = web.Application(
    middlewares=[cors_middleware]
)

app.router.add_post("/offer", offer)
app.router.add_options("/offer", offer)

app.on_shutdown.append(close_connections)


if __name__ == "__main__":

    print("\nStarting WorldForge WebRTC Backend...")

    web.run_app(
        app,
        host="127.0.0.1",
        port=8081
    )
