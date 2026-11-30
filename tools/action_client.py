import asyncio
import websockets


async def main():
    uri = "ws://localhost:8765"

    async with websockets.connect(uri) as websocket:
        print("Connected to PoseGoalix AI Action Server.")

        while True:
            message = await websocket.recv()
            print(message)


if __name__ == "__main__":
    asyncio.run(main())