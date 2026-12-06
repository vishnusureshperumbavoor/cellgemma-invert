"""Run it: `python -m app` (or `make run`)."""

from __future__ import annotations

import argparse

from .server import build


def main() -> int:
    parser = argparse.ArgumentParser(prog="cellgemma-lab")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--data", default="runs", help="where screens.db and run directories live")
    args = parser.parse_args()

    server, api, worker = build(args.host, args.port, args.data)
    host, port = server.server_address[:2]
    print(f"cellgemma lab  ->  http://{host}:{port}", flush=True)
    print("mock mode needs no GPU; 'real' mode needs cellgemma-invert[model] on a GPU box.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopping", flush=True)
    finally:
        worker.stop()
        server.shutdown()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
