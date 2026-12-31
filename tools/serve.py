"""Local preview at the same path GitHub Pages uses. Start it with: npm start

Python's own http.server queues only 5 connections, so it can drop a module when the page
loads many at once. This one queues more, and turns off caching so that a reload shows your edits.
"""
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE = "/segmentation_loss_visualization/"
PORT = 8000


class Handler(SimpleHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def __init__(self, *args):
        super().__init__(*args, directory=ROOT)

    def send_head(self):
        if self.path.startswith(BASE):
            self.path = self.path[len(BASE) - 1:]
            return super().send_head()
        if self.path in ("/", BASE[:-1]):
            self.send_response(302)
            self.send_header("Location", BASE)
            self.send_header("Content-Length", "0")
            self.end_headers()
        else:
            self.send_error(404, f"The site is at {BASE}")
        return None

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


class Server(ThreadingHTTPServer):
    request_queue_size = 128
    daemon_threads = True


if __name__ == "__main__":
    print(f"http://localhost:{PORT}{BASE}", flush=True)
    try:
        Server(("127.0.0.1", PORT), Handler).serve_forever()
    except KeyboardInterrupt:
        pass
