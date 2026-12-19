"""
Handwritten digits on the FPGA, with a GUI in the browser.

    make -C hardware/soc gui              program the FPGA, start sw/mnist_live, open the GUI
    python3 hardware/soc/gui/mnist_gui.py [--no-board] [--port 8028]

Draw a digit with the mouse, or pick an MNIST test image, and press Recognise. The image
goes to the board over the JTAG UART (juart-terminal), the board runs the tiny ViT with the
attention on the accelerator (sw/mnist_live), and the answer comes back. The Python model
(model/vit_mnist.py, the same bfloat16 weights and int8 attention as the board) answers
too, for comparison. --no-board: Python only, no FPGA needed.

The page (index.html) talks to this server:
    GET  /api/status                       {"board": true|false}
    GET  /api/test[?i=N]                   an MNIST test image (random without i)
    POST /api/prepare   {"pixels": 280x280 in [0, 1]}   drawing -> 28x28 the MNIST way
    POST /api/python    {"pixels": 784 of 0..255}       the Python model's answer
    POST /api/fpga      {"pixels": 784 of 0..255}       the board's answer (~10 s)
"""

import argparse
import json
import os
import queue
import subprocess
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "model"))
import gen_mnist_data as G      # noqa: E402  (bfloat16 weights, as on the board)
import vit_mnist as V           # noqa: E402


# ---------------- the board ----------------
class Board:
    """sw/mnist_live on the FPGA, through juart-terminal's stdin / stdout"""

    def __init__(self):
        self.proc = subprocess.Popen(["juart-terminal", "--quiet"], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     text=True, bufsize=1)
        self.lines = queue.Queue()
        self.lock = threading.Lock()            # one image on the board at a time
        self.other = []                         # juart-terminal's own messages
        threading.Thread(target=self._read, daemon=True).start()
        try:                                    # it quits at once if it cannot connect
            self.proc.wait(timeout=2)
            sys.exit("juart-terminal: " + " ".join(self.other).replace("juart-terminal: ", "")
                     + "\n(only one program can use the JTAG UART; close the other one)")
        except subprocess.TimeoutExpired:
            pass

    def _read(self):
        # keep only the protocol lines; the UART may still hold output of an earlier program
        for line in self.proc.stdout:
            if line.startswith(("READY", "RESULT", "ERROR")):
                self.lines.put(line.split())
            elif line.startswith("juart-terminal"):
                self.other.append(line.strip())
        self.lines.put(["ERROR", "juart-terminal", "stopped"])

    def classify(self, img, timeout=60):
        with self.lock:
            while not self.lines.empty():       # drop a stale READY
                self.lines.get()
            try:
                self.proc.stdin.write("IMG " + bytes(img.reshape(-1)).hex() + "\n")
                self.proc.stdin.flush()
            except BrokenPipeError:
                return {"error": "juart-terminal stopped"}
            while True:
                try:
                    w = self.lines.get(timeout=timeout)
                except queue.Empty:
                    return {"error": f"no answer from the board in {timeout} s"}
                if w[0] == "RESULT":
                    logits = np.array([int(v) for v in w[2:12]]) / 1000.0
                    return {"digit": int(w[1]), "probs": probs(logits),
                            "total_us": int(w[12]), "acc_us": int(w[13])}
                if w[0] == "ERROR":
                    return {"error": " ".join(w[1:])}


# ---------------- the Python model ----------------
PARAMS = {k: v.astype(np.float32) for k, v in np.load(V.NPZ).items()}
PARAMS = {k: G.bf16(v) if k in G.BF16 else v for k, v in PARAMS.items()}
ATTENTION = V.int8_attention(V.trained_scales())


def probs(logits):
    e = np.exp(logits - logits.max())
    return [round(float(v), 4) for v in e / e.sum()]


def python_model(img):
    logits = V.forward(img, PARAMS, ATTENTION)
    return {"digit": int(np.argmax(logits)), "probs": probs(logits)}


# ---------------- a drawing -> 28 x 28, as MNIST was made ----------------
def resize(a, h, w):
    """area average: each output pixel is the mean of the input it covers"""
    a = np.repeat(a, h, axis=0).reshape(h, a.shape[0], a.shape[1]).mean(1)
    return np.repeat(a, w, axis=1).reshape(h, w, a.shape[1]).mean(2)


def prepare(drawing):
    """MNIST digits are scaled to fit 20 x 20 (keeping the aspect ratio) and placed in the
    28 x 28 image so that their centre of mass is in the middle."""
    a = np.asarray(drawing, np.float32)
    rows, cols = np.nonzero(a > 0.05)
    if len(rows) == 0:
        return np.zeros((28, 28), np.uint8)
    a = a[rows.min():rows.max() + 1, cols.min():cols.max() + 1]
    s = 20.0 / max(a.shape)
    a = resize(a, max(1, round(a.shape[0] * s)), max(1, round(a.shape[1] * s)))
    r, c = np.indices(a.shape)
    cy, cx = (r * a).sum() / a.sum(), (c * a).sum() / a.sum()
    y0 = int(np.clip(round(14 - cy), 0, 28 - a.shape[0]))
    x0 = int(np.clip(round(14 - cx), 0, 28 - a.shape[1]))
    out = np.zeros((28, 28), np.float32)
    out[y0:y0 + a.shape[0], x0:x0 + a.shape[1]] = a
    return np.clip(out * 255 + 0.5, 0, 255).astype(np.uint8)


# ---------------- the web server ----------------
class Handler(BaseHTTPRequestHandler):
    board = None
    images = labels = None

    def log_message(self, *_):
        pass

    def send(self, obj, ctype="application/json"):
        body = obj if isinstance(obj, bytes) else json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path, _, query = self.path.partition("?")
        if path == "/":
            self.send(open(os.path.join(HERE, "index.html"), "rb").read(), "text/html")
        elif path == "/api/status":
            self.send({"board": self.board is not None})
        elif path == "/api/test":
            q = dict(p.split("=", 1) for p in query.split("&") if "=" in p)
            i = int(q["i"]) if "i" in q else int(np.random.randint(len(self.images)))
            i %= len(self.images)
            self.send({"index": i, "label": int(self.labels[i]),
                       "pixels": self.images[i].reshape(-1).tolist()})
        else:
            self.send_error(404)

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/api/prepare":
            px = np.array(req["pixels"], np.float32).reshape(280, 280)
            self.send({"pixels": prepare(px).reshape(-1).tolist()})
            return
        img = np.clip(np.array(req["pixels"]), 0, 255).astype(np.uint8).reshape(28, 28)
        if self.path == "/api/python":
            self.send(python_model(img))
        elif self.path == "/api/fpga":
            self.send(self.board.classify(img) if self.board else {"error": "no board (--no-board)"})
        else:
            self.send_error(404)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8028)
    ap.add_argument("--no-board", action="store_true", help="Python model only")
    ap.add_argument("--no-browser", action="store_true", help="do not open a browser")
    args = ap.parse_args()

    Handler.images, Handler.labels = V.load_mnist()
    Handler.board = None if args.no_board else Board()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    url = f"http://127.0.0.1:{args.port}/"
    print(f"MNIST GUI at {url} ({'Python only' if args.no_board else 'board on the JTAG UART'})"
          "; Ctrl-C to stop")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if Handler.board:
            Handler.board.proc.kill()


if __name__ == "__main__":
    main()
