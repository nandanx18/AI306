"""Local web server with a workspace-backed document upload endpoint.
Run: python server.py  (then open http://127.0.0.1:8000)
Uploaded .txt/.md files are saved in ./uploads/.
"""
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from email.parser import BytesParser
from email.policy import default
from pathlib import Path
import json
import re

ROOT = Path(__file__).resolve().parent
UPLOADS = ROOT / "uploads"
UPLOADS.mkdir(exist_ok=True)
MAX_UPLOAD = 5 * 1024 * 1024

class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def send_json(self, status, payload):
        data = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        if self.path != "/upload":
            return self.send_json(404, {"error": "Not found"})
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > MAX_UPLOAD:
            return self.send_json(413, {"error": "Choose a file smaller than 5 MB."})
        content_type = self.headers.get("Content-Type", "")
        if "multipart/form-data" not in content_type:
            return self.send_json(400, {"error": "Expected a file upload."})
        body = self.rfile.read(length)
        message = BytesParser(policy=default).parsebytes(
            b"Content-Type: " + content_type.encode("ascii") + b"\r\nMIME-Version: 1.0\r\n\r\n" + body
        )
        part = next((p for p in message.iter_parts() if p.get_param("name", header="content-disposition") == "file"), None)
        if part is None or not part.get_filename():
            return self.send_json(400, {"error": "No file was selected."})
        original = Path(part.get_filename()).name
        suffix = Path(original).suffix.lower()
        if suffix not in {".txt", ".md"}:
            return self.send_json(415, {"error": "Only .txt and .md files are supported. Use the Course Catalog block format."})
        raw = part.get_payload(decode=True) or b""
        if len(raw) > MAX_UPLOAD:
            return self.send_json(413, {"error": "Choose a file smaller than 5 MB."})
        try:
            content = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            return self.send_json(400, {"error": "The file must be UTF-8 text."})
        safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(original).stem).strip("._") or "document"
        target = UPLOADS / f"{safe_name}{suffix}"
        counter = 2
        while target.exists():
            target = UPLOADS / f"{safe_name}_{counter}{suffix}"
            counter += 1
        target.write_text(content, encoding="utf-8")
        return self.send_json(200, {"message": "File saved in your workspace uploads folder.", "filename": target.name, "path": f"uploads/{target.name}", "content": content})

if __name__ == "__main__":
    print("Course Catalog QA is running at http://127.0.0.1:8000")
    print(f"Uploaded files will be stored in: {UPLOADS}")
    ThreadingHTTPServer(("127.0.0.1", 8000), Handler).serve_forever()
