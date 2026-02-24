#!/usr/bin/env python3
"""
在项目根目录启动的简易 HTTP 服务，用于打开 web_demo。
- 支持 Range 请求（206），便于浏览器流式加载大视频
- 忽略客户端提前断开导致的 BrokenPipeError，避免刷屏

用法（在项目根目录执行）:
  python3 web_demo/scripts/serve.py [端口，默认 8080]
"""
import os
import re
import sys
from http.server import SimpleHTTPRequestHandler, HTTPServer


# 大文件传输时的块大小（字节）
COPY_BUF_SIZE = 512 * 1024


class QuietHTTPRequestHandler(SimpleHTTPRequestHandler):
    """支持 Range 请求，写响应时忽略 BrokenPipeError / ConnectionResetError。"""

    def copyfile(self, source, outputfile):
        try:
            super().copyfile(source, outputfile)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def send_range(self, f, start, size, total):
        """发送 206 Partial Content，并忽略写断开的错误。"""
        self.send_response(206, "Partial Content")
        self.send_header("Content-Range", "bytes %d-%d/%d" % (start, start + size - 1, total))
        self.send_header("Content-Length", str(size))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Type", self.guess_type(getattr(self, "_path", self.path)))
        self.end_headers()
        try:
            f.seek(start)
            remaining = size
            while remaining > 0:
                chunk = min(COPY_BUF_SIZE, remaining)
                data = f.read(chunk)
                if not data:
                    break
                self.wfile.write(data)
                remaining -= len(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        """支持 Range 头，便于大视频流式加载。"""
        f = self.send_head()
        if f is None:
            return
        try:
            range_header = self.headers.get("Range")
            total = os.fstat(f.fileno()).st_size
            if range_header and total > 0:
                m = re.match(r"bytes=(\d*)-(\d*)", range_header)
                if m:
                    start_s, end_s = m.group(1), m.group(2)
                    start = int(start_s) if start_s else 0
                    end = int(end_s) if end_s else total - 1
                    end = min(end, total - 1)
                    if start <= end:
                        size = end - start + 1
                        self.send_range(f, start, size, total)
                        f.close()
                        return
            self.send_response(200)
            self.send_header("Content-Length", str(total))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Type", self.guess_type(getattr(self, "_path", self.path)))
            self.end_headers()
            self.copyfile(f, self.wfile)
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            if f:
                try:
                    f.close()
                except Exception:
                    pass

    def send_head(self):
        """复制父类逻辑但对目录请求不改变，仅对文件返回 f 并让 do_GET 发头。"""
        path = self.translate_path(self.path)
        if os.path.isdir(path):
            if not self.path.endswith("/"):
                self.send_response(301)
                self.send_header("Location", self.path + "/")
                self.end_headers()
                return None
            for index in "index.html", "index.htm":
                index = os.path.join(path, index)
                if os.path.exists(index):
                    path = index
                    break
            else:
                return self.list_directory(path)
        ctype = self.guess_type(path)
        try:
            f = open(path, "rb")
        except OSError:
            self.send_error(404, "File not found")
            return None
        try:
            os.fstat(f.fileno())
        except Exception:
            f.close()
            raise
        self._path = path
        return f

    def log_message(self, format, *args):
        if self.log_request and len(args) > 1 and args[1][0] != "2":
            sys.stderr.write("%s - - [%s] %s\n" % (self.address_string(), self.log_date_time_string(), format % args))


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8080
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    os.chdir(root)
    server = HTTPServer(("", port), QuietHTTPRequestHandler)
    print("Serving at http://0.0.0.0:%d/  (web_demo: http://localhost:%d/web_demo/)" % (port, port))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
        server.shutdown()


if __name__ == "__main__":
    main()
