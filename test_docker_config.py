"""Docker 配置静态测试。

本机没有 Docker / WSL / Podman，也没有其它机器，无法真实构建镜像。
这里只校验文件结构与关键字段，避免配置漂移；运行时验证仍需在有 Docker 的环境完成。
"""

import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(name):
    return (ROOT / name).read_text(encoding="utf-8")


class DockerConfigTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dockerfile = read("Dockerfile")
        cls.compose = read("docker-compose.yml")
        cls.dockerignore = read(".dockerignore")

    def test_dockerfile_key_instructions(self):
        for fragment in (
            "FROM python:3.13-slim",
            "COPY requirements.txt",
            "pip install --no-cache-dir -r requirements.txt",
            "USER app",
            "HEALTHCHECK",
            'CMD ["uvicorn", "main:app"',
        ):
            self.assertIn(fragment, self.dockerfile)

    def test_dockerfile_references_existing_files(self):
        for name in ("requirements.txt", "main.py"):
            self.assertTrue((ROOT / name).exists(), name)
        self.assertTrue((ROOT / "web" / "index.html").exists())

    def test_compose_services_and_ports(self):
        for fragment in (
            "services:",
            "qdrant:",
            "app:",
            "image: qdrant/qdrant:v1.20.3",
            "6333:6333",
            "8000:8000",
            "depends_on:",
        ):
            self.assertIn(fragment, self.compose)

    def test_compose_wires_qdrant_and_host_ollama(self):
        for fragment in (
            "SMARTDOCS_QDRANT_URL: http://qdrant:6333",
            "host.docker.internal",
            "host-gateway",
            "qdrant_data:/qdrant/storage",
            "app_data:/app/workspace_files/data",
        ):
            self.assertIn(fragment, self.compose)

    def test_compose_declares_volumes(self):
        tail = self.compose.split("volumes:", 1)[-1]
        for name in ("qdrant_data", "app_data"):
            self.assertIn(name, tail)

    def test_dockerignore_excludes_local_state(self):
        for entry in (".venv/", "workspace_files/", "eval/reports/"):
            self.assertIn(entry, self.dockerignore)


if __name__ == "__main__":
    unittest.main()
