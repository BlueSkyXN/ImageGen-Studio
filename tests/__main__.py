"""在仓库根目录运行 python -m tests，执行离线 CPU 回归。"""

import ipaddress
import os
import sys
import unittest
from importlib.util import find_spec


class OfflineResult(unittest.TextTestResult):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.missing = {"tests.test_asset_downloads", "tests.test_ui_smoke"}

    def addSuccess(self, test):
        self.missing.discard(type(test).__module__)
        super().addSuccess(test)

    def wasSuccessful(self):
        return super().wasSuccessful() and not self.skipped and not self.missing


def block_network(event, args):
    if event == "socket.getaddrinfo":
        # 图片地址校验需要解析 IP 字面量，这一步不查询 DNS。
        try:
            ipaddress.ip_address(args[0])
            return
        except ValueError:
            pass
    elif event not in {
        "socket.connect", "socket.sendto", "socket.sendmsg",
        "socket.gethostbyname", "socket.gethostbyaddr",
    }:
        return
    raise RuntimeError(f"离线回归禁止网络访问，请模拟 {event}")


def main():
    os.environ.update(
        CUDA_VISIBLE_DEVICES="",
        GRADIO_ANALYTICS_ENABLED="False",
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
    )
    sys.addaudithook(block_network)
    missing = []
    for name in ("gradio", "mcp", "yaml", "PIL", "requests"):
        spec = find_spec(name)
        # 缺少 PyYAML 时，仓库里的 yaml/ 仍会被识别为命名空间包。
        if spec is None or spec.loader is None:
            missing.append(name)
    if missing:
        sys.exit(f"缺少模块 {', '.join(missing)}，请运行 python -m pip install -r requirements-test.txt")

    suite = unittest.defaultTestLoader.discover("tests", top_level_dir=".")
    result = unittest.TextTestRunner(verbosity=2, resultclass=OfflineResult).run(suite)
    if result.missing:
        print(f"以下测试模块没有通过的用例：{', '.join(sorted(result.missing))}", file=sys.stderr)
    return not result.wasSuccessful()


if __name__ == "__main__":
    sys.exit(main())
