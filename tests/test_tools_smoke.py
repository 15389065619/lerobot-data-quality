"""数据构造脚本模块的导入冒烟测试。

tools/make_demo_dataset.py 与 adapters/sim_acquisition.py 都依赖 tools/v3_writer.py；
这四个文件必须同批提交，否则已跟踪文件的 import 在 HEAD 上直接失败，而 CI 的
pytest 不会触碰它们。本测试把「四个模块可导入」钉住，漏提交一个就红。
"""

from __future__ import annotations


def test_synth_script_modules_importable():
    import adapters.sim_acquisition  # noqa: F401
    import tools.make_demo_dataset  # noqa: F401
    import tools.sim_acquisition  # noqa: F401
    import tools.v3_writer  # noqa: F401
