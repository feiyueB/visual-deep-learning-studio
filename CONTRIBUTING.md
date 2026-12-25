# 参与开发

1. 按 [开发指南](docs/development.md) 安装依赖，用 `python scripts/dev.py` 启动。请在独立分支上修改。
2. 变更图算子时，同步形状推断、执行、独立代码导出和前端参数。Rust 改动应覆盖 Python 对照路径。
3. 运行相关 pytest、前端构建和 Playwright 测试，注明操作系统、设备模式及尚未验证的路径。
4. 提交前检查 `git diff --cached` 和提交邮箱。可选择 GitHub 提供的 noreply 地址。测试只使用项目内示例或合成数据。
5. 在 PR 中解释改动原因和验证方式。添加第三方素材时记录作者、原始链接、改动和许可。原创贡献按 [MIT](LICENSE) 分发。

遵守[行为准则](CODE_OF_CONDUCT.md)，安全问题参见[安全说明](SECURITY.md)。
