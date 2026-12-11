# OPPO-AI-mental

《隐变量》是面向青少年的身心状态回看与情绪支持原型。用户先回看同一片段在不同活动情境下的心率线索，再选择当前需要的支持。活动反馈分别更新可执行性、完成后的帮助体验和继续意愿。

## 运行回看原型

使用 Node.js 24。在项目根目录执行以下命令，然后在开发服务地址打开 `/wearable-replay`。

```powershell
npm --prefix client ci
npm --prefix client run dev
```

回看使用标明来源的合成心率和睡眠示例。活动历史只保留在当前页面，按场地分别累积，支持清除。线上账号、倾诉、设备接入和部分模型资源需要另行配置，完整本地启动见 `START-NO-TTS.md`。

## 验证

```powershell
node --test scripts/test_support_activity_history.mjs
npm --prefix client run build
```
