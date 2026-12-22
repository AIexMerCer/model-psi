# Repository Rules

## Git 上传与分支规范
- 后续上传代码到远程仓库时，**必须先在 `dev` 分支提交或将改动合并至 `dev` 分支，并推送至 `origin/dev`**。
- 未经用户明确要求，**禁止直接向 `main`（`origin/main`）分支推送代码**。
- 执行 `git add` / `git commit` 前先确认当前所在分支（必要时先切换/合并到 `dev`），且仅暂存与本次任务相关的文件。
