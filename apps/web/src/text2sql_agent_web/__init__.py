"""text2sql-agent-mvp 的 Web 界面。

FastAPI 单文件入口：
- /health
- /v1/task       （POST 跑一次 Agent）
- /v1/task/{id}  （GET 拉审计）
- /v1/tasks      （GET 最近任务列表）
- /chat          （GET 内嵌 HTML UI）
"""